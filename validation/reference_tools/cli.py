"""Command line: inventory | run | report."""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from collections import Counter

from . import digital, NGSPICE, PROBE, ROOT, UPSTREAM
from . import compare as cmp
from . import inventory as inv_mod
from . import report as report_mod
from . import spicetext
from .sandbox import run_bounded

NG_WALL = 30
PROBE_WALL = 30
MAX_RAW = 80_000_000
MAX_TSV = 150_000_000
def safe_name(cid):
    return re.sub(r"[^\w.-]", "_", cid)[:80] + "_" + hashlib.sha1(cid.encode()).hexdigest()[:8]


def first_error(path, limit=3):
    out = []
    for p in (path.replace(".log", ".stderr"), path):
        try:
            lines = open(p, "r", errors="replace").read().splitlines()
        except OSError:
            continue
        for i, line in enumerate(lines):
            if re.search(r"\b(error|fatal|aborted|singular matrix|no such|cannot|unable|could not)\b", line, re.I) and not line.startswith(("Note", "Warning")):
                ctx = line.strip()
                if re.match(r"Error on line", line) and i + 2 < len(lines):
                    ctx += " " + lines[i + 1].strip() + " " + lines[i + 2].strip()
                out.append(ctx[:200])
                if len(out) >= limit:
                    return out
    return out


def bucket(msg):
    m = re.sub(r"^line \d+:\s*", "", msg)
    m = re.sub(r"`([^`]*)`", lambda g: g.group(0) if g.group(1).startswith(".") else "`X`", m)
    m = re.sub(r"\d+(\.\d+)?", "N", m)
    return m[:110]


def probe_error(errpath):
    try:
        txt = open(errpath, "r", errors="replace").read()
    except OSError:
        return ""
    m = re.search(r'Error: "(.*)"', txt, re.S)
    if m:
        return m.group(1).replace("\\n", " ").replace('\\"', '"').strip()
    m = re.search(r"panicked at ([^\n]*)\n([^\n]*)", txt)
    if m:
        return "PANIC " + m.group(1)[:80] + " :: " + m.group(2)[:100]
    return txt.strip().replace("\n", " ")[:160]


def run_probe(deck, wd, tag="probe"):
    tsv, err = os.path.join(wd, tag + ".tsv"), os.path.join(wd, tag + ".err")
    r = run_bounded([PROBE, deck], wd, tsv, err, wall_s=PROBE_WALL, as_gb=4.0, fsize_mb=200)
    r["tsv"], r["err"] = tsv, err
    return r


def run_ngspice(deck, wd, tag="ref"):
    raw, log = os.path.join(wd, tag + ".raw"), os.path.join(wd, tag + ".log")
    if os.path.exists(raw):
        os.unlink(raw)
    r = run_bounded([NGSPICE, "-n", "-b", "-r", raw, deck], wd, log, os.path.join(wd, tag + ".stderr"),
                    wall_s=NG_WALL, as_gb=3.0, fsize_mb=400)
    r["raw"], r["log"] = raw, log
    return r


def plots_signature(path):
    plots = cmp.read_raw(path)
    return [(p["plotname"], p["npoints"], [round(v.real if isinstance(v, complex) else v, 12) for v in (p["data"][p["names"][-1]][:50] if p["names"] else [])]) for p in plots]


def summarize_compare(res):
    """Fold compare_files() output into counts + outcome."""
    c = Counter()
    fails, nears = [], []
    grid_fail = []
    ref_signals = common = 0
    ref_only = probe_only = 0
    for p in res["plots"]:
        ref_signals += p["n_ref_signals"]
        common += p["n_common"]
        ref_only += len(p["ref_only"])
        probe_only += len(p["probe_only"])
        if not p["grid_ok"]:
            grid_fail.append("%s: %s" % (p["kind"], p["grid_note"]))
        for s in p["signals"]:
            c[s["status"]] += 1
            item = dict(plot=p["kind"], signal=s["name"], ratio=None if s["ratio"] is None else round(s["ratio"], 3), note=s["note"][:140])
            if s["status"] == "FAIL":
                fails.append(item)
            elif s["status"] == "NEAR":
                nears.append(item)
    fails.sort(key=lambda x: -(x["ratio"] if x["ratio"] is not None else 1e99))
    nears.sort(key=lambda x: -(x["ratio"] or 0))
    missing_plots = res["missing_plots"]
    n_cmp = c["PASS"] + c["NEAR"] + c["FAIL"]
    if c["FAIL"]:
        outcome = "FAIL_NUMERIC"
    elif grid_fail:
        outcome = "FAIL_GRID"
    elif n_cmp == 0:
        outcome = "NO_COMMON_SIGNALS"
    elif c["NEAR"]:
        outcome = "NEAR_MISS"
    elif missing_plots or ref_only or c["MISSING_PROBE"] or c["MISSING_REF"] or c["REF_QUIRK"]:
        outcome = "PASS_PARTIAL"
    else:
        outcome = "PASS_FULL"
    return dict(outcome=outcome, counts=dict(c), ref_signals=ref_signals, common_signals=common, ref_only=ref_only,
                probe_only=probe_only, n_ref_plots=res["n_ref_plots"], n_probe_plots=res["n_probe_plots"],
                missing_plots=missing_plots, extra_plots=res["extra_plots"], grid_fail=grid_fail,
                top_fail=fails[:8], top_near=nears[:4],
                ref_only_names=[n for p in res["plots"] for n in p["ref_only"]][:12])


def run_case(rec, args):
    cid = rec["id"]
    wd = os.path.join(ROOT, "work", safe_name(cid))
    shutil.rmtree(wd, ignore_errors=True)
    os.makedirs(wd)
    out = dict(id=cid, source=rec["source"], mode=rec.get("mode", "direct"), analyses=rec.get("analyses", []),
               letters=rec.get("letters", []), model_families=rec.get("model_families", []), workdir=wd)
    deck = os.path.join(wd, "deck.cir")
    if rec.get("mode") == "event-listing":
        return digital.compare(rec, wd, out)
    ref_deck = deck
    if rec["source"] in ("qa-generated", "families"):
        shutil.copyfile(rec["path"], deck)
        text = spicetext.read_text(deck)
    elif rec.get("mode") in ("include-derived", "control-derived", "control-include-derived",
                             "library-derived", "control-library-derived"):
        native = {}
        scan, mode, text, errors = inv_mod.derive_variant(rec["path"], reference=native)
        if errors or mode != rec["mode"] or hashlib.sha256(text.encode()).hexdigest() != rec["derived_sha256"]:
            raise ValueError("Changed deck or include. Rebuild the inventory.")
        if mode.endswith("library-derived"):
            if (not native or inv_mod.sha(rec["path"]) != rec["sha256"]
                    or scan["library"] != rec.get("library")):
                raise ValueError("Changed library input. Rebuild the inventory.")
            # Names are generated by the resolver, never read from the inventory.
            for name, content in native.items():
                with open(os.path.join(wd, name), "x", encoding="utf-8") as f:
                    f.write(content)
            ref_deck = os.path.join(wd, "reference.cir")
            out.update(library=scan["library"], sha256=rec["sha256"], derived_sha256=rec["derived_sha256"])
        with open(deck, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        shutil.copyfile(rec["path"], deck)
        text = spicetext.read_text(deck)
    if rec.get("mode") == "direct" and rec.get("sha256"):
        with open(deck, "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != rec["sha256"]:
                raise ValueError("Changed deck. Rebuild the inventory.")
    # ---- reference
    ng = run_ngspice(ref_deck, wd)
    out["ng_wall"] = ng["wall"]
    if ng["timed_out"]:
        out.update(outcome="REF_TIMEOUT", detail="ngspice > %ds" % NG_WALL)
        return finish(out, wd, args)
    raw_ok = os.path.exists(ng["raw"]) and os.path.getsize(ng["raw"]) > 0
    ref_err = ng["rc"] != 0 or not raw_ok
    if raw_ok and os.path.getsize(ng["raw"]) > MAX_RAW:
        out.update(outcome="REF_TOO_LARGE", detail="raw %d bytes > %d bound" % (os.path.getsize(ng["raw"]), MAX_RAW))
        return finish(out, wd, args)
    log_err = first_error(ng["log"])
    if not ref_err:
        try:
            plots = cmp.read_raw(ng["raw"])
            if not plots:
                ref_err = True
        except Exception as e:
            ref_err = True
            log_err = ["raw unreadable: %s" % e] + log_err
    # ---- probe (always, so we can report agreement on rejection)
    pr = run_probe(deck, wd)
    out["probe_wall"] = pr["wall"]
    pmsg = probe_error(pr["err"]) if pr["rc"] not in (0,) else ""
    if ref_err:
        out["ref_error"] = (log_err or ["rc=%s, no raw output" % ng["rc"]])[0]
        if pr["timed_out"]:
            out.update(outcome="REF_ERROR", detail=out["ref_error"], probe_state="timeout")
        elif pr["rc"] == 0:
            out.update(outcome="PROBE_ACCEPTS_REF_REJECTS", detail=out["ref_error"], probe_state="ok")
        elif pr["rc"] == 101:
            out.update(outcome="REF_ERROR", detail=out["ref_error"], probe_state="panic", probe_msg=pmsg)
        else:
            out.update(outcome="BOTH_REJECT", detail=out["ref_error"], probe_state="refused", probe_msg=pmsg[:200], bucket=bucket(pmsg))
        return finish(out, wd, args)
    if rec.get("mode") == "direct" and rec.get("sha256"):
        with open(deck, "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != rec["sha256"]:
                raise ValueError("Changed deck. Rebuild the inventory.")
    # ---- reference sanity: determinism check only for decks with random sources
    if rec.get("random_flag"):
        time.sleep(1.2)
        ng2 = run_ngspice(ref_deck, wd, "ref2")
        try:
            same = plots_signature(ng["raw"]) == plots_signature(ng2["raw"])
        except Exception:
            same = False
        if not same:
            out.update(outcome="REF_NONDETERMINISTIC", detail="two ngspice runs 1.2s apart differ")
            return finish(out, wd, args)
    # ---- classify probe
    if pr["timed_out"]:
        out.update(outcome="PROBE_TIMEOUT", detail="probe > %ds" % PROBE_WALL)
        return finish(out, wd, args)
    if pr["rc"] == 101 or (pr["signal"] is not None):
        out.update(outcome="PROBE_CRASH", detail=("signal %s" % pr["signal"]) if pr["signal"] else pmsg[:200], bucket=bucket(pmsg) if pmsg else "signal")
        return finish(out, wd, args)
    if pr["rc"] != 0:
        out.update(outcome="PROBE_REFUSED", detail=pmsg[:240], bucket=bucket(pmsg))
        return finish(out, wd, args)
    if os.path.getsize(pr["tsv"]) > MAX_TSV:
        out.update(outcome="PROBE_BAD_OUTPUT", detail="probe output > %d bytes" % MAX_TSV)
        return finish(out, wd, args)
    try:
        res = cmp.compare_files(ng["raw"], pr["tsv"])
    except Exception as e:
        out.update(outcome="PROBE_BAD_OUTPUT", detail="compare failed: %s: %s" % (type(e).__name__, str(e)[:150]))
        return finish(out, wd, args)
    out.update(summarize_compare(res))
    return finish(out, wd, args)


def finish(out, wd, args):
    if out["outcome"] in ("PASS_FULL",) and not args.keep_all:
        for f in os.listdir(wd):
            if f.endswith((".raw", ".tsv")):
                os.unlink(os.path.join(wd, f))
    return out


def load_inventory():
    with open(os.path.join(ROOT, "inventory", "inventory.json")) as fh:
        return json.load(fh)


def run_fingerprint(inventory):
    fingerprint = hashlib.sha256(json.dumps(inventory, sort_keys=True).encode())
    for path in [NGSPICE, PROBE] + sorted(
        os.path.join(ROOT, "reference_tools", name) for name in os.listdir(os.path.join(ROOT, "reference_tools"))
        if name.endswith(".py")
    ):
        fingerprint.update(inv_mod.sha(path).encode())
    return fingerprint.hexdigest()


def main(argv):
    ap = argparse.ArgumentParser(prog="run.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inventory", help="rebuild inventory + generated decks")
    r = sub.add_parser("run", help="run eligible cases (single CPU, sequential)")
    r.add_argument("--only", help="regex on case id")
    r.add_argument("--source", action="append", help="restrict to source: tests examples visualc paranoia_parallel qa-generated families")
    r.add_argument("--limit", type=int)
    r.add_argument("--resume", action="store_true")
    r.add_argument("--keep-all", action="store_true")
    r.add_argument("--out", default=os.path.join(ROOT, "results", "results.jsonl"))
    sub.add_parser("report", help="aggregate results into REPORT.md")
    a = ap.parse_args(argv)
    try:
        os.sched_setaffinity(0, {0})
    except (AttributeError, OSError):
        pass
    if a.cmd == "inventory":
        inv = inv_mod.build()
        c = Counter((r["source"], r["status"]) for r in inv)
        for k, v in sorted(c.items()):
            print(v, k)
        print("total entries", len(inv))
        return 0
    if a.cmd == "run":
        inv = load_inventory()
        todo = [r for r in inv if r["status"] == "eligible"]
        if a.source:
            todo = [r for r in todo if r["source"] in a.source]
        if a.only:
            pat = re.compile(a.only)
            todo = [r for r in todo if pat.search(r["id"])]
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        run_id = run_fingerprint(inv)
        done = set()
        if a.resume and os.path.exists(a.out):
            with open(a.out) as prior:
                for line in prior:
                    row = json.loads(line)
                    if row.get("run_id") != run_id:
                        ap.error("Cannot resume with different decks, executables or harness. Choose a new --out.")
                    done.add(row["id"])
        todo = [r for r in todo if r["id"] not in done]
        if a.limit:
            todo = todo[:a.limit]
        t0 = time.time()
        with open(a.out, "a" if a.resume else "w") as fh:
            for i, rec in enumerate(todo, 1):
                try:
                    res = run_case(rec, a)
                except Exception as e:                                   # harness bug must never hide a case
                    res = dict(id=rec["id"], source=rec["source"], outcome="HARNESS_ERROR", detail="%s: %s" % (type(e).__name__, str(e)[:200]))
                res["run_id"] = run_id
                if "qa" in rec:
                    res["qa"] = rec["qa"]
                fh.write(json.dumps(res) + "\n")
                fh.flush()
                print("[%d/%d %.0fs] %-28s %s" % (i, len(todo), time.time() - t0, res["outcome"], rec["id"][:90]), flush=True)
        return 0
    if a.cmd == "report":
        return report_mod.main(run_fingerprint(load_inventory()))
    return 2
