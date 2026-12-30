"""Linux paired benchmark. Pass the release probe, optionally --parent and --profile
(separately built with --features profile). JSON lines retain every timed sample.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
# The package initializer expects a source tree. The comparator only reads outputs.
os.environ.setdefault("NGSPICE_SOURCE", str(HERE))
from reference_tools.compare import compare_files, probe_plots, ref_plots


def diagnostics(lines):
    return [re.sub(r"( plots in | samples · )\d+\.\d{3} s$", r"\1", line)
            for line in lines if not line.startswith("PERF ")]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(raw, tsv, accepted):
    ref, = ref_plots(raw)
    probe, = probe_plots(tsv)
    data = probe["data"]
    x = data["x"]
    expected = ["x"]
    for name in ref["sigs"]:
        expected.append(name)
        if ref["complex"]:
            expected.append(f"phase({name})")
    if list(data) != expected or not x or len(tsv.read_bytes().splitlines()) != len(expected):
        raise ValueError("missing, extra or unordered vectors")
    if any(len(v) != len(x) or not all(map(math.isfinite, v)) for v in data.values()):
        raise ValueError("incomplete or non-finite output")
    if ref["kind"] == "op" and len(x) != 1:
        raise ValueError("incorrect operating point count")
    if ref["kind"] == "tran":
        # Each generated deck has one analysis, starts at zero without UIC
        # and saves the initial point plus every accepted advance.
        if len(x) != accepted + 1:
            raise ValueError("missing transient samples or extra output")
        t = ref["axis"][1]
        for axis in (t, x):
            if any(a >= b for a, b in zip(axis, axis[1:])):
                raise ValueError("non-increasing time")
        if x[0] != t[0] or not math.isclose(x[-1], t[-1], rel_tol=1e-12):
            raise ValueError("incomplete interval")
        # All generated transients reach their shared .tran maximum step.
        # Adaptive steps may differ, but no output interval may skip that grid.
        max_step = max(b - a for a, b in zip(t, t[1:]))
        if any(b - a > max_step + 8 * math.ulp(t[-1]) for a, b in zip(x, x[1:])):
            raise ValueError("missing transient samples")
    plot, = compare_files(raw, tsv)["plots"]
    signals = plot["signals"]
    if not (plot["grid_ok"] and signals and all(s["status"] == "PASS" for s in signals)):
        raise ValueError(plot)
    return dict(points=len(x), reference_points=ref["npoints"],
                ratio=max(s["ratio"] for s in signals))


def measure(exe, deck, folder, key, *, expected_error=None):
    out = folder / key
    log = folder / (key + ".log")
    reference = key == "ng"
    cmd = [exe, "-b", "-r", out, deck] if reference else [exe, deck]
    # A direct wait4 from Python can include the pre-exec Python RSS.
    # Use the same small GNU time wrapper on both sides to isolate child RSS.
    rss = folder / (key + ".rss")
    cmd = ["/usr/bin/time", "-f", "%M", "-o", rss, *cmd]
    env = os.environ.copy()
    for flag in ("TOKITO_ACCEPTED", "TOKITO_STEP_TRACE", "TOKITO_DISABLE_ORDER"):
        env.pop(flag, None)
    with log.open("wb") as err, (folder / "stdout" if reference else out).open("wb") as stdout:
        start = time.monotonic_ns()
        with subprocess.Popen(cmd, stdout=stdout, stderr=err, env=env) as child:
            _, status, usage = os.wait4(child.pid, 0)
            child.returncode = os.waitstatus_to_exitcode(status)
        wall = (time.monotonic_ns() - start) / 1e6
    if expected_error:
        if child.returncode != 1 or out.stat().st_size or expected_error not in log.read_text():
            raise ValueError(f"{key} expected {expected_error}, got exit {child.returncode}: {log.read_text()[-500:]}")
    elif child.returncode or not out.exists() or not out.stat().st_size:
        raise ValueError(f"{key} exit {child.returncode}: {log.read_text()[-500:]}")
    if key != "ng" and (b"PERF " in log.read_bytes()) != (key == "profile"):
        raise ValueError(f"{key}: wrong profiling feature")
    return dict(exit=child.returncode, ms=wall, cpu_ms=1000*(usage.ru_utime + usage.ru_stime),
                rss_kib=int(rss.read_text().splitlines()[-1]), bytes=out.stat().st_size)


def accepted_steps(exe, deck, folder):
    observed = folder / "observed"
    with observed.open("wb") as output:
        result = subprocess.run([exe, deck], stdout=output, stderr=subprocess.PIPE,
                                env=dict(os.environ, TOKITO_ACCEPTED="1"))
    if result.returncode:
        raise ValueError(f"observer exit {result.returncode}: {result.stderr[-500:]!r}")
    if digest(observed) != digest(folder / "probe"):
        raise ValueError("observer changed TSV")
    accepted, = [int(line.split()[1]) for line in result.stderr.splitlines()
                 if line.startswith(b"ACCEPTED ")]
    return accepted


def bench(deck, programs, pairs, profile):
    samples = []
    row = dict(deck=deck.stem, sha256=digest(deck), samples=samples)
    try:
        for i in range(pairs + 1):
            with tempfile.TemporaryDirectory(dir=deck.parent) as tmp:
                folder = Path(tmp)
                keys = list(programs)
                if i % 2:
                    keys.reverse()
                sample = {k: measure(programs[k], deck, folder, k) for k in keys}
                if i:
                    samples.append(sample)
                if "parent" in programs and digest(folder/"parent") != digest(folder/"probe"):
                    raise ValueError("parent TSV differs")
                accepted = accepted_steps(programs["probe"], deck, folder)
                row.update(compare(folder/"ng", folder/"probe", accepted))
                if not i and profile:
                    measure(profile, deck, folder, "profile")
                    if digest(folder/"profile") != digest(folder/"probe"):
                        raise ValueError("instrumentation changed TSV")
                    row["profile"] = {k: int(v) for line in (folder/"profile.log").read_text().splitlines()
                                      if line.startswith("PERF ") for _, k, v in [line.split()]}
                    if not row["profile"]:
                        raise ValueError("missing counters")
                    acct = folder/"acct.cir"
                    acct.write_text(deck.read_text().replace(".end\n", ".options acct\n.end\n"))
                    with tempfile.TemporaryDirectory(dir=folder) as acct_dir:
                        measure(programs["ng"], acct, Path(acct_dir), "ng")
                        row["acct"] = (Path(acct_dir)/"stdout").read_text()
        for k in programs:
            times = sorted(s[k]["ms"] for s in samples)
            row[k] = dict(ms=median(times), p90=times[math.ceil(.9*pairs)-1],
                          cpu_ms=median(s[k]["cpu_ms"] for s in samples),
                          output_bytes=max(s[k]["bytes"] for s in samples),
                          peak_kib=max(s[k]["rss_kib"] for s in samples),
                          paired=median(s["probe"]["ms"]/s[k]["ms"] for s in samples))
        row["status"] = "PASS"
    except (OSError, ValueError, KeyError, IndexError, ArithmeticError, RuntimeError) as exc:
        row.update(status="FAIL", error=str(exc))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--pairs", type=int, default=7)
    parser.add_argument("--deck", action="append")
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("need at least one pair")
    programs = dict(ng=Path(shutil.which("ngspice")), probe=args.probe.resolve())
    if args.parent:
        programs["parent"] = args.parent.resolve()
    print(json.dumps(dict(programs={k: digest(p) for k, p in programs.items()},
                          revision=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
                          rustc=subprocess.check_output(["rustc","-V"], text=True).strip())))
    failed = False
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, HERE/"decks.py"], cwd=tmp, check=True)
        decks = {p.stem: p for p in sorted(Path(tmp).glob("*.cir"))}
        for name in args.deck or decks:
            row = bench(decks[name], programs, args.pairs, args.profile)
            print(json.dumps(row), flush=True)
            failed |= row["status"] != "PASS"
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
