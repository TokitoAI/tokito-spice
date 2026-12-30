"""Generate self-contained ngspice decks from the upstream CMC model-QA specs (tests/<model>/<polarity>/qaSpec).

The upstream QA harness is a perl driver that shells out; we do NOT run it.  Instead each `test` block is
turned into a plain deck: model parameter file text is inlined, bias sources are explicit, and a single
analysis is emitted.  Each temperature, bias and AC stimulus has an independent case.
N(pin) uses a unity transimpedance probe as in tests/bin/ngspice.pm.
"""
import os
from pathlib import Path
import re

from . import UPSTREAM

SUITES = ["bsim3", "bsim4", "bsimsoi", "hisim", "hisimhv1", "hisimhv2", "hicum2"]
PARAM_RE = re.compile(r"([A-Za-z_]\w*)\s*=\s*\(?\s*([^()\s]+)\s*\)?")


def parse_qaspec(path):
    gen, tests, cur = {}, [], None
    stack = []
    for raw in Path(path).read_text(encoding="latin-1").splitlines():
        line = re.sub(r"//.*", "", raw).strip()
        if not line:
            continue
        m = re.match(r"`(ifdef|ifndef)\s+(\w+)", line)
        if m:
            stack.append((m.group(1) == "ifdef") == (m.group(2) == "ngspice"))
            continue
        if line.startswith("`endif"):
            if stack:
                stack.pop()
            continue
        if line.startswith("`else"):
            if stack:
                stack[-1] = not stack[-1]
            continue
        if stack and not all(stack):
            continue
        key, _, rest = line.partition(" ")
        rest = rest.strip()
        if key == "test":
            cur = dict(name=rest, modelParameters=[], instanceParameters=[])
            tests.append(cur)
            continue
        tgt = cur if cur is not None else gen
        if key in ("modelParameters", "instanceParameters"):
            tgt.setdefault(key, []).append(rest)
        else:
            tgt[key] = rest
    return gen, tests


def read_params(path):
    out = {}
    for line in Path(path).read_text(encoding="latin-1").splitlines():
        line = line.strip()
        if line.startswith("+"):
            line = line[1:]
        for k, v in PARAM_RE.findall(line):
            out[k.lower()] = v
    return out


def _bias(tok):
    m = re.fullmatch(r"V\((\w+)\)=(.+)", tok)
    return (m.group(1), m.group(2)) if m else None


def _frange(a, b, s):
    a, b, s = float(a), float(b), float(s)
    if s == 0:
        return [a]
    if (b - a) * s < 0:
        s = -s
    n = int(round((b - a) / s - 1e-9)) + 1 if abs((b - a) / s - round((b - a) / s)) < 1e-6 else int((b - a) / s + 1e-9) + 1
    return [a + i * s for i in range(max(n, 1))]


def _fmt(x):
    return "%.9g" % x


def generate(outdir):
    """Return (cases, exclusions). cases: list of dict(id, path, suite, polarity, test, family, analyses)."""
    os.makedirs(outdir, exist_ok=True)
    cases, excl = [], []
    for suite in SUITES:
        for pol in ("nmos", "pmos", "npn"):
            spec = os.path.join(UPSTREAM, "tests", suite, pol, "qaSpec")
            if not os.path.exists(spec):
                continue
            base = os.path.dirname(spec)
            gen, tests = parse_qaspec(spec)
            letter = gen.get("keyLetter", "m").strip().lower()
            pins = gen.get("pins", "d g s b").split()
            sel = gen.get("nTypeSelectionArguments" if pol in ("nmos", "npn") else "pTypeSelectionArguments")
            if sel is None:
                for t in tests:
                    excl.append(dict(id="qa/%s/%s/%s" % (suite, pol, t["name"]), reason="QA_NO_NGSPICE_SELECTION",
                                     detail="no ngspice model selection in qaSpec"))
                continue
            for t in tests:
                tid = "qa/%s/%s/%s" % (suite, pol, t["name"])
                outs = t.get("outputs", "").split()
                noise = [o[2:-1] for o in outs if o.startswith("N(")]
                try:
                    biases = [_bias(b) for b in t.get("biases", "").split()]
                    biases = {k: v for k, v in (b for b in biases if b)}
                    sweep = None
                    if "biasSweep" in t:
                        m = re.fullmatch(r"V\((\w+)\)=([^,]+),([^,]+),([^,]+)", t["biasSweep"].strip())
                        sweep = (m.group(1), m.group(2), m.group(3), m.group(4))
                    blist = None
                    if "biasList" in t:
                        m = re.fullmatch(r"V\((\w+)\)=(.+)", t["biasList"].strip())
                        blist = (m.group(1), [x.strip() for x in m.group(2).split(",")])
                    mp, inst = {}, ""
                    for e in t.get("modelParameters", []):
                        e = e.strip()
                        if "/" in e and "=" not in e:
                            mp.update(read_params(os.path.join(base, e)))
                        else:
                            for k, v in PARAM_RE.findall(e):
                                mp[k.lower()] = v
                    inst = " ".join(t.get("instanceParameters", []))
                    temps = [x for x in (t.get("temperature") or gen.get("temperature", "27")).split()]
                    if not temps:
                        raise ValueError("empty temperature list")
                except Exception as exc:                                    # malformed spec entry
                    excl.append(dict(id=tid, reason="QA_PARSE_ERROR", detail=str(exc)[:100]))
                    continue
                model_line = ".model qamod %s %s" % (sel, " ".join("%s=%s" % kv for kv in mp.items()))
                dev = "%s1 %s qamod %s" % (letter, " ".join(pins), inst)
                freq = t.get("freq")
                want_ac = freq is not None or any(o[0] in "CG" and o[1] == "(" for o in outs)
                stim_pins = list(noise)
                if want_ac:
                    for o in outs:
                        m = re.fullmatch(r"[CG]\((\w+),(\w+)\)", o)
                        if m and m.group(2) not in stim_pins:
                            stim_pins.append(m.group(2))
                    if not stim_pins:
                        excl.append(dict(id=tid, reason="QA_NO_AC_STIMULUS", detail="no C()/G() output"))
                        continue
                # Keep every requested bias. DC handles the sweep in one deck.
                fixed_variants = [dict()]
                sweep_vals = None
                if blist:
                    fixed_variants = [{blist[0]: v} for v in blist[1]]
                if sweep:
                    sweep_vals = _frange(sweep[1], sweep[2], sweep[3])
                analyses_variants = []
                if not want_ac:
                    if sweep is None:
                        excl.append(dict(id=tid, reason="QA_NO_SWEEP", detail="dc test without biasSweep"))
                        continue
                    for fx in fixed_variants:
                        analyses_variants.append((fx, None, ".dc v_%s %s %s %s" % (sweep[0], _fmt(float(sweep[1])), _fmt(float(sweep[2])), _fmt(float(sweep[3]) if (float(sweep[2]) - float(sweep[1])) * float(sweep[3]) >= 0 else -float(sweep[3])))))
                else:
                    fcard = (".ac " + freq) if freq else ".ac lin 1 1meg 1meg"
                    pts = [dict()] if sweep is None else [{sweep[0]: _fmt(v)} for v in sweep_vals]
                    for fx in fixed_variants:
                        for pt in pts:
                            for sp in stim_pins:
                                d = dict(fx)
                                d.update(pt)
                                card = ".noise v(n_%s) vin %s" % (sp, freq) if noise else fcard
                                analyses_variants.append((d, sp, card))
                corners = ((temp, *variant) for temp in temps for variant in analyses_variants)
                for vi, (temp, fx, stim, card) in enumerate(corners):
                    lines = ["* QA-derived (no script executed): %s temp=%s" % (tid, temp), dev, model_line]
                    for p in pins:
                        val = fx.get(p, biases.get(p))
                        if val is None and sweep and sweep[0] == p and not want_ac:
                            val = sweep[1]
                        if val is None and p == (blist[0] if blist else None):
                            val = blist[1][0]
                        if val is None and p == stim:
                            val = "0"
                        if val is None:
                            val = "0"
                        ac = " AC 1" if p == stim and not noise else ""
                        lines.append("v_%s %s 0 DC %s%s" % (p, p, val, ac))
                    if noise:
                        lines += ["vin dummy 0 0 ac 1", "hn 0 n_%s v_%s 1" % (stim,stim)]
                    lines += [".temp %s" % temp, card, ".end"]
                    cid = "%s/%s/%s#%d" % (suite, pol, t["name"], vi)
                    fn = os.path.join(outdir, re.sub(r"[^\w.=+-]", "_", cid.replace("/", "__").replace("#", "_v")) + ".cir")
                    with open(fn, "w") as fh:
                        fh.write("\n".join(lines) + "\n")
                    cases.append(dict(id="qa/" + cid, path=fn, temperature=temp, bias=fx, stimulus=stim, suite=suite, polarity=pol, test=t["name"],
                                      model=sel.split()[0] + " " + " ".join(x for x in sel.split()[1:2]),
                                      analyses=[card.split()[0][1:]], family=_fam(letter, sel)))
    return cases, excl


def _fam(letter, sel):
    lv = re.search(r"level\s*=\s*(\w+)", sel)
    from .spicetext import model_family
    return model_family(sel.split()[0], lv.group(1) if lv else "")
