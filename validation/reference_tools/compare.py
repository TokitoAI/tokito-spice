"""Numerical comparison of an ngspice raw file against the probe TSV.

Only signals present on BOTH sides are compared.  Every signal gets a normalised error ratio
    r = max_i |probe_i - ref_i| / (floor + rtol*|ref_i| + span_tol*scale)
PASS: r <= 1, NEAR: 1 < r <= 10 (reported, NOT counted as a pass), FAIL: r > 10 or structural mismatch.
Tolerances are declared in TOL below and printed in the report.
"""
import bisect
import math
import re

from .probeparse import parse_probe
from .rawread import read_raw

# kind: (floor_v, floor_i, rtol, span_tol, scale_mode)   scale_mode: 'peak' | 'pkpk' | 'none'
TOL = {
    "op":          (1e-6, 1e-11, 2e-3, 0.0,  "none"),
    "tf":          (1e-9, 1e-9,  2e-3, 0.0,  "none"),
    "dc":          (1e-6, 1e-11, 2e-3, 1e-4, "peak"),
    "ac":          (0.0,  0.0,   5e-3, 1e-6, "peak"),    # magnitude; phase separately below
    "sp":          (0.0,  0.0,   5e-3, 1e-6, "peak"),
    "tran":        (1e-6, 1e-11, 5e-3, 5e-3, "pkpk"),
    "noise":       (0.0,  0.0,   1e-2, 1e-6, "peak"),
    "noise_total": (0.0,  0.0,   1e-2, 0.0,  "none"),
    "sens":        (0.0,  0.0,   5e-3, 1e-9, "plotpeak"),
    "disto":       (0.0,  0.0,   1e-2, 1e-6, "peak"),
    "pz":          (0.0,  0.0,   1e-3, 1e-6, "rootpeak"),
}
PHASE_TOL_DEG = 0.5          # AC / disto phase, wrapped to (-180,180]
PHASE_MIN_REL = 1e-6         # phase is not assessed where |ref| < 1e-6 * vector peak (phase undefined)
NEAR_FACTOR = 10.0
GRID_RTOL = 1e-6             # sweep / frequency axes must agree to this relative-to-span tolerance

KIND_OF_TITLE = [
    ("operating point", "op"), ("dc transfer characteristic", "dc"), ("ac analysis", "ac"), ("sp analysis", "sp"),
    ("transient analysis", "tran"), ("noise spectral density", "noise"), ("integrated noise", "noise_total"),
    ("transfer function", "tf"), ("pole-zero", "pz"), ("sensitivity", "sens"), ("distortion", "disto"),
]


def kind_of(title):
    t = title.lower()
    for key, kind in KIND_OF_TITLE:
        if t.startswith(key) or key in t:
            return kind
    return "other"


def norm_name(n):
    n = n.strip().lower()
    m = re.fullmatch(r"([^#]+)#branch", n)
    if m:
        return "i(%s)" % m.group(1)
    return n


def _sig_type_current(name, rtype):
    return rtype == "current" or name.startswith("i(")


def _tran_body_probe_key(key, ref_sigs, probe_sigs):
    """Find Tokito's name for a real transient MOS body voltage saved by ngspice."""
    m = re.fullmatch(r"v\((@m[^()\[\]]*\[vbs\])\)", key)
    if not m:
        return None
    target = m.group(1)
    if target in ref_sigs or target not in probe_sigs:
        return None
    return target


# ----------------------------------------------------------------------------- plot normalisation
def ref_plots(path):
    out = []
    for p in read_raw(path):
        kind = kind_of(p["plotname"])
        names, types = p["names"], p["types"]
        axis = None
        sigs = {}
        sigtype = {}
        first = names[0] if names else None
        has_axis = kind in ("dc", "ac", "sp", "tran", "noise", "disto") or (kind == "sens" and types and types[0] == "frequency")
        for i, nm in enumerate(names):
            if i == 0 and has_axis:
                axis = (nm, [v.real if isinstance(v, complex) else v for v in p["data"][nm]])
                continue
            key = norm_name(nm)
            sigs[key] = p["data"][nm]
            sigtype[key] = types[i]
        out.append(dict(kind=kind, title=p["plotname"], axis=axis, sigs=sigs, types=sigtype,
                        complex=p["complex"], npoints=p["npoints"]))
    return out


def probe_plots(path):
    raw = parse_probe(path)
    flat = []
    corners = set()
    for p in raw:
        # Only adjacent corners of the same outer sweep share a plot.
        # A new .dc can use the same title with a different outer source
        # or can start a fresh family at a previously visited setting.
        outer = p["sub"].partition("=")[0]
        if (flat and p["sub"] and p["sub"] not in corners
                and flat[-1]["base"] == p["base"]
                and flat[-1]["sub"].partition("=")[0] == outer):
            q = flat[-1]
            for k, v in p["data"].items():
                q["data"].setdefault(k, []).extend(v)
            q["nsub"] += 1
        else:
            corners.clear()
            flat.append(dict(title=p["title"], base=p["base"], sub=p["sub"], data={k: list(v) for k, v in p["data"].items()}, nsub=1))
        corners.add(p["sub"])
    out = []
    for q in flat:
        kind = kind_of(q["base"])
        d = q["data"]
        axis = d.get("x") if kind in ("dc", "ac", "sp", "tran", "noise", "disto") or (kind == "sens" and any(k.startswith("phase(") for k in d)) or ("x" in d and len(d["x"]) > 1) else None
        out.append(dict(kind=kind, title=q["base"], axis=axis, data=d, nsub=q["nsub"], sub=q["sub"]))
    return out


# ----------------------------------------------------------------------------- numerics
def _finite(vals):
    return all(math.isfinite(v) for v in vals)


def _wrap_deg(d):
    return (d + 180.0) % 360.0 - 180.0


def _d2(xs, ys, k):
    """Second divided difference at knot k (0 at the ends / degenerate spacing)."""
    if k <= 0 or k >= len(xs) - 1:
        return 0.0
    h0, h1 = xs[k] - xs[k - 1], xs[k + 1] - xs[k]
    if h0 <= 0 or h1 <= 0:
        return 0.0
    return 2.0 * ((ys[k + 1] - ys[k]) / h1 - (ys[k] - ys[k - 1]) / h0) / (xs[k + 1] - xs[k - 1])


def eval_lr(xs, ys, t):
    """(left limit, right limit, interpolation allowance) of the piecewise-linear waveform at t.
    allowance = h^2/8 * max|f''| at the bracketing knots (0 when t is a knot): the error a piecewise-linear
    reconstruction of a smooth waveform can legitimately carry between two samples."""
    if t <= xs[0]:
        return ys[0], ys[0], 0.0
    if t >= xs[-1]:
        return ys[-1], ys[-1], 0.0
    hi = bisect.bisect_right(xs, t)
    lo = bisect.bisect_left(xs, t)
    if lo < hi:                           # t is a knot (possibly duplicated)
        return ys[lo], ys[hi - 1], 0.0
    x0, x1, y0, y1 = xs[lo - 1], xs[lo], ys[lo - 1], ys[lo]
    v = y0 + (y1 - y0) * (t - x0) / (x1 - x0) if x1 != x0 else y1
    allow = (x1 - x0) ** 2 / 8.0 * max(abs(_d2(xs, ys, lo - 1)), abs(_d2(xs, ys, lo)))
    return v, v, allow


def linf_union(xa, ya, xb, yb, limit_fn):
    """Max of max(0, err - interp allowances)/limit over the union of knots of two PL waveforms.
    Returns (ratio, t_at_max, a_val, b_val)."""
    worst = (0.0, xa[0], ya[0], yb[0])
    pts = sorted(set(xa) | set(xb))
    for t in pts:
        al, ar, ea = eval_lr(xa, ya, t)
        bl, br, eb = eval_lr(xb, yb, t)
        best = None
        for a in (al, ar):
            for b in (bl, br):
                e = abs(a - b)
                if best is None or e < best[0]:
                    best = (e, a, b)
        e, a, b = best
        r = max(0.0, e - ea - eb) / limit_fn(a)
        if r > worst[0]:
            worst = (r, t, a, b)
    return worst


def classify(r):
    if r <= 1.0:
        return "PASS"
    if r <= NEAR_FACTOR:
        return "NEAR"
    return "FAIL"


def _limit_parts(kind, is_current, ref_vals, plot_peak=0.0):
    fv, fi, rtol, stol, mode = TOL[kind]
    floor = fi if is_current else fv
    if mode == "peak":
        scale = max((abs(v) for v in ref_vals), default=0.0)
    elif mode == "pkpk":
        scale = (max(ref_vals) - min(ref_vals)) if ref_vals else 0.0
    elif mode == "plotpeak":
        scale = plot_peak
    else:
        scale = 0.0
    return floor, rtol, stol * scale


def axes_match(ref_ax, pr_ax):
    """Sweep/frequency axes must coincide point-by-point (ngspice vs probe)."""
    if ref_ax is None or pr_ax is None:
        return True, ""
    if len(ref_ax) != len(pr_ax):
        return False, "axis length ref=%d probe=%d" % (len(ref_ax), len(pr_ax))
    span = max(abs(max(ref_ax) - min(ref_ax)), abs(max(ref_ax)), 1e-300)
    for i, (a, b) in enumerate(zip(ref_ax, pr_ax)):
        if not math.isfinite(b) or abs(a - b) > GRID_RTOL * span + 1e-15:
            return False, "axis differs at point %d: ref=%.9g probe=%.9g" % (i, a, b)
    return True, ""


def compare_scalar_or_vector(kind, name, is_cur, rvals, pvals):
    """Pointwise compare (op, tf, dc, ac mag, noise...)."""
    if len(rvals) != len(pvals):
        return dict(name=name, status="FAIL", ratio=None, note="length ref=%d probe=%d" % (len(rvals), len(pvals)))
    if not _finite(pvals):
        return dict(name=name, status="FAIL", ratio=None, note="non-finite probe value")
    floor, rtol, spanlim = _limit_parts(kind, is_cur, rvals, _PLOT_PEAK.get("v", 0.0))
    worst, wi = 0.0, 0
    for i, (a, b) in enumerate(zip(rvals, pvals)):
        lim = floor + rtol * abs(a) + spanlim
        e = abs(a - b)
        r = e / lim if lim > 0 else (0.0 if e == 0 else math.inf)
        if r > worst:
            worst, wi = r, i
    return dict(name=name, status=classify(worst), ratio=worst,
                note="worst@%d ref=%.9g probe=%.9g" % (wi, rvals[wi], pvals[wi]) if rvals else "")


_PLOT_PEAK = {}


def compare_phase(name, rph, pph, rmag, peak):
    if len(rph) != len(pph):
        return dict(name=name, status="FAIL", ratio=None, note="length")
    worst, wi, used = 0.0, 0, 0
    for i, (a, b, m) in enumerate(zip(rph, pph, rmag)):
        if m < PHASE_MIN_REL * peak or m == 0:
            continue
        used += 1
        if not math.isfinite(b):
            return dict(name=name, status="FAIL", ratio=None, note="non-finite phase")
        e = abs(_wrap_deg(a - b))
        r = e / PHASE_TOL_DEG
        if r > worst:
            worst, wi = r, i
    if used == 0:
        return dict(name=name, status="SKIP", ratio=None, note="phase undefined everywhere (|ref| ~ 0)")
    return dict(name=name, status=classify(worst), ratio=worst, note="worst@%d ref=%.6g deg probe=%.6g deg" % (wi, rph[wi], pph[wi]))


def compare_tran(name, is_cur, rt, rv, pt, pv):
    if len(pt) != len(pv) or len(pt) < 2:
        return dict(name=name, status="FAIL", ratio=None, note="probe waveform malformed")
    if not _finite(pv):
        return dict(name=name, status="FAIL", ratio=None, note="non-finite probe value")
    tend_r, tend_p = rt[-1], pt[-1]
    if abs(tend_r - tend_p) > 1e-6 * max(abs(tend_r), 1e-30):
        return dict(name=name, status="FAIL", ratio=None, note="time range differs: ref end=%.9g probe end=%.9g" % (tend_r, tend_p))
    floor, rtol, spanlim = _limit_parts("tran", is_cur, rv)
    r, t, a, b = linf_union(rt, rv, pt, pv, lambda ref: floor + rtol * abs(ref) + spanlim if (floor + rtol * abs(ref) + spanlim) > 0 else 1e-300)
    return dict(name=name, status=classify(r), ratio=r, note="worst@t=%.6g ref=%.9g probe=%.9g" % (t, a, b))


def _cx_mag_phase(vals):
    return [abs(v) for v in vals], [math.degrees(math.atan2(v.imag, v.real)) for v in vals]


def _pz_lists(ref):
    poles, zeros = [], []
    for k, v in ref.items():
        m = re.fullmatch(r"v\((pole|zero)\((\d+)\)\)", k)
        if m:
            (poles if m.group(1) == "pole" else zeros).append((int(m.group(2)), v[0]))
    poles.sort(); zeros.sort()
    return [v for _, v in poles], [v for _, v in zeros]


def _probe_pz(data):
    def grab(tag):
        cnt = data.get("count(%ss)" % tag)
        n = int(cnt[0]) if cnt else 0
        res = []
        for k in range(1, n + 1):
            re_ = data.get("real(%s(%d))" % (tag, k))
            im_ = data.get("imag(%s(%d))" % (tag, k))
            if re_ is None or im_ is None:
                return None
            res.append(complex(re_[0], im_[0]))
        return res
    return grab("pole"), grab("zero")


def compare_pz(ref, data):
    rp, rz = _pz_lists(ref)
    pp, pzs = _probe_pz(data)
    results = []
    peak = max([abs(v) for v in rp + rz] + [0.0])
    for tag, rl, pl in (("poles", rp, pp), ("zeros", rz, pzs)):
        if pl is None:
            results.append(dict(name=tag, status="FAIL", ratio=None, note="probe lists no %s vector" % tag))
            continue
        if len(rl) != len(pl):
            results.append(dict(name=tag, status="FAIL", ratio=None, note="count ref=%d probe=%d" % (len(rl), len(pl))))
            continue
        rem = list(pl)
        worst = 0.0
        for a in sorted(rl, key=lambda z: (abs(z), z.real)):
            j = min(range(len(rem)), key=lambda k: abs(rem[k] - a))
            b = rem.pop(j)
            lim = 1e-6 * peak + 1e-3 * abs(a)
            lim = lim if lim > 0 else 1e-300
            worst = max(worst, abs(a - b) / lim)
        results.append(dict(name=tag, status=classify(worst) if rl else "PASS", ratio=worst, note="n=%d" % len(rl)))
    return results


def compare_sens(ref_sigs, data, rtype, ref_axis=None, probe_axis=None):
    """probe `d(<out>)/d(<param>)` <-> ngspice `v(<param>)` (DC) / `v(<param>_ac)` or `v(<src>_acmag)` (AC)."""
    res = []
    used = set()
    for k, pv in data.items():
        m = re.fullmatch(r"d\((.+)\)/d\((.+)\)", k)
        if not m:
            continue
        P = m.group(2).replace(".", "_")
        cands = (["v(%s_ac)" % P, "v(%s)" % P, P] if ref_axis is not None else ["v(%s)" % P, P, "v(%s_ac)" % P])
        rk = next((c for c in cands if c in ref_sigs), None)
        if rk is None:
            res.append(dict(name=k, status="MISSING_REF", ratio=None, note="no ngspice vector for parameter"))
            continue
        used.add(rk)
        rvals = ref_sigs[rk]
        cplx = any(isinstance(v, complex) for v in rvals)
        rv = [abs(v) if cplx else v for v in rvals]
        if len(rv) != len(pv):
            res.append(dict(name=k, status="FAIL", ratio=None, note="length ref=%d probe=%d" % (len(rv), len(pv))))
            continue
        if not _finite(pv):
            res.append(dict(name=k, status="FAIL", ratio=None, note="non-finite probe value"))
            continue
        rtol = TOL["sens"][2]
        # Derivatives have different dimensions. An IS derivative must
        # never set the absolute tolerance for a resistance derivative.
        lim_floor = TOL["sens"][3] * max(map(abs, rv), default=0.)
        worst, wi = 0.0, 0
        for i, (a, b) in enumerate(zip(rv, pv)):
            lim = rtol * abs(a) + lim_floor
            e = abs(a - b)
            r = e / lim if lim > 0 else (0 if e == 0 else math.inf)
            if r > worst:
                worst, wi = r, i
        res.append(dict(name=k, status=classify(worst), ratio=worst, note="vs %s worst@%d ref=%.6g probe=%.6g" % (rk, wi, rv[wi], pv[wi])))
        if cplx:
            pk = "phase(%s)" % k
            if pk in data:
                mag, ph = _cx_mag_phase(rvals)
                res.append(compare_phase(pk, ph, data[pk], mag, max(mag) if mag else 0.0))
            else:
                res.append(dict(name=pk, status="MISSING_PROBE", ratio=None, note="no phase vector"))
    for key in sorted(set(ref_sigs) - used):
        res.append(dict(name=key, status="MISSING_PROBE", ratio=None, note="no Tokito vector for reference parameter"))
    return res


def noise_arbiter(ref_plots_list):
    """ngspice-42 integrates `inoise_total` with a one-sided scheme (see corpus notes).  As an arbiter we integrate the
    ngspice spectrum itself with power-law (log-log) segments; returned as {total_name: value}."""
    spec = next((p for p in ref_plots_list if p["kind"] == "noise" and p["axis"]), None)
    out = {}
    if not spec:
        return out
    f = spec["axis"][1]
    for sname, tname in (("onoise_spectrum", "v(onoise_total)"), ("inoise_spectrum", "v(inoise_total)")):
        y = spec["sigs"].get(sname)
        if not y or len(f) < 2:
            continue
        tot = 0.0
        for i in range(len(f) - 1):
            f1, f2, p1, p2 = f[i], f[i + 1], y[i] ** 2, y[i + 1] ** 2
            if f1 <= 0 or f2 <= f1 or p1 <= 0 or p2 <= 0 or abs(p2 / p1 - 1) < 1e-9:
                tot += 0.5 * (p1 + p2) * (f2 - f1)
            else:
                a_ = math.log(p2 / p1) / math.log(f2 / f1)
                tot += p1 * f1 / (a_ + 1) * ((f2 / f1) ** (a_ + 1) - 1) if abs(a_ + 1) > 1e-9 else p1 * f1 * math.log(f2 / f1)
        out[tname] = math.sqrt(tot)
    return out


def pair_plots(rplots, pplots):
    """Pair plots of equal kind; duplicates are paired in the better-fitting of forward/reverse order."""
    pairs, unpaired_ref, unpaired_probe = [], [], []
    kinds = []
    for p in rplots + pplots:
        if p["kind"] not in kinds:
            kinds.append(p["kind"])
    for k in kinds:
        R = [p for p in rplots if p["kind"] == k]
        P = [p for p in pplots if p["kind"] == k]
        n = min(len(R), len(P))
        if k in ("noise", "noise_total"):
            # Batch ngspice traverses the analysis list newest-first.
            # All output vector names and grids can be identical, so the
            # ordering must be fixed independently of measured amplitudes.
            R.reverse()
        elif len(R) > 1 and len(P) > 1:
            def cost(order):
                c = 0
                for a, b in zip(order, P):
                    ax_r, ax_p = a["axis"], b["axis"]
                    arr = ax_r[1] if isinstance(ax_r, tuple) else ax_r
                    c += (0 if arr and ax_p and len(arr) == len(ax_p) and abs(arr[-1] - ax_p[-1]) < 1e-6 * (abs(arr[-1]) + 1e-30) else 1)
                    c += len(set(a["sigs"]) ^ set(b["data"]))
                return c
            if cost(list(reversed(R))) < cost(R):
                R = list(reversed(R))
        for a, b in zip(R, P):
            pairs.append((a, b))
        unpaired_ref += R[n:]
        unpaired_probe += P[n:]
    return pairs, unpaired_ref, unpaired_probe


def compare_files(raw_path, probe_path):
    """Return dict(plots=[...], n_ref_plots, ...). Raises on unreadable inputs (caller classifies)."""
    R = ref_plots(raw_path)
    P = probe_plots(probe_path)
    pairs, ur, up = pair_plots(R, P)
    out = dict(n_ref_plots=len(R), n_probe_plots=len(P), plots=[],
               missing_plots=[p["title"] for p in ur], extra_plots=[p["title"] for p in up])
    # A total belongs to its own spectrum only.
    spectra = iter(p for p in R if p["kind"] == "noise")
    arbiters = {id(p): noise_arbiter([next(spectra)]) for p in R if p["kind"] == "noise_total"} if sum(p["kind"] == "noise_total" for p in R) == sum(p["kind"] == "noise" for p in R) else {}
    quirk_ratio = {}
    for rp, pp in pairs:
        arb = arbiters.get(id(rp), {})
        kind = rp["kind"]
        entry = dict(kind=kind, title=rp["title"], signals=[], grid_ok=True, grid_note="",
                     n_ref_signals=0, n_common=0, ref_only=[], probe_only=[])
        out["plots"].append(entry)
        d = pp["data"]
        ref_axis = rp["axis"][1] if rp["axis"] else None
        # probe-side lookup tables
        ref_sigs = rp["sigs"]
        entry["n_ref_signals"] = len(ref_sigs)
        if kind == "pz":
            entry["signals"] = compare_pz(ref_sigs, d)
            entry["n_common"] = len(entry["signals"])
            continue
        if kind == "sens":
            entry["signals"] = compare_sens(ref_sigs, d, rp["types"], ref_axis, pp["axis"])
            if ref_axis is not None:
                entry["grid_ok"], entry["grid_note"] = axes_match(ref_axis, pp["axis"] if pp["axis"] else [])
            entry["ref_only"] = [s["name"] for s in entry["signals"] if s["status"] == "MISSING_PROBE"]
            entry["probe_only"] = [s["name"] for s in entry["signals"] if s["status"] == "MISSING_REF"]
            entry["n_common"] = sum(s["name"].startswith("d(") and not s["status"].startswith("MISSING") for s in entry["signals"])
            continue
        if ref_axis is not None:
            ok, note = axes_match(ref_axis, pp["axis"]) if kind != "tran" else (True, "")
            if kind == "tran" and pp["axis"] is None:
                ok, note = False, "probe has no time axis"
            entry["grid_ok"], entry["grid_note"] = ok, note
        if not entry["grid_ok"]:
            continue
        cplx = rp["complex"]
        used_aliases = set()
        for key, rvals in ref_sigs.items():
            pkey = key if key in d else None
            if pkey is None and kind == "tran" and not cplx:
                pkey = _tran_body_probe_key(key, ref_sigs, d)
                if pkey is not None:
                    used_aliases.add(pkey)
            if pkey is not None:
                cur = _sig_type_current(key, rp["types"].get(key))
                entry["n_common"] += 1
                if cplx:
                    mag, ph = _cx_mag_phase(rvals)
                    s = compare_scalar_or_vector(kind, key, cur, mag, d[key])
                    entry["signals"].append(s)
                    pk = "phase(%s)" % key
                    if pk in d:
                        peak = max(mag) if mag else 0.0
                        entry["signals"].append(compare_phase(pk, ph, d[pk], mag, peak))
                    else:
                        entry["signals"].append(dict(name=pk, status="MISSING_PROBE", ratio=None, note="no phase vector"))
                elif kind == "tran":
                    entry["signals"].append(compare_tran(key, cur, ref_axis, rvals, pp["axis"], d[pkey]))
                else:
                    sg = compare_scalar_or_vector(kind, key, cur, rvals, d[key])
                    if kind == "noise_total" and key in arb and sg["status"] != "PASS":
                        pv = d[key][0]
                        pa, ra = pv / arb[key] - 1, rvals[0] / arb[key] - 1
                        sg["note"] += " | arbiter(ngspice spectrum, log-log integral)=%.6g ; probe-vs-arbiter=%.2f%% ; ngspice-vs-arbiter=%.2f%%" % (
                            arb[key], 100 * pa, 100 * ra)
                        if abs(pa) < 0.01 and abs(ra) > 0.05:
                            sg["status"] = "REF_QUIRK"
                            quirk_ratio[key] = pv / rvals[0]
                    if kind == "noise_total":
                        sg["_pv"], sg["_rv"] = d[key][0], rvals[0]
                    entry["signals"].append(sg)
            else:
                entry["ref_only"].append(key)
        if kind == "noise_total":
            for sg in entry["signals"]:
                if sg["status"] == "FAIL" and sg["name"].startswith(("v(inoise_total_", "v(onoise_total_")):
                    base = "v(" + sg["name"][2:].split("_total_")[0] + "_total)"
                    qr = quirk_ratio.get(base)
                    if qr is not None and abs(sg["_pv"] / sg["_rv"] - qr) < 1e-3 * qr:
                        sg["status"] = "REF_QUIRK"
                        sg["note"] += " | same probe/ngspice ratio as the arbiter-confirmed %s" % base
            for sg in entry["signals"]:
                sg.pop("_pv", None)
                sg.pop("_rv", None)
        for key in d:
            if key == "x" or key.startswith(("phase(", "sweep(")):
                continue
            if key not in ref_sigs and key not in used_aliases:
                entry["probe_only"].append(key)
    return out
