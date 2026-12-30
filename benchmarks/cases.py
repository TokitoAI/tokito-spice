"""Synthetic benchmark decks and numerical comparison of ASCII raw plots."""
import hashlib
import math
import re
from bisect import bisect_left
from pathlib import Path

SIZES = {'dc': 64, 'ac': 400, 'tran': 80, 'op': 30}
DC_POINTS = 1001
AC_POINTS = 251
TRAN_STOP = 20e-6
TRAN_STEP = 10e-9   # also the maximum step: no output interval may exceed it

# kind: (floor, rtol, span_tol, scale_mode)
TOL = {
    'op': (1e-6, 2e-3, 0.0, 'none'),
    'dc': (1e-6, 2e-3, 1e-4, 'peak'),
    'ac': (0.0, 5e-3, 1e-6, 'peak'),
    'tran': (1e-6, 5e-3, 5e-3, 'pkpk'),
}
PHASE_TOL_DEG = 0.5
PHASE_MIN_REL = 1e-6
DC_AXIS_RTOL = 1e-6
AC_AXIS_RTOL = 1e-9
TRAN_END_RTOL = 1e-6
PLOT_NAME = {'op': 'operating point', 'dc': 'dc transfer characteristic',
             'ac': 'ac analysis', 'tran': 'transient analysis'}
FAIL_TEXT = re.compile(r'benchsim: error|panicked at|\baborted\b|timestep too small|'
                       r'\bfatal\b|segmentation|^\s*error\b', re.I | re.M)


# ---- decks -----------------------------------------------------------------

def _rc_ladder(n, analysis, r, c):
    """n sections of series r, shunt c. The line time constant n*n*r*c is what
    sets where the response rolls off, so r or c is scaled with n to keep the
    interesting part of the response inside the analysis window."""
    out = [f'RC ladder {n}', 'V1 n0 0 PULSE(0 1 0 1n 1n 5u 10u) AC 1']
    for i in range(1, n + 1):
        out += [f'R{i} n{i - 1} n{i} {r:.4g}', f'C{i} n{i} 0 {c:.4g}']
    vecs = [f'v(n{n // 4})', f'v(n{n // 2})', f'v(n{n})']
    out += ['.save ' + ' '.join(vecs), analysis, '.end']
    return out, vecs


def _diode_ladder(n):
    out = [f'Diode ladder {n}', 'V1 n0 0 0', '.model dm d(is=1e-14 rs=1 n=1.1)']
    for i in range(1, n + 1):
        out += [f'R{i} n{i - 1} n{i} 10', f'Rs{i} n{i} 0 100k']
        if i % 8 == 0:
            out.append(f'D{i} n{i} 0 dm')
    out += [f'.save v(n1) v(n{n // 2}) v(n{n})', f'.dc V1 0 5 {5 / (DC_POINTS - 1):g}', '.end']
    return out, ['v(n1)', f'v(n{n // 2})', f'v(n{n})']


def _grid(n):
    out = [f'Grid {n}', 'V1 g0_0 0 1']
    k = 0
    for i in range(n):
        for j in range(n):
            if i + 1 < n:
                out.append(f'R{k} g{i}_{j} g{i + 1}_{j} 1'); k += 1
            if j + 1 < n:
                out.append(f'R{k} g{i}_{j} g{i}_{j + 1} 1'); k += 1
    last = f'g{n - 1}_{n - 1}'
    vecs = [f'v({last})', f'v(g{n // 2}_{n // 2})', f'v(g{n - 1}_0)']
    out += [f'Rl {last} 0 1', '.save ' + ' '.join(vecs), '.op', '.end']
    return out, vecs


def _build(family, n):
    if family == 'dc':
        return _diode_ladder(n)
    if family == 'op':
        return _grid(n)
    if family == 'ac':  # n*n*r*c = 2e-7 s: roll-off near 1 MHz, inside the sweep
        return _rc_ladder(n, '.ac dec 50 1k 100meg', 1.0, 2e-7 / n ** 2)
    # n*n*r*c = 4e-6 s: the pulse crosses the whole line inside the 20 us window
    return _rc_ladder(n, '.tran 10n 20u 0 10n', 4e6 / n ** 2, 1e-12)


def cases(directory):
    for family, size in SIZES.items():
        lines, vectors = _build(family, size)
        data = ('\n'.join(lines) + '\n').encode()
        deck = directory / f'{family}.cir'
        deck.write_bytes(data)
        yield dict(kind=family, size=size, deck=deck,
                   deck_sha256=hashlib.sha256(data).hexdigest(), vectors=vectors,
                   points={'dc': DC_POINTS, 'ac': AC_POINTS, 'op': 1, 'tran': None}[family])


# ---- raw files -------------------------------------------------------------

class RawError(Exception):
    pass


def _num(tok):
    if ',' in tok:
        re_, im = tok.split(',')
        return complex(float(re_), float(im))
    return float(tok)


def read_raw(path):
    """List of plots: dict(plotname, complex, names, points, data{name: list})."""
    text = Path(path).read_text('latin-1')
    plots = []
    for chunk in re.split(r'(?m)^(?=Title: )', text):
        if not chunk.strip():
            continue
        head, sep, body = chunk.partition('\nValues:\n')
        if not sep:
            raise RawError('no Values: section')
        info, names, in_vars = {}, [], False
        for line in head.splitlines():
            if in_vars:
                parts = line.split()
                if len(parts) < 3:
                    raise RawError(f'bad variable line {line!r}')
                names.append(parts[1].lower())
            elif line.startswith('Variables:'):
                in_vars = True
            elif ':' in line:
                key, value = line.split(':', 1)
                info[key.strip()] = value.strip()
        nvar, npts = int(info['No. Variables']), int(info['No. Points'])
        cplx = 'complex' in info.get('Flags', '').split()
        if len(names) != nvar or len(set(names)) != nvar:
            raise RawError(f'variable list {names[:4]}... is not {nvar} unique names')
        toks = body.split()
        if len(toks) != npts * (nvar + 1):
            raise RawError(f'{len(toks)} tokens for {npts} points x {nvar} variables')
        data = {}
        for k, name in enumerate(names):
            # Each point is its index followed by the nvar values.
            data[name] = [_num(t) for t in toks[k + 1::nvar + 1]]
        plots.append(dict(plotname=info.get('Plotname', ''), complex=cplx, names=names,
                          points=npts, data=data))
    return plots


def load(path, kind):
    """One canonical plot: axis (list or None) and real vectors by name.

    ngspice complex vectors become magnitude and phase(name) in degrees."""
    plots = read_raw(path)
    if len(plots) != 1:
        raise RawError(f'{len(plots)} plots, expected 1')
    p = plots[0]
    if PLOT_NAME[kind] not in p['plotname'].lower():
        raise RawError(f"plot {p['plotname']!r} is not a {PLOT_NAME[kind]}")
    names = list(p['names'])
    axis = None
    if kind != 'op':
        axis = [v.real if isinstance(v, complex) else v for v in p['data'][names.pop(0)]]
    vecs = {}
    for name in names:
        col = p['data'][name]
        if p['complex']:
            vecs[name] = [abs(v) for v in col]
            vecs[f'phase({name})'] = [math.degrees(math.atan2(v.imag, v.real)) for v in col]
        else:
            vecs[name] = col
    return dict(plotname=p['plotname'], axis=axis, vecs=vecs, points=p['points'])


def _text(path):
    try:
        return Path(path).read_text('utf-8', 'replace')
    except OSError:
        return ''


# ---- validate --------------------------------------------------------------

def _expected_names(case):
    names = list(case['vectors'])
    if case['kind'] == 'ac':
        names += [f'phase({n})' for n in case['vectors']]
    return names


def validate(case, side, out):
    out = Path(out)
    problems = []
    log = _text(out / 'stdout') + '\n' + _text(out / 'stderr')
    hit = FAIL_TEXT.search(log)
    if hit:
        problems.append('log: ' + log[max(0, hit.start() - 20):hit.end() + 100].strip()[:160])
    res = dict(side=side, kind=case['kind'], size=case['size'])
    raw = out / 'result.raw'
    if not raw.is_file() or raw.stat().st_size == 0:
        problems.append('result.raw missing or empty')
        return dict(res, ok=False, problems=problems)
    res['bytes'] = raw.stat().st_size
    try:
        plot = load(raw, case['kind'])
    except (RawError, ValueError, KeyError, OSError) as e:
        problems.append(f'result.raw unreadable: {str(e)[:160]}')
        return dict(res, ok=False, problems=problems)
    vecs, axis, n = plot['vecs'], plot['axis'], plot['points']
    res.update(points=n, plotname=plot['plotname'])
    expect = _expected_names(case)
    if sorted(vecs) != sorted(expect):
        problems.append(f'vectors {sorted(vecs)} != expected {sorted(expect)}')
    bad = [k for k, v in vecs.items() if not all(math.isfinite(x) for x in v)]
    if bad or (axis is not None and not all(math.isfinite(x) for x in axis)):
        problems.append(f'non-finite values in {bad or "axis"}')
    if n == 0:
        return dict(res, ok=False, problems=['empty plot'])
    if case['points'] is not None and n != case['points']:
        problems.append(f"{n} points, expected {case['points']}")
    if axis is not None:
        if any(b <= a for a, b in zip(axis, axis[1:])):
            problems.append('axis not strictly increasing')
        res['axis'] = [axis[0], axis[-1]]
    if case['kind'] in ('dc', 'ac'):
        start, stop = {'dc': (0, 5), 'ac': (1e3, 1e8)}[case['kind']]
        if not math.isclose(axis[0], start, rel_tol=1e-9, abs_tol=1e-12) or not math.isclose(
            axis[-1], stop, rel_tol=1e-9, abs_tol=1e-12
        ):
            problems.append(f'sweep range {axis[0]}..{axis[-1]}, expected {start}..{stop}')
    if case['kind'] == 'tran':
        if axis and max((b - a for a, b in zip(axis, axis[1:])), default=math.inf) > TRAN_STEP * (1 + 1e-6):
            problems.append(f'output interval above the {TRAN_STEP:g} s maximum step')
        if axis and (axis[0] != 0 or abs(axis[-1] - TRAN_STOP) > TRAN_END_RTOL * TRAN_STOP):
            problems.append(f'time range {axis[0]}..{axis[-1]}, expected 0..{TRAN_STOP}')
    res['last'] = {k: v[-1] for k, v in vecs.items() if v and not k.startswith('phase(')}
    return dict(res, ok=not problems, problems=problems)


# ---- compare ---------------------------------------------------------------

def _wrap(d):
    return (d + 180.0) % 360.0 - 180.0


def _stats(ref, got, limits):
    """Worst ratio plus absolute and peak-normalised error statistics."""
    peak = max(map(abs, ref), default=0.0) or 1.0
    worst, wi, sq, top = 0.0, 0, 0.0, 0.0
    for i, (a, b, lim) in enumerate(zip(ref, got, limits)):
        e = abs(a - b)
        r = e / lim if lim > 0 else (0.0 if e == 0 else math.inf)
        if r > worst:
            worst, wi = r, i
        top = max(top, e)
        sq += e * e
    return dict(ratio=worst, max_abs=top, max_norm=top / peak,
                rms_norm=math.sqrt(sq / max(len(ref), 1)) / peak, worst_index=wi,
                ref_at_worst=ref[wi] if ref else None, tokito_at_worst=got[wi] if got else None)


def _scale(mode, ref):
    if mode == 'peak':
        return max(map(abs, ref), default=0.0)
    if mode == 'pkpk':
        return max(ref) - min(ref) if ref else 0.0
    return 0.0


def _interp(t, ts, vs):
    j = bisect_left(ts, t)
    if j < len(ts) and ts[j] == t:
        return vs[j]
    if j == 0:
        return vs[0]
    if j == len(ts):
        return vs[-1]
    t0, t1 = ts[j - 1], ts[j]
    return vs[j - 1] + (vs[j] - vs[j - 1]) * (t - t0) / (t1 - t0)


def _tran_stats(rt, rv, pt, pv, floor, rtol, spanlim):
    grid = sorted(set(rt) | set(pt))
    ref = [_interp(t, rt, rv) for t in grid]
    got = [_interp(t, pt, pv) for t in grid]
    limits = [floor + rtol * abs(a) + spanlim for a in ref]
    s = _stats(ref, got, limits)
    s['worst_time'] = grid[s.pop('worst_index')]
    s['union_points'] = len(grid)
    return s


def compare(case, tokito_out, ngspice_out):
    kind = case['kind']
    floor, rtol, span_tol, mode = TOL[kind]
    res = dict(kind=kind, size=case['size'], vectors={}, problems=[],
               tolerances=dict(floor=floor, rtol=rtol, span_tol=span_tol, scale=mode,
                               phase_deg=PHASE_TOL_DEG if kind == 'ac' else None,
                               phase_min_rel=PHASE_MIN_REL if kind == 'ac' else None,
                               axis_rtol={'dc': DC_AXIS_RTOL, 'ac': AC_AXIS_RTOL}.get(kind)))
    tk = load(Path(tokito_out) / 'result.raw', kind)
    ng = load(Path(ngspice_out) / 'result.raw', kind)
    res['points'] = dict(tokito=tk['points'], ngspice=ng['points'])
    if set(tk['vecs']) != set(ng['vecs']):
        res['problems'].append(f"vector sets differ: tokito {sorted(tk['vecs'])} ngspice {sorted(ng['vecs'])}")
        return dict(res, ok=False)
    ta, na = tk['axis'], ng['axis']
    if kind in ('dc', 'ac'):
        if len(ta) != len(na):
            res['problems'].append(f'axis length tokito {len(ta)} ngspice {len(na)}')
            return dict(res, ok=False)
        span = max(abs(max(na) - min(na)), abs(max(na)), 1e-300)
        worst = max(abs(a - b) / ((AC_AXIS_RTOL * abs(b)) if kind == 'ac'
                                  else (DC_AXIS_RTOL * span + 1e-15)) for a, b in zip(ta, na))
        res['axis_ratio'] = worst
        if worst > 1:
            res['problems'].append(f'axis differs, ratio {worst:.3g}')
    elif kind == 'tran':
        end = abs(ta[-1] - na[-1]) / max(abs(na[-1]), 1e-30)
        res['axis_end_rel_diff'] = end
        if ta[0] != na[0] or end > TRAN_END_RTOL:
            res['problems'].append(f'time range differs: tokito {ta[0]}..{ta[-1]} ngspice {na[0]}..{na[-1]}')
    ratios = []
    for name in sorted(ng['vecs']):
        ref, got = ng['vecs'][name], tk['vecs'][name]
        if kind != 'tran' and len(ref) != len(got):
            res['problems'].append(f'{name}: {len(got)} points, ngspice {len(ref)}')
            continue
        if not all(map(math.isfinite, got)):
            res['problems'].append(f'{name}: non-finite Tokito value')
            continue
        if name.startswith('phase('):
            mag = ng['vecs'][name[6:-1]]
            peak = max(mag, default=0.0)
            keep = [i for i, m in enumerate(mag) if m > 0 and m >= PHASE_MIN_REL * peak]
            r = [ref[i] for i in keep]
            g = [got[i] for i in keep]
            s = _stats(r, [a + _wrap(b - a) for a, b in zip(r, g)], [PHASE_TOL_DEG] * len(r))
            s['assessed'] = len(keep)
            s['of'] = len(ref)
            if not keep:
                s['ratio'] = 0.0
        elif kind == 'tran':
            s = _tran_stats(ng['axis'], ref, tk['axis'], got, floor, rtol, span_tol * _scale(mode, ref))
        else:
            sl = span_tol * _scale(mode, ref)
            s = _stats(ref, got, [floor + rtol * abs(a) + sl for a in ref])
        s['ok'] = s['ratio'] <= 1.0
        ratios.append(s['ratio'])
        res['vectors'][name] = s
    res['max_ratio'] = max(ratios, default=None)
    res['ok'] = not res['problems'] and bool(ratios) and all(r <= 1.0 for r in ratios)
    return res
