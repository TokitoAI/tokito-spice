"""Differential eprint tests. Only inspected upstream control blocks may run."""
import hashlib
import re
from pathlib import Path

from . import NGSPICE, PROBE
from .sandbox import run_bounded

# Pin inputs with executable control statements. A changed upstream program
# goes back through the ordinary scanner pending review. No oracle answers
# are stored here. Both simulators run afresh on the supplied data.
REVIEWED = {
    '03a7a5f0e46f5cce39dafaf44d42106a2e3e0821cdab887ae606096785809b02': ['d_ram-stimulus.txt'],
    '8ade0471f1b08901d97d91f64e037120c796b705896ffa0991726d2bbc4bcba9': ['d_source-stimulus.txt'],
    'f69d4b87340b5b990e893fa5d6490800677af2ab6d7ecf10f541cafd44a2390b': ['d_state-stimulus.txt', 'd_state-updn.txt'],
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def assets(path, fingerprint):
    result = {}
    for name in REVIEWED.get(fingerprint, []):
        file = Path(path).with_name(name)
        if file.is_symlink() or not file.is_file() or file.stat().st_size > 1 << 20:
            return {}
        result[name] = digest(file.read_bytes())
    return result


def events(text):
    rows = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) >= 2 and re.fullmatch('[01U][srzu]', fields[1]):
            rows.append((float(fields[0]), fields[1:]))
    return rows


def compare(rec, wd, out):
    source, scratch = Path(rec['path']), Path(wd)
    data = source.read_bytes()
    if digest(data) != rec['sha256'] or set(REVIEWED[digest(data)]) != set(rec['assets']):
        raise ValueError('Digital program changed')
    # VCD export is a separate host operation outside this comparison.
    lines = data.decode('ascii').splitlines()
    out['excluded_commands'] = [line for line in lines if line.startswith('eprvcd ')]
    deck = '\n'.join(line for line in lines if line not in out['excluded_commands']) + '\n'
    (scratch / 'deck.cir').write_text(deck)
    for name, expected in rec['assets'].items():
        path = source.with_name(name)
        if path.is_symlink() or digest(content := path.read_bytes()) != expected:
            raise ValueError('Stimulus file changed')
        (scratch / name).write_bytes(content)
    results = []
    for tag, cmd in [('ref', [NGSPICE, '-n', '-b', 'deck.cir']),
                     ('probe', [PROBE, 'deck.cir', *rec['assets']])]:
        log, err = scratch / (tag + '.log'), scratch / (tag + '.err')
        run = run_bounded(cmd, wd, log, err, wall_s=30, fsize_mb=16)
        out[tag + '_wall'] = run['wall']
        rows = events((err if tag == 'probe' else log).read_text())
        if run['rc'] or not rows or run['timed_out']:
            out.update(outcome=tag.upper() + '_EVENT_ERROR', detail=err.read_text()[:240])
            return out
        results.append(rows)
    ref, actual = results
    out.update(ref_rows=len(ref), probe_rows=len(actual))
    errors = [i for i, ((t, a), (u, b)) in enumerate(zip(ref, actual))
              if a != b or abs(t - u) > max(1e-17, abs(t) * 1e-9)]
    success = 'PASS_PARTIAL' if out['excluded_commands'] else 'PASS_FULL'
    out.update(outcome=success if len(ref) == len(actual) and not errors else 'FAIL_NUMERIC',
               event_mismatches=errors[:12])
    return out
