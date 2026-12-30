"""Count every inventoried case and preserve nonpassing IDs."""
import json
from collections import Counter
from pathlib import Path

from . import ROOT
from .compare import TOL, PHASE_TOL_DEG, PHASE_MIN_REL, GRID_RTOL


def main(run_id):
    root = Path(ROOT)
    tasks = json.loads((root / 'inventory/inventory.json').read_text())
    results = {}
    for line in (root / 'results/results.jsonl').read_text().splitlines():
        row = json.loads(line)
        if row.get("run_id") != run_id:
            raise ValueError("Results do not match this inventory, harness or simulator pair")
        if row['id'] in results:
            raise ValueError(f"Duplicate result {row['id']}")
        results[row['id']] = row
    totals = Counter()
    missing = []
    for task in tasks:
        key = task['id']
        if task['status'] != 'eligible':
            totals['EXCLUDED'] += 1
            missing.append(f"- EXCLUDED `{key}` ({task.get('reason', 'unknown reason')})")
            continue
        row = results.pop(key, {})
        state = row.get('outcome', 'NOT_RUN')
        totals[state] += 1
        if state != 'PASS_FULL':
            missing.append(f"- {state} `{key}`")
    if results:
        raise ValueError(f"Unexpected results for {list(results)[:5]}")
    lines = [
        '# Embedded SPICE differential results', '',
        'See the inventory for every exclusion and the results directory for file hashes, revisions and vector discrepancies.',
        '', '| Outcome | Count |', '|---|---:|',
        *(f'| {label} | {count} |' for label, count in sorted(totals.items())),
        '', '## Numerical tolerances', '',
        f'Grid relative tolerance {GRID_RTOL}. Phase tolerance {PHASE_TOL_DEG} degrees above relative magnitude {PHASE_MIN_REL}.',
        '', '| Analysis | Voltage floor | Current floor | Relative | Span | Scale |',
        '|---|---:|---:|---:|---:|---|',
        *('| ' + ' | '.join(map(str, [k, *v])) + ' |' for k, v in TOL.items()),
        '', '## Incomplete or failed comparisons', '', *missing,
    ]
    (root / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    print(dict(totals))
    return int(bool(missing or totals['EXCLUDED'] or not tasks))
