#!/usr/bin/env python3
"""Render median measurements from a run directory as an SVG."""
import csv
import sys
from pathlib import Path
from statistics import median


def main(directory):
    with (directory / 'measurements.csv').open() as file:
        rows = list(csv.DictReader(file))
    engines = {'Tokito': '#55e5ca', 'ngspice': '#b5a4ff'}
    cases = {'dc': 'Diode DC', 'ac': 'RC AC', 'tran': 'RC transient', 'op': 'Grid OP'}
    metrics = {'wall_ms': 'Wall time · ms', 'cpu_ms': 'CPU time · ms',
               'peak_rss_kib': 'Peak RSS · KiB'}

    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 480" role="img" aria-labelledby="title desc">',
           '<title id="title">Tokito and ngspice process benchmark</title>',
           '<desc id="desc">Median wall time, CPU time, and peak memory across four matched circuits.</desc>',
           '<rect width="900" height="480" rx="22" fill="#111827"/>',
           '<g font-family="system-ui,sans-serif" fill="#eef2ff">']

    def label(x, y, value, size=14, color='#eef2ff'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}">{value}</text>')

    label(28, 42, 'Four circuits, two SPICE engines', 25)
    label(28, 69, 'Process medians · scales shared within each column', 14, '#a9b5cc')
    for j, (engine, color) in enumerate(engines.items()):
        x = 630 + 120 * j
        svg.append(f'<circle cx="{x}" cy="39" r="5" fill="{color}"/>')
        label(x + 11, 44, engine)
    for col, (key, heading) in enumerate(metrics.items()):
        x = 151 + col * 245
        label(x, 110, heading, 16)
        values = {(case, engine): median(float(r[key]) for r in rows
                                        if r['case'] == case and r['engine'] == engine)
                  for case in cases for engine in engines}
        ceiling = max(values.values()) or 1
        for i, (case, title) in enumerate(cases.items()):
            y = 135 + i * 83
            if col == 0:
                label(28, y + 26, title)
            for j, (engine, color) in enumerate(engines.items()):
                bar_y = y + j * 26
                value = values[case, engine]
                width = 160 * value / ceiling
                svg.append(f'<rect x="{x}" y="{bar_y}" width="160" height="14" rx="4" fill="#293449"/>')
                svg.append(f'<rect x="{x}" y="{bar_y}" width="{width:.3f}" height="14" rx="4" fill="{color}"/>')
                display = f'{value:,.0f}' if key == 'peak_rss_kib' else f'{value:.2f}'
                label(x + 167, bar_y + 12, display, 12)
    svg.append('</g></svg>')
    (directory / 'comparison.svg').write_text('\n'.join(svg) + '\n')


if __name__ == '__main__':
    main(Path(sys.argv[1]))
