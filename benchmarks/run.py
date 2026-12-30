#!/usr/bin/env python3
"""Run matched process benchmarks on Linux using wait4 resource counters."""
import argparse
import csv
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

from cases import cases, compare, validate


def measure(meter, command, directory, env):
    process = subprocess.run([meter, *command], cwd=directory, env=env, text=True,
                             capture_output=True)
    if process.returncode:
        log = (directory / 'stderr').read_text(errors='replace') if (directory / 'stderr').exists() else ''
        raise RuntimeError(f"benchmark process exited {process.returncode}: {process.stderr}{log}")
    wall, user, system, rss = process.stdout.split()
    return dict(wall_ms=float(wall), user_ms=float(user), system_ms=float(system),
                peak_rss_kib=int(rss))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokito', type=Path, default=Path('target/release/examples/public_bench'))
    parser.add_argument('--ngspice', default='ngspice')
    parser.add_argument('--trials', type=int, default=5)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if platform.system() != 'Linux' or args.trials < 3:
        parser.error('Linux and at least three trials are required')
    tokito = args.tokito.resolve(strict=True)
    ngspice = str(Path(args.ngspice).resolve()) if '/' in args.ngspice else args.ngspice
    args.out.mkdir(parents=True, exist_ok=False)
    rows, checks = [], []
    env = dict(os.environ, LC_ALL='C', OMP_NUM_THREADS='1')
    with tempfile.TemporaryDirectory(prefix='spice-bench-') as temp:
        root = Path(temp)
        meter = root / 'meter'
        source = Path(__file__).with_name('meter.c')
        subprocess.run(['cc', '-O2', '-Wall', '-Wextra', '-o', meter, source], check=True)
        for case in cases(root):
            deck = case['deck']
            commands = {
                'Tokito': [tokito, deck, 'result.raw'],
                'ngspice': [ngspice, '-b', '-n', '-D', 'filetype=ascii', '-r', 'result.raw', deck],
            }
            for trial in range(args.trials + 1):
                order = list(commands)
                if trial % 2 == 0:
                    order.reverse()
                paths, pair = {}, []
                for position, engine in enumerate(order, 1):
                    with tempfile.TemporaryDirectory(dir=root) as run_dir:
                        directory = Path(run_dir)
                        counters = measure(meter, commands[engine], directory, env)
                        result = validate(case, engine, directory)
                        if not result['ok']:
                            raise RuntimeError(f"{case['kind']} {engine}: {result['problems']}")
                        paths[engine] = root / engine
                        paths[engine].mkdir(exist_ok=True)
                        (directory / 'result.raw').replace(paths[engine] / 'result.raw')
                    pair.append(dict(case=case['kind'], size=case['size'], trial=trial,
                                     position=position, engine=engine, **counters,
                                     cpu_ms=counters['user_ms'] + counters['system_ms'],
                                     points=result['points'], raw_bytes=result['bytes'],
                                     deck_sha256=case['deck_sha256']))
                check = compare(case, paths['Tokito'], paths['ngspice'])
                if not check['ok']:
                    raise RuntimeError(f"{case['kind']}: {check}")
                if trial:
                    rows.extend(pair)
                    checks.append(dict(trial=trial, **check))
            print(f"{case['kind']}: {args.trials} measured pairs passed", flush=True)
    with (args.out / 'measurements.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / 'checks.json').write_text(json.dumps(checks, indent=2, allow_nan=False) + '\n')
    cpu = next((line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                if line.startswith('model name')), 'unknown')
    metadata = dict(cpu=cpu, machine=platform.machine(), kernel=platform.release(),
                    available_cpus=len(os.sched_getaffinity(0)),
                    rustc=subprocess.check_output(['rustc', '--version'], text=True).strip(),
                    ngspice=subprocess.check_output([ngspice, '--version'], text=True, env=env).strip(),
                    measured_trials=args.trials, warmup_pairs_per_case=1)
    (args.out / 'environment.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    main()
