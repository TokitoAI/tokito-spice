# SPICE benchmark

Four synthetic circuits exercise a diode DC sweep, RC frequency response, RC pulse response, and a resistive grid operating point. Both engines read the same deck bytes and save the same three node voltages per circuit.

![Median wall time, CPU time, and peak RSS for Tokito and ngspice](results/comparison.svg)

Five measured pairs per circuit passed against ngspice 42. Each metric lists the Tokito / ngspice medians. The error column gives the largest probe error relative to its tolerance across all five pairs.

| Circuit | Wall ms | CPU ms | Peak RSS KiB | Worst error / tolerance |
| --- | ---: | ---: | ---: | ---: |
| Diode DC | 1262.09 / 34.36 | 1149.24 / 33.93 | 7,344 / 12,912 | 0.000102 |
| RC AC | 75.26 / 34.97 | 71.13 / 32.41 | 7,720 / 13,556 | 5.68e-10 |
| RC transient | 1995.16 / 71.63 | 1895.43 / 70.78 | 7,188 / 13,004 | 0.192 |
| Grid OP | 56.19 / 59.26 | 55.87 / 58.64 | 9,060 / 15,244 | 6.51e-12 |

## Circuits

| Circuit | Workload |
| --- | --- |
| Diode DC | 64 ladder sections, a shunt diode every eighth section, 1,001 bias points from 0 to 5 V |
| RC AC | 400 ladder sections, 251 logarithmic frequency points from 1 kHz to 100 MHz |
| RC transient | 80 ladder sections, 20 µs pulse-response window, 10 ns requested and maximum step |
| Grid OP | 30 × 30 nodes joined by 1 Ω links, driven and loaded at opposite corners |

## Reproduce

From the repository root, use Linux, Rust 1.95 or newer, Python 3, a C compiler available as cc, and ngspice on PATH. Cargo auto-discovers the example.

    cargo build --release -j1 --example public_bench
    PYTHONDONTWRITEBYTECODE=1 python3 benchmarks/run.py --out benchmark-run
    python3 benchmarks/chart.py benchmark-run

Choose a fresh output directory for each run. Use --ngspice to select an executable and --trials to set the number of pairs (minimum three). The [deck generator](cases.py) defines the circuit values. The recorded run includes [individual measurements and deck hashes](results/measurements.csv), [per-probe comparisons](results/checks.json), and [environment details](results/environment.json).

## Measurement and checks

The runner launches fresh processes sequentially, discards one warmup pair per circuit, and alternates engine order across pairs. Wall time spans launch through exit. The runner compiles a small native launcher so the Python process does not inflate child peak RSS. Linux wait4 reports user and system CPU time and peak resident memory in KiB. The chart shows the median per engine and circuit on a linear zero-based scale shared by all circuits within each metric.

Each pair must pass plot, vector, finite-value, point-count, and axis checks. The allowed voltage and AC magnitude difference is the floor plus the relative factor times the absolute ngspice value plus the span factor times the scale.

| Analysis | Floor | Relative | Span factor | Scale |
| --- | ---: | ---: | ---: | --- |
| DC | 1 µV | 0.002 | 0.0001 | Peak magnitude |
| AC magnitude | 0 V | 0.005 | 0.000001 | Peak magnitude |
| Transient | 1 µV | 0.005 | 0.005 | Peak-to-peak |
| OP | 1 µV | 0.002 | 0 | — |

Wrapped AC phase error must stay within 0.5° wherever the reference magnitude reaches one millionth of its peak. Transient checks linearly interpolate each output on the union of both time grids. An error ratio of 1 consumes the full tolerance.

## Scope

These process measurements include startup, parsing, solving, and ASCII output. Tokito uses its Rust API through the example driver with unbounded limits. ngspice uses batch mode with default solver settings (SPARSE 1.3 in the recorded run) and skips user startup files. ASCII formatting and transient sample counts can differ, so output byte counts can differ. These results cover one host, the selected circuit sizes, and the recorded engine builds. The host ran with normal scheduling, which can affect short timings.
