# SPICE benchmark

Four synthetic circuits exercise a diode DC sweep, RC frequency response, RC pulse response, and a resistive grid operating point. Both engines read the same deck bytes and save the same three node voltages per circuit.

![Median wall time, CPU time, and peak RSS for Tokito and ngspice](results/comparison.svg)

All 15 measured pairs per circuit passed the numerical checks against ngspice 47. Each metric lists the Tokito / ngspice medians. The last column gives the largest probe error as a fraction of its tolerance across the 15 pairs.

| Circuit | Wall ms | CPU ms | Peak RSS KiB | Worst error / tolerance |
| --- | ---: | ---: | ---: | ---: |
| Diode DC | 12.65 / 22.75 | 12.49 / 22.52 | 7,212 / 11,076 | 0.000102 |
| RC AC | 25.58 / 27.69 | 25.35 / 27.30 | 7,644 / 11,724 | 3.00e-10 |
| RC transient | 48.87 / 67.93 | 48.53 / 67.46 | 7,380 / 11,052 | 7.23e-12 |
| Grid OP | 15.66 / 39.70 | 15.49 / 39.51 | 8,816 / 13,320 | 7.02e-12 |

## Circuits

| Circuit | Workload |
| --- | --- |
| Diode DC | 64 ladder sections, a shunt diode every eighth section, 1,001 bias points from 0 to 5 V |
| RC AC | 400 ladder sections, 251 logarithmic frequency points from 1 kHz to 100 MHz |
| RC transient | 80 ladder sections, 20 µs pulse-response window, 10 ns requested and maximum step |
| Grid OP | 30 × 30 nodes joined by 1 Ω links, driven and loaded at opposite corners |

## Reproduce

From the repository root, use Linux, Rust 1.95 or newer, Python 3, a C compiler available as `cc`, and `taskset`. Put ngspice 47 on `PATH`. The recorded ngspice build included KLU support and used default solver settings.

```sh
cargo build --locked -j1 --release --example public_bench
cpu=1
taskset -c "$cpu" python3 -B benchmarks/run.py \
    --tokito target/release/examples/public_bench --ngspice ngspice \
    --trials 15 --out benchmark-run
python3 -B benchmarks/chart.py benchmark-run
```

The recorded run used CPU 1. Set `cpu` to a single CPU available to your process. Choose a fresh output directory for each run and pass that same directory to `chart.py`. Use `--ngspice` to select another executable. The [deck generator](cases.py) defines the circuit values.

The recorded run includes [individual measurements and deck hashes](results/measurements.csv), [per-probe comparisons](results/checks.json), and [environment details](results/environment.json).

## Measurement and checks

The runner launches fresh processes sequentially, discards one warmup pair per circuit, and alternates engine order across pairs. Wall time spans launch through exit. The runner compiles a small native launcher so the Python process does not inflate child peak RSS. Linux wait4 reports user and system CPU time and peak resident memory in KiB. The chart shows the median per engine and circuit on a linear zero-based scale shared by all circuits within each metric.

Each pair must pass plot, vector, finite-value, point-count, and axis checks. The allowed voltage and AC magnitude difference is the floor plus the relative factor times the absolute ngspice value plus the span factor times the scale.

| Analysis | Floor | Relative | Span factor | Scale |
| --- | ---: | ---: | ---: | --- |
| DC | 1 µV | 0.002 | 0.0001 | Peak magnitude |
| AC magnitude | 0 V | 0.005 | 0.000001 | Peak magnitude |
| Transient | 1 µV | 0.005 | 0.005 | Peak-to-peak |
| OP | 1 µV | 0.002 | 0 | None |

Wrapped AC phase error must stay within 0.5° wherever the reference magnitude reaches one millionth of its peak. Transient checks linearly interpolate each output on the union of both time grids. An error ratio of 1 consumes the full tolerance.

## Scope

These process measurements include startup, parsing, solving, and ASCII output. Tokito uses its Rust API through the example driver with unbounded limits. ngspice runs in batch mode and skips user startup files. ASCII formatting and transient sample counts can differ, which can affect output size and timing. Pinning the run to one CPU limits where the processes run. Other work scheduled on that CPU can still affect short timings.

The results cover one host, one size per synthetic circuit, three saved node voltages per circuit, and the recorded engine builds. Performance can vary with circuit topology, size, device models, solver settings, and output volume. See the [validation harness](../validation/README.md) for comparisons on other circuits and analyses.
