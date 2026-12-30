# Tokito SPICE

[![Rust tests](https://github.com/TokitoAI/tokito-spice/actions/workflows/ci.yml/badge.svg)](https://github.com/TokitoAI/tokito-spice/actions/workflows/ci.yml)
[Crate](https://crates.io/crates/tokito-spice) · [API reference](https://docs.rs/tokito-spice) · [Examples](https://github.com/TokitoAI/tokito-spice/tree/main/examples)

Simulate a circuit inside a Rust application. Give Tokito SPICE a netlist and
get back named voltage and current traces, sweep coordinates and a run log.
The solver runs in your process with the Rust standard library alone.
It needs no editor, external simulator or native library.

![Simulated gain and phase of a 1 kΩ, 100 nF low-pass filter across five decades](https://raw.githubusercontent.com/TokitoAI/tokito-spice/main/docs/low-pass.svg)

## Your first circuit

With Rust 1.95 or later, run `cargo add tokito-spice`. This circuit divides
5 V across two equal resistors. The operating point should be 2.5 V.

```rust
use std::sync::atomic::AtomicBool;

fn main() -> Result<(), String> {
    let deck = "Voltage divider
V1 in 0 5
R1 in out 1k
R2 out 0 1k
.op
.end";
    let cancel = AtomicBool::new(false);
    let (plots, log) = tokito_spice::run(deck, &cancel)?;
    let output = plots[0].traces.iter()
        .find(|t| t.name == "v(out)").ok_or("missing output")?;
    assert!((output.values[0] - 2.5).abs() < 1e-6);
    println!("{} V", output.values[0]);
    eprintln!("{log}");
    Ok(())
}
```

The first line is a title. Node `0` is ground. Each analysis chooses its
own horizontal axis. Pair `plot.x` with each trace’s `values` and read its
`unit` before plotting. A deck can return more than one plot.

## From a netlist to a waveform

Clone this repository and run the [low-pass example](https://github.com/TokitoAI/tokito-spice/blob/main/examples/low_pass.rs).

```sh
cargo run --locked --example low_pass > response.csv
```

The example drives a 1 kΩ resistor and 100 nF capacitor with a 1 V AC
source. It checks the gain and phase at every frequency against the analytic
transfer function. At the corner frequency of about 1.59 kHz the gain falls
to −3.01 dB and the output lags by 45°. The CSV contains the sweep shown above.

## Choose an analysis

| Question | Analysis | Example input |
| --- | --- | --- |
| Where does the circuit settle? | Operating point | `.op` |
| How does bias affect the output? | DC sweep | `.dc V1 0 5 0.01` |
| What is the bandwidth? | Small-signal AC | `.ac dec 40 10 1meg` |
| How long does a pulse take to settle? | Transient | `.tran 1u 5m` |
| How much noise reaches the output? | Noise spectrum | `.noise v(out) V1 dec 20 10 1meg` |

The [reference circuits](https://github.com/TokitoAI/tokito-spice/tree/main/tests/reference)
also exercise sensitivity, poles and zeros, nested sweeps and device models.
Support varies by model and directive. Check your operating range against
measurements or independent reference results before relying on a design.

## Embed the solver

- **Interactive tools** can run `run_with_progress` on a worker thread.
  Return `Err(Stop::Cancelled)` from the observer or set the shared atomic
  flag. Cancellation is cooperative. The function returns a typed error.
- **Component libraries** stay under the host’s control. Pass named text
  files to `import_libraries` to expand supported includes and library
  sections in memory. The solver cannot open arbitrary paths in a deck.
- **Tolerance studies** can use `monte_carlo` with a fixed seed. Trials
  advance one random stream and share a run budget.
- **Resource policy** defaults to `Limits::Bounded`. Reserve
  `Limits::Unbounded` for trusted workloads with caller-managed resources.
  In-process budgets provide no OS isolation or hard memory guarantee.

## Validation and performance

Run `cargo test --locked` to exercise the solver and its integration tests.
The [reference methodology](https://github.com/TokitoAI/tokito-spice/blob/main/tests/reference/README.md)
explains the independently computed ngspice results, tolerances and
interpolation rules. Running these tests requires no ngspice installation.

### Tokito SPICE and ngspice 42

![Median wall time, CPU time and peak resident memory for four circuits](https://raw.githubusercontent.com/TokitoAI/tokito-spice/main/benchmarks/results/comparison.svg)

All 20 paired runs met the numerical tolerances. Tokito used less peak
resident memory on all four circuits. ngspice finished the diode sweep and
RC transient much faster. The grid operating point was close on this host.
These measurements include process startup and ASCII output.

[Reproduce the benchmark](https://github.com/TokitoAI/tokito-spice/tree/main/benchmarks)
or inspect the [raw measurements](https://github.com/TokitoAI/tokito-spice/blob/main/benchmarks/results/measurements.csv).
A separate [validation harness](https://github.com/TokitoAI/tokito-spice/tree/main/validation)
compares decks from a local ngspice source checkout.

## Contributing

The [fuzzing guide](https://github.com/TokitoAI/tokito-spice/blob/main/docs/fuzzing.md) covers parser testing and replay.


See the [contributor guide](https://github.com/TokitoAI/tokito-spice/blob/main/CONTRIBUTING.md)
for the test workflow and how to report a numerical discrepancy.

## License

HiSIM model development is credited to Hiroshima University and STARC.

Tokito’s original code is available under the [MIT license](https://github.com/TokitoAI/tokito-spice/blob/main/LICENSE).
The distribution also includes BSD-3-Clause and ECL-2.0 model material.
Retain the [third-party notices](https://github.com/TokitoAI/tokito-spice/blob/main/THIRD_PARTY.txt)
when redistributing the engine.
