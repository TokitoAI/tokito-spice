# Contributing to Tokito SPICE

The checkout pins Rust 1.96.0 for linting and formatting. CI also runs the
solver suite with the minimum supported Rust version, 1.95.0.

Start with a small, self-contained deck you can share. For solver issues,
include your Rust version, OS, exact command, analysis settings, expected
values with units and observed results. When comparing with another solver,
record its version and settings. Remove proprietary models and customer data.

Run these checks from the repository root.

```sh
cargo fmt --all --check
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo test --locked -- --test-threads=2
cargo run --locked --example low_pass > response.csv
cargo doc --locked --no-deps
cargo package --locked
```

For a numerical change, include a regression test with a closed-form answer
or an independently generated reference and justify the tolerance. Check
units, signs, endpoints and sample counts. A transient that stops early
cannot pass by matching the initial samples. Document any performance
trade-off using the same input and output checks on both revisions.

Keep runtime dependencies out of the engine. The host owns filesystem access,
rendering and task scheduling. Keep cancellation and bounded runs working
through numerical fallback paths. Include only fixtures you can redistribute.

Report security concerns through [private security reporting](https://github.com/TokitoAI/tokito-spice/security/advisories/new).
