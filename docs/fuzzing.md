# Parser fuzzing

Run from the repository root on Linux with Rust 1.95 or later and Clang
with the compiler-rt libFuzzer runtime installed. Set `CXX` to select a
versioned Clang executable if needed, such as `clang++-18`.

```sh
export CARGO_TARGET_DIR="$(mktemp -d)"
bash fuzz/run.sh deck -runs=200
bash fuzz/run.sh libraries -runs=200
```

The runner builds with one Cargo job at optimization level 0 and enables coverage and integer
overflow checks. Each target defaults to one libFuzzer process, 60 seconds
per run, 16 KiB per input, a 5-second input timeout, and a 512 MiB RSS limit.
Additional libFuzzer options follow the target name.

- `deck` passes UTF-8 netlists through bounded expansion, binding, and
  circuit setup. The observer cancels on entry to the first analysis,
  before solver work.
- `libraries` splits UTF-8 input at NUL bytes. The first field is a deck
  and the next fields are up to eight alternating basenames and file
  bodies. An incomplete final pair is ignored. Includes resolve only
  against these in-memory files. A successfully expanded deck goes
  through the same parser and cancellation path.

Malformed inputs and bounded resource errors are expected. Panics,
timeouts, and libFuzzer resource failures are findings. The campaign
covers parser and import paths through circuit setup. Analysis-specific
parsing, control edits during analysis, and numerical solving are outside
that boundary.

The runner copies seeds into `${CARGO_TARGET_DIR:-target}/fuzz/<target>/corpus/`
and saves failing inputs under the sibling `artifacts/` directory. To replay
a saved input, run the built executable from the same build:

```sh
"${CARGO_TARGET_DIR:-target}/fuzz/deck/fuzz" /path/to/crash-input
```

Use the matching executable for library inputs. Pull requests run 1,000
iterations per target. Scheduled and manual jobs use the default time
budget and cache the grown corpora.
