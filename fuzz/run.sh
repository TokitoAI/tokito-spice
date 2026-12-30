#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

target=${1:-}
case "$target" in
    deck|libraries) ;;
    *) echo "usage: $0 {deck|libraries} [libFuzzer options]" >&2; exit 2 ;;
esac
shift

root=${CARGO_TARGET_DIR:-target}/fuzz
out=$root/$target
mkdir -p "$out"/{corpus,artifacts}
cp fuzz/seeds/"$target"/* "$out/corpus/"

host=$(rustc -vV | sed -n 's/^host: //p')
# Instrument target code only. Host build scripts do not link libFuzzer.
flags=(-Cpanic=abort -Coverflow-checks=yes -Cpasses=sancov-module
    -Cllvm-args=-sanitizer-coverage-level=3
    -Cllvm-args=-sanitizer-coverage-inline-8bit-counters
    -Cllvm-args=-sanitizer-coverage-pc-table
    -Cllvm-args=-sanitizer-coverage-trace-compares)
env -u CARGO_ENCODED_RUSTFLAGS CARGO_PROFILE_RELEASE_OPT_LEVEL=0 RUSTFLAGS="${flags[*]}" cargo build \
    --locked --release --lib --jobs 1 --target "$host" --target-dir "$root/build"

lib=$root/build/$host/release
FUZZ_TARGET="$target" rustc --edition=2021 --crate-type staticlib -O "${flags[@]}" \
    -L "dependency=$lib/deps" --extern "tokito_spice=$lib/libtokito_spice.rlib" \
    fuzz/harness.rs -o "$out/harness.a"
"${CXX:-clang++}" -fsanitize=fuzzer "$out/harness.a" -ldl -lpthread -lm -o "$out/fuzz"
exec "$out/fuzz" "$out/corpus" -artifact_prefix="$out/artifacts/" \
    -max_total_time=60 -max_len=16384 -timeout=5 -rss_limit_mb=512 \
    -print_final_stats=1 "$@"
