#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${NGSPICE_SOURCE:?Set the path to the upstream source tree}"
TOKITO_SOURCE=$(cd .. && pwd)
export PROBE="$PWD/probe"
mkdir -p results
rustc --crate-name tokito_spice --edition 2021 -O --crate-type lib "$TOKITO_SOURCE/src/lib.rs" -o libtokito_spice.rlib
rustc --edition 2021 -O probe.rs --extern tokito_spice=libtokito_spice.rlib -o "$PROBE"
sha256sum "$PROBE" "${NGSPICE:-/usr/bin/ngspice}" >results/tools.sha256
git -C "$TOKITO_SOURCE" rev-parse HEAD >results/engine.commit
git -C "$NGSPICE_SOURCE" rev-parse HEAD >results/reference.commit
python3 run.py inventory
python3 run.py run "$@"
python3 run.py report
