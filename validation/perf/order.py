"""Check replay, opt-out and one-point grids on the same runs compared with ngspice 47."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from controls import generate
from run import compare, diagnostics


def require_hit(stats, phase):
    if stats.get(f"{phase}.order_hit", 0) < 1:
        raise AssertionError(f"no {phase} order replay in compared run")


def check(probe, ngspice, deck, folder, phase, disabled):
    env = dict(os.environ, TOKITO_ACCEPTED="1", TOKITO_STEP_TRACE="1")
    env.pop("TOKITO_DISABLE_ORDER", None)
    if disabled:
        env["TOKITO_DISABLE_ORDER"] = "1"
    raw = folder / "ng"
    out = folder / ("disabled" if disabled else "enabled")
    if not raw.exists():
        subprocess.run([ngspice, "-b", "-r", raw, deck], check=True, capture_output=True)
    with out.open("wb") as sink:
        result = subprocess.run([probe, deck], env=env, stdout=sink, stderr=subprocess.PIPE,
                                check=True, text=True)
    lines = result.stderr.splitlines()
    accepted, = [int(line.split()[1]) for line in lines if line.startswith("ACCEPTED ")]
    stats = {key: int(value) for line in lines if line.startswith("PERF ")
             for _, key, value in [line.split()]}
    if not stats.get(f"{phase}.sparse_factor"):
        raise ValueError("expected an instrumented sparse solve")
    # Use the output, progress, and counters from this one process.
    report = compare(raw, out, accepted)
    print(json.dumps(dict(deck=deck.stem, disabled=disabled, stats=stats, **report)), flush=True)
    if deck.stem in ("cold", "hertz"):
        if stats["ac.sparse_factor"] != report["points"] or any(
                key.startswith("ac.order_") and value for key, value in stats.items()):
            raise AssertionError("one-point grid attempted order reuse")
    else:
        check_replay(stats, phase, disabled)
    if not disabled and deck.stem == "winners":
        if not (0 < stats["transient.order_winner"] == stats["transient.order_fallback"] <= 4
                and stats["transient.order_match"] < stats["transient.sparse_factor"]):
            raise AssertionError("winner changes did not stop recording")
    if not disabled and deck.stem == "changing" and not stats.get("transient.order_pattern"):
        raise AssertionError("expected a changed Jacobian pattern")
    if phase == "transient":
        steps = [line for line in lines if line.startswith("STEP ")]
        if len(steps) != stats["transient.attempts"]:
            raise AssertionError("incomplete step history")
        if deck.stem == "rc100_tran" and not any("lte_retry" in s for s in steps):
            raise AssertionError("no rejected trial")
    stable = {k: v for k, v in stats.items()
              if (".order_" not in k or k.endswith(".order_change")) and not k.endswith("_ns")}
    return out.read_bytes(), diagnostics(lines), stable


def check_replay(stats, phase, disabled):
    try:
        require_hit(stats, phase)
    except AssertionError as error:
        if not disabled:
            raise
        print(f"expected negative control: {error}", file=sys.stderr)
    else:
        if disabled:
            raise AssertionError("reuse was not disabled")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("ngspice", type=Path)
    args = parser.parse_args()
    version = subprocess.check_output([args.ngspice, "-v"], text=True)
    if "ngspice-47 " not in version:
        raise ValueError(version)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        generate(root)
        for name in ("rc100_tran", "rc100_ac", "rc2000_ac", "cold", "hertz", "winners", "changing"):
            phase = "transient" if name in ("rc100_tran", "winners", "changing") else "ac"
            folder = root / name
            folder.mkdir()
            params = args.profile, args.ngspice, root / (name + ".cir"), folder, phase
            if check(*params, False) != check(*params, True):
                raise AssertionError(f"{name}: changed TSV, steps, diagnostics or counters")


if __name__ == "__main__":
    main()
