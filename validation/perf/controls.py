"""Run alternating release pairs for sparse order replay. Keep the raw logs and TSVs."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from run import HERE, accepted_steps, compare, diagnostics, digest, measure, ref_plots

CASES = ("rc100_tran", "rc2000_ac", "rc100_ac", "winners", "hertz", "cold", "changing",
         "grid40", "tran_pwl_rc", "ac_rc_lowpass", "switch", "rect", "ring11", "ring51",
         "conflict", "chatter")
ERRORS = {"chatter": "Transient timestep too small", "conflict": "closes a loop of voltage sources"}


def generate(root):
    subprocess.run([sys.executable, HERE / "decks.py"], cwd=root, check=True)
    for path in (HERE / "controls").glob("*.cir"):
        shutil.copy(path, root)
    for name in ("tran_pwl_rc", "ac_rc_lowpass"):
        shutil.copy(HERE.parents[1] / "tests" / "reference" / (name + ".cir"), root)

    ladder = (root / "rc2000_ac.cir").read_text().splitlines()[:-2]
    (root / "cold.cir").write_text("\n".join(ladder + [".ac lin 1 1k 1k", ".end", ""]))
    (root / "hertz.cir").write_text("\n".join(ladder + [
        "Bhz h 0 V={v(n0)*(1+hertz/1meg)}", ".ac lin 101 1k 100k", ".end", ""]))

    # Vary the shortest eligible row in the first block. The other blocks
    # keep the remaining column queue large when a replay has to fall back.
    with (root / "winners.cir").open("w") as out:
        print("Transient with alternating pivot eligibility", file=out)
        for i, row in enumerate([[1, 0.7, 0.4], [0, 0, 1], [0.02, 0, 0, 1, 0.23],
                                 [0, 0.4, 0, 0.6, 1], [0, 1, 0.4, 0.8, 0.9]]):
            for j, g in enumerate(row):
                if g:
                    print(f"Gm{i}_{j} p{i} 0 p{j} 0 {g}", file=out)
        print("Bchange p1 0 I={v(p0)*ternary_fcn(sin(2*pi*500k*time)>0,0.01,0.11)}", file=out)
        for k in range(250):
            for i, row in enumerate([[8, 1, 1], [1, 4, 2], [1, 2, 8]]):
                for j, g in enumerate(row):
                    print(f"G{k}_{i}_{j} n{k}_{i} 0 n{k}_{j} 0 {g}", file=out)
        print(".save v(p0)\n.tran 1u 500u 0 1u\n.end", file=out)


def preflight(parent, deck, folder):
    error = ERRORS.get(deck.stem)
    measure(parent, deck, folder, "probe", expected_error=error)
    if error:
        result = subprocess.run(["ngspice", "-b", "-r", folder / "ng", deck],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (folder / "ng.log").write_bytes(result.stdout)
        if result.returncode != 1:
            raise ValueError(f"unexpected ngspice exit {result.returncode}")
        if deck.stem == "conflict":
            # The aborted OP has a header but no variable table or data.
            if b"singular matrix" not in result.stdout or b"No. Points: 0 " not in (folder / "ng").read_bytes():
                raise ValueError("expected a singular OP without samples")
            points = 0
        else:
            ref, = ref_plots(folder / "ng")
            points = ref["npoints"]
            if b"Timestep too small" not in result.stdout or not points or ref["axis"][1][-1] >= 2e-6:
                raise ValueError("expected a partial switch transient")
        return dict(expected_error=error, reference_points=points)
    measure("ngspice", deck, folder, "ng")
    accepted = accepted_steps(parent, deck, folder)
    return compare(folder / "ng", folder / "probe", accepted)


def pairs(programs, deck, folder, count):
    expected = digest(folder / "probe")
    log = diagnostics((folder / "probe.log").read_text().splitlines())
    for i in range(count + 1):
        dest = folder / str(i)
        dest.mkdir()
        keys = list(programs)
        if i % 2:
            keys.reverse()
        sample = dict(deck=deck.stem, pair=i, keys=keys, load=os.getloadavg(),
                      pressure=Path("/proc/pressure/cpu").read_text().splitlines()[0])
        for key in keys:
            sample[key] = measure(programs[key], deck, dest, key, expected_error=ERRORS.get(deck.stem))
        for key in keys:
            if digest(dest / key) != expected:
                raise ValueError(f"{dest / key}: output differs from preflight")
            if diagnostics((dest / (key + ".log")).read_text().splitlines()) != log:
                raise ValueError(f"{dest / key}: diagnostics differ from preflight")
        yield sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path, help="new directory for raw evidence")
    parser.add_argument("--pairs", type=int, default=15, help="measured pairs after one warmup")
    parser.add_argument("--deck", action="append", choices=CASES)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("need at least one measured pair")
    if "ngspice-47 " not in subprocess.check_output(["ngspice", "-v"], text=True):
        parser.error("need ngspice 47 on PATH")
    programs = dict(parent=args.parent.resolve(), candidate=args.candidate.resolve())
    print(json.dumps({k: digest(v) for k, v in programs.items()}), flush=True)
    args.output.mkdir()
    generate(args.output)
    for name in args.deck or CASES:
        folder = args.output / name
        folder.mkdir()
        deck = args.output / (name + ".cir")
        check = preflight(programs["parent"], deck, folder)
        print(json.dumps(dict(deck=name, sha256=digest(deck), **check)), flush=True)
        for sample in pairs(programs, deck, folder, args.pairs):
            print(json.dumps(sample), flush=True)


if __name__ == "__main__":
    main()
