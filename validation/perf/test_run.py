"""Run with python3 -B -m unittest discover -s validation/perf."""
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import run


class Oracle(unittest.TestCase):
    def test_generated_fixtures_and_oracle(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            subprocess.run([sys.executable, run.HERE / "decks.py"], cwd=tmp, check=True)
            decks = list(folder.glob("*.cir"))
            self.assertEqual(len(decks), 19)
            for deck in decks:
                payload = deck.read_bytes()
                self.assertTrue(payload.isascii() and payload.endswith(b".end\n"))
                self.assertNotIn(b"\r", payload)
            run.measure("ngspice", folder / "rc100_tran.cir", folder, "ng")
            ref, = run.ref_plots(folder / "ng")
            axis = ref["axis"][1]
            values = ref["sigs"]["v(n100)"]

            def compare(times, data, accepted=None):
                probe = folder / "probe"
                with probe.open("w") as output:
                    for name, vector in [("x", times), *data]:
                        print("Transient Analysis", name, *vector, sep="\t", file=output)
                return run.compare(folder / "ng", probe, len(times) - 1 if accepted is None else accepted)

            signal = [("v(n100)", values)]
            self.assertEqual(compare(axis, signal)["points"], len(axis))
            # Omit an early sub-step while keeping the entire time interval.
            adaptive = axis[:1] + axis[2:]
            self.assertEqual(compare(adaptive, [("v(n100)", values[:1] + values[2:])])["points"],
                             len(axis) - 1)
            with self.assertRaisesRegex(ValueError, "missing transient samples"):
                compare(adaptive, [("v(n100)", values[:1] + values[2:])], len(axis) - 1)
            # Keep both endpoints, so interpolation alone would accept the loss.
            with self.assertRaisesRegex(ValueError, "missing transient samples"):
                compare(axis[:-1:2] + axis[-1:], [("v(n100)", values[:-1:2] + values[-1:])])
            for times, data in [(axis, []), (axis, signal * 2),
                                (axis[:-1], [("v(n100)", values[:-1])]),
                                (axis, [("v(n100)", [float("nan")] * len(axis))]),
                                (axis, [("v(n100)", [0.] * len(axis))])]:
                with self.assertRaises(ValueError):
                    compare(times, data)

    def test_observer_only_runs_for_matching_validation_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            deck = folder / "test.cir"
            deck.write_text("test\n.end\n")
            exe = folder / "simulate"
            exe.write_text("""#!/bin/sh
if [ -n "${TOKITO_ACCEPTED+x}" ]; then
    echo 'ACCEPTED 42' >&2
    echo observed
else
    echo plain
fi
""")
            exe.chmod(0o755)
            with patch.dict(run.os.environ, TOKITO_ACCEPTED="1"):
                for key in ("probe", "parent"):
                    run.measure(exe, deck, folder, key)
                    self.assertEqual((folder / key).read_text(), "plain\n")
            with self.assertRaisesRegex(ValueError, "observer changed TSV"):
                run.accepted_steps(exe, deck, folder)
            (folder / "probe").write_text("observed\n")
            self.assertEqual(run.accepted_steps(exe, deck, folder), 42)
