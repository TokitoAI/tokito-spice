"""Regression checks for the sparse-order timing protocol."""
from pathlib import Path
import tempfile
import unittest

import controls
from run import digest


class Controls(unittest.TestCase):
    def test_review_decks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            controls.generate(root)
            for case in controls.CASES:
                self.assertTrue((root / (case + ".cir")).read_bytes().endswith(b".end\n"))
            # Pin the reviewer's two reproductions and the original miss and cold controls.
            for name, sha in {
                "winners": "19b8740cf664cab0b1f9cc6f06621f273485a0c38b020e2cac86d9661a2e4945",
                "hertz": "562479401ddb562f1321cc4c5a79b2d5a166e61e4c17d88c6927573ddedce2eb",
                "cold": "a9c4c2ed2018f9e00ee227c6d97de4bb9149961963f8b3b06b9921c43a600654",
                "changing": "fc944e23a1b5c971d42c740c86e799f887c04e06d29267ab584c17ef7b3c17d5",
            }.items():
                self.assertEqual(digest(root / (name + ".cir")), sha)

    def test_alternation_and_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            programs = {k: root / k for k in ("parent", "candidate")}

            def run(deck, output, message, status, candidate):
                case = root / deck
                case.mkdir()
                (case / "probe").write_text(output)
                (case / "probe.log").write_text(message)
                for key, path in programs.items():
                    path.write_text(f"#!/bin/sh\nprintf '{output}'\nprintf '{message}' >&2\n"
                                    + (candidate if key == "candidate" else "") + f"exit {status}\n")
                    path.chmod(0o755)
                return list(controls.pairs(programs, root / (deck + ".cir"), case, 2))

            rows = run("cold", "data", "1 plots in 0.123 s", 0, "")
            self.assertEqual([row["keys"] for row in rows],
                             [list(programs), list(reversed(programs)), list(programs)])
            rows = run("conflict", "", controls.ERRORS["conflict"], 1, "")
            self.assertEqual(rows[-1]["candidate"]["exit"], 1)
            for case, change, error in [
                ("winners", "echo extra\n", "output differs"),
                ("hertz", "echo extra >&2\n", "diagnostics differ"),
                ("changing", "exit 1\n", "exit 1"),
                ("grid40", "echo 'PERF x 1' >&2\n", "profiling feature"),
            ]:
                with self.assertRaisesRegex(ValueError, error):
                    run(case, "data", "log", 0, change)
            with self.assertRaisesRegex(ValueError, "expected Transient"):
                run("chatter", "", controls.ERRORS["chatter"], 1, "echo partial\n")
