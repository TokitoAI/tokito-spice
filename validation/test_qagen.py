"""Ensure the CMC generator covers every prescribed corner without aliasing."""
import itertools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from reference_tools import qagen


class Corners(unittest.TestCase):
    def test_cartesian_product(self):
        with tempfile.TemporaryDirectory() as work, patch.object(qagen, 'UPSTREAM', work):
            spec = Path(work, 'tests/bsim4/nmos/qaSpec')
            spec.parent.mkdir(parents=True)
            spec.write_text("""nTypeSelectionArguments nmos level=14
temperature 27 -50 150
test ac
biases V(b)=0 V(s)=0
biasList V(g)=0,1,2,3
biasSweep V(d)=3,0,-1
outputs C(g,d) G(d,g) G(g,d)
test dc
temperature 80 90
biases V(b)=0 V(s)=0
biasList V(g)=0,1,2,3
biasSweep V(d)=3,0,-1
outputs I(d)
""")
            cases, excluded = qagen.generate(Path(work, 'generated'))
            self.assertEqual(excluded, [])
            self.assertEqual(len(cases), 104)
            self.assertEqual(len({c['path'] for c in cases}), len(cases))
            self.assertEqual(len({c['id'] for c in cases}), len(cases))
            ac = set()
            dc = set()
            for c in cases:
                lines = Path(c['path']).read_text().splitlines()
                temp, bias, stim = c['temperature'], c['bias'], c['stimulus']
                self.assertIn(f'.temp {temp}', lines)
                for pin, value in bias.items():
                    suffix = ' AC 1' if pin == stim else ''
                    self.assertIn(f'v_{pin} {pin} 0 DC {value}{suffix}', lines)
                if stim:
                    ac.add((temp, bias['g'], bias['d'], stim))
                else:
                    self.assertIn('.dc v_d 3 0 -1', lines)
                    dc.add((temp, bias['g']))
            self.assertEqual(ac, set(itertools.product(['27', '-50', '150'], '0123', '3210', 'dg')))
            self.assertEqual(dc, set(itertools.product(['80', '90'], '0123')))

    def test_resume_key_covers_decks_and_simulators(self):
        from reference_tools import cli

        with tempfile.TemporaryDirectory() as work:
            tool = Path(work, 'tool')
            tool.write_bytes(b'1')
            with patch.object(cli, 'PROBE', tool), patch.object(cli, 'NGSPICE', tool):
                old = cli.run_fingerprint([{'temperature': '27'}])
                self.assertNotEqual(old, cli.run_fingerprint([{'temperature': '28'}]))
                tool.write_bytes(b'2')
                self.assertNotEqual(old, cli.run_fingerprint([{'temperature': '27'}]))
