import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from reference_tools import digital


class EventTests(unittest.TestCase):
    def run_pair(self, actual, exclude=False):
        deck = b'test\n' + (b'eprvcd clk > clock.vcd\n' if exclude else b'')
        key = digital.digest(deck)
        reference = '0 0s 1s\n1e-6 1s 0r\n'

        def launch(cmd, wd, log, err, **kwargs):
            self.assertNotIn('eprvcd', Path(wd, 'deck.cir').read_text())
            if log.name == 'ref.log':
                log.write_text(reference)
            else:
                err.write_text(actual)
            return dict(rc=0, wall=0, timed_out=False)

        with tempfile.TemporaryDirectory() as wd, patch.dict(digital.REVIEWED, {key: []}), \
                patch.object(digital, 'run_bounded', launch):
            path = Path(wd, 'input.cir')
            path.write_bytes(deck)
            return digital.compare(dict(path=path, sha256=key, assets={}), wd, {})['outcome']

    def test_strength_time_and_missing_row(self):
        for data in ['0 0s 1s\n1e-6 1s 0s', '0 0s 1s\n2e-6 1s 0r', '0 0s 1s']:
            self.assertEqual(self.run_pair(data), 'FAIL_NUMERIC')

    def test_export_is_not_counted(self):
        data = '0 0s 1s\n1e-6 1s 0r'
        self.assertEqual(self.run_pair(data), 'PASS_FULL')
        self.assertEqual(self.run_pair(data, True), 'PASS_PARTIAL')
