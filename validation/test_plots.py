"""Keep multiple nested sweeps separate while retaining the outer-major grid."""
import tempfile
import unittest
from pathlib import Path

from reference_tools.compare import probe_plots


class SweepTests(unittest.TestCase):
    def test_repeated_and_changed_outer_source(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'probe.tsv'
            with path.open('w') as f:
                for i, source in enumerate(('vbs', 'vgs', 'vgs')):
                    for setting in (0, 1):
                        title = f'DC transfer characteristic · {source}={setting}'
                        f.write(f'{title}\tx\t0\t1\n')
                        f.write(f'{title}\tv(o)\t{i}\t{setting}\n')
            plots = probe_plots(path)
        self.assertEqual(len(plots), 3)
        for i, plot in enumerate(plots):
            self.assertEqual(plot['axis'], [0, 1, 0, 1])
            self.assertEqual(plot['data']['v(o)'], [i, 0, i, 1])


if __name__ == '__main__':
    unittest.main()
