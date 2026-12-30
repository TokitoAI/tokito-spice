"""No solver or upstream data is required for these resolver tests."""
import tempfile
import unittest
from pathlib import Path

from reference_tools.includes import flatten


class IncludeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / 'models'
        self.root.mkdir()
        self.path = self.root / 'main.cir'

    def read(self, line):
        return flatten(self.path, f'Circuit\n{line}\n.op\n.end', self.root)

    def test_nested(self):
        nested = self.root / 'nested'
        nested.mkdir()
        (nested / 'diode.lib').write_text('.inc ../params.mod')
        (self.root / 'params.mod').write_text('.model dd d(is=1p)')
        self.assertEqual(self.read('.INCLUDE "nested/diode.lib"'),
                         'Circuit\n.model dd d(is=1p)\n.op\n.end\n')

    def test_controls_removed_before_flattening(self):
        from unittest.mock import patch
        from reference_tools import inventory
        self.path.write_text("Circuit\n.include model.inc\n.control\nop\nprint v(a)\n.endc\n.end\n")
        model = self.root / "model.inc"
        model.write_text("R1 a 0 1k\nV1 a 0 1")
        with patch.object(inventory, "UPSTREAM", self.root):
            _, mode, text, reasons = inventory.derive_variant(self.path)
            self.assertFalse(reasons)
            self.assertEqual(mode, "control-include-derived")
            self.assertNotIn(".control", text)
            self.assertIn(".op", text)
            self.assertIn("R1 a 0 1k", text)
            model.write_text(".control\nop\n.endc")
            self.assertTrue(inventory.derive_variant(self.path)[3])

    def test_cycle(self):
        (self.root / 'loop').write_text('.inc loop')
        with self.assertRaises(ValueError):
            self.read('.inc loop')

    def test_outside_tree(self):
        outside = self.root.parent / 'outside'
        outside.write_text('not a model')
        (self.root / 'link').symlink_to(outside)
        for path in ('../outside', 'link', outside):
            with self.assertRaises(ValueError):
                self.read(f'.inc {path}')

    def test_section_at_call_site_and_independent_reference(self):
        library = self.root / "local.lib"
        library.write_text(".LIB Other\nRbad x y 1\n.endl\n"
                           ".lib Fast\n.lib 'local.lib' rEs\n.endl FAST\n"
                           ".lib RES\nR1 x y 300\n.endl RES\n")
        text = ('title\n.subckt a x y\n.lib "local.lib" fast\n.ends\n'
                '.subckt b x y\n.lib local.lib RES\n.ends\n.end\n')
        native, manifest = {}, {}
        candidate = flatten(self.path, text, self.root, reference=native, manifest=manifest)
        self.assertEqual(candidate, "title\n.subckt a x y\nR1 x y 300\n.ends\n"
                                    ".subckt b x y\nR1 x y 300\n.ends\n.end\n")
        self.assertIn('.lib "input1.lib" fast', native["reference.cir"])
        self.assertIn("Rbad x y 1", native["input1.lib"])
        self.assertIn(".lib 'input1.lib' rEs", native["input1.lib"])
        self.assertEqual([r["section"] for r in manifest["selections"]], ["fast", "res", "res"])
        self.assertEqual(manifest["inputs"][1]["path"], "local.lib")

    def test_nested_relative_library_and_include(self):
        sub = self.root / "sub"
        sub.mkdir()
        (sub / "a.lib").write_text(".lib corner\n.lib ../b.lib TT\n.endl corner")
        (self.root / "b.lib").write_text(".lib tt\n.include sub/value.inc\n.endl")
        (sub / "value.inc").write_text("r1 a 0 2k")
        self.assertEqual(self.read(".lib sub/a.lib CORNER"), "Circuit\nr1 a 0 2k\n.op\n.end\n")

    def test_reject_ambiguous_or_bad_sections(self):
        for document in [".lib other\n.endl", ".lib f\n.endl g", ".lib f",
                         ".lib f\n.lib g\n.endl\n.endl", ".lib f\n.endl\n.lib F\n.endl",
                         ".lib f\n.lib a.lib G\n.endl\n.lib g\n.lib a.lib F\n.endl"]:
            (self.root / "a.lib").write_text(document)
            with self.subTest(document=document), self.assertRaises(ValueError):
                self.read(".lib a.lib f")
        for request in [".lib", ".lib a.lib", ".lib a.lib f extra", ".lib $PDK/a.lib f",
                        ".lib '../outside' f", ".lib /absolute f", ".lib 'file with spaces' f"]:
            with self.subTest(request=request), self.assertRaises(ValueError):
                self.read(request)

    def test_no_executable_or_output_cards_even_in_unused_section(self):
        for card in [".control\nshell touch out\n.endc", ".shell command", ".exec cmd",
                     "*#write data", "*#pre_shell command", "+ output rootfile=out",
                     "write hostfile", ".print dc v(x) > result", ".osdi module.so",
                     ".include ../outside", ".model a filesource(file=source.txt)"]:
            (self.root / "a.lib").write_text(f".lib f\nr1 a 0 2k\n.endl\n.lib g\n{card}\n.endl")
            with self.subTest(card=card), self.assertRaises(ValueError):
                self.read(".lib a.lib f")

    def test_refuse_internal_symlinks_and_escape_then_reentry(self):
        (self.root / "a.lib").write_text(".lib f\nr1 a 0 2k\n.endl")
        (self.root / "linked").symlink_to(self.root, target_is_directory=True)
        (self.root / "alias.lib").symlink_to(self.root / "a.lib")
        for path in ("alias.lib", "linked/a.lib", "../models/a.lib"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.read(f".lib {path} f")

    def test_bounded_repeated_expansion(self):
        from unittest.mock import patch
        from reference_tools import includes
        (self.root / "a.lib").write_text(".lib f\n.include resistor\n.endl")
        (self.root / "resistor").write_text("r1 1 0 2k")
        with patch.object(includes, "MAX_DEPTH", 1), self.assertRaises(ValueError):
            self.read(".lib a.lib f")
        with patch.object(includes, "MAX_FILES", 4), self.assertRaises(ValueError):
            self.read(".lib a.lib f\n.lib a.lib f")
        with patch.object(includes, "MAX_BYTES", 100), self.assertRaises(ValueError):
            self.read(".lib a.lib f\n.lib a.lib f")

    def test_control_library_provenance_and_stale_input(self):
        import hashlib
        from unittest.mock import patch
        from reference_tools import cli, inventory
        library = self.root / "a.lib"
        library.write_text(".lib used\nr1 1 0 2k\n.endl\n.lib other\nr2 1 0 3k\n.endl\n")
        self.path.write_text("Check\n.lib a.lib used\n.control\nop\nwrite data\n.endc\n.end\n")
        with patch.object(inventory, "UPSTREAM", self.root), patch.object(cli, "ROOT", str(self.root)):
            native = {}
            scan, mode, candidate, reasons = inventory.derive_variant(self.path, reference=native)
            self.assertFalse(reasons)
            self.assertEqual(mode, "control-library-derived")
            for text in [candidate, native["reference.cir"]]:
                self.assertNotIn("write", text)
                self.assertIn(".op", text)
            rec = dict(id="test", source="tests", path=self.path, mode=mode, library=scan["library"],
                       derived_sha256=hashlib.sha256(candidate.encode()).hexdigest(),
                       sha256=inventory.sha(self.path))
            library.write_text(library.read_text().replace("3k", "4k"))
            self.assertEqual(inventory.derive_variant(self.path)[2], candidate)
            with patch.object(cli, "run_ngspice") as run, self.assertRaisesRegex(ValueError, "Changed library"):
                cli.run_case(rec, None)
            run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
