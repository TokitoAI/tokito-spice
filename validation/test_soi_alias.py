"""Compare ngspice's saved MOS body voltage with Tokito's instance parameter name."""
import tempfile
import unittest
from pathlib import Path

from reference_tools.compare import TOL, compare_files


TITLE = "Transient Analysis"


def write_raw(path, signals, axis, title, axis_name, complex_plot):
    def format_value(value):
        if complex_plot:
            return f"{value.real},{value.imag}"
        return repr(value)

    names = [axis_name] + list(signals)
    types = [axis_name] + ["current" if name.lower().startswith("i(") else "voltage" for name in signals]
    with open(path, "w") as f:
        f.write("Title: * soi alias\n")
        f.write("Date: Fri Jan 01 00:00:00 2027\n")
        f.write(f"Plotname: {title}\n")
        f.write("Flags: complex\n" if complex_plot else "Flags: real\n")
        f.write("No. Variables: %d\n" % len(names))
        f.write("No. Points: %d\n" % len(axis))
        f.write("Variables:\n")
        for i, (name, typ) in enumerate(zip(names, types)):
            f.write("\t%d\t%s\t%s\n" % (i, name, typ))
        f.write("Values:\n")
        for i, point in enumerate(axis):
            f.write("%d %s\n" % (i, format_value(point)))
            for name in signals:
                f.write("\t%s\n" % format_value(signals[name][i]))


def write_probe(path, signals, axis, title):
    with open(path, "w") as f:
        f.write("%s\tx\t%s\n" % (title, "\t".join(repr(v) for v in axis)))
        for name, values in signals.items():
            f.write("%s\t%s\t%s\n" % (title, name, "\t".join(repr(v) for v in values)))


class SoiAliasTests(unittest.TestCase):
    times = [0.0, 1e-9]

    def compare(self, ref_signals, probe_signals, *, title=TITLE, axis=None,
                axis_name="time", complex_plot=False):
        if axis is None:
            axis = self.times
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder) / "ref.raw"
            probe = Path(folder) / "probe.tsv"
            write_raw(raw, ref_signals, axis, title, axis_name, complex_plot)
            write_probe(probe, probe_signals, axis, title)
            return compare_files(str(raw), str(probe))

    def test_alias_matches_body_voltage(self):
        ref = {"v(g)": [0.0, 1.0], "v(@m1[vbs])": [0.0, -0.5]}
        probe = {"v(g)": [0.0, 1.0], "@m1[vbs]": [0.0, -0.5]}
        res = self.compare(ref, probe)
        self.assertEqual(len(res["plots"]), 1)
        plot = res["plots"][0]
        self.assertTrue(plot["grid_ok"])
        self.assertEqual(plot["n_ref_signals"], 2)
        self.assertEqual(plot["n_common"], 2)
        self.assertEqual(plot["ref_only"], [])
        self.assertEqual(plot["probe_only"], [])
        signals = {s["name"]: s for s in plot["signals"]}
        self.assertEqual(set(signals), {"v(g)", "v(@m1[vbs])"})
        self.assertTrue(all(s["status"] == "PASS" for s in plot["signals"]))
        self.assertEqual(signals["v(@m1[vbs])"]["ratio"], 0.0)

    def test_mismatched_value_fails_with_declared_tolerance(self):
        ref = {"v(g)": [0.0, 1.0], "v(@m1[vbs])": [0.0, 0.1]}
        probe = {"v(g)": [0.0, 1.0], "@m1[vbs]": [0.0, 0.2]}
        plot = self.compare(ref, probe)["plots"][0]
        self.assertEqual(plot["n_common"], 2)
        self.assertEqual(plot["ref_only"], [])
        self.assertEqual(plot["probe_only"], [])
        body = next(s for s in plot["signals"] if s["name"] == "v(@m1[vbs])")
        self.assertEqual(body["status"], "FAIL")
        floor, _, rtol, span_tol, _ = TOL["tran"]
        expected = 0.1 / (floor + rtol * 0.1 + span_tol * 0.1)
        self.assertAlmostEqual(body["ratio"], expected, places=6)

    def test_mismatched_names_stay_distinct(self):
        for probe_name in ("@m1[vgs]", "@m2[vbs]"):
            with self.subTest(probe_name=probe_name):
                ref = {"v(g)": [0.0, 1.0], "v(@m1[vbs])": [0.0, -0.5]}
                probe = {"v(g)": [0.0, 1.0], probe_name: [0.0, -0.5]}
                plot = self.compare(ref, probe)["plots"][0]
                self.assertEqual(plot["n_ref_signals"], 2)
                self.assertEqual(plot["n_common"], 1)
                self.assertEqual(plot["ref_only"], ["v(@m1[vbs])"])
                self.assertEqual(plot["probe_only"], [probe_name])
                self.assertEqual([s["name"] for s in plot["signals"]], ["v(g)"])

    def test_missing_body_voltage_remains_missing(self):
        ref = {"v(g)": [0.0, 1.0], "v(@m1[vbs])": [0.0, -0.5]}
        plot = self.compare(ref, {"v(g)": [0.0, 1.0]})["plots"][0]
        self.assertEqual(plot["n_common"], 1)
        self.assertEqual(plot["ref_only"], ["v(@m1[vbs])"])
        self.assertEqual(plot["probe_only"], [])

        plot = self.compare({"v(g)": [0.0, 1.0]}, {"v(g)": [0.0, 1.0], "@m1[vbs]": [0.0, -0.5]})["plots"][0]
        self.assertEqual(plot["n_common"], 1)
        self.assertEqual(plot["ref_only"], [])
        self.assertEqual(plot["probe_only"], ["@m1[vbs]"])

    def test_exact_name_wins_over_alias_collision(self):
        ref = {"v(g)": [0.0, 1.0], "v(@m1[vbs])": [0.0, 0.1]}
        probe = {"v(g)": [0.0, 1.0], "v(@m1[vbs])": [0.0, 0.1], "@m1[vbs]": [0.0, 100.0]}
        plot = self.compare(ref, probe)["plots"][0]
        self.assertEqual(plot["n_common"], 2)
        self.assertEqual(plot["ref_only"], [])
        self.assertEqual(plot["probe_only"], ["@m1[vbs]"])
        body = next(s for s in plot["signals"] if s["name"] == "v(@m1[vbs])")
        self.assertEqual(body["status"], "PASS")
        self.assertEqual(body["ratio"], 0.0)

    def test_alias_does_not_steal_reference_signal(self):
        ref = {"v(g)": [0.0, 1.0], "v(@m1[vbs])": [0.0, -50.0], "@m1[vbs]": [0.0, 0.2]}
        probe = {"v(g)": [0.0, 1.0], "@m1[vbs]": [0.0, 0.2]}
        plot = self.compare(ref, probe)["plots"][0]
        self.assertEqual(plot["n_ref_signals"], 3)
        self.assertEqual(plot["n_common"], 2)
        self.assertEqual(plot["ref_only"], ["v(@m1[vbs])"])
        self.assertEqual(plot["probe_only"], [])
        self.assertEqual(set(s["name"] for s in plot["signals"]), {"v(g)", "@m1[vbs]"})
        self.assertTrue(all(s["status"] == "PASS" for s in plot["signals"]))

    def test_complex_ac_aliases_stay_distinct(self):
        ref = {"v(g)": [1j, -2j], "v(@m1[vbs])": [3j, -4j]}
        probe = {
            "v(g)": [1.0, 2.0],
            "phase(v(g))": [90.0, -90.0],
            "@m1[vbs]": [3.0, 4.0],
            "phase(@m1[vbs])": [-90.0, 90.0],
            "phase(v(@m1[vbs]))": [90.0, -90.0],
        }
        plot = self.compare(ref, probe, title="AC Analysis", axis=[1e3, 1e4],
                            axis_name="frequency", complex_plot=True)["plots"][0]
        self.assertTrue(plot["grid_ok"])
        self.assertEqual(plot["n_common"], 1)
        self.assertEqual(plot["ref_only"], ["v(@m1[vbs])"])
        self.assertEqual(plot["probe_only"], ["@m1[vbs]"])
        self.assertEqual([(s["name"], s["status"]) for s in plot["signals"]],
                         [("v(g)", "PASS"), ("phase(v(g))", "PASS")])


if __name__ == "__main__":
    unittest.main()
