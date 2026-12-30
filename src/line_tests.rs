//! Lossless transmission line (`T`) checked through `run()` against ngspice 42
//! reference data (see `line_fixtures.rs`) and against closed forms.
//!
//! * DC and AC agree with ngspice to rounding, matched, reflected, with
//!   `f`/`nl` length and with floating ports.
//! * Transient without breakpoints reproduces the ngspice time grid and
//!   values step for step. With breakpoints the base integrator has no
//!   ngspice 42 behaviour of not equalising the last two steps before a
//!   breakpoint, so the grids drift apart after the first one. Those decks
//!   are compared at the time points both runs share.
use super::*;
use crate::line_fixtures::*;

fn sim(deck: &str) -> Result<Vec<Plot>, String> {
    run(deck, &AtomicBool::new(false)).map(|r| r.0)
}

fn trace<'a>(p: &'a Plot, name: &str) -> &'a [f64] {
    &p.traces
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("missing vector {name}: {:?}", names(p)))
        .values
}

fn names(p: &Plot) -> Vec<&str> {
    p.traces.iter().map(|t| t.name.as_str()).collect()
}

/// ngspice calls the port currents `v(t1#i1)`; here they are `i(t1#i1)`.
fn ours(reference: &str) -> String {
    match reference.strip_prefix("v(t1#i") {
        Some(rest) if !rest.starts_with("nt") => format!("i(t1#i{rest}"),
        _ => reference.to_string(),
    }
}

fn close(a: f64, b: f64, scale: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * scale + 1e-15
}

// ---------------------------------------------------------------------------
// DC
// ---------------------------------------------------------------------------

fn check_op(fx: &Op) {
    let plots = sim(fx.deck).unwrap();
    let p = &plots[0];
    let scale = fx.vectors.iter().fold(0f64, |m, (_, v)| m.max(v.abs()));
    for (name, want) in fx.vectors {
        let got = trace(p, &ours(name))[0];
        assert!(
            close(got, *want, scale, 1e-9),
            "{} {name}: got {got:e}, ngspice {want:e}",
            fx.name
        );
    }
    // Nothing ngspice does not report, apart from ngspice's own naming of branch currents.
    for t in &p.traces {
        assert!(
            fx.vectors.iter().any(|(n, _)| ours(n) == t.name),
            "{} reports {} which ngspice does not",
            fx.name,
            t.name
        );
    }
}

#[test]
fn operating_point_matches_ngspice_matched_reflected_and_floating() {
    check_op(&OP_MATCHED);
    check_op(&OP_REFLECTED);
    check_op(&OP_FLOATING_PORTS);
}

#[test]
fn dc_line_is_a_through_connection_with_exact_power_balance() {
    // v1 = v2 and i1 = -i2 at DC, so the load sees the source through Rs only.
    let p = &sim(OP_REFLECTED.deck).unwrap()[0];
    let (v, i1, i2) = (
        trace(p, "v(b)")[0],
        trace(p, "i(t1#i1)")[0],
        trace(p, "i(t1#i2)")[0],
    );
    let want = 2. * 300. / (25. + 300.);
    assert!((v - want).abs() < 1e-9, "{v} vs {want}");
    assert!((i1 + i2).abs() < 1e-12 && (i1 - v / 300.).abs() < 1e-12);
    // Private nodes sit one characteristic drop behind the terminals.
    let va = trace(p, "v(a)")[0];
    assert!((trace(p, "v(t1#int1)")[0] - (va - 75. * i1)).abs() < 1e-9);
    assert!((trace(p, "v(t1#int2)")[0] - (v - 75. * i2)).abs() < 1e-9);
}

#[test]
fn dc_sweep_over_a_line_matches_ngspice() {
    // Sweep of the matched deck: ngspice 42 gives v(b) = v1 / 2 and i(t1#i1) = v1 / 100 at
    // every point (checked against the operating point above).
    let deck = OP_MATCHED.deck.replace(".op", ".dc v1 -2 2 0.5");
    let p = &sim(&deck).unwrap()[0];
    assert_eq!(p.x.len(), 9);
    for (k, x) in p.x.iter().enumerate() {
        assert!((trace(p, "v(b)")[k] - x / 2.).abs() < 1e-9);
        assert!((trace(p, "i(t1#i1)")[k] - x / 100.).abs() < 1e-11);
        assert!((trace(p, "i(t1#i2)")[k] + x / 100.).abs() < 1e-11);
    }
}

// ---------------------------------------------------------------------------
// AC
// ---------------------------------------------------------------------------

fn check_ac(fx: &Ac) {
    let p = &sim(fx.deck).unwrap()[0];
    assert_eq!(p.x.len(), fx.freq.len());
    for (a, b) in p.x.iter().zip(fx.freq) {
        assert!(
            (a - b).abs() <= 1e-9 * b,
            "{} frequency {a} vs {b}",
            fx.name
        );
    }
    let scale = fx
        .vectors
        .iter()
        .fold(0f64, |m, (_, mag, _)| mag.iter().fold(m, |m, v| m.max(*v)));
    for (name, mag, phase) in fx.vectors {
        let (got_mag, got_phase) = (
            trace(p, &ours(name)),
            trace(p, &format!("phase({})", ours(name))),
        );
        for k in 0..mag.len() {
            assert!(
                close(got_mag[k], mag[k], scale, 1e-9),
                "{} |{name}| at {} Hz: {:e} vs ngspice {:e}",
                fx.name,
                fx.freq[k],
                got_mag[k],
                mag[k]
            );
            // Phase is meaningless for numerically zero phasors.
            if mag[k] > 1e-9 * scale {
                let d = (got_phase[k] - phase[k] + 180.).rem_euclid(360.) - 180.;
                assert!(
                    d.abs() < 1e-6,
                    "{} arg {name} at {} Hz: {} vs ngspice {}",
                    fx.name,
                    fx.freq[k],
                    got_phase[k],
                    phase[k]
                );
            }
        }
    }
}

#[test]
fn ac_matches_ngspice_matched_reflected_length_and_floating() {
    check_ac(&AC_MATCHED);
    check_ac(&AC_REFLECTED);
    check_ac(&AC_F_NL);
    check_ac(&AC_BIASED_FLOATING);
}

#[test]
fn ac_matched_line_is_a_pure_delay_and_default_length_is_a_quarter_wave_at_1ghz() {
    let p = &sim(AC_MATCHED.deck).unwrap()[0];
    for (k, f) in p.x.iter().enumerate() {
        // Rs = Z0 = Rl: v(b) = v(in) / 2 delayed by td; v(a) = v(in) / 2 undelayed.
        assert!((trace(p, "v(a)")[k] - 0.5).abs() < 1e-9);
        assert!((trace(p, "v(b)")[k] - 0.5).abs() < 1e-9);
        let want = -(360. * f * 5e-9) % 360.;
        let d = (trace(p, "phase(v(b))")[k] - want + 180.).rem_euclid(360.) - 180.;
        assert!(d.abs() < 1e-6, "{f} Hz: {}", trace(p, "phase(v(b))")[k]);
    }
    let with = |line: &str| {
        let deck = format!("Default length\nV1 in 0 DC 0 AC 1\nRs in a 50\n{line}\nRl b 0 80\n.ac lin 4 1meg 500meg\n.end\n");
        let plots = sim(&deck).unwrap();
        (
            trace(&plots[0], "v(b)").to_vec(),
            trace(&plots[0], "phase(v(b))").to_vec(),
        )
    };
    // The default delay is 0.25 / 1e9 = 2.5e-10. INPevaluate reads 0.25n as
    // 25 * pow(10, -11), one ulp lower, so spell the delay as 250p.
    assert_eq!(with("T1 a 0 b 0 Z0=50"), with("T1 a 0 b 0 Z0=50 TD=250p"));
    assert_eq!(
        with("T1 a 0 b 0 Z0=50 NL=0.5"),
        with("T1 a 0 b 0 Z0=50 TD=0.5n")
    );
    assert_eq!(
        with("T1 a 0 b 0 ZO=50 F=500meg"),
        with("T1 a 0 b 0 Z0=50 TD=0.5n")
    );
    assert_eq!(
        with("T1 a 0 b 0 Z0=50 F=1meg TD=0.25n"),
        with("T1 a 0 b 0 Z0=50 TD=0.25n")
    );
}

#[test]
fn small_signal_dc_analyses_see_the_through_connection() {
    // ngspice 42: .tf v(b) v1 gives 0.666666666666, 150 and 33.3333333333 for this deck.
    let deck = "Transfer function\nV1 in 0 DC 1\nRs in a 50\nT1 a 0 b 0 Z0=50 TD=5n\nRl b 0 100\n.tf v(b) v1\n.end\n";
    let p = &sim(deck).unwrap()[0];
    let get = |n: &str| trace(p, n)[0];
    assert!((get("v(transfer_function)") - 2. / 3.).abs() < 1e-9);
    assert!((get("v(v1#input_impedance)") - 150.).abs() < 1e-6);
    assert!((get("v(output_impedance_at_v(b))") - 100. / 3.).abs() < 1e-6);
}

#[test]
fn ac_noise_of_the_resistors_passes_through_the_line() {
    // ngspice 42: onoise 7.433273422e-10 and inoise 1.114991013e-9 V/rtHz, flat in frequency.
    let deck = "Noise\nV1 in 0 DC 1 AC 1\nRs in a 50\nT1 a 0 b 0 Z0=50 TD=5n\nRl b 0 100\n.noise v(b) v1 lin 3 1meg 100meg\n.end\n";
    let p = &sim(deck).unwrap()[0];
    for v in trace(p, "onoise_spectrum") {
        assert!((v / 7.433273422281734e-10 - 1.).abs() < 1e-5, "{v:e}");
    }
    for v in trace(p, "inoise_spectrum") {
        assert!((v / 1.11499101334226e-09 - 1.).abs() < 1e-5, "{v:e}");
    }
}

// ---------------------------------------------------------------------------
// Transient
// ---------------------------------------------------------------------------

#[test]
fn transients_match_every_point_of_ngspice() {
    for fx in [
        &TRAN_SLOW_SINE,
        &TRAN_MATCHED_PULSE,
        &TRAN_REFLECTED_PULSE,
        &TRAN_SINE_BREAKPOINTS,
        // The history starts flat at the operating point, at the `ic` values
        // under uic, and with a source at both ports.
        &TRAN_DC_START,
        &TRAN_UIC_HISTORY,
        &TRAN_BOTH_PORTS_DRIVEN,
    ] {
        let p = &sim(fx.deck).unwrap()[0];
        assert_eq!(p.x.len(), fx.time.len(), "{}", fx.name);
        for (k, (got, want)) in p.x.iter().zip(fx.time).enumerate() {
            let off = (got - want).abs();
            assert!(off <= 1e-14 * want, "{} time {k}: {got:e}", fx.name);
        }
        for (name, want) in fx.vectors {
            let got = trace(p, &ours(name));
            let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
            for (k, (&got, &want)) in got.iter().zip(*want).enumerate() {
                assert!(
                    close(got, want, scale, 1e-9),
                    "{} {name}[{k}]: {got:e} vs {want:e}",
                    fx.name
                );
            }
        }
    }
}

fn at(p: &Plot, name: &str, t: f64) -> f64 {
    let y = trace(p, name);
    let k = p.x.partition_point(|&x| x < t);
    let (x0, x1) = (p.x[k - 1], p.x[k]);
    y[k - 1] + (y[k] - y[k - 1]) * (t - x0) / (x1 - x0)
}

#[test]
fn transient_follows_the_lattice_diagram() {
    // Rs = 20, Z0 = 50, Rl = 200, td = 3 ns, 1 V step after 2 ns with 1 ns edges.
    // Incident wave Vs Z0 / (Rs + Z0) = 0.714286 V; the load doubles it by
    // 1 + (Rl - Z0) / (Rl + Z0) = 1.6; the source end reflects with (Rs - Z0) / (Rs + Z0).
    let deck = "Lattice\nV1 in 0 PULSE(0 1 2n 1n 1n 100n 200n)\nRs in a 20\nT1 a 0 b 0 Z0=50 TD=3n\nRl b 0 200\n.tran 0.25n 80n\n.end\n";
    let p = &sim(deck).unwrap()[0];
    let inc = 50. / 70.;
    let (gl, gs) = (150. / 250., -30. / 70.);
    assert!(at(p, "v(a)", 1.9e-9).abs() < 1e-9);
    assert!((at(p, "v(a)", 4.5e-9) - inc).abs() < 5e-3);
    assert!((at(p, "v(b)", 9e-9) - inc * (1. + gl)).abs() < 5e-3);
    // Second plateau at b after the first reflection from the source end returned.
    let second = inc * (1. + gl) + inc * gl * gs * (1. + gl);
    assert!(
        (at(p, "v(b)", 15e-9) - second).abs() < 1e-2,
        "{}",
        at(p, "v(b)", 15e-9)
    );
    assert!((at(p, "v(b)", 79e-9) - 200. / 220.).abs() < 5e-3);
    // Delay: the output is still zero a delay after the input corner.
    assert!(at(p, "v(b)", 4.5e-9).abs() < 1e-6);
}

#[test]
fn transient_line_is_pure_delay_for_a_matched_load() {
    let deck = "Delay\nV1 in 0 PULSE(0 2 1n 1n 1n 20n 100n)\nRs in a 50\nT1 a 0 b 0 Z0=50 TD=12.5n\nRl b 0 50\n.tran 0.5n 50n\n.end\n";
    let p = &sim(deck).unwrap()[0];
    for t in [14e-9, 16e-9, 20e-9, 30e-9, 33e-9, 36e-9, 40e-9] {
        let want = at(p, "v(a)", t - 12.5e-9);
        let got = at(p, "v(b)", t);
        assert!((got - want).abs() < 2e-2, "t={t:e}: {got} vs {want}");
    }
}

// ---------------------------------------------------------------------------
// Parser, naming and refusals
// ---------------------------------------------------------------------------

fn deck_with(line: &str, analysis: &str) -> String {
    format!("Line deck\nV1 in 0 DC 1 AC 1\nRs in a 50\n{line}\nRl b 0 100\n{analysis}\n.end\n")
}

#[test]
fn card_errors_are_reported() {
    for (line, needle) in [
        ("T1 a 0 b 0", "z0 must be given"),
        ("T1 a 0 b 0 TD=1n", "z0 must be given"),
        ("T1 a 0 b Z0=50 TD=1n", "valid node"),
        ("T1 a 0 b 0 c Z0=50 TD=1n", "positional"),
        ("T1 a 0 b 0 50 TD=1n", "positional"),
        ("T1 a 0 b 0 Z0=0 TD=1n", "greater than zero"),
        ("T1 a 0 b 0 Z0=-50 TD=1n", "greater than zero"),
        ("T1 a 0 b 0 Z0=50 TD=0", "delay"),
        ("T1 a 0 b 0 Z0=50 TD=-1n", "delay"),
        ("T1 a 0 b 0 Z0=50 F=0 NL=1", "delay"),
        ("T1 a 0 b 0 Z0=50 NL=0", "delay"),
        ("T1 a 0 b 0 Z0=50 TD=x", "not a finite number"),
        ("T1 a 0 b 0 Z0=50 TD=1e999", "not a finite number"),
        ("T1 a 0 b 0 Z0=50 TD=1n REL=1", "not supported"),
        ("T1 a 0 b 0 Z0=50 TD=1n ABS=1", "not supported"),
        ("T1 a 0 b 0 Z0=50 TD=1n LEN=2", "not supported"),
        ("T1 a 0 b 0 Z0=50 TD=1n IC=1,2,3,4,5", "one to four"),
        ("T1 a 0 b 0 Z0=50 TD=1n IC=", "followed by a value"),
        ("T1 a 0 b 0 Z0=50 TD=1n IC=1,,3", "one to four"),
        ("T1 a 0 b 0 Z0=50 TD=1n IC=1,x", "not a finite number"),
        ("T1 a 0 b 0 Z0=50 TD=1n 3", "name=value"),
        ("T1 a 0 b 0 Z0=50 TD={nope}", "nope"),
    ] {
        let err = sim(&deck_with(line, ".op")).unwrap_err();
        assert!(
            err.to_lowercase().contains(&needle.to_lowercase()),
            "{line}: {err}"
        );
    }
    // Same name twice and a card that reuses another device's name.
    assert!(sim(&deck_with(
        "T1 a 0 b 0 Z0=50 TD=1n\nT1 a 0 b 0 Z0=50 TD=1n",
        ".op"
    ))
    .is_err());
}

#[test]
fn ic_forms_and_case_are_accepted() {
    for line in [
        "T1 a 0 b 0 Z0=50 TD=1n IC=1,2,3,4",
        "t1 a 0 b 0 z0=50 td=1n ic = 1, 2, 3, 4",
        "T1 a 0 b 0 Z0=50 TD=1n IC=1 V2=3 I2=4 I1=2",
        "T1 a 0 b 0 Z0=50 TD=1n V1=1 I1=2 V2=3 I2=4",
        "T1 a 0 b 0 Z0=50 TD=1n IC=1,2",
        "T1 a 0 b 0 Z0=50 TD=1n IC=1",
        "T1 a 0 b 0 Z0=50 TD=1n IC=1,2,3",
    ] {
        sim(&deck_with(line, ".op")).unwrap_or_else(|e| panic!("{line}: {e}"));
    }
}

#[test]
fn ic_values_only_matter_with_uic() {
    let run = |ic: &str, tail: &str| {
        let deck = format!(
            "Ic\nV1 in 0 DC 1\nRs in a 50\nT1 a 0 b 0 Z0=50 TD=4n {ic}\nRl b 0 100\n.tran 0.5n 20n {tail}\n.end\n"
        );
        let p = sim(&deck).unwrap().remove(0);
        trace(&p, "v(b)").to_vec()
    };
    assert_eq!(run("", ""), run("IC=9,9,9,9", ""));
    assert_ne!(run("", "UIC"), run("IC=0.3,0.002,0.1,-0.001", "UIC"));
    // Order matters: V1 I1 V2 I2.
    assert_eq!(
        run("IC=0.3,0.002,0.1,-0.001", "UIC"),
        run("V1=0.3 I1=0.002 V2=0.1 I2=-0.001", "UIC")
    );
}

#[test]
fn private_nodes_and_port_currents_are_saved_and_selectable() {
    let all = &sim(&deck_with("T1 a 0 b 0 Z0=50 TD=1n", ".op")).unwrap()[0];
    for n in [
        "v(in)",
        "v(a)",
        "v(b)",
        "v(t1#int1)",
        "v(t1#int2)",
        "i(v1)",
        "i(t1#i1)",
        "i(t1#i2)",
    ] {
        trace(all, n);
    }
    assert_eq!(all.traces.len(), 8);
    let deck = deck_with(
        "T1 a 0 b 0 Z0=50 TD=1n",
        ".save i(t1#i2) v(t1#int1) i(t1)\n.op",
    );
    let p = &sim(&deck).unwrap()[0];
    assert_eq!(names(p), ["i(t1#i2)", "v(t1#int1)", "i(t1)"]);
    assert_eq!(trace(p, "i(t1)")[0], trace(all, "i(t1#i1)")[0]);
    for bad in [
        ".save i(t1#i3)",
        ".save i(t9#i1)",
        ".save v(t1#i1)",
        ".save v(r1#int1)",
        ".save i(rs#i1)",
        ".save v(t9#int1)",
    ] {
        let deck = deck_with("T1 a 0 b 0 Z0=50 TD=1n", &format!("{bad}\n.op"));
        let (_, warnings) = crate::run(&deck, &AtomicBool::new(false)).unwrap();
        assert!(warnings.contains("Warning"), "{bad} gave no warning");
    }
    // Currents also work in AC and transient output selection.
    let ac = &sim(&deck_with(
        "T1 a 0 b 0 Z0=50 TD=1n",
        ".save i(t1#i2) v(t1#int2)\n.ac lin 2 1meg 2meg",
    ))
    .unwrap()[0];
    assert_eq!(
        names(ac),
        [
            "i(t1#i2)",
            "phase(i(t1#i2))",
            "v(t1#int2)",
            "phase(v(t1#int2))"
        ]
    );
    let tr = &sim(&deck_with(
        "T1 a 0 b 0 Z0=50 TD=1n",
        ".save i(t1#i1)\n.tran 1n 5n",
    ))
    .unwrap()[0];
    assert!((trace(tr, "i(t1#i1)")[0] - 1. / 150.).abs() < 1e-9);
}

#[test]
fn line_is_not_a_voltage_source_loop_and_may_share_nodes_with_sources() {
    // Both ports tied to voltage sources directly: not a source loop, the line decides the currents.
    let deck = "Two sources\nV1 a 0 DC 1\nV2 b 0 DC 1\nT1 a 0 b 0 Z0=50 TD=1n\n.op\n.end\n";
    let p = &sim(deck).unwrap()[0];
    assert!(trace(p, "i(t1#i1)")[0].abs() < 1e-9 && trace(p, "i(t1#i2)")[0].abs() < 1e-9);
    assert!((trace(p, "v(t1#int1)")[0] - 1.).abs() < 1e-9);
}

#[test]
fn subcircuit_instances_with_parameters_expand_and_match_a_flat_deck() {
    let flat = "Flat\nV1 in 0 DC 1 AC 1\nRs in a 50\nT1 a 0 b 0 Z0=75 TD=2n IC=0,0,0,0\nRl b 0 100\n.ac lin 3 10meg 90meg\n.end\n";
    let nested = "Subckt\n.param zline=75\n.subckt tl p q params: z=50 d=1n\nT1 p 0 q 0 Z0={z} TD={d} IC=0,0,0,0\n.ends\nV1 in 0 DC 1 AC 1\nRs in a 50\nX1 a b tl z={zline} d={2*1n}\nRl b 0 100\n.ac lin 3 10meg 90meg\n.end\n";
    let (a, b) = (&sim(flat).unwrap()[0], &sim(nested).unwrap()[0]);
    assert_eq!(trace(a, "v(b)"), trace(b, "v(b)"));
    assert_eq!(trace(a, "phase(v(b))"), trace(b, "phase(v(b))"));
    // Private names carry the hierarchical device name.
    assert!(b.traces.iter().any(|t| t.name.contains("t1#int1")));
}

#[test]
fn analyses_that_cannot_represent_a_delay_are_refused() {
    for analysis in [".pz a 0 b 0 vol pz", ".disto dec 2 1meg 10meg 2"] {
        let deck = deck_with("T1 a 0 b 0 Z0=50 TD=1n", analysis);
        let err = sim(&deck).unwrap_err();
        assert!(
            err.contains("Transmission lines") || err.contains("DISTOF1") || err.contains("pz"),
            "{analysis}: {err}"
        );
    }
    let deck = "Disto\nV1 in 0 DC 1 AC 1 DISTOF1 1\nRs in a 50\nT1 a 0 b 0 Z0=50 TD=1n\nRl b 0 100\n.disto dec 2 1meg 10meg 2\n.end\n";
    assert!(sim(deck).unwrap_err().contains("Transmission lines"));
}

#[test]
fn bounded_runs_with_short_delays_finish() {
    // td far below the print step forces the step control to chase the delay.
    let deck = "Short\nV1 in 0 PULSE(0 1 1n 1n 1n 20n 100n)\nRs in a 50\nT1 a 0 b 0 Z0=50 TD=0.05n\nRl b 0 100\n.tran 1n 40n\n.end\n";
    let start = Instant::now();
    let p = &sim(deck).unwrap()[0];
    assert!(start.elapsed().as_secs() < 20, "took {:?}", start.elapsed());
    assert!((at(p, "v(b)", 15e-9) - 100. / 150.).abs() < 1e-3);
}
