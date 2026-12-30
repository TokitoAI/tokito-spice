use super::*;
fn sim(deck: &str) -> Result<Vec<Plot>, String> {
    run(deck, &AtomicBool::new(false)).map(|r| r.0)
}
#[test]
fn refuse_missing_models_floating_nodes_and_control_commands() {
    for body in [
        ".control\n.endc",
        ".include bogus",
        ".lib x",
        "Rz n1 n2 100",
        "X1 a 0 undefined",
        "Dx a 0 absent",
        "Vbad a 0 2",
        "Rz a 0 1e999",
        "Rz a 0 {missing}",
        ".ac dec 1 0 1000",
        ".dc v1 0 2 0",
        ".tran 0 1",
        ".options unhandled=1",
    ] {
        let deck = format!("Invalid input\nV1 a 0 1\nR1 a 0 1k\n{body}\n.op\n.end\n");
        assert!(sim(&deck).is_err(), "Accepted {body}");
    }
}
#[test]
fn cancellation_precedes_parsing() {
    assert!(run("", &AtomicBool::new(true))
        .unwrap_err()
        .contains("cancelled"));
}
#[test]
fn ladder_checks_against_series_parallel_reduction() {
    for n in 1..16 {
        let mut deck = String::from("Loaded ladder\nVin n0 0 12\n");
        let mut tail = f64::INFINITY;
        for i in (1..=n).rev() {
            let r = 17. * i as f64;
            let shunt = 1200. / i as f64;
            deck += &format!("R{i} n{} n{i} {r}\nRs{i} n{i} 0 {shunt}\n", i - 1);
            tail = r + 1. / (1. / tail + 1. / shunt);
        }
        let plots = sim(&(deck + ".op\n.end\n")).unwrap();
        let current = plots[0]
            .traces
            .iter()
            .find(|t| t.name == "i(vin)")
            .unwrap()
            .values[0];
        assert!((current + 12. / tail).abs() < 1e-11);
    }
}

#[test]
fn reactance_and_feedback_across_component_values() {
    for (r, cap) in [(10., 2e-6), (1e4, 1e-9), (7.2e3, 220e-12)] {
        let deck=format!("RC low pass\nVsrc in 0 AC 1\nR1 in out {r}\nC1 out 0 {cap}\n.ac lin 51 1 200000\n.end\n");
        let p = &sim(&deck).unwrap()[0];
        let signal = |name: &str| &p.traces.iter().find(|s| s.name == name).unwrap().values;
        for (i, f) in p.x.iter().enumerate() {
            let w = std::f64::consts::TAU * f * r * cap;
            assert!((signal("v(out)")[i] - 1. / w.hypot(1.)).abs() < 1e-9);
            assert!((signal("phase(v(out))")[i] + w.atan().to_degrees()).abs() < 1e-8);
        }
    }
}
#[test]
fn dc_differential_output_sign_and_branch_orientation() {
    let p = &sim(
        "Reversed\nV1 a 0 0\nR1 a b 10\nR2 b 0 20\n.dc V1 6 -6 -3\n.save v(b,a) i(v1)\n.end\n",
    )
    .unwrap()[0];
    assert_eq!(p.x, [6., 3., 0., -3., -6.]);
    for t in &p.traces {
        let ratio = match t.name.as_str() {
            "v(b,a)" => -1. / 3.,
            "i(v1)" => -1. / 30.,
            _ => panic!("Unexpected vector"),
        };
        for (&x, &v) in p.x.iter().zip(&t.values) {
            assert!((v - x * ratio).abs() < 1e-10);
        }
    }
}
#[test]
fn numbers() {
    for (s, n) in [
        ("2.5M", 0.0025),
        ("4.7Meg", 4700000.),
        ("4uF", 4e-6),
        ("1000mil", 0.0254),
        ("2.7e3V", 2700.),
    ] {
        assert!((number(s).unwrap() - n).abs() < 1e-12);
    }
    for s in ["NaN", "Inf", "1e999", "--2", "+", "1-2", "(33)"] {
        assert!(number(s).is_err());
    }
}
#[test]
fn numbers_scale_like_ngspice_inpevaluate() {
    // digits * pow(10, decimals + exponent + prefix), rounded once.
    let inp = |digits: f64, power: i32| digits * 10f64.powf(f64::from(power));
    for (s, want) in [
        ("15.8n", inp(158., -10)),
        ("1.58e-8", inp(158., -10)),
        ("158e-10", inp(158., -10)),
        ("1.58E+1n", inp(158., -10)),
        ("15.8Ns", inp(158., -10)),
        (".3", inp(3., -1)),
        ("3.3", inp(33., -1)),
        ("-1.2e2p", -inp(12., -11)),
        ("+.9E+02u", inp(9., -5)),
        ("2.5mil", inp(25. * 25.4, -7)),
        ("1.3MeG", inp(13., 5)),
        ("3.14KHz", inp(314., 1)),
        ("901023653632985688", 9.010236536329857e17),
    ] {
        assert_eq!(number(s).unwrap(), want, "{s}");
    }
    assert_ne!(number("3.3").unwrap(), 3.3);
    assert_ne!(number(".3").unwrap(), 0.3);
}

#[test]
fn number_underflow_and_overflow_follow_the_combined_power() {
    // The explicit exponent and prefix cancel before pow, so a literal
    // whose pieces would overflow or underflow separately still parses.
    assert_eq!(number("1e309m").unwrap(), 1e306);
    assert_eq!(number("1e-325T").unwrap(), 10f64.powf(-313.));
    assert_eq!(number("1e-320").unwrap(), 10f64.powf(-320.));
    // The product underflows to zero, as in ngspice.
    assert_eq!(number("1e-400").unwrap(), 0.);
    assert_eq!(number("100000000000000000000e-330").unwrap(), 0.);
    assert_eq!(number("1e-2147483648a").unwrap(), 0.);
    for s in [
        "1e309",
        "1e309k",
        "1e2147483647t",
        "1e2147483648",
        "0e999",
        "1d-3",
        "1.5.2",
        "1e2.2",
        "1ne2",
        "1e+2e+3",
        ".",
        "-.",
    ] {
        assert!(number(s).is_err(), "{s}");
    }
    assert!(number(&format!("1e{}", "9".repeat(125))).is_err());
}

#[test]
fn frequency() {
    let grid = |s: &str| {
        frequency_grid(
            &s.split_whitespace().map(str::to_owned).collect::<Vec<_>>(),
            crate::Limits::Bounded,
        )
    };
    assert_eq!(grid("lin 3 1 3").unwrap(), [1., 2., 3.]);
    assert_eq!(grid("dec 10 1 1k").unwrap().len(), 31);
    assert_eq!(grid("oct 1 10 160").unwrap().len(), 5);
    assert!(grid("lin 0 1 3").is_err());
    assert!(grid("dec 1000000 1 1Meg").is_err());
}

#[test]
fn ac_current_drive_has_an_ideal_reference_in_both_directions() {
    for (pins, phase) in [("0 n", 30.), ("n 0", -150.)] {
        let deck = format!("AC injection\nI1 {pins} dc 0 ac 2m 30\nR1 n 0 2k\n.save v(n) v(0)\n.ac lin 1 100 100\n.end\n");
        let plot = sim(&deck).unwrap().remove(0);
        let get = |name: &str| plot.traces.iter().find(|t| t.name == name).unwrap().values[0];
        assert!((get("v(n)") - 4.).abs() < 1e-9);
        assert!((get("phase(v(n))") - phase).abs() < 1e-9);
        assert_eq!(get("v(0)"), 0.);
    }
}

#[test]
fn ac_capacitor_and_resistor_currents_match_kirchhoff() {
    let result=sim("Phase\nV1 n 0 AC 1\nR1 n 0 1k\nC1 n 0 1u\n.options savecurrents\n.ac lin 1 1000 1000\n.end\n").unwrap();
    let get = |id: &str| {
        result[0]
            .traces
            .iter()
            .find(|v| v.name == id)
            .unwrap()
            .values[0]
    };
    let ic = std::f64::consts::TAU * 1e-3;
    assert!((get("i(c1)") - ic).abs() < 1e-12);
    assert!((get("phase(i(c1))") - 90.).abs() < 1e-9);
    assert!((get("i(r1)") - 1e-3).abs() < 1e-12);
    assert!((get("i(v1)") - ic.hypot(1e-3)).abs() < 1e-12);
}

#[test]
fn temporary_conductance_cannot_mask_a_floating_island() {
    let deck="Floating island\nV1 a 0 1\nR1 a b 1k\nD1 b 0 dm\n.model dm D(IS=1e-12)\nR2 c d 100\n.op\n.end\n";
    assert!(sim(deck).unwrap_err().contains("singular"));
}

#[test]
fn transient_reports_displacement_current_with_both_integrators() {
    for method in ["trap", "gear"] {
        let deck=format!("RC charge\nV1 in 0 PWL(0 0 1u 1 2m 1 2.001m 0 5m 0)\nR1 in out 1k\nC1 out 0 1u\n.options method={method} savecurrents reltol=1e-6\n.tran 10u 5m\n.end\n");
        let p = &sim(&deck).unwrap()[0];
        let get = |id: &str| &p.traces.iter().find(|v| v.name == id).unwrap().values;
        let cap = get("i(c1)");
        assert!(cap.iter().any(|i| *i > 0.0009));
        assert!(cap.iter().any(|i| *i < -0.0008));
        for (&ic, &ir) in cap.iter().zip(get("i(r1)")) {
            assert!((ic - ir).abs() < 1e-8, "{method}: {ic} vs {ir}");
        }
    }
}

#[test]
fn temperature_sweep_changes_bias_and_leaves_the_next_analysis_alone() {
    let plots=sim("Temperature\nV1 in 0 3.3\nR1 in out 1k\nD1 out 0 dm\n.model dm D(IS=1e-14)\n.temp 25\n.dc temp 0 100 25\n.op\n.end\n").unwrap();
    let out = |n: usize| {
        &plots[n]
            .traces
            .iter()
            .find(|v| v.name == "v(out)")
            .unwrap()
            .values
    };
    assert_eq!(plots[0].x, [0., 25., 50., 75., 100.]);
    assert!(out(0).windows(2).all(|pair| pair[0] > pair[1]));
    assert!((out(0)[1] - out(1)[0]).abs() < 1e-9);
}

#[test]
fn resistor_noise_settings_survive_deck_parsing() {
    let deck = |settings: &str| {
        format!("Johnson noise\nV1 in 0 AC 1\nR1 in out 1k {settings}\nR2 out 0 1k noisy=0\n.temp 27\n.noise v(out) V1 lin 2 10 20\n.end\n")
    };
    let expected = (1.380649e-23_f64 * 310.15 * 1000.).sqrt();
    for settings in ["temp=37", "dtemp=10 noisy=1"] {
        let plots = sim(&deck(settings)).unwrap();
        let density = plots[0]
            .traces
            .iter()
            .find(|tr| tr.name == "onoise_spectrum")
            .unwrap();
        for v in &density.values {
            assert!((v - expected).abs() < 1e-15);
        }
    }
    for settings in ["temp=-300", "noisy=2", "temp=27 dtemp=1"] {
        assert!(sim(&deck(settings)).is_err());
    }
}

#[test]
fn adaptive_steps_resolve_a_diode_clamping_a_fast_ramp() {
    let plots = sim("Clamp\nV1 in 0 pulse(0 3 100u 1u 1u 2m 4m)\nR1 in out 1k\nD1 out 0 dm\n.model dm D(IS=1e-14 N=1)\nC1 out 0 1n\n.options reltol=1e-6\n.tran 10u 1m\n.end").unwrap();
    let p = &plots[0];
    let y = &p.traces.iter().find(|t| t.name == "v(out)").unwrap().values;
    // Independently integrate C dv/dt = (Vin-v)/R - Is*expm1(v/Vt)
    // at 0.1 ns. Check the curve between adaptive samples too.
    let vt = 1.380649e-23 * 300.15 / 1.602176634e-19;
    let rate =
        |t: f64, v: f64| ((3.0 * (t / 1e-6).min(1.) - v) / 1e3 - 1e-14 * (v / vt).exp_m1()) / 1e-9;
    let h = 1e-10;
    let mut v = 0.;
    for k in 0..20_000 {
        let t = k as f64 * h;
        let at = 100e-6 + t;
        let j = p.x.partition_point(|&s| s < at);
        let interpolated = y[j - 1] + (y[j] - y[j - 1]) * (at - p.x[j - 1]) / (p.x[j] - p.x[j - 1]);
        assert!(
            (interpolated - v).abs() < 0.001,
            "{at}: {interpolated} vs {v}"
        );
        let a = rate(t, v);
        let b = rate(t + h / 2., v + h * a / 2.);
        let c = rate(t + h / 2., v + h * b / 2.);
        let d = rate(t + h, v + h * c);
        v += h * (a + 2. * b + 2. * c + d) / 6.;
    }
}

#[test]
fn omitted_bjt_substrate_includes_junction_charge_to_ground() {
    let deck = |sub: &str| {
        sim(&format!("Substrate\nVc c 0 1 ac 1\nQ1 c 0 0 {sub} qn\n.model qn npn(cjs=10p iss=1e-15)\n.op\n.ac dec 4 10 1g\n.end")).unwrap()
    };
    let plots = deck("");
    assert_eq!(plots, deck("0"));
    let current = plots[1].traces.iter().find(|t| t.name == "i(vc)").unwrap();
    assert!(*current.values.last().unwrap() > 0.01);
}

#[test]
fn behavioral_temperature_is_updated_at_each_sweep_point() {
    let p =
        sim("Temperature\nB1 out 0 v=1+0.01*temper\nR1 out 0 1k\n.dc temp 0 100 25\n.end").unwrap();
    assert_eq!(
        p[0].traces
            .iter()
            .find(|t| t.name == "v(out)")
            .unwrap()
            .values,
        [1., 1.25, 1.5, 1.75, 2.]
    );
}

#[test]
fn global_shunts_stamp_the_same_node_load_as_explicit_components() {
    let deck = |extra: &str| {
        sim(&format!(
            "Shunts\nV1 a 0 1 ac 1\nR1 a b 1k\n{extra}\n.op\n.ac dec 3 1 1meg\n.end"
        ))
        .unwrap()
    };
    let actual = deck(".options cshunt=10n rshunt=2k itl2=20 itl4=50");
    let expected = deck("Ra a 0 2k\nRb b 0 2k\nCa a 0 10n\nCb b 0 10n");
    for (a, e) in actual.iter().zip(expected) {
        for t in &a.traces {
            let reference = e.traces.iter().find(|r| r.name == t.name).unwrap();
            for (x, y) in t.values.iter().zip(&reference.values) {
                assert!((x - y).abs() < 1e-10);
            }
        }
    }
}

#[test]
fn listing_and_scaled_dimensions_are_independent_of_option_order() {
    let deck = |size: &str, options: &str| {
        format!("Scale\nVd d 0 1\nVg g 0 2\nM1 d g 0 0 m {size}\n.model m nmos(level=1 kp=100u vto=1)\n{options}\n.op\n.end")
    };
    let reference = sim(&deck("w=10u l=2u ad=20p pd=24u", "")).unwrap();
    let (values, log) = run(
        &deck("w=10 l=2 ad=20 pd=24", ".opt noacct list node scale=1u"),
        &AtomicBool::new(false),
    )
    .unwrap();
    assert_eq!(values, reference);
    assert!(
        log.contains("Expanded circuit")
            && log.contains("Node connections")
            && log.contains("d  vd m1")
    );
    assert!(!log.contains("plots in"));
}

#[test]
fn quoted_title_and_conditional_equality_leave_devices_unambiguous() {
    let p=sim("Check \"DC\" bias\n* \"optional\" resistor\n.param sel=3\nV1 a 0 1\n.if (sel!=3)\nR1 a 0 100\n.elseif (sel=3)\nR1 a 0 300\n.endif\n.op\n.end").unwrap();
    let i = p[0].traces.iter().find(|v| v.name == "i(v1)").unwrap();
    assert!((i.values[0] + 1. / 300.).abs() < 1e-12);
}

#[test]
fn ac_linear_can_begin_at_dc_without_permitting_log_zero() {
    let run = |mode: &str| {
        sim(&format!("AC\nV1 in 0 ac 1\nR1 in mid 1k\nL1 mid out 1u\nC1 out 0 1u\nR2 out 0 1k\n.ac {mode} 3 0 1k\n.end"))
    };
    let p = run("lin").unwrap();
    assert_eq!(p[0].x, [0., 500., 1000.]);
    assert!(
        (p[0]
            .traces
            .iter()
            .find(|v| v.name == "v(out)")
            .unwrap()
            .values[0]
            - 0.5)
            .abs()
            < 1e-10
    );
    assert!(run("dec").is_err());
    assert!(run("oct").is_err());
}

#[test]
fn pivot_options_preserve_scaled_systems_and_reject_invalid_thresholds() {
    let run = |opts: &str| {
        sim(&format!("Pivoting\nV1 a 0 dc 1 ac 1\nR1 a b 1g\nR2 b 0 1g\nC1 b 0 1p\n{opts}\n.op\n.ac dec 2 1 1k\n.tf v(b) v1\n.noise v(b) v1 dec 3 1 1k\n.end"))
    };
    let reference = run("").unwrap();
    let plots = run(".options pivtol=1e-14 pivrel=1").unwrap();
    assert_eq!(plots.len(), reference.len());
    for (a, e) in plots.iter().zip(reference) {
        assert_eq!(a.x, e.x);
        for (t, u) in a.traces.iter().zip(e.traces) {
            assert_eq!(t.name, u.name);
            for (x, y) in t.values.iter().zip(u.values) {
                assert!(
                    (x - y).abs() <= 1e-10 * y.abs().max(1e-10),
                    "{}: {x} {y}",
                    t.name
                );
            }
        }
    }
    for bad in ["pivtol=-1", "pivrel=0", "pivrel=1.1"] {
        assert!(run(&format!(".options {bad}")).is_err());
    }
}

#[test]
fn opposite_junction_charges_survive_node_cancellation_for_step_control() {
    let deck = "Balanced junctions\nRmid mid 0 1k\nD1 a mid junction\nD2 mid b junction\n.model junction d(cjo=2p)\n.tran 1n 1u\n.end";
    let cancel = AtomicBool::new(false);
    let lines = expand::expand(deck, &mut new_budget(&cancel), None).unwrap();
    let c = parse::parse(&lines, crate::Limits::Bounded).unwrap();
    let mut x = vec![0.; c.size()];
    x[c.node("a").unwrap()] = -1.;
    x[c.node("b").unwrap()] = 1.;
    let (rows, terminals) = system::transient_charges(&c, &x).unwrap();
    assert_eq!(rows[c.node("mid").unwrap()], 0.);
    assert_eq!(terminals.iter().filter(|q| q.abs() > 1e-12).count(), 2);
}

#[test]
fn legacy_output_flags_and_default_sources_remain_visible_in_the_log() {
    let deck = "legacy\n.options post trans lvlcod=2 noacct\nvds d 0\nr1 d 0 1k\n.model old nmos(level=6 xj=1u)\n.dc vds 0 2 1\n.end";
    let (plots, log) = run(deck, &AtomicBool::new(false)).unwrap();
    assert_eq!(
        plots[0]
            .traces
            .iter()
            .find(|t| t.name == "v(d)")
            .unwrap()
            .values,
        [0., 1., 2.]
    );
    for word in ["post", "trans", "lvlcod", "vds", "parameter xj is ignored"] {
        assert!(log.contains(word), "{log}");
    }
    assert!(sim(&deck.replace("lvlcod=2", "lvlcod=bad")).is_err());
}

#[test]
fn cascaded_inductive_high_pass_has_three_repeated_poles() {
    // The transfer is (s / (s + R/L))^3. At very small radii the
    // numerator vanishes cubically, unlike the denominator.
    let deck = "cascade\niin a 0 ac 1\nr1 a 0 1\nl1 a 0 50m\ng2 b 0 a 0 1\nr2 b 0 1\nl2 b 0 50m\ng3 c 0 b 0 1\nr3 c 0 1\nl3 c 0 50m\n.pz a 0 c 0 cur pol\n.print pz all\n.end";
    let result = sim(deck).unwrap();
    let t = &result[0].traces;
    assert_eq!(t[0].values, [3.]);
    for pair in t[1..].chunks_exact(2) {
        assert!((pair[0].values[0] + 20.).abs() < 1e-4, "{t:?}");
        assert!(pair[1].values[0].abs() < 1e-4);
    }
    let (_, warnings) = run(
        &deck.replace(".print pz", ".print tf"),
        &AtomicBool::new(false),
    )
    .unwrap();
    assert!(warnings.contains("no .tf analysis"));
}

#[test]
fn floating_coupling_capacitor_adds_only_one_pole_and_one_dc_zero() {
    let result =
        sim("high pass\nr1 a 0 1k\nr2 b 0 1k\nc1 a b 1p\n.pz a 0 b 0 cur pz\n.print pz all\n.end")
            .unwrap();
    let t = &result[0].traces;
    assert_eq!(t.len(), 6);
    assert!((t[1].values[0] + 5e8).abs() < 1.);
    assert_eq!(t[4].values, [0.]);
}

#[test]
fn abrupt_ramp_resolves_junction_displacement_current_at_the_corner() {
    let deck="Junction edge\nv1 a 0 pwl(0 0 1n 0 2n -1 3n -1)\nd1 a 0 dj\n.model dj d(cjo=1p vj=1)\n.tran 10p 3n\n.options reltol=1e-6\n.end";
    let p = &sim(deck).unwrap()[0];
    let k = p.x.partition_point(|t| *t <= 1e-9);
    // ngspice 47 restarts 1.344e-15 s after the corner.
    assert!((p.x[k] - 1.000001344336e-9).abs() < 1e-20);
    // At zero bias the capacitance is CJO. A 1 V/ns negative ramp
    // therefore draws 1 mA into the positive source terminal.
    let i = &p.traces.iter().find(|v| v.name == "i(v1)").unwrap().values;
    assert!((i[k] - 1e-3).abs() < 1e-7, "{}", i[k]);
}

fn temperature_trace<'a>(plot: &'a Plot, name: &str) -> &'a [f64] {
    &plot
        .traces
        .iter()
        .find(|tr| tr.name == name)
        .unwrap()
        .values
}

#[test]
fn temper_rebinds_diode_models_at_each_bias() {
    // Same ratio as ngspice's temper-2 regression. Both diodes share the
    // same voltage and temperature, differing only by saturation current.
    let deck = "temperature ratio
.model fixed d(is=1p)
.model moving d(is='1p * temper')
vs supply 0 5
r1 supply anode 5k
d1 anode a moving
d2 anode b fixed
va a 0 0
vb b 0 0
.dc temp 10 100 10
.op
.end";
    let plots = sim(deck).unwrap();
    for (plot, temperatures) in [(&plots[0], plots[0].x.as_slice()), (&plots[1], &[27.][..])] {
        for ((ia, ib), t) in temperature_trace(plot, "i(va)")
            .iter()
            .zip(temperature_trace(plot, "i(vb)"))
            .zip(temperatures)
        {
            assert!((ia / ib / t - 1.).abs() < 1e-6);
        }
    }
}

#[test]
fn temper_rebinds_each_nested_sweep_order_and_subcircuit_override() {
    for inner in [false, true] {
        let sweep = if inner {
            "temp 10 30 10 v1 1 3 1"
        } else {
            "v1 1 3 1 temp 10 30 10"
        };
        let deck = format!(
            "nested sweep
.param k=2
v1 in 0 1
x1 in 0 load slope={{k}}
.subckt load p n params: slope=1
.func ohms(x) {{1000+slope*x}}
.model modelr r(r={{ohms(temper)}})
r1 p n modelr
.ends
.dc {sweep}
.end"
        );
        let plots = sim(&deck).unwrap();
        assert_eq!(plots.len(), 3);
        for (j, p) in plots.iter().enumerate() {
            for (i, &current) in temperature_trace(p, "i(v1)").iter().enumerate() {
                let (a, b) = if inner { (i, j) } else { (j, i) };
                let temp = 10. * (a + 1) as f64;
                let supply = (b + 1) as f64;
                assert!((current + supply / (1000. + 2. * temp)).abs() < 1e-14);
            }
        }
    }
}

#[test]
fn temper_respects_base_temperature_and_outer_resistance() {
    let plots = sim("resistors
.param target=40
.options temp={target}
v1 a 0 2
r1 a b 1k
r2 b 0 {500+temper}
.dc temp 100 0 -50 r1 1k 2k 1k
.op
.end")
    .unwrap();
    for (j, plot) in plots.iter().take(2).enumerate() {
        for (&t, &current) in plot.x.iter().zip(temperature_trace(plot, "i(v1)")) {
            assert!((current + 2. / (1500. + 1000. * j as f64 + t)).abs() < 1e-14);
        }
    }
    assert!((temperature_trace(&plots[2], "i(v1)")[0] + 2. / 1540.).abs() < 1e-14);
    let p = sim("initial temperature
v1 a 0 1
r1 a 0 {1k/(temper-27)}
.temp 37
.op
.end")
    .unwrap();
    assert!((temperature_trace(&p[0], "i(v1)")[0] + 0.01).abs() < 1e-14);
}

#[test]
fn temper_sweep_keeps_random_parameters_fixed() {
    let plots = sim("random
.param base={aunif(1000,20)} resistance={base+temper}
v1 a 0 1
r1 a 0 {resistance}
.dc temp 10 30 10
.op
.end")
    .unwrap();
    let nominal = -1. / temperature_trace(&plots[1], "i(v1)")[0] - 27.;
    for (&t, &i) in plots[0].x.iter().zip(temperature_trace(&plots[0], "i(v1)")) {
        assert!((-1. / i - t - nominal).abs() < 1e-9);
    }
}

#[test]
fn temper_default_model_value_and_measurement_probes() {
    let deck = "model temperature\n.model dm d(is='temper+1000')\nd1 a 0 dm\n.op\n.end";
    let cancel = AtomicBool::new(false);
    let lines = expand::expand(deck, &mut new_budget(&cancel), None).unwrap();
    let circuit = parse::parse(&lines, crate::Limits::Bounded).unwrap();
    assert_eq!(circuit.devices[0].model.params["is"], 1027.);
    let plots = sim("restricted save
v1 a 0 1
r1 a b 1k
r2 b 0 {1000+temper}
.save v(a)
.dc temp 10 30 10
.meas dc endnode find v(b) at=20
.end")
    .unwrap();
    assert!((temperature_trace(&plots[1], "endnode")[0] - 1020. / 2020.).abs() < 1e-12);
}

#[test]
fn analog_feedback_continues_to_positive_root() {
    let plots = sim("climit loop
vin in 0 2
vhi hi 0 5
vlo lo 0 -5
a_sq [out out] sq mu
a_sum [in sq] err su
a_lim err hi lo out cl
.model mu mult
.model su summer(in_gain=[1 -1] out_gain=500)
.model cl climit(limit_range=0.1)
.op
.end")
    .unwrap();
    {
        let (name, index, expected) = ("v(out)", 0, (8.000004_f64.sqrt() - 0.002) / 2.);
        let actual = plots[0]
            .traces
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .values[index];
        assert!(
            (actual - expected).abs() < expected * 1e-7,
            "{name}: {actual}"
        );
    }
}

#[test]
fn distributed_line_internal_states_exclude_deck_shunts() {
    let plots = sim("tline cshunt
.options cshunt=1n
vin in 0 dc 0 ac 1
rs in p1 50
t1 p1 0 p2 0 z0=50 td=1n
rl p2 0 50
.ac lin 1 250meg 250meg
.end")
    .unwrap();
    for (name, index, expected) in [
        ("v(p2)", 0, 0.0001621138853),
        ("phase(v(p2))", 0, 91.4591827),
    ] {
        let actual = plots[0]
            .traces
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .values[index];
        assert!(
            (actual - expected).abs() < expected * 1e-7,
            "{name}: {actual}"
        );
    }
}

#[test]
fn analog_filter_states_exclude_deck_shunts() {
    let plots = sim("shunt ac test
.options cshunt=10n rshunt=2k
v1 x 0 dc 0 ac 1
a1 x y mod_f
a2 x z mod_i
.model mod_f s_xfer(num_coeff=[1] den_coeff=[1 1] denormalized_freq=6.283185307179586e8)
.model mod_i int(gain=1 out_ic=0 out_lower_limit=-10 out_upper_limit=10)
.ac lin 2 1e-4 1e8
.end")
    .unwrap();
    for (name, index, expected) in [
        ("v(z)", 0, 1591.5494309189535),
        ("v(y)", 1, std::f64::consts::FRAC_1_SQRT_2),
    ] {
        let actual = plots[0]
            .traces
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .values[index];
        assert!(
            (actual - expected).abs() < expected * 1e-7,
            "{name}: {actual}"
        );
    }
}

#[test]
fn behavioral_temperature_and_resistor_gain_follow_bias_in_ac() {
    let deck = "Temperature
v1 in 0 dc 100 ac 10
v0 ctl 0 0
b2 a 0 i=v(in) tc1=0.001
v2 0 a 0
b3 b 0 v=v(in) tc1=0.001
r3 in c r = {1k + v(ctl)} tc1=0.001
v3 c 0 0
.temp 127
.op
.ac lin 1 1k 1k
.end";
    let plots = sim(deck).unwrap();
    for (plot, scale) in plots.iter().zip([100., 10.]) {
        for (name, factor) in [("i(v2)", 1.1), ("v(b)", 1.1), ("i(v3)", 1. / 1100.)] {
            let y = plot.traces.iter().find(|t| t.name == name).unwrap().values[0];
            assert!((y - scale * factor).abs() < 1e-7 * scale, "{name}: {y}");
        }
    }
}

#[test]
fn both_unicode_micro_signs_and_inactive_plot_warning() {
    let (plots, log) = run(
        "Micro
I1 0 a 2µ
R1 a 0 1meg
C1 a 0 1μ
.op
.print dc v(a)
.plot op v(a)
.end",
        &AtomicBool::new(false),
    )
    .unwrap();
    assert!((plots[0].traces[0].values[0] - 2.).abs() < 1e-10);
    assert!(log.contains("No .dc analysis"));
}

#[test]
fn logarithmic_bias_can_start_from_a_grounded_drive() {
    for source in ["v1 a 0 2.7", "v1 0 a -2.7"] {
        let p = sim(&format!(
            "logarithm\n{source}\nb1 b 0 v=ln(v(a))\n.save v(b)\n.op\n.end"
        ))
        .unwrap();
        assert!((p[0].traces[0].values[0] - 2.7_f64.ln()).abs() < 1e-9);
    }
    assert!(sim("invalid\nv1 a 0 -1\nb1 b 0 v=ln(v(a))\n.op\n.end").is_err());
}

#[test]
fn pole_only_request_keeps_modes_with_a_clamped_input() {
    let p = sim(
        "RC\nv1 in 0 1\nr1 in out 1k\nc1 out 0 100n\nrl out 0 10k\n.pz in 0 out 0 cur pol\n.end",
    )
    .unwrap();
    let t = &p[0].traces;
    assert_eq!(t[0].values, [1.]);
    assert!((t[1].values[0] + 11000.).abs() < 1e-6);
}

#[test]
fn family_specific_ignored_parameters_are_reported() {
    for (device, model, ignored) in [
        (
            "q1 d g 0 m",
            "npn(level=4 bf=100)",
            "parameter bf is ignored",
        ),
        (
            "z1 d g 0 m",
            "nmf(level=2 cgs=1p)",
            "parameter cgs is ignored",
        ),
        ("z1 d g 0 m", "nmf(level=3 b=0.3)", "parameter b is ignored"),
    ] {
        let deck =
            format!("diagnostics\nvd d 0 1\nvg g 0 0\n{device}\n.model m {model}\n.op\n.end");
        let (_, log) = run(&deck, &AtomicBool::new(false)).unwrap();
        assert!(log.contains(ignored), "{log}");
    }
}

#[test]
fn legacy_listing_and_identical_model_keys_do_not_change_the_solution() {
    let deck="legacy\n.width in=72 out=80\nv1 a 0 1\nm1 a a 0 0 m w=10u l=1u\n.model m nmos(level=1 phi=0.55 PHI=0.55)\n.op\n.end";
    let (p, log) = run(deck, &AtomicBool::new(false)).unwrap();
    assert!(
        log.contains(".width") && log.contains("repeated identical"),
        "{log}"
    );
    assert_eq!(
        p,
        sim(&deck
            .replace(".width in=72 out=80", "")
            .replace(" PHI=0.55", ""))
        .unwrap()
    );
    // Of two different values the last one counts.
    let (p, log) = run(
        &deck.replace("PHI=0.55", "PHI=0.6"),
        &AtomicBool::new(false),
    )
    .unwrap();
    assert!(log.contains("repeated model parameter"), "{log}");
    assert_eq!(
        p,
        sim(&deck.replace("phi=0.55 PHI=0.55", "phi=0.6")).unwrap()
    );
}

#[test]
fn ground_formal_must_be_grounded() {
    let deck="ground\n.subckt load out gnd\nr1 out gnd 1k\n.ends load\nx1 out 0 load\nv1 out 0 2\n.options acct noinit\n.save i(v1)\n.op\n.end";
    let p = sim(deck).unwrap();
    assert!((p[0].traces[0].values[0] + 0.002).abs() < 1e-12);
    assert!(sim(&deck.replace("out 0 load", "out ref load"))
        .unwrap_err()
        .contains("must connect to ground"));
}

#[test]
fn pole_zero_opens_ac_excitation_for_a_current_drive() {
    for drive in ["cur pol", "cur pz", "vol pol"] {
        let deck=format!("RC port\nv1 in 0 dc 1 ac 1\nr1 in out 1k\nc1 out 0 100n\nrl out 0 10k\n.pz in 0 out 0 {drive}\n.end");
        let p = sim(&deck).unwrap();
        let t = &p[0].traces;
        assert_eq!(t[0].values, [1.]);
        let rate = if drive.starts_with("cur") {
            1000.
        } else {
            11000.
        };
        assert!((t[1].values[0] + rate).abs() < 1e-6);
    }
}

#[test]
fn gear_maxord_is_a_ceiling() {
    let run = |n| {
        sim(&format!("RC\nv1 a 0 pulse(0 1 1u 1n 1n 1m 2m)\nr a b 1k\nc b 0 1n\n.options\n.option method=gear maxord={n}\n.tran 100n 4u\n.end")).unwrap()
    };
    let reference = run(2);
    for ceiling in 3..=6 {
        assert_eq!(reference, run(ceiling));
    }
    assert_ne!(reference, run(1));
}
#[test]
fn closing_name_is_advisory_and_reported() {
    let (p, log) = run(
        "vendor\nv1 a 0 1\nx1 a load\n.subckt load p\nr1 p 0 1k\n.ends legacy\n.op\n.end",
        &AtomicBool::new(false),
    )
    .unwrap();
    assert!(log.contains(".ends legacy closes .subckt load"));
    assert!(
        (p[0]
            .traces
            .iter()
            .find(|t| t.name == "i(v1)")
            .unwrap()
            .values[0]
            + 0.001)
            .abs()
            < 1e-12
    );
}

#[test]
fn sparse_pole_zero_eliminates_only_algebraic_equations() {
    // A distributed series resistance followed by one shunt capacitance.
    let mut chain = String::from("600 ohm feed\nv1 n0 0 dc 0 ac 1\n");
    for i in 0..600 {
        chain.push_str(&format!("r{i} n{i} n{} 1\n", i + 1));
    }
    chain.push_str("rl n600 0 1.2k\nc1 n600 0 1u\n.pz n0 0 n600 0 vol pz\n.end");
    for (drive, rate) in [("vol", 2500.), ("cur", 1e6 / 1200.)] {
        let plots = sim(&chain.replace("vol", drive)).unwrap();
        let traces = &plots[0].traces;
        assert_eq!(traces[0].values, [1.]);
        assert!((traces[1].values[0] + rate).abs() < 1e-6);
        assert_eq!(traces[3].values, [0.]);
    }
}

#[test]
fn only_a_caller_can_lift_the_policy_ceilings() {
    let flag = std::sync::atomic::AtomicBool::new(false);
    let mut b = crate::new_budget(&flag);
    b.start -= std::time::Duration::from_secs(61);
    assert_eq!(b.tick(1).unwrap_err(), crate::TIMEOUT);
    let mut open = crate::budget_with(&flag, crate::Limits::Unbounded);
    open.start -= std::time::Duration::from_secs(61);
    open.tick(1).unwrap();
    let deck = "bias\nv1 a 0 1\nr1 a 0 1k\n.op\n.end";
    assert_eq!(
        crate::run_with(deck, &flag, crate::Limits::Unbounded)
            .unwrap()
            .0,
        sim(deck).unwrap()
    );
    flag.store(true, std::sync::atomic::Ordering::Relaxed);
    assert!(crate::run_with(deck, &flag, crate::Limits::Unbounded)
        .unwrap_err()
        .contains("cancelled"));
}

#[test]
fn low_iteration_options_do_not_force_artificial_timestep_rejection() {
    let circuit = |n| {
        sim(&format!(
            "Fast driven junction
.options itl1={n} itl2={n} itl4={n}
v1 in 0 pulse(0 4 0.1n 5p 5p 0.3n 0.7n)
r1 in out 50
d1 out 0 silicon
.model silicon d(is=1e-14 tt=1n cjo=1p)
.dc v1 0 4 1
.tran 10p 1n
.end"
        ))
        .unwrap()
    };
    assert_eq!(circuit(1), circuit(100));
}

#[test]
fn a_computed_model_version_selects_the_same_release_as_its_literal() {
    // The expression evaluator rounds 3.3 to 3.3000000000000003.
    for (level, version) in [(8, "3.3"), (68, "2.8")] {
        let current = |v: &str| {
            let deck = format!(
                "version\n.param v={version}\nvd d 0 1\nvg g 0 1.5\nm1 d g 0 0 nm w=1u l=1u\n.model nm nmos(level={level} version={v})\n.op\n.end\n"
            );
            let plots = run(&deck, &AtomicBool::new(false)).unwrap().0;
            let trace = plots[0].traces.iter().find(|t| t.name == "i(vd)");
            trace.unwrap().values[0]
        };
        assert_eq!(current("{v}"), current(version), "level {level}");
    }
}
