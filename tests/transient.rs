use std::sync::atomic::AtomicBool;
use tokito_spice::{run, Plot};

fn sim(deck: &str) -> Result<Vec<Plot>, String> {
    run(deck, &AtomicBool::new(false)).map(|r| r.0)
}

fn signal<'a>(p: &'a Plot, name: &str) -> &'a [f64] {
    &p.traces
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("missing {name}"))
        .values
}

fn ramp_rc(t: f64, td: f64, tr: f64, tau: f64) -> f64 {
    let s = t - td;
    if s <= 0. {
        0.
    } else if s < tr {
        s / tr - tau / tr * (1. - (-s / tau).exp())
    } else {
        1. - tau / tr * ((-(s - tr) / tau).exp() - (-s / tau).exp())
    }
}

/// The oracle deck the RC transient example.
#[test]
fn rc_fixture_deck_is_within_thirty_microvolts() {
    let deck = "Tokito numerical oracle - rc\nVstep in 0 PULSE(0 1 1m 1n 1n 20m 40m)\nR1 in out 1k\nC1 out 0 1u\n.tran 10u 6m 0 10u\n.end\n";
    let plots = sim(deck).unwrap();
    assert_eq!(plots.len(), 1);
    let p = &plots[0];
    assert_eq!(p.name, "Transient Analysis");
    assert_eq!(p.axis, "s");
    for (&t, &v) in p.x.iter().zip(signal(p, "v(out)")) {
        assert!((v - ramp_rc(t, 1e-3, 1e-9, 1e-3)).abs() < 3e-5, "t = {t:e}");
    }
    assert_eq!(p.x[0], 0.);
    assert_eq!(*p.x.last().unwrap(), 6e-3);
}

#[test]
fn rc_with_default_tmax_and_component_scaling() {
    // tstep 10u < 6m / 50, so tmax defaults to tstep.
    for (r, c) in [(1e3, 1e-6), (2e3, 0.5e-6), (500., 4e-6)] {
        let deck = format!(
            "RC\nV1 in 0 PULSE(0 1 0.5m 1n 1n 20m 40m)\nR1 in out {r}\nC1 out 0 {c}\n.tran 10u 6m\n.end\n"
        );
        let p = &sim(&deck).unwrap()[0];
        assert!(p.x.windows(2).all(|w| w[1] - w[0] <= 10e-6 * (1. + 1e-9)));
        for (&t, &v) in p.x.iter().zip(signal(p, "v(out)")) {
            assert!(
                (v - ramp_rc(t, 0.5e-3, 1e-9, r * c)).abs() < 1e-4,
                "{r} {c} {t:e}"
            );
        }
    }
}

#[test]
fn ic_card_and_uic_start_from_the_requested_state() {
    let held = "Charge from zero\nV1 in 0 DC 5\nR1 in out 1k\nC1 out 0 1u\n.ic v(out)=0\n.tran 10u 5m\n.end\n";
    let p = &sim(held).unwrap()[0];
    assert!(signal(p, "v(out)")[0].abs() < 1e-9);
    let last = *signal(p, "v(out)").last().unwrap();
    assert!((last - 5. * (1. - (-5.0_f64).exp())).abs() < 1e-3);

    let uic = "Discharge\nR1 out 0 1k\nC1 out 0 1u ic=2\n.tran 10u 5m uic\n.end\n";
    let p = &sim(uic).unwrap()[0];
    for (&t, &v) in p.x.iter().zip(signal(p, "v(out)")) {
        assert!((v - 2. * (-t / 1e-3_f64).exp()).abs() < 2e-4, "t = {t:e}");
    }
}

#[test]
fn per_device_capacitor_current_can_be_saved() {
    let deck = "Cap power\nV1 in 0 PULSE(0 1 1m 1n 1n 20m 40m)\nR1 in out 1k\nC1 out 0 1u\n.save v(out) @c1[i] @c1[p]\n.tran 10u 3m 0 10u\n.end\n";
    let p = &sim(deck).unwrap()[0];
    let (v, i) = (signal(p, "v(out)"), signal(p, "@c1[i]"));
    for k in 0..p.x.len() {
        if p.x[k] > 1.001e-3 {
            assert!((i[k] - (1. - v[k]) / 1e3).abs() < 2e-7);
        }
    }
}

#[test]
fn mixed_fixture_transient_section_runs_with_a_diode() {
    let deck = "Model verification\nV1 in 0 dc 3 ac 1 pulse(0 3 0.0001 1u 1u 2m 4m)\nR1 in out 1k\nD1 out 0 dm\n.model dm D(IS=1e-14 N=1)\nC1 out 0 1n\n.tran 10u 1m\n.end\n";
    let p = &sim(deck).unwrap()[0];
    let v = signal(p, "v(out)");
    assert!(
        v[0].abs() < 1e-9,
        "the transient starts from the t = 0 waveform value"
    );
    let settled = *v.last().unwrap();
    assert!(settled > 0.55 && settled < 0.85, "{settled}");
}

#[test]
fn malformed_transient_cards_are_errors() {
    for card in [
        ".tran 0 1m",
        ".tran 10u 0",
        ".tran 10u 1m 2m",
        ".tran 10u 1m 0 -1u",
        ".tran 10u",
        ".tran 1p 1",
        ".tran 10u 1m bogus",
        ".tran 10u 1m 0 1u extra",
    ] {
        let deck = format!("Bad\nV1 a 0 1\nR1 a 0 1k\n{card}\n.end\n");
        assert!(sim(&deck).is_err(), "accepted {card}");
    }
}

/// The delay network of HICUM keeps a charge in coulombs as an unknown. A
/// substrate behind a resistor once made its equations look singular.
#[test]
fn hicum_switches_with_a_resistive_substrate() {
    let deck = "hicum inverter
vdd vdd 0 3
v1 in 0 pulse(0 2 1n .2n .2n 4n 10n)
r1 in g 1k
r2 vdd o 2k
c2 o 0 20f
rs s 0 1k
q1 o g 0 s m1
.model m1 npn(level=8 c10=2e-30 qp0=2e-14 hfe=1 cjei0=8f cjci0=5f t0=2p
+ rbi0=50 rbx=20 re=5 rcx=20 cjs0=20f)
.options reltol=1e-6 abstol=1e-15 vntol=1e-9
.tran 20p 8n
.end
";
    let plot = &sim(deck).unwrap()[0];
    // ngspice 47.
    for (time, name, want) in [
        (0.5e-9, "v(o)", 2.999999981999411),
        (3e-9, "v(o)", 0.08838642045087684),
        (5.3e-9, "v(o)", 0.10978193122655885),
        (1.15e-9, "v(s)", -0.7011557201302704),
        (5.6e-9, "v(s)", 0.010861149191814093),
    ] {
        let values = signal(plot, name);
        let k = plot.x.partition_point(|&x| x < time).max(1);
        let part = (time - plot.x[k - 1]) / (plot.x[k] - plot.x[k - 1]);
        let got = values[k - 1] + part * (values[k] - values[k - 1]);
        assert!(
            (got - want).abs() < 1e-5,
            "{name} at {time}: {got}, not {want}"
        );
    }
}
