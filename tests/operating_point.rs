//! Which of several exact solutions `.op` returns, and the MOS conductances
//! that decide it. Every expected value was read from ngspice 47.

use std::sync::atomic::AtomicBool;
use tokito_spice::run;

fn value(deck: &str, trace: &str) -> f64 {
    let (plots, _) = run(deck, &AtomicBool::new(false)).unwrap();
    let t = plots[0].traces.iter().find(|t| t.name == trace).unwrap();
    t.values[0]
}

#[track_caller]
fn latch(deck: &str, a: f64, b: f64) {
    let deck = format!("t\nvcc c 0 {deck}\n.op\n.end\n");
    for (trace, want) in [("v(a)", a), ("v(b)", b)] {
        let got = value(&deck, trace);
        // ngspice stops within its reltol of 1e-3.
        assert!(
            (got - want).abs() < 1e-3 * want,
            "{trace} = {got}, not {want}"
        );
    }
}

fn bipolar(models: &str, r: [&str; 6]) -> String {
    let [a, b, x, y, e, feed] = r;
    format!(
        "{models}\nr1 c a {a}\nr2 c b {b}\nr3 a x {x}\nr4 b y {y}\nq1 a y e n\nq2 b x e n\n\
         re e 0 {e}\nr5 c x {feed}\nq3 a b c p"
    )
}

#[test]
fn bipolar_latch_settles_on_the_same_side() {
    let models = "12\n.model n npn is=5.26e-14 bf=76.6 rb=100 re=1 vaf=80\n\
                  .model p pnp is=1.09e-15 bf=50 rc=10";
    let r = ["4.65k", "334", "1.4k", "1.81k", "24.8", "546k"];
    latch(&bipolar(models, r), 5.864459614297, 11.1504834536);
}

#[test]
fn bipolar_latch_needs_true_gmin_stepping() {
    // ngspice reports that stepping a shunt fails here and that stepping the
    // junction conductance completes.
    let models = "12\n.model n npn is=2.44e-15 bf=149 rb=100 re=1 vaf=80\n\
                  .model p pnp is=7.21e-15 bf=50 rc=10";
    let r = ["599", "632", "16.6k", "2.58k", "4.64", "185k"];
    latch(&bipolar(models, r), 7.583813085485, 11.17466502575);
}

#[test]
fn released_node_sets_pick_a_side_without_holding_it() {
    let bjt = "12\n.model n npn is=3.34e-16 bf=104 vaf=80\n\
               .model p pnp is=2.5e-16 bf=50 rc=10";
    let r = ["848", "684", "2.09k", "3.87k", "128", "18.3k"];
    let deck = bipolar(bjt, r) + "\n.nodeset v(a)=0.14";
    latch(&deck, 11.85499819074, 11.12289447921);

    let cmos = |models: &str, w: [&str; 4]| {
        let [m1, m2, m3, m4] = w;
        format!(
            "{models}\nm1 a b 0 0 n l=2u w={m1}\nm2 b a 0 0 n l=2u w={m2}\n\
             m3 a b c c p l=2u w={m3}\nm4 b a c c p l=2u w={m4}\n"
        )
    };
    let one = "12\n.model n nmos level=1 vto=0.65 gamma=0.4 kp=1.37e-05 lambda=0.02\n\
               .model p pmos level=1 vto=-0.83 kp=1.37e-05 lambda=0.02 rd=10";
    let deck = cmos(one, ["19.9u", "37.8u", "45.4u", "7.69u"])
        + "r1 a c 252k\nr2 b 0 68.9k\n.nodeset v(a)=0.16";
    latch(&deck, 0.0315369249655, 11.70658045074);

    let six = "3\n.model n nmos level=6 vto=1.17 gamma=0.4 kc=5e-5 nc=1.2 kv=1 nv=0.6\n\
               .model p pmos level=6 vto=-1.18 kc=5e-5 nc=1.2 kv=1 nv=0.6 rd=10";
    let deck = cmos(six, ["3.25u", "11.5u", "32.1u", "5.98u"])
        + "r1 a c 928k\nr2 b 0 146k\n.nodeset v(a)=0.66";
    latch(&deck, 0.0140618722238, 2.9515604838);

    let jfet = "12\n.model n njf vto=-1.82 beta=0.000327 lambda=0.01 rd=5\nr1 c a 4.98k\n\
                r2 c b 4.68k\nj1 a y e n\nj2 b x e n\nre e 0 1.52k\nr3 a x 1meg\nr4 x 0 808k\n\
                r5 b y 1meg\nr6 y 0 578k\n.nodeset v(a)=2.08";
    latch(jfet, 4.305516857936, 10.53441754927);
}

#[test]
fn mos_conductances_under_forward_body_bias_and_without_drain_voltage() {
    // The gain from one swept source to the drain fixes one conductance.
    for (model, sources, want) in [
        (
            "level=1",
            "vd d1 0 1\nrd d1 d 10k\nvg g 0 1.5\nvb b 0 dc 0.3 ac 1\nm1 d g 0 b n w=10u l=2u",
            1.67616021364e-1,
        ),
        (
            "level=2",
            "vd d1 0 dc 0.02 ac 1\nrd d1 d 1k\nvg g 0 1.2\nvb b 0 0.5\nm1 d g 0 b n w=1000u l=2u",
            5.960708971801e-2,
        ),
        (
            "level=2",
            "vd d1 0 dc 0 ac 1\nrd d1 d 1k\nvg g 0 0.6\nvb b 0 0\nm1 d g 0 b n w=1000u l=2u",
            0.99999999900,
        ),
    ] {
        let deck = format!(
            "t\n{sources}\n.model n nmos {model} vto=0.7 kp=50u gamma=0.6 phi=0.7 lambda=0.02 is=1e-20\n\
             .ac lin 1 1 1\n.end\n"
        );
        let got = value(&deck, "v(d)");
        assert!(
            (got / want - 1.).abs() < 1e-6,
            "{sources}: {got}, not {want}"
        );
    }
}

#[test]
fn a_short_transient_replaces_a_missing_operating_point() {
    for (deck, trace, want) in [
        ("i1 0 a 1m\nc1 a 0 1u", "v(a)", 9.99999999995e-3),
        ("v1 in 0 1\nr1 in a 1k\nc1 a b 1u", "v(b)", 1.),
        // The capacitors are still charging after 10 us.
        (
            "v1 in 0 2\nr1 in a 1k\nc1 a b 1u\nc2 b 0 1u",
            "v(b)",
            1.980132675349e-2,
        ),
        ("v1 in 0 1\nl1 in 0 1m", "i(l1)", 9.99999999999e-3),
        // A waveform stays at its first value, whatever the DC value is.
        (
            "v1 in 0 dc 2 pulse(0.5 1 0 1n 1n 50u 200u)\nr1 in a 1k\nc1 a b 1u\nc2 b 0 1u",
            "v(b)",
            4.9503316883718e-3,
        ),
        (
            "v1 in 0 dc 3 sin(1 1 20k)\nr1 in a 1k\nc1 a b 1u\nc2 b 0 1u",
            "v(b)",
            9.9006633767436e-3,
        ),
    ] {
        let (plots, log) =
            run(&format!("t\n{deck}\n.op\n.end\n"), &AtomicBool::new(false)).unwrap();
        let t = plots[0].traces.iter().find(|t| t.name == trace).unwrap();
        let got = t.values[0];
        assert!((got / want - 1.).abs() < 1e-5, "{deck}: {got}, not {want}");
        assert!(log.contains("did not converge"), "{log}");
    }
    let loops = "t\nv1 a 0 1\nv2 a 0 2\n.op\n.end\n";
    assert!(run(loops, &AtomicBool::new(false)).is_err());
}

#[test]
fn a_dc_sweep_keeps_the_gmin_of_a_short_transient() {
    // Values of ngspice 47. Only the first point is the end of a transient.
    for (deck, trace, want) in [
        (
            "v1 in 0 dc 0 pulse(0.5 1 0 1n 1n 50u 200u)\nr1 in a 1k\nc1 a b 1u\nc2 b 0 1u\n\
             .dc v1 0 2 1",
            "v(b)",
            [4.9503316883718e-3, 0., 0.],
        ),
        (
            "i1 0 a 1m\nc1 a 0 1u\n.dc i1 1m 3m 1m",
            "v(a)",
            [9.99999999995e-3, 2e9, 3e9],
        ),
    ] {
        let (plots, _) = run(&format!("t\n{deck}\n.end\n"), &AtomicBool::new(false)).unwrap();
        let t = plots[0].traces.iter().find(|t| t.name == trace).unwrap();
        for (got, want) in t.values.iter().zip(want) {
            assert!(
                (got - want).abs() <= 1e-5 * want,
                "{deck}: {got}, not {want}"
            );
        }
        assert_eq!(t.values.len(), want.len());
    }
}

#[test]
fn starting_voltages_of_a_transistor_pick_a_side() {
    for (first, second, a, b) in [
        ("0,3,0", "3,0,0", 0.2527795, 3.),
        ("3 , 0", "0 , 3", 3., 0.2527795),
    ] {
        latch(
            &format!(
                "3\nr1 c a 10k\nr2 c b 10k\nm1 a b 0 0 n w=10u l=1u ic={first}\n\
                 m2 b a 0 0 n w=10u l=1u ic={second}\n.model n nmos vto=0.7 kp=50u"
            ),
            a,
            b,
        );
    }
}
