//! Series resistance must isolate charge storage dynamically. The tests use
//! both ngspice-42 reference gains and equivalent explicit resistor networks.
use std::sync::atomic::AtomicBool;
use tokito_spice::{run, Plot};

fn simulate(deck: &str) -> Plot {
    run(deck, &AtomicBool::new(false)).unwrap().0.remove(0)
}

fn signal<'a>(p: &'a Plot, name: &str) -> &'a [f64] {
    &p.traces.iter().find(|t| t.name == name).unwrap().values
}

#[test]
fn transistor_base_resistance_rolls_off_gain() {
    let p = simulate(COMMON_EMITTER);
    let gain = signal(&p, "v(c)");
    assert_eq!(gain.len(), 4);
    for (k, reference) in [(2, 167.162), (3, 24.783)] {
        assert!((gain[k] / reference - 1.).abs() < 0.001, "{gain:?}");
    }
}

#[test]
fn stored_charge_behind_a_series_resistance_matches_an_explicit_branch() {
    for (deck, device, replacement, parameter, out) in [
        (
            DIODE_RECOVERY,
            "D1 a 0 DX",
            "Rseries a ai .568\nD1 ai 0 DX",
            "RS=.568",
            "v(a)",
        ),
        (
            BIPOLAR_SWITCH,
            "Q1 c b 0 QN",
            "Rseries b bi 500\nQ1 c bi 0 QN",
            "RB=500",
            "v(c)",
        ),
    ] {
        let p = simulate(deck);
        let q = simulate(&deck.replace(device, replacement).replace(parameter, ""));
        assert!(p.traces.iter().all(|t| t.name != "v()"));
        assert_eq!(p.x.last(), q.x.last());
        let y = signal(&q, out);
        compare(&p, &q, out, y);
    }
}
fn compare(p: &Plot, q: &Plot, out: &str, y: &[f64]) {
    let interpolate = |t: f64| {
        let j = q.x.partition_point(|&s| s < t).clamp(1, q.x.len() - 1);
        let u = ((t - q.x[j - 1]) / (q.x[j] - q.x[j - 1])).clamp(0., 1.);
        y[j - 1] + u * (y[j] - y[j - 1])
    };
    // Adaptive grids differ. At reverse recovery the voltage swings several
    // volts in picoseconds. Allow 0.1 ps of timing error and 2 mV of level error.
    for (&t, &v) in p.x.iter().zip(signal(p, out)) {
        let a = interpolate(t - 1e-13);
        let b = interpolate(t + 1e-13);
        let error = (v - v.clamp(a.min(b), a.max(b))).abs();
        assert!(error < 0.002, "{out} at {t}: {v} vs {a}..{b}");
    }
}

const COMMON_EMITTER: &str = "Common emitter
Vcc vcc 0 12
Vin in 0 DC 0 AC 1
Cin in b 1u
R1 vcc b 100k
R2 b 0 22k
Rc vcc c 4.7k
Re e 0 1k
Q1 c b e QN
Ce e 0 100u
.model QN NPN(IS=1e-15 BF=150 TF=0.3n RB=100)
.ac dec 1 1e6 1e9
.end";

const DIODE_RECOVERY: &str = "Diode
V1 in 0 PULSE(-5 5 10n 1n 1n 50n 120n)
R1 in a 50
D1 a 0 DX
.model DX D(IS=2.52n RS=.568 TT=20n CJO=1p)
.options reltol=1e-6
.tran 0.5n 200n 0 50p
.end";

const BIPOLAR_SWITCH: &str = "BJT
Vcc vcc 0 5
Vin in 0 PULSE(0 5 1n 0.1n 0.1n 20n 50n)
Rb in b 100
Rc vcc c 1k
Q1 c b 0 QN
.model QN NPN(IS=1e-14 BF=100 CJE=2p CJC=1p TF=0.5n TR=10n RB=500)
.options reltol=1e-6
.tran 0.1n 10n 0 5p
.end";

#[test]
fn jfet_gate_leakage_matches_reference_input_resistance() {
    let deck="JFET input resistance\nVDD vdd 0 12\nVin in 0 DC -1 AC 1\nRG in g 100\nRD vdd d 2k\nRS s 0 200\nJ1 d g s jm\n.model jm NJF(VTO=-2 BETA=1m LAMBDA=0.02 RD=10 RS=10 IS=1e-14)\n.tf v(d) Vin\n.end";
    let input = |deck: &str| {
        tokito_spice::run(deck, &std::sync::atomic::AtomicBool::new(false))
            .unwrap()
            .0[0]
            .traces[1]
            .values[0]
    };
    let r = input(deck);
    assert!((r / 2.23515489e11 - 1.).abs() < 1e-5);
    let larger_shunt = input(&deck.replace(".tf", ".options gmin=10p\n.tf"));
    assert!((larger_shunt / r - 0.1).abs() < 0.001);
}

#[test]
fn reverse_biased_gate_sensitivity_agrees_with_finite_dc_change() {
    let deck="JFET\nVDD vdd 0 12\nVin in 0 -1\nRG in g 100\nRD vdd d 2k\nRS s 0 200\nJ1 d g s jm\n.model jm NJF(VTO=-2 BETA=1m LAMBDA=0.02 RD=10 RS=10 IS=1e-14)\n.sens v(d)\n.end";
    let slope = signal(&simulate(deck), "d(v(d))/d(j1:is)")[0];
    let op = deck.replace(".sens v(d)", ".op");
    let drain = |s: &str| signal(&simulate(s), "v(d)")[0];
    let measured = (drain(&op.replace("1e-14", "1e-9")) - drain(&op)) / (1e-9 - 1e-14);
    assert!(
        (slope / measured - 1.).abs() < 1e-5,
        "{slope} vs {measured}"
    );
    // ngspice 42 operating points at IS = 10 fA and 1 nA.
    assert!((slope / (-3093.0087) - 1.).abs() < 1e-5);
}
