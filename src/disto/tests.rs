//! Output magnitudes from ngspice 42 and 47 at the sweep endpoints.
use std::sync::atomic::AtomicBool;

fn verify(deck: &str, node: &str, expected: &[(f64, f64, f64)]) {
    let (plots, _) = crate::run(deck, &AtomicBool::new(false)).unwrap();
    assert_eq!(plots.len(), expected.len());
    for (plot, &(first, last, rel)) in plots.iter().zip(expected) {
        let y = &plot.traces.iter().find(|t| t.name == node).unwrap().values;
        for (got, reference) in [(y[0], first), (y[y.len() - 1], last)] {
            assert!(
                (got - reference).abs() <= reference * rel,
                "{} {node}: {got}, expected {reference}",
                plot.name
            );
        }
    }
}

#[test]
fn exponential_diode_harmonics() {
    verify(
        "diode
V1 in 0 DC 0.6 AC 1 DISTOF1 1
R1 in a 100
D1 a 0 dm
.model dm D(IS=1e-14 N=1)
.disto dec 2 100 10k
.end",
        "v(a)",
        &[
            (1.35576417481, 1.35576417481, 1e-7),
            (1.67932019835, 1.67932019835, 1e-7),
        ],
    );
}

#[test]
fn mos_harmonics_with_series_resistances() {
    let deck = "MOS CS
VDD vdd 0 5
Vin in 0 DC 1.5 AC 1 DISTOF1 1
RG in g 100
RD vdd d 5k
RS s 0 500
CS s 0 100u
M1 d g s 0 mm W=20u L=1u
.model mm NMOS(LEVEL=1 KP=50u VTO=0.8 GAMMA=0.4 PHI=0.65 LAMBDA=0.03
+ CBD=5f CBS=5f CGSO=0.3n CGDO=0.3n CGBO=0.1n RSH=10 CJ=1e-4
+ MJ=0.5 CJSW=1e-10 MJSW=0.33 PB=0.8 JS=1e-8 TOX=20n)
.disto dec 2 1k 1meg
.end";
    verify(
        deck,
        "v(d)",
        &[
            (1.20036687459, 1.20037937967, 1e-5),
            (0.11433970372, 0.11433863498, 2e-4),
        ],
    );
    let two = deck
        .replace("DISTOF1 1", "DISTOF1 1 DISTOF2 0.5")
        .replace("1meg", "1meg 0.9");
    verify(
        &two,
        "v(d)",
        &[
            (1.200365398647, 1.200372483005, 1e-5),
            (1.199801546988, 1.200372482964, 1e-5),
            (1.057374136083, 1.057841734434, 3e-5),
        ],
    );
}

#[test]
fn current_dependent_base_spreading_resistance() {
    let deck = "BJT CE
VCC vcc 0 12
Vin in 0 DC 0.7 AC 1 DISTOF1 1
RB in b 1k
RC vcc c 2k
RE e 0 100
CE e 0 100u
Q1 c b e qn
.model qn NPN(IS=1e-15 BF=120 BR=4 NF=1 NR=1 VAF=80 VAR=20 IKF=0.05 IKR=0.02
+ ISE=1e-14 NE=1.5 ISC=1e-14 NC=2 RB=80 RBM=20 IRB=1e-4 RE=1 RC=5
+ CJE=1p VJE=0.75 MJE=0.33 CJC=0.6p VJC=0.7 MJC=0.4 XCJC=0.5
+ TF=0.3n XTF=2 VTF=5 ITF=0.05 TR=20n CJS=1p VJS=0.6 MJS=0.4
+ EG=1.11 XTI=3 XTB=1.5 KF=1e-16 AF=1 FC=0.5)
.disto dec 2 1k 100k
.end";
    verify(
        deck,
        "v(c)",
        &[
            (131.890539466, 131.959166643, 1e-5),
            (371.194748855, 375.725483305, 1e-4),
        ],
    );
    let two = deck
        .replace("DISTOF1 1", "DISTOF1 1 DISTOF2 0.5")
        .replace("100k", "100k 0.9");
    verify(
        &two,
        "v(c)",
        &[
            (131.880546905, 131.926252369, 1e-5),
            (128.311122832, 131.920088917, 1e-4),
            (546.550308038, 560.916381176, 0.007),
        ],
    );
}

#[test]
fn kink_at_bias_is_still_rejected() {
    let deck = "kink
v1 i 0 0 distof1 1
b1 o 0 v=abs(v(i))
r1 o 0 1k
.disto dec 1 1k 10k
.end";
    for expression in [
        "abs(v(i))",
        "max(0,v(i))",
        "min(0,v(i))",
        "min(1,max(0,v(i)))",
    ] {
        let clipped = deck.replace("abs(v(i))", expression);
        let error = crate::run(&clipped, &AtomicBool::new(false)).unwrap_err();
        assert!(error.contains("not smooth"), "{expression}: {error}");
    }
}

#[test]
fn mos1_im3_uses_the_ngspice_kernel_only_for_the_mos() {
    // Independent square-law B source shares the input and should have
    // zero third-order response. MOS magnitude and phase from 42 and 47.
    let deck = "phase-shifted tones
vdd vdd 0 5
vin x 0 dc 1.5 distof1 0.05 30 distof2 0.01 20
rd vdd d 2k
bcheck sq 0 v=v(x)*v(x)
m1 d x 0 0 mm w=10u l=1u
.model mm nmos(level=1 vto=.5 kp=200u)
.disto dec 1 1k 10k 0.9
.end";
    let (plots, _) = crate::run(deck, &AtomicBool::new(false)).unwrap();
    let im3 = &plots[2];
    for (name, expected) in [
        ("v(d)", 0.000999999998),
        ("phase(v(d))", -170.),
        ("v(sq)", 0.),
    ] {
        let trace = im3.traces.iter().find(|t| t.name == name).unwrap();
        for y in &trace.values {
            assert!((y - expected).abs() < 1e-9, "{name} {y}");
        }
    }
}
