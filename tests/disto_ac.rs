use std::sync::atomic::AtomicBool;
use tokito_spice::{run, Plot};

fn trace<'a>(plot: &'a Plot, name: &str) -> &'a [f64] {
    &plot.traces.iter().find(|t| t.name == name).unwrap().values
}

#[test]
fn ac_resistance_sets_diode_harmonics_at_the_dc_bias() {
    let deck = "Diode distortion with AC resistance
V1 in 0 DC 0.7 DISTOF1 1
R1 in a 100 ac=1k
D1 a 0 dm
.model dm d
.op
.disto lin 2 1k 2k
.end";
    let stop = AtomicBool::new(false);
    let (plots, _) = run(deck, &stop).unwrap();
    let (without_ac, _) = run(&deck.replace(" ac=1k", ""), &stop).unwrap();
    assert_eq!(plots.len(), 3);
    let bias = trace(&plots[0], "v(a)");
    assert_eq!(bias, trace(&without_ac[0], "v(a)"));
    assert!((bias[0] - 0.6413269769563351).abs() < 1e-8);

    // Complex v(a) from ngspice 47, expressed as magnitude and phase.
    for (plot, (magnitude, phase)) in plots[1..]
        .iter()
        .zip([(0.01650322827504202, 180.0), (0.008411228001839815, 0.0)])
    {
        assert_eq!(plot.x.first(), Some(&1e3));
        assert_eq!(plot.x.last(), Some(&2e3));
        for &v in trace(plot, "v(a)") {
            assert!(
                (v - magnitude).abs() < magnitude * 1e-6,
                "{}: {v}",
                plot.name
            );
        }
        for &v in trace(plot, "phase(v(a))") {
            assert!((v.abs() - phase).abs() < 1e-6, "{}: {v} deg", plot.name);
        }
    }
}

fn assert_products(deck: &str, node: &str, expected: &[f64]) {
    let (plots, _) = run(deck, &AtomicBool::new(false)).unwrap();
    assert_eq!(plots.len(), expected.len());
    for (plot, &signed) in plots.iter().zip(expected) {
        let phase_name = format!("phase({node})");
        for (&magnitude, &phase) in trace(plot, node).iter().zip(trace(plot, &phase_name)) {
            let (sin, cos) = phase.to_radians().sin_cos();
            let real = magnitude * cos;
            let imaginary = magnitude * sin;
            assert!(
                (real - signed).hypot(imaginary) <= signed.abs().max(1e-12) * 2e-3,
                "{}: {real} + {imaginary}j vs {signed}",
                plot.name,
            );
        }
    }
}

#[test]
fn large_ac_resistance_preserves_small_mos_second_harmonic() {
    // ngspice 47 gives a negative HD2 and exactly zero HD3.
    assert_products(
        "MOS distortion with a large AC load
VDD vdd 0 10
Vg g 0 DC 0 DISTOF1 1e-6
RD vdd d 100 ac=1G
M1 d g 0 0 nm w=10u l=1u
.model nm nmos(level=1 vto=-2 kp=500u)
.disto lin 2 1k 2k
.end",
        "v(d)",
        &[-1.248751248751248e-6, 0.0],
    );
}

#[test]
fn small_ac_resistance_preserves_diode_harmonics() {
    assert_products(
        "Diode distortion with a large DC load
V1 in 0 DC 10 DISTOF1 1
R1 in a 100G ac=0.1
D1 a 0 dm
.model dm d
.disto lin 2 1k 2k
.end",
        "v(a)",
        &[-3.639765804442454e-9, -2.345368566201330e-8],
    );
}

#[test]
fn scaled_hot_ac_resistance_preserves_two_tone_diode_products() {
    assert_products(
        "Two-tone distortion with a temperature-adjusted AC load
V1 in 0 DC 10 DISTOF1 1 DISTOF2 0.4
R1 in a 100G ac=0.1 scale=2 m=3 tc1=0.01
D1 a 0 dm
.model dm d
.temp 67
.disto lin 2 1k 2k 0.7
.end",
        "v(a)",
        &[
            -2.348117668628227e-9,
            -2.348117668628227e-9,
            -2.002703457923100e-8,
        ],
    );
}
