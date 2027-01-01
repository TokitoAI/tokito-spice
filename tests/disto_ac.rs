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
                (real - signed).hypot(imaginary) <= signed.abs().max(1e-15) * 2e-3,
                "{}: {real} + {imaginary}j vs {signed}",
                plot.name,
            );
        }
    }
}

fn mos_deck(bias: f64, vto: f64, options: &str, ratio: &str) -> String {
    format!(
        "MOS distortion with a large AC load
VDD vdd 0 10
Vg g 0 DC {bias} DISTOF1 1e-6 DISTOF2 0.4e-6
RD vdd d 100 ac=1G
M1 d g 0 0 nm w=10u l=1u
.model nm nmos(level=1 vto={vto} kp=500u)
{options}
.disto lin 2 1k 2k {ratio}
.end"
    )
}

// The same overdrive reached from a zero and a nonzero gate bias must give
// the same products. Expected values are from ngspice 47.
const MOS_BIAS: [(f64, f64); 2] = [(0.0, -2.0), (2.0, 0.0)];

#[test]
fn large_ac_resistance_preserves_small_mos_second_harmonic() {
    for (bias, vto) in MOS_BIAS {
        for (options, second) in [
            ("", -1.248751248751248e-6),
            (".options gmin=1e-15", -1.24999875000125e-6),
        ] {
            assert_products(&mos_deck(bias, vto, options, ""), "v(d)", &[second, 0.0]);
        }
    }
}

#[test]
fn large_ac_resistance_preserves_small_mos_two_tone_products() {
    for (bias, vto) in MOS_BIAS {
        for (options, second) in [
            ("", -9.99000999000998e-7),
            (".options gmin=1e-15", -9.99999000001e-7),
        ] {
            assert_products(&mos_deck(bias, vto, options, "0.7"), "v(d)", &[second; 3]);
        }
    }
}

#[test]
fn source_dc_current_preserves_small_mos_products() {
    // The plain resistor carries milliamperes of DC beside the products,
    // through a voltage source in the second network.
    for network in ["RS s 0 100", "RS x 0 100\nVS s x 0"] {
        let options = format!(".options gmin=1e-15\n{network}");
        let deck = mos_deck(2.5, 0.0, &options, "0.7").replace("M1 d g 0 0", "M1 d g s 0");
        let second = -1.52720552235425e-7;
        assert_products(&deck, "v(d)", &[second, second, -1.52720541326814e-7]);
    }
}

#[test]
fn low_gain_ac_load_preserves_mos_third_order_intermodulation() {
    let deck = mos_deck(2.0, 0.0, "", "0.7").replace("ac=1G", "ac=1k");
    assert_products(&deck, "v(d)", &[-9.99999999e-13; 3]);
}

#[test]
fn small_ac_resistance_preserves_strongly_driven_diode_products() {
    let deck = "Diode distortion with cancelling fundamental currents
V1 in 0 DC 5 DISTOF1 1 DISTOF2 0.4
R1 in a 1 ac=0.01
D1 a 0 dm
.model dm d
.disto lin 2 1k 2k
.end";
    // Values from ngspice 47.
    assert_products(deck, "v(a)", &[-0.88148055044703, 1.847641734612852]);
    assert_products(
        &deck.replace("1k 2k", "1k 2k 0.7"),
        "v(a)",
        &[-0.705184440357624, -0.705184440357624, 2.217170081535422],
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
        &[-3.639765804442454e-9, -2.34536856620133e-8],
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
            -2.0027034579231e-8,
        ],
    );
}
