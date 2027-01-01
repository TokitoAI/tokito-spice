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
