use std::sync::atomic::AtomicBool;
use tokito_spice::run;

#[test]
fn inverter_charge_history_survives_two_edges_and_repeats() {
    for deck in [
        include_str!("mos/inverter2.cir"),
        include_str!("mos/inverter3.cir"),
    ] {
        let (plots, _) = run(deck, &AtomicBool::new(false)).unwrap();
        let plot = &plots[0];
        let out = &plot
            .traces
            .iter()
            .find(|v| v.name == "v(out)")
            .unwrap()
            .values;
        // ngspice 42 settles to within 2 nV of the rails at these times.
        for (t, rail) in [(0., 3.3), (3e-9, 0.), (5e-9, 3.3), (8e-9, 0.), (10e-9, 3.3)] {
            let k = plot.x.partition_point(|&x| x < t).min(out.len() - 1);
            assert!((plot.x[k] - t).abs() < 1.01e-11);
            assert!(
                (out[k] - rail).abs() < 1e-6,
                "{} V at {} s",
                out[k],
                plot.x[k]
            );
        }
    }
}

#[test]
fn bsim4_without_intrinsic_charge_still_switches() {
    // `mult_q=0` removes the charge but leaves the current.
    let deck = "mult_q
vdd dd 0 1.2
v1 in 0 pulse(0 1.2 1n 50p 50p 3n 8n)
rl dd out 2k
cl out 0 50f
mn out in 0 0 nb4 w=2u l=0.1u mult_q=0
.model nb4 nmos(level=14 version=4.8.3 toxe=2n vth0=0.3 cgso=2e-10 cgdo=2e-10)
.tran 50p 8n
.end";
    let (plots, _) = run(deck, &AtomicBool::new(false)).unwrap();
    let plot = &plots[0];
    let out = plot.traces.iter().find(|v| v.name == "v(out)").unwrap();
    // ngspice 47 at the settled levels.
    for (t, want) in [(0.5e-9, 1.2), (3e-9, 0.1195341), (7.8e-9, 1.2)] {
        let k = plot.x.partition_point(|&x| x < t);
        assert!(
            (out.values[k] - want).abs() < 1e-5,
            "{} V at {t} s",
            out.values[k]
        );
    }
}
