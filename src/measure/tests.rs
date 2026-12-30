use crate::{run, Plot};
use std::sync::atomic::AtomicBool;

fn simulate(extra: &str) -> Vec<Plot> {
    let deck = format!(
        "measurements
.options autostop
V1 a 0 PWL(0 0 1n 1 2n 0 3n 1 4n 0)
R1 a 0 1k
.tran 10p 5n
{extra}
.end"
    );
    run(&deck, &AtomicBool::new(false)).unwrap().0
}

#[test]
fn last_crossing_before_other_conditions_complete() {
    // ngspice 47 batch, measurements enabled (no rawfile).
    let cards = ".meas tran f when v(a)=.5 fall=last
.meas tran y find v(a) at=2.6n
.meas tran z trig at=.5n targ v(a) val=.5 rise=2
.meas tran u param='z+f'";
    let plots = simulate(cards);
    assert!((plots[0].x.last().unwrap() - 2.605e-9).abs() < 1e-18);
    for (i, value) in [1.5e-9, 0.6, 2e-9, 3.5e-9].into_iter().enumerate() {
        assert!((plots[1].traces[i].values[0] / value - 1.).abs() < 1e-8);
    }
    let plots = simulate(&format!("{cards}\n.meas tran st avg v(a) from=1n to=2n"));
    assert!((plots[0].x.last().unwrap() - 5e-9).abs() < 1e-18);
    assert!((plots[1].traces[0].values[0] - 3.5e-9).abs() < 1e-18);
}

#[test]
fn repeated_measurements_preserve_every_value_and_update_name() {
    let plots = simulate(
        ".meas tran edge when v(a)=.5 rise=1
.meas tran edge when v(a)=.5 rise=2
.meas tran last param='edge'",
    );
    for (t, (name, time)) in
        plots[1]
            .traces
            .iter()
            .zip([("edge", 0.5e-9), ("edge#2", 2.5e-9), ("last", 2.5e-9)])
    {
        assert_eq!(t.name, name);
        assert!((t.values[0] - time).abs() < 1e-18);
    }
}

#[test]
fn parameter_measurements_expand_user_functions() {
    let plots = simulate(
        ".func cap(a,b,c,d) '2*a*sqrt(b*c*d)'
.param val='max(cap(1,2,3,4))'
.meas tran copy param='val'
.meas tran direct param='max(cap(1,2,3,4))'
.meas tran unary param='min(3)+max(-5)'",
    );
    assert_eq!(plots[0].x, [0.]);
    for t in &plots[1].traces[..2] {
        assert!((t.values[0] - 2. * 24f64.sqrt()).abs() < 1e-12);
    }
    assert_eq!(plots[1].traces[2].values, [2.]);
}
