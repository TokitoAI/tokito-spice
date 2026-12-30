use std::sync::atomic::AtomicBool;
use tokito_spice::{run, Plot};

fn simulate(body: &str) -> Result<Plot, String> {
    Ok(run(
        &format!("RF\n{body}\n.sp dec 3 1meg 1g\n.end"),
        &AtomicBool::new(false),
    )?
    .0
    .remove(0))
}
fn check(p: &Plot, name: &str, k: usize, re: f64, im: f64) {
    let sample = |n: &str| p.traces.iter().find(|t| t.name == n).unwrap().values[k];
    let phase = sample(&format!("phase({name})")).to_radians();
    let mag = sample(name);
    let tol = 1e-8 * mag.max(1.);
    assert!(
        (mag * phase.cos() - re).abs() < tol && (mag * phase.sin() - im).abs() < tol,
        "{name} at {} Hz: {mag} @ {phase}",
        p.x[k]
    );
}

#[test]
fn terminated_rc_two_port() {
    let p=simulate("V1 in 0 DC 0 AC 1 portnum 1 z0 50\nR1 in out 50\nC1 out 0 10p\nV2 out2 0 DC 0 portnum 2 z0 50\nR2 out out2 0.001").unwrap();
    assert_eq!(p.x.len(), 10);
    check(&p, "v(v2#res)", 0, 1., 0.);
    check(&p, "v(v1#res)", 0, 0., 0.);
    check(&p, "i(v2)", 0, -0.00666668070878642, -2.7924773203781392e-5);
    // First power waves from ngspice 42. Cross-check the complete sweep
    // against the Z matrix of the shunt capacitance and both series arms.
    check(&p, "s_1_1", 0, 0.33333631553296383, -0.0006981472551469864);
    check(&p, "s_2_1", 0, 0.6666592978799704, -0.0013962665849622737);
    for (k, f) in p.x.iter().enumerate() {
        let x = -1. / (std::f64::consts::TAU * f * 1e-11);
        check(&p, "z_1_1", k, 50., x);
        check(&p, "z_1_2", k, 0., x);
        check(&p, "z_2_2", k, 0.001, x);
    }
}

#[test]
fn one_port_and_invalid_assignments() {
    let p = simulate("Vp a 0 portnum=1 z0=75\nR1 a 0 25").unwrap();
    check(&p, "s_1_1", 0, -0.5, 0.);
    check(&p, "y_1_1", 0, 0.04, 0.);
    check(&p, "z_1_1", 0, 25., 0.);
    for bad in [
        "V1 a 0 0",
        "I1 a 0 portnum 1",
        "V1 a 0 portnum 2",
        "V1 a 0 portnum=1.1",
        "V1 a 0 portnum=1 z0=-1",
        "V1 a 0 portnum=1\nV2 b 0 portnum=1",
    ] {
        assert!(simulate(&format!("R1 a 0 50\n{bad}")).is_err(), "{bad}");
    }
}

#[test]
fn matched_line_preserves_power_and_delays_phase() {
    let p = simulate(
        "Vp1 input 0 portnum=1\nVp2 output 0 portnum=2\nT1 input 0 output 0 z0=50 td=750p",
    )
    .unwrap();
    for (k, f) in p.x.iter().enumerate() {
        let a = -std::f64::consts::TAU * f * 750e-12;
        check(&p, "s_1_1", k, 0., 0.);
        check(&p, "s_2_1", k, a.cos(), a.sin());
        check(&p, "s_1_2", k, a.cos(), a.sin());
    }
}
