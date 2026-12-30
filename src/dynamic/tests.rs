use crate::{run, Plot};
use std::sync::atomic::AtomicBool;
fn simulate(deck: &str) -> Plot {
    run(deck, &AtomicBool::new(false)).unwrap().0.remove(0)
}
fn trace<'a>(p: &'a Plot, name: &str) -> &'a [f64] {
    &p.traces.iter().find(|t| t.name == name).unwrap().values
}

#[test]
fn sampled_ddt_matches_ngspice_47() {
    let p = simulate(
        "ddt
V1 in 0 SIN(0 1 1k)
R1 in 0 1k
B1 out 0 V=ddt(v(in))*1m
RL out 0 1k
.tran 10u 2m
.end",
    );
    let out = trace(&p, "v(out)");
    assert_eq!(out.len(), 208);
    assert_eq!(&out[..3], &[0.; 3]);
    for (k, value) in [
        (3, 6.28318241326),
        (8, 6.28022219922),
        (9, 6.27133605788),
        (27, 2.39313096421),
        (73, -3.76245478572),
        (113, 6.00094425708),
        // Version 47 splits the last two steps equally, unlike 42.
        (207, 6.26179571516),
    ] {
        assert!(
            (out[k] - value).abs() < 1e-8,
            "{} at {} expected {value}",
            out[k],
            p.x[k]
        );
    }
}

#[test]
fn value_ddt_ac_is_zero() {
    let p = simulate(
        "g ddt ac
V1 in 0 DC 0 AC 1
G1 0 out in 0 VALUE={ddt(v(in))*1u}
RL out 0 1k
.ac dec 3 100 100k
.end",
    );
    assert_eq!(trace(&p, "v(out)"), &[0.; 10]);
}

#[test]
fn independent_histories_and_time_argument() {
    let p = simulate(
        "ddt
V1 in 0 SIN(0 1 1k)
E1 ex 0 value={ddt(time)}
G1 0 gx value={ddt(v(in))*1u}
R gx 0 1k
.tran 10u 2m
.end",
    );
    for (k, ex, gx) in [
        (3, 2., 6.28318241326),
        (9, 1.5625, 6.27133605788),
        (27, 1., 2.39313096421),
    ] {
        assert!((trace(&p, "v(ex)")[k] - ex).abs() < 1e-8);
        assert!((trace(&p, "v(gx)")[k] - gx).abs() < 1e-8);
    }
}

#[test]
fn feedback_integral_matches_unit_capacitor() {
    for method in ["trap", "gear"] {
        let p = simulate(&format!(
            "closed loop
.options method={method}
v1 in 0 1
b1 out 0 v=idt(1k*v(in,out),.25)
g1 0 ref in ref 1k
c1 ref 0 1
.ic v(ref)=.25
.tran 10u 1m
.end"
        ));
        let out = trace(&p, "v(out)");
        let reference = trace(&p, "v(ref)");
        assert!((out[0] - 0.25).abs() < 1e-10);
        for (&v, &expected) in out.iter().zip(reference) {
            assert!(
                (v - expected).abs() < 1e-8,
                "{method} {v} expected {expected}"
            );
        }
        assert!((out.last().unwrap() - (1. - 0.75 * (-1_f64).exp())).abs() < 1e-3);
    }
}

#[test]
fn integral_ac_nonlinear_argument_and_sparse_rows() {
    for pads in [0, 105] {
        let mut deck = "integral
v1 in 0 dc 2 ac 1
e1 out 0 value={idt(v(in)*v(in),1)}
b2 0 x i=idt(i(v1))
r1 in 0 1k
r2 x 0 1k
"
        .to_string();
        for k in 0..pads {
            deck.push_str(&format!("rpad{k} pad{k} 0 1k\n"));
        }
        deck.push_str(".save v(out) v(x)\n.ac lin 1 1k 1k\n.end");
        let p = simulate(&deck);
        let w = std::f64::consts::TAU * 1000.;
        for (name, mag, phase) in [("v(out)", 4. / w, -90.), ("v(x)", 1. / w, 90.)] {
            assert!((trace(&p, name)[0] - mag).abs() < 1e-10);
            assert!((trace(&p, &format!("phase({name})"))[0] - phase).abs() < 1e-8);
        }
    }
}

#[test]
fn initial_values_under_uic_and_nested_calls() {
    let p = simulate(
        "nested
b1 out 0 v=idt(idt(2,1),3)
.tran 100u 1m uic
.end",
    );
    let out = trace(&p, "v(out)");
    assert!((out.last().unwrap() - 3.001001).abs() < 1e-7);
}

#[test]
fn malformed_operators() {
    for expr in [
        "ddt()",
        "idt(1,2,3)",
        "ddt(time,0)",
        "idt(time,v(in))",
        "idt(1)999",
        "ddt(bogus)",
        "__dyn_state_999",
    ] {
        let deck = format!("bad\nv1 in 0 1\nb out 0 v={expr}\n.op\n.end");
        assert!(run(&deck, &AtomicBool::new(false)).is_err(), "{expr}");
    }
}
