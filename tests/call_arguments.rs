//! Arguments of subcircuit calls compared with ngspice 47.

use std::sync::atomic::AtomicBool;
use tokito_spice::run;

/// Header, call, and the value of `a + 10 b + 100 c` that ngspice 47 uses. The
/// caller has `a=2`, `b=3` and `c=5`.
const CALLS: &[(&str, &str, f64)] = &[
    ("a=1 b=1 c=1", "a={a} b={b} c={c}", 532.0),
    ("a=1 b=1 c=1", "a={b} b={a} c={c}", 533.0),
    ("a=1 b=1 c=1", "a={2*a} b={a} c={a}", 444.0),
    ("a=1 b=1 c=1", "b={a} a={2*a} c={a}", 444.0),
    ("a=1 b=1 c=1", "c={a} b={a} a={2*a}", 444.0),
    ("a=1 b=1 c=1", "a=7 b={a} c={a}", 777.0),
    ("a=1 b=1 c=1", "b={a} c={a} a=7", 777.0),
    ("a=1 b=1 c=1", "b={a}", 111.0),
    ("a=1 b=1 c=1", "c={b}", 111.0),
    ("a=1 b=1 c=1", "c={b} b=8", 881.0),
    ("a=1 b=1 c=1", "c={b} b={8}", 881.0),
    ("a=1 b=1 c=1", "c={b} b={a}", 111.0),
    ("a=1 b=1 c=1", "b={a} c={b}", 111.0),
    ("a=1 b=1 c=1", "a={c} b={c} c={1}", 111.0),
    ("a=1 b=1 c=1", "a={b} b={c} c={a}", 353.0),
    ("a=1 b=1 c=1", "a={c+1} c={a+1} b={a+c}", 816.0),
    ("a={b} b=1 c=1", "b={a}", 122.0),
    ("c=1 b=1 a=1", "b={a}", 111.0),
    ("c=1 b=1 a=1", "c={a} a={c}", 212.0),
    ("a={b} b=1 c={a}", "b=4", 444.0),
    ("a={b} b=6 c={a}", "", 666.0),
    ("a=7 b={a} c={b}", "", 777.0),
    ("c={b} b={a} a=7", "", 777.0),
    ("a=1 b=1 c=1 d=9", "a={a} b={d}", 192.0),
    ("a=1 b=1 c=1", "a={c} b={c} c='1'", 111.0),
    ("a=1 b=1 c=1", "a={c} b={c} c={1+0}", 155.0),
    ("a=1 b=1 c=1", "a={c} b={c} c=(1)", 155.0),
    ("a=1 b=1 c=1", "a={c} b={c} c={1k}", 111000.0),
    ("a=1 b=1 c=1", "a={c} b={c} c=1kohm", 111000.0),
    ("a=1 b=1 c=1", "a={c} b={c} c={ 1 }", 155.0),
    ("a=1 b=1 c=1", "a={c} b={c} c=+1", 111.0),
    ("a=1 b=1 c=1", "a={c} b={c} c=2e0", 222.0),
    ("a=1 b=1 c=1", "a={c} b={c} c=.5", 55.5),
    ("a=1 b=1 c=1", "a={c} b={c} c={{1}}", 155.0),
];

#[test]
fn an_argument_sees_the_ones_that_are_already_set() {
    let mut wrong = Vec::new();
    for &(header, call, want) in CALLS {
        let deck = format!(
            "t\nv1 in 0 1\n.param a=2 b=3 c=5\n.subckt s p {header}\nr1 p 0 {{a+10*b+100*c}}\n.ends\nx1 in s {call}\n.op\n.end\n"
        );
        let got = run(&deck, &AtomicBool::new(false)).map(|(plots, _)| {
            let current = plots[0].traces.iter().find(|t| t.name == "i(v1)");
            -1. / current.unwrap().values[0]
        });
        if !got.as_ref().is_ok_and(|v| (v - want).abs() < 1e-9 * want) {
            wrong.push(format!("{header} | {call}: {got:?}, ngspice {want}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
