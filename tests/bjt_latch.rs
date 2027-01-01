//! Which state of a latch the operating point finds when a Gummel-Poon
//! transistor starts `off`. The held transistor must let the search go as soon
//! as ngspice 47 does. Otherwise the search falls back to its conductance
//! steps, which end between the two states. Every expected value was read from
//! ngspice 47.
use std::sync::atomic::AtomicBool;
use tokito_spice::run;

/// The voltages of `x` and `y` in a latch of `q3` and `q4`, which have a 2k
/// load each.
fn latch(supply: f64, cards: &str) -> [f64; 2] {
    let deck = format!("latch\nvcc 2 0 {supply}\nr3 2 x 2k\nr4 2 y 2k\n{cards}\n.op\n.end\n");
    let (plots, _) = run(&deck, &AtomicBool::new(false)).unwrap();
    ["v(x)", "v(y)"].map(|name| {
        let trace = plots[0].traces.iter().find(|t| t.name == name);
        trace.unwrap_or_else(|| panic!("missing {name}")).values[0]
    })
}

fn check(cases: &[(&str, f64, &str, [f64; 2])]) {
    let mut wrong = Vec::new();
    for &(title, supply, cards, want) in cases {
        let got = latch(supply, cards);
        // ngspice stops within its own tolerance of the exact point.
        if got.iter().zip(&want).any(|(a, b)| (a - b).abs() > 1e-6) {
            wrong.push(format!("{title}: {got:?} {want:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn the_transistor_that_starts_off_stays_off() {
    check(&[
        (
            "second off",
            0.9,
            "q3 x y 0 n\nq4 y x 0 n off\n.model n npn(is=1e-16)",
            [0.055333897562176215, 0.7588800850206227],
        ),
        (
            "first off",
            0.9,
            "q3 x y 0 n off\nq4 y x 0 n\n.model n npn(is=1e-16)",
            [0.7588800850206227, 0.05533389756217665],
        ),
        (
            "higher supply",
            5.,
            "q3 x y 0 n\nq4 y x 0 n off\n.model n npn(is=1e-16)",
            [0.03031104840599419, 0.8227690802768712],
        ),
        (
            "internal nodes",
            0.9,
            "q3 x y 0 n\nq4 y x 0 n off\n\
             .model n npn(is=1e-16 rb=100 rc=10 re=1 vaf=50 ikf=10m ise=1e-15 ne=2)",
            [0.06272655227428126, 0.766983116333334],
        ),
    ]);
}

/// The leakage of the substrate junction loads the circuit but does not count
/// in the convergence test of ngspice, wherever the substrate is.
#[test]
fn the_substrate_does_not_hold_up_the_search() {
    check(&[
        (
            "substrate junction",
            0.9,
            "q3 x y 0 0 n\nq4 y x 0 0 n off\n.model n npn(is=1e-16 iss=1e-15)",
            [0.0553338974361135, 0.75888008490502],
        ),
        (
            "biased substrate",
            0.9,
            "vs s 0 -5\nq3 x y 0 s n\nq4 y x 0 s n off\n.model n npn(is=1e-16)",
            [0.05533389672160283, 0.7588800826662762],
        ),
        (
            "vertical pnp",
            -0.9,
            "q3 x y 0 n\nq4 y x 0 n off\n.model n pnp(is=1e-16 subs=1)",
            [-0.05533389756217622, -0.7588800850206227],
        ),
        (
            "lateral pnp",
            -0.9,
            "q3 x y 0 n\nq4 y x 0 n off\n.model n pnp(is=1e-16)",
            [-0.05533389756217844, -0.7588800850206221],
        ),
        (
            "lateral pnp with biased substrate",
            -0.9,
            "vs s 0 -5\nq3 x y 0 s n\nq4 y x 0 s n off\n.model n pnp(is=1e-16)",
            [-0.05533389449758941, -0.7588800840317688],
        ),
    ]);
}

/// ngspice tests the currents of one of the parallel transistors.
#[test]
fn the_multiplier_does_not_scale_the_test() {
    check(&[
        (
            "ten in parallel",
            0.9,
            "q3 x y 0 n m=10\nq4 y x 0 n off m=10\n.model n npn(is=1e-15)",
            [0.044272007052190476, 0.6447487940441683],
        ),
        (
            "a tenth, which fails the test",
            0.9,
            "q3 x y 0 n m=0.1\nq4 y x 0 n off m=0.1\n.model n npn(is=1e-14)",
            [0.6596174570935851, 0.6596174570935841],
        ),
    ]);
}

/// A junction whose current at zero does not hold at the node voltages keeps
/// the search from ending, here through the smallest junction conductance.
#[test]
fn an_idle_transistor_holds_up_the_search_above_the_tolerance() {
    let idle = |volts: f64| {
        format!(
            "vb b 0 {volts}\nq1 0 b 0 n off\nq3 x y 0 n\nq4 y x 0 n off\n.model n npn(is=1e-16)"
        )
    };
    check(&[
        (
            "below",
            0.9,
            &idle(0.4),
            [0.055333895609598116, 0.7588800833490223],
        ),
        (
            "above",
            0.9,
            &idle(0.5),
            [0.7127174111673558, 0.7127174111673555],
        ),
    ]);
}
