//! Linear circuits whose transient steps share one set of matrix factors.
use std::sync::atomic::{AtomicBool, Ordering};
use tokito_spice::{run, run_with_progress_and_limits, Limits, Phase, Plot};

fn sim(deck: &str) -> Plot {
    run(deck, &AtomicBool::new(false)).unwrap().0.remove(0)
}

fn signal<'a>(p: &'a Plot, name: &str) -> &'a [f64] {
    let trace = p.traces.iter().find(|t| t.name == name);
    &trace.unwrap_or_else(|| panic!("missing {name}")).values
}

/// Runs `deck` as it is and with an explicit pivot threshold, which selects
/// the general solver. The steps and the waveforms must be the same.
fn agrees_with_the_general_solver(deck: &str) -> Plot {
    let shared = sim(&format!("linear\n{deck}\n.end"));
    let general = sim(&format!("linear\n{deck}\n.options pivrel=1e-3\n.end"));
    assert_eq!(shared.x.len(), general.x.len(), "{deck}");
    for (a, b) in shared.x.iter().zip(&general.x) {
        assert!((a - b).abs() <= 1e-6 * b, "{a:e} {b:e}\n{deck}");
    }
    assert_eq!(shared.traces.len(), general.traces.len());
    for (a, b) in shared.traces.iter().zip(&general.traces) {
        assert_eq!((&a.name, &a.unit), (&b.name, &b.unit));
        let peak = b.values.iter().fold(0_f64, |m, v| m.max(v.abs()));
        for (k, (v, w)) in a.values.iter().zip(&b.values).enumerate() {
            let error = (v - w).abs();
            assert!(
                error <= 1e-7 * peak + 1e-12,
                "{} at {:e}: {v:e} {w:e}\n{deck}",
                a.name,
                general.x[k]
            );
        }
    }
    shared
}

fn ladder(sections: usize, r: f64, c: f64) -> String {
    (1..=sections)
        .map(|i| format!("r{i} n{} n{i} {r}\nc{i} n{i} 0 {c}\n", i - 1))
        .collect()
}

#[test]
fn waveforms_match_the_general_solver() {
    let pulse = "pulse(0 1 20n 1n 3n 400n 900n)";
    for deck in [
        // Enough unknowns for the sparse general solver, and few.
        format!("v1 n0 0 {pulse}\n{}.tran 10n 2u", ladder(120, 20., 1e-12)),
        format!("v1 n0 0 {pulse}\n{}.tran 10n 2u", ladder(3, 1e3, 1e-10)),
        format!("v1 n0 0 {pulse}\n{}.options method=gear\n.tran 10n 2u", ladder(5, 1e3, 5e-11)),
        format!("v1 n0 0 {pulse}\n{}.options maxord=1\n.tran 10n 2u", ladder(5, 1e3, 5e-11)),
        // Loose tolerances may not loosen the solution.
        format!("v1 n0 0 {pulse}\n{}.options reltol=1e-2\n.tran 10n 2u", ladder(5, 1e3, 5e-11)),
        // Current sources, a node held only by capacitors, saved currents.
        "i1 0 a sin(1m 1m 2meg)\nr1 a 0 1k\nc1 a b 100p\nc2 b 0 50p\n.save all @c1[i] @r1[p] i(i1)\n.tran 10n 2u".into(),
        // Coupled windings with a floating secondary.
        format!("v1 in 0 {pulse}\nr1 in a 50\nl1 a 0 10u\nl2 b c 40u\nk1 l1 l2 0.9\nr2 b c 1k\nr3 c 0 1meg\n.tran 5n 2u"),
        // Initial conditions, with and without a start from the operating point.
        "v1 in 0 1\nr1 in a 1k\nc1 a 0 1n ic=0.25\nl1 a b 1m ic=1m\nr2 b 0 100\n.tran 10n 5u uic".into(),
        "v1 in 0 1\nr1 in a 1k\nc1 a 0 1n\n.ic v(a)=0.3\n.tran 10n 5u".into(),
        // Coefficients more than twenty decades apart.
        "v1 in 0 sin(0 1 1meg)\nr1 in a 1m\nc1 a b 1f\nr2 b 0 1g\nl1 a c 1\nc2 c 0 1p\nr3 c d 1\nc3 d 0 1u\n.tran 10n 2u".into(),
        // A multiplier of zero removes a capacitor that still limits the step.
        format!("v1 in 0 {pulse}\nr1 in a 1k\nc1 a 0 100p\nc2 a 0 1n m=0\n.tran 10n 2u"),
    ] {
        agrees_with_the_general_solver(&deck);
    }
}

#[test]
fn nonlinear_and_shunted_circuits_keep_the_general_solver() {
    for deck in [
        "v1 in 0 sin(0 2 1meg)\nr1 in a 1k\nd1 a 0 dm\nc1 a 0 10p\n.model dm d(is=1e-14)\n.tran 10n 2u",
        "v1 in 0 sin(0 2 1meg)\nr1 in a 1k\nc1 a 0 100p\n.options rshunt=1meg cshunt=1p\n.tran 10n 2u",
        "v1 in 0 sin(0 2 1meg)\nr1 in a 1k\nc1 a 0 100p\ne1 b 0 a 0 3\nr2 b 0 1k\n.tran 10n 2u",
    ] {
        agrees_with_the_general_solver(deck);
    }
}

/// Every mode of a uniform ladder is known: the end of a line of `n` sections
/// that starts at one of them decays as a single exponential.
#[test]
fn ladder_mode_decays_at_its_own_rate() {
    let n = 100;
    let (r, c) = (10., 1e-12);
    let angle = std::f64::consts::PI / (2 * n + 1) as f64;
    let rate = (2. - 2. * angle.cos()) / (r * c);
    let mut deck = format!("mode\nv1 n0 0 0\n{}", ladder(n, r, c));
    for i in 1..=n {
        deck += &format!(".ic v(n{i})={:e}\n", (angle * i as f64).sin());
    }
    let stop = 2. / rate;
    deck += &format!(
        ".tran {:e} {stop:e} 0 {:e} uic\n.end",
        stop / 400.,
        stop / 400.
    );
    let p = sim(&deck);
    for name in [30, n] {
        let start = (angle * name as f64).sin();
        for (&t, &v) in p.x.iter().zip(signal(&p, &format!("v(n{name})"))) {
            let exact = start * (-rate * t).exp();
            assert!((v - exact).abs() < 2e-5, "n{name} at {t:e}: {v} {exact}");
        }
    }
}

/// The charge that the source delivers is the charge on the capacitors.
#[test]
fn source_current_satisfies_charge_conservation() {
    let (sections, c) = (100, 1e-12);
    let p = sim(&format!(
        "charge\nv1 n0 0 pulse(0 1 10n 10n 10n 1 2)\n{}.tran 1n 1u\n.end",
        ladder(sections, 10., c)
    ));
    let current = signal(&p, "i(v1)");
    let delivered: f64 = (1..p.x.len())
        .map(|k| -0.5 * (current[k] + current[k - 1]) * (p.x[k] - p.x[k - 1]))
        .sum();
    let stored: f64 = (1..=sections)
        .map(|i| c * signal(&p, &format!("v(n{i})")).last().unwrap())
        .sum();
    assert!(
        (delivered / stored - 1.).abs() < 1e-3,
        "{delivered:e} {stored:e}"
    );
}

#[test]
fn steps_can_be_cancelled_and_report_progress() {
    let deck = format!(
        "stop\nv1 n0 0 sin(0 1 1meg)\n{}.tran 1n 1u\n.tran 1n 2u\n.end",
        ladder(100, 10., 1e-12)
    );
    for limits in [Limits::Bounded, Limits::Unbounded] {
        let cancel = AtomicBool::new(false);
        let mut last = 0.;
        let stop = run_with_progress_and_limits(&deck, &cancel, limits, |p| {
            // Phase transitions always notify the observer.
            if p.phase == Phase::Postprocess && p.analysis == 1 {
                assert!(p.accepted > 0);
                assert!(p.iterations >= p.accepted);
                last = p.time.unwrap();
            }
            if p.phase == Phase::Transient && p.analysis == 2 {
                cancel.store(true, Ordering::Relaxed);
            }
            Ok(())
        })
        .unwrap_err();
        assert!(stop.to_string().contains("cancelled"), "{stop}");
        assert!((last - 1e-6).abs() < 1e-15, "{last:e}");
    }
}
