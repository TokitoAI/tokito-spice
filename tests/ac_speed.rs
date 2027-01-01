//! AC sweep accuracy and reusable band-solver coverage.
use std::sync::atomic::AtomicBool;
use tokito_spice::{run_with, run_with_progress_and_limits, Limits, Phase, Stop};

fn simulate(deck: &str) -> Vec<tokito_spice::Plot> {
    let cancel = AtomicBool::new(false);
    run_with(deck, &cancel, Limits::Unbounded).unwrap().0
}

fn trace<'a>(plot: &'a tokito_spice::Plot, name: &str) -> &'a [f64] {
    &plot
        .traces
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("missing trace {name}"))
        .values
}

fn cmul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn reciprocal(b: (f64, f64)) -> (f64, f64) {
    let d = b.0 * b.0 + b.1 * b.1;
    (b.0 / d, -b.1 / d)
}

fn cdiv_real(a: f64, b: (f64, f64)) -> (f64, f64) {
    let inv = reciprocal(b);
    (a * inv.0, a * inv.1)
}

#[test]
fn public_rc_ladder_matches_analytic_transfer() {
    let n = 400usize;
    let r = 1.0_f64;
    let c = 2e-7 / (n as f64 * n as f64);
    let mut deck = format!("RC ladder {n}\nV1 n0 0 PULSE(0 1 0 1n 1n 5u 10u) AC 1\n");
    for i in 1..=n {
        deck.push_str(&format!("R{i} n{} n{i} {r}\n", i - 1));
        deck.push_str(&format!("C{i} n{i} 0 {c}\n"));
    }
    let saves = [n / 4, n / 2, n];
    deck.push_str(&format!(
        ".save {}\n.ac dec 50 1k 100meg\n.end\n",
        saves
            .iter()
            .map(|k| format!("v(n{k})"))
            .collect::<Vec<_>>()
            .join(" ")
    ));
    let plots = simulate(&deck);
    assert_eq!(plots.len(), 1);
    let plot = &plots[0];
    assert_eq!(plot.traces.len(), 6);
    for k in saves {
        let mag = trace(plot, &format!("v(n{k})"));
        let phase = trace(plot, &format!("phase(v(n{k}))"));
        for (index, &f) in plot.x.iter().enumerate() {
            let w = std::f64::consts::TAU * f;
            let s = (0.0, w * r * c);
            let mut ratios = vec![(0.0_f64, 0.0_f64); n + 1];
            ratios[n] = cdiv_real(1.0, (1.0 + s.0, s.1));
            for j in (1..n).rev() {
                let denom = (2.0 + s.0 - ratios[j + 1].0, s.1 - ratios[j + 1].1);
                ratios[j] = cdiv_real(1.0, denom);
            }
            let mut value = (1.0_f64, 0.0_f64);
            for &ratio in &ratios[1..=k] {
                value = cmul(value, ratio);
            }
            let got_mag = mag[index];
            let want_mag = value.0.hypot(value.1);
            assert!(
                (got_mag - want_mag).abs() <= 2e-9 * want_mag.max(1e-12) + 1e-12,
                "magnitude at {f} Hz node {k}: got {got_mag} want {want_mag}"
            );
            let want_phase = value.1.atan2(value.0).to_degrees();
            let diff = (phase[index] - want_phase + 180.0).rem_euclid(360.0) - 180.0;
            assert!(
                diff.abs() <= 2e-5,
                "phase at {f} Hz node {k}: got {} want {want_phase} diff {diff}",
                phase[index]
            );
        }
    }
}

#[test]
fn general_rlc_controlled_network_matches_ordinary_sparse_path() {
    let mut body = String::from(
        "General RLC network\nV1 in 0 AC 1\nR1 in a 10\nL1 a b 1u\nC1 b 0 10n\n\
         R2 b c 100\nC2 c 0 1n\nG1 c 0 b 0 0.01\nE1 e 0 c 0 2\nR3 e 0 1k\n",
    );
    for i in 1..=36 {
        let prev = if i == 1 {
            "e".to_string()
        } else {
            format!("m{}", i - 1)
        };
        body.push_str(&format!(
            "Rm{i} {prev} m{i} {}\nLm{i} m{i} 0 {}u\nCm{i} m{i} 0 {}p\n",
            5.0 + i as f64,
            0.2 + i as f64 * 0.01,
            50.0 + i as f64 * 2.0
        ));
    }
    body.push_str(".save v(e) v(m36) i(v1)\n.ac dec 20 100 10meg\n.end\n");
    let fast = simulate(&body);
    let ordinary = simulate(&body.replace(".ac dec 20", ".options pivrel=1e-3\n.ac dec 20"));
    let (fa, or) = (&fast[0], &ordinary[0]);
    assert_eq!(fa.x, or.x);
    assert_eq!(fa.traces.len(), or.traces.len());
    for (a, b) in fa.traces.iter().zip(&or.traces) {
        assert_eq!(a.name, b.name);
        for (i, (&x, &y)) in a.values.iter().zip(&b.values).enumerate() {
            let scale = y.abs().max(1.0);
            assert!(
                (x - y).abs() <= 1e-6 * scale,
                "{} at point {i}: {x} vs {y}",
                a.name
            );
        }
    }
}

#[test]
fn long_mixed_ladder_matches_ordinary_sparse_path() {
    // A non-uniform ladder exercises scaling and pivot selection across a
    // frequency range where impedances vary by many orders of magnitude.
    let mut deck = String::from("Mixed RC ladder\nV1 s 0 AC 1\n");
    for i in 0..180 {
        let prev = if i == 0 {
            "s".to_string()
        } else {
            format!("p{i}")
        };
        let r = 1.0 + (i % 7) as f64 * 2.5;
        let c = 1e-12 * (1.0 + (i % 5) as f64 * 3.0);
        deck.push_str(&format!(
            "R{i} {prev} p{} {r}\nC{i} p{} 0 {c}\n",
            i + 1,
            i + 1
        ));
    }
    deck.push_str(".save v(p180)\n.ac dec 12 10 1g\n.end\n");
    let steady = simulate(&deck).remove(0);
    let perturbed =
        simulate(&deck.replace(".ac dec 12", ".options pivrel=1e-3\n.ac dec 12")).remove(0);
    assert_eq!(steady.x, perturbed.x);
    for (a, b) in steady.traces.iter().zip(&perturbed.traces) {
        assert_eq!(a.name, b.name);
        for (i, (&x, &y)) in a.values.iter().zip(&b.values).enumerate() {
            assert!(x.is_finite() && y.is_finite());
            let tol = if a.name.starts_with("phase(") {
                1e-3
            } else {
                1e-4 * y.abs().max(1e-15) + 1e-15
            };
            assert!((x - y).abs() <= tol, "{} point {i}: {x} vs {y}", a.name);
        }
    }
}

#[test]
fn small_lc_tank_reports_singularity_mid_sweep() {
    let deck =
        "Singular LC\nV1 a 0 AC 1\nC1 b 0 1\nL1 b 0 0.025330295910584444\n.ac lin 11 0.5 1.5\n.end";
    let flag = AtomicBool::new(false);
    for limits in [Limits::Bounded, Limits::Unbounded] {
        let err = run_with_progress_and_limits(deck, &flag, limits, |_| Ok(())).unwrap_err();
        assert!(matches!(err, Stop::Numerical(_)), "{err}");
        assert!(err.to_string().contains("singular matrix"), "{err}");
    }
}

#[test]
fn cancellation_at_first_frequency_stops_an_eligible_sweep() {
    let mut deck = String::from("Cancel AC sweep\nV1 s 0 AC 1\n");
    for i in 0..100 {
        let prev = if i == 0 {
            "s".to_owned()
        } else {
            format!("n{i}")
        };
        deck.push_str(&format!(
            "R{i} {prev} n{} 1k\nC{i} n{} 0 1u\n",
            i + 1,
            i + 1
        ));
    }
    deck.push_str(".ac lin 11 0.5 1.5\n.end");
    let flag = AtomicBool::new(false);
    let err = run_with_progress_and_limits(&deck, &flag, Limits::Unbounded, |progress| {
        if progress.phase == Phase::Sweep {
            assert_eq!(progress.frequency, Some(0.5));
            assert_eq!(progress.done, 0);
            flag.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(())
    })
    .unwrap_err();
    assert!(matches!(err, Stop::Cancelled), "{err}");
}

#[test]
fn small_series_conductance_survives_ac_stamping_and_elimination() {
    for pivot in ["", ".options pivrel=1e-3\n"] {
        let mut deck = String::from("Wide conductance range\nV1 n0 0 AC 1\n");
        // With only an end capacitor, all sections carry the same current.
        // At n1, a 1e-14 S contribution shares a diagonal with 1 S.
        deck.push_str("R1 n0 n1 1e14\n");
        for i in 2..=100 {
            deck.push_str(&format!("R{i} n{} n{i} 1\n", i - 1));
        }
        deck.push_str("C1 n100 0 1e-15\n.save v(n100)\n");
        deck.push_str(pivot);
        deck.push_str(".ac lin 5 0.1 10\n.end\n");
        let plot = simulate(&deck).remove(0);
        let magnitude = trace(&plot, "v(n100)");
        let phase = trace(&plot, "phase(v(n100))");
        for (i, &f) in plot.x.iter().enumerate() {
            let omega_rc = std::f64::consts::TAU * f * (1e14 + 99.) * 1e-15;
            let expected_magnitude = 1. / 1_f64.hypot(omega_rc);
            let expected_phase = -omega_rc.atan().to_degrees();
            assert!(
                (magnitude[i] - expected_magnitude).abs() < 1e-11,
                "{pivot} {f} Hz"
            );
            assert!((phase[i] - expected_phase).abs() < 1e-9, "{pivot} {f} Hz");
        }
    }
}
