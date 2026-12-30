use super::*;
use crate::{new_budget, run, Plot};
use std::sync::atomic::AtomicBool;

fn circuit(def: &str) -> String {
    format!("Noise test\n{def}\nr1 out 0 1\n.tran 1u 20u\n.control\nsetseed 123\nrun\n.endc\n.end")
}
fn simulate(def: &str) -> Plot {
    run(&circuit(def), &AtomicBool::new(false))
        .unwrap()
        .0
        .remove(0)
}

#[test]
fn seeded_distributions_match_ngspice_42_and_47() {
    for (kind, scale, first, second) in [
        (1, 2, 0.088291560299698, 1.9234090698883),
        (2, 1, 0.389438838500028, 0.017876677005826),
        (3, 1, 0.64994806468886, 0.01933342456748),
        (4, 2, 2., 5.),
    ] {
        for (source, delay) in [("v1 out 0", 3.), ("i1 0 out", 0.)] {
            let p = simulate(&format!(
                "{source} dc 3 trrandom({kind} 2u {delay}u {scale} 4)"
            ));
            let v = &p.traces[0].values;
            let k =
                p.x.iter()
                    .position(|&t| (t - delay * 1e-6).abs() < 1e-18)
                    .unwrap();
            let j =
                p.x.iter()
                    .position(|&t| (t - (delay + 2.) * 1e-6).abs() < 1e-18)
                    .unwrap();
            assert!(v[..=k].iter().all(|&x| x == 7.));
            assert!(v[k + 1..=j].iter().all(|&x| (x - 7. - first).abs() < 1e-12));
            assert!((v[j + 1] - 7. - second).abs() < 1e-12);
        }
    }
}

#[test]
fn delayed_current_requires_a_coincident_breakpoint() {
    let source = "i1 0 out dc 3 trrandom(1 2u 3u 2 4)";
    let p = simulate(source);
    assert!(p.traces[0].values.iter().all(|&v| v == 7.));
    let p = simulate(&format!("{source}\nv1 gate 0 pulse(0 1 3u 1u 1u)"));
    assert!(p.traces[0]
        .values
        .iter()
        .any(|v| (v - 7.088291560299698).abs() < 1e-12));
}

#[test]
fn simultaneous_events_use_ngspice_device_order() {
    let p=simulate("v1 a 0 trrandom(1 2u)\ni1 0 b trrandom(1 2u)\nv2 c 0 trrandom(1 2u)\ni2 0 out trrandom(1 2u)\nr2 b 0 1");
    for (node, expected) in [
        ("v(a)", 0.18352492526),
        ("v(b)", 0.96170453494),
        ("v(c)", 0.91847802186),
        ("v(out)", 0.04414578015),
    ] {
        let v = p.traces.iter().find(|v| v.name == node).unwrap();
        assert!((v.values[1] - expected).abs() < 1e-10);
    }
}

#[test]
fn telegraph_corners_match_ngspice_47() {
    let p = simulate("i1 0 out dc 3 trnoise(0 0 0 0 2 2u 2u)");
    let v = &p.traces[0].values;
    let start = v.iter().position(|&x| x == 5.).unwrap();
    let end = start + v[start..].iter().position(|&x| x == 3.).unwrap() - 1;
    assert!((p.x[start] - 1.2998961293777204e-6).abs() < 1e-18);
    assert!((p.x[end] - 1.3385629785126834e-6).abs() < 1e-18);
}

#[test]
fn white_and_flicker_interpolate_and_repeat() {
    for source in [
        "v1 out 0 dc 3 trnoise(1 2u)",
        "i1 0 out dc 3 trnoise(0 2u 1 1)",
    ] {
        let p = simulate(source);
        assert_eq!(p, simulate(source));
        let v = &p.traces[0].values;
        let k = p.x.iter().position(|&t| (t - 2e-6).abs() < 1e-18).unwrap();
        assert_eq!(v[0], 3.);
        assert_ne!(v[k], v[0]);
        for (&t, &x) in p.x[..k].iter().zip(v) {
            assert!((x - 3. - (v[k] - 3.) * t / 2e-6).abs() < 1e-12);
        }
        let other = run(
            &circuit(source).replace("123", "124"),
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_ne!(p.traces, other.0[0].traces);
    }
}

#[test]
fn flicker_matches_direct_circular_convolution() {
    let flag = AtomicBool::new(false);
    let mut rng = Stream::new(73).unwrap();
    let x = noise(29, 0., 1., 2., &mut rng.clone(), &mut new_budget(&flag)).unwrap();
    let g: Vec<_> = (0..16).flat_map(|_| rng.pair().unwrap()).collect();
    let mut h = vec![1.];
    for i in 1..32 {
        h.push(h[i - 1] * (1. - 0.5 / i as f64));
    }
    let expected = |k: usize| {
        (0..32)
            .map(|i| h[i] * 2. * g[(32 + k - i) % 32])
            .sum::<f64>()
    };
    for (k, y) in x.into_iter().enumerate() {
        assert!((y - expected(k) + expected(0)).abs() < 1e-12);
    }
}

#[test]
fn invalid_sources_and_unbounded_generation_are_rejected() {
    for def in [
        "trrandom(0 1)",
        "trrandom(1 0)",
        "trrandom(2 1 -1)",
        "trnoise(1 -1)",
        "trnoise(0 0 0 0 1 1)",
        "trnoise(1 1p)",
    ] {
        assert!(run(
            &circuit(&format!("v1 out 0 {def}")),
            &AtomicBool::new(false)
        )
        .is_err());
    }
    for seed in ["0", "2147483648", "1 2", "system"] {
        assert!(run(
            &circuit("v1 out 0 trrandom(1 2u)").replace("123", seed),
            &AtomicBool::new(false)
        )
        .is_err());
    }
}
