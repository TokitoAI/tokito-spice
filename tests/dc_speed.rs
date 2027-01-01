use std::sync::atomic::AtomicBool;
use tokito_spice::{run_with, Limits, Plot};

fn compare_dc(deck: &str) -> Vec<Plot> {
    let cancel = AtomicBool::new(false);
    let (reference, _) = run_with(deck, &cancel, Limits::Bounded).unwrap();
    let (actual, _) = run_with(deck, &cancel, Limits::Unbounded).unwrap();
    assert_eq!(actual.len(), reference.len());
    for (actual, reference) in actual.iter().zip(&reference) {
        assert_eq!(actual.x, reference.x);
        assert_eq!(actual.traces.len(), reference.traces.len());
        for (actual, reference) in actual.traces.iter().zip(&reference.traces) {
            assert_eq!(actual.name, reference.name);
            assert_eq!(actual.values.len(), reference.values.len());
            for (i, (&a, &b)) in actual.values.iter().zip(&reference.values).enumerate() {
                let tol =
                    if actual.unit == "V" { 1e-9 } else { 1e-12 } + 1e-8 * a.abs().max(b.abs());
                assert!(
                    (a - b).abs() <= tol,
                    "{} point {i}: {a} != {b}",
                    actual.name
                );
            }
        }
    }
    actual
}

#[test]
fn continues_source_sweeps_across_diode_bias_and_temperature() {
    compare_dc(
        "Diode DC continuation\n\
         Vbias 0 in 0\n\
         I1 0 out 0\n\
         R1 in out 1k\n\
         R2 out 0 10k\n\
         D1 out 0 simple\n\
         D2 in out series m=2\n\
         .model simple D(Is=2e-14 Bv=1 Ibv=1u)\n\
         .model series D(Is=1e-15 Rs=5 N=1.8 Cjo=10p Tt=1n)\n\
         .save v(in) v(out) i(vbias) @d1[i] @d2[i]\n\
         .dc Vbias 2 -2 -0.125 temp 0 80 40\n\
         .dc I1 -2m 2m 20u\n\
         .end\n",
    );
}

#[test]
fn continues_on_general_solver_when_source_constraints_need_pivoting() {
    compare_dc(
        "Floating source DC continuation\n\
         V1 in mid 0\n\
         R1 mid 0 10k\n\
         R2 in out 1k\n\
         D1 out 0 dm\n\
         .model dm D(Is=1e-14 Rs=10)\n\
         .options pivtol=1e-13 pivrel=1e-3\n\
         .dc V1 -1 2 0.02\n\
         .end\n",
    );
}

#[test]
fn starts_at_zero_and_reuses_the_prepared_forward_junction() {
    compare_dc(
        "Forward model DC continuation\n\
         V1 in 0 0\n\
         R1 in out 1k\n\
         D1 out 0 dm area=2 m=3 dtemp=20\n\
         .model dm D(JS=2e-14 RS=4 N=1.7 Tnom=22)\n\
         .save v(in) v(out) i(v1) @d1[i]\n\
         .dc V1 0 1.4 0.01 temp 0 80 40\n\
         .end\n",
    );
}

#[test]
fn continues_plain_shockley_forward_sweep() {
    compare_dc(
        "Plain Shockley DC continuation\n\
         V1 in 0 0\n\
         R1 in out 1k\n\
         D1 out 0 dm\n\
         .model dm D(Is=1e-14)\n\
         .save v(in) v(out) i(v1) @d1[i]\n\
         .dc V1 0 1.4 0.01\n\
         .end\n",
    );
}

#[test]
fn continues_current_sweeps_through_large_reverse_diode_bias() {
    let plots = compare_dc(
        "Current-driven diode DC continuation\n\
         Iload supply 0 0\n\
         Rlead supply junction 820\n\
         D1 junction 0 dm\n\
         .model dm D(Is=8e-15 N=1.45 Rs=13)\n\
         .options gmin=2e-11\n\
         .save v(supply) v(junction)\n\
         .dc Iload 0 400u 50u\n\
         .dc Iload 400u -100u -50u\n\
         .end\n",
    );

    let reverse = &plots[0];
    assert_eq!(reverse.x.len(), 9);
    let voltage = |plot: &Plot, name: &str, point: usize| {
        plot.traces.iter().find(|t| t.name == name).unwrap().values[point]
    };
    for (point, &current) in reverse.x.iter().enumerate().skip(1) {
        let supply = voltage(reverse, "v(supply)", point);
        let junction = voltage(reverse, "v(junction)", point);
        assert!((junction * 2e-11 + current).abs() < 1e-11);
        assert!((junction - supply - current * 820.).abs() < 1e-8);
    }
    let forward = &plots[1];
    assert_eq!(forward.x.len(), 11);
    assert!((0.8..1.).contains(&voltage(forward, "v(junction)", 10)));
}

#[test]
fn sensitivity_at_large_reverse_diode_bias() {
    for rs in [0, 13] {
        let deck = format!(
            "reverse\nIdrv mid 0 100u\nDfwd mid 0 dm\n.model dm d(is=1e-14 rs={rs})\n.sens v(mid)\n.end"
        );
        let plots = compare_dc(&deck);
        let slope = plots[0]
            .traces
            .iter()
            .find(|t| t.name == "d(v(mid))/d(idrv)")
            .unwrap()
            .values[0];
        assert!((slope / -1e12 - 1.).abs() < 1e-5, "rs={rs}: {slope}");
    }
}

#[test]
fn ac_and_transient_at_large_reverse_diode_bias() {
    for rs in [0, 13] {
        let deck = format!(
            "reverse\nIdrv mid 0 dc 100u ac 1u\nDfwd mid 0 dm\n.model dm d(is=1e-14 rs={rs})"
        );
        let ac = compare_dc(&format!("{deck}\n.ac lin 1 1 1\n.end"));
        let magnitude = ac[0]
            .traces
            .iter()
            .find(|t| t.name == "v(mid)")
            .unwrap()
            .values[0];
        assert!((magnitude - 1e6).abs() < 10., "rs={rs}: {magnitude}");

        let tran = compare_dc(&format!("{deck}\n.save v(mid) @dfwd[p]\n.tran 1u 3u\n.end"));
        let power = &tran[0]
            .traces
            .iter()
            .find(|t| t.name == "@dfwd[p]")
            .unwrap()
            .values;
        assert!(!power.is_empty());
        for &p in power {
            assert!((p - 1e4).abs() < 0.1, "rs={rs}: {p}");
        }
    }
}
