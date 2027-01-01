use std::sync::atomic::{AtomicBool, Ordering};
use tokito_spice::{run_with_progress, Phase, Plot, Stop};

const BRIDGE: &str = "Resistive bridge
Vhigh high 0 5
Vlow 0 low 1
R1 high mid 2k
R2 mid low 3k
R3 mid 0 6k
R4 mid out 4k
R5 out 0 2k
I1 0 mid 1m
I2 high low 2m
C1 mid low 1u
.save v(high) v(low) v(mid) v(out) i(vhigh) i(vlow)
.op
.end
";

fn check(plot: &Plot, name: &str, expected: f64) {
    let got = plot.traces.iter().find(|t| t.name == name).unwrap().values[0];
    assert!(
        (got - expected).abs() < 1e-12,
        "{name}: {got} != {expected}"
    );
}

#[test]
fn grounded_sources_and_branch_currents_in_one_iteration() {
    let mut iterations = 0;
    let (plots, _) = run_with_progress(BRIDGE, &AtomicBool::new(false), |p| {
        iterations = p.iterations;
        Ok(())
    })
    .unwrap();
    assert_eq!(iterations, 1);
    let plot = &plots[0];
    let mid = 19. / 7.;
    check(plot, "v(high)", 5.);
    check(plot, "v(low)", -1.);
    check(plot, "v(mid)", mid);
    check(plot, "v(out)", mid / 3.);
    check(plot, "i(vhigh)", -0.002 - (5. - mid) / 2000.);
    check(plot, "i(vlow)", -0.002 - (mid + 1.) / 3000.);
}

#[test]
fn dc_sensitivity_is_zero_for_an_unloaded_resistor() {
    let deck = "Unloaded RC network\nV1 in 0 1\nR1 in out 1k\nC1 out 0 1u\n.sens v(out)\n.end\n";
    let (plots, _) = run_with_progress(deck, &AtomicBool::new(false), |_| Ok(())).unwrap();
    let derivative = plots[0]
        .traces
        .iter()
        .find(|t| t.name == "d(v(out))/d(r1)")
        .unwrap();
    assert_eq!(derivative.values, [0.]);
}

#[test]
fn explicit_pivots_use_the_general_solver() {
    let deck = BRIDGE.replace(".op", ".options pivrel=1m\n.op");
    let mut iterations = 0;
    let (plots, _) = run_with_progress(&deck, &AtomicBool::new(false), |p| {
        iterations = p.iterations;
        Ok(())
    })
    .unwrap();
    assert!(iterations > 1);
    check(&plots[0], "v(mid)", 19. / 7.);
}

#[test]
fn floating_source_uses_the_general_solver() {
    let deck = "Floating series source\nV1 a b 1\nR1 a 0 1k\nR2 b 0 1k\n.op\n.end\n";
    let mut iterations = 0;
    let (plots, _) = run_with_progress(deck, &AtomicBool::new(false), |p| {
        iterations = p.iterations;
        Ok(())
    })
    .unwrap();
    assert!(iterations > 1);
    check(&plots[0], "v(a)", 0.5);
    check(&plots[0], "v(b)", -0.5);
}

#[test]
fn cancellation_at_bias_stops_the_run() {
    let cancel = AtomicBool::new(false);
    let result = run_with_progress(BRIDGE, &cancel, |p| {
        if p.phase == Phase::Bias {
            cancel.store(true, Ordering::Relaxed);
        }
        Ok(())
    });
    assert!(matches!(result, Err(Stop::Cancelled)));
}

const DIVIDER: &str = "Series divider\nV1 in 0 1\nR1 in a 1e6\nR2 a b 1e-7\nR3 b 0 1e6\n.op\n";

#[test]
fn ill_conditioned_resistive_networks_use_the_general_solver() {
    let shunted = "Shunted floating pair\nI1 0 a 1m\nR1 a b 1\n.options rshunt=1e12\n.op\n";
    for (deck, expected) in [(DIVIDER, 0.5_f64), (shunted, 5e8)] {
        let mut iterations = 0;
        let (plots, _) = run_with_progress(deck, &AtomicBool::new(false), |p| {
            iterations = p.iterations;
            Ok(())
        })
        .unwrap();
        assert!(iterations > 1, "{}", deck.lines().next().unwrap());
        for name in ["v(a)", "v(b)"] {
            let got = plots[0]
                .traces
                .iter()
                .find(|t| t.name == name)
                .unwrap()
                .values[0];
            assert!(
                (got - expected).abs() <= 1e-7 * expected,
                "{name}: {got} != {expected}"
            );
        }
    }
}

#[test]
fn correction_check_respects_user_voltage_tolerances() {
    let deck = DIVIDER.replace("a b 1e-7", "a b 1");
    let tight = deck.replace(".op", ".options reltol=1e-12 vntol=1e-14\n.op");
    for (deck, fast) in [(&deck, true), (&tight, false)] {
        let mut iterations = 0;
        let (plots, _) = run_with_progress(deck, &AtomicBool::new(false), |p| {
            iterations = p.iterations;
            Ok(())
        })
        .unwrap();
        assert_eq!(iterations == 1, fast);
        if !fast {
            check(&plots[0], "v(a)", 1. - 1e6 / 2_000_001.);
            check(&plots[0], "v(b)", 1e6 / 2_000_001.);
        }
    }
}
