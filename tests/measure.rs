use std::sync::atomic::AtomicBool;
use tokito_spice::{run, Plot};

fn check(deck: &str, expected: &[(&str, f64, f64)]) {
    let (plots, _) = run(deck, &AtomicBool::new(false)).unwrap();
    let p = plots.last().unwrap();
    assert_eq!(p.axis, "Measurement");
    assert_eq!(p.traces.len(), expected.len());
    for (t, &(name, value, abs)) in p.traces.iter().zip(expected) {
        assert_eq!(t.name, name);
        assert!(
            (t.values[0] - value).abs() < abs,
            "{name} = {} instead of {value}",
            t.values[0]
        );
    }
}

#[test]
fn timing_and_integrals_on_pwl() {
    check(
        "ramp
V1 a 0 pwl(0 0 1m 2 2m 0)
R1 a 0 1k
.tran 2u 2m
.meas tran width trig v(a) val=1 rise=1 targ v(a) val=1 fall=1
.meas tran peak max v(a)
.meas tran span pp v(a)
.meas tran last when v(a)=1 cross=last
.meas tran area integ v(a)
.meas tran eff rms v(a)
.meas tran scaled param='peak*2'
.end",
        &[
            ("width", 0.001, 1e-10),
            ("peak", 2., 1e-9),
            ("span", 2., 1e-9),
            ("last", 0.0015, 1e-10),
            ("area", 0.002, 1e-8),
            ("eff", 2. / 3f64.sqrt(), 1e-5),
            ("scaled", 4., 1e-9),
        ],
    );
}
#[test]
fn phase_in_radians_and_db() {
    check(
        "phase
V1 in 0 ac 1
R1 in out 1k
C1 out 0 1u
.ac lin 11 100 200
.meas ac ph find vp(out) at=150
.meas ac gain find vdb(out) at=150
.end",
        &[
            ("ph", -(std::f64::consts::TAU * 0.15).atan(), 1e-8),
            (
                "gain",
                -10. * (1. + (std::f64::consts::TAU * 0.15).powi(2)).log10(),
                1e-8,
            ),
        ],
    );
}
const RAMP: &str = "ramp
V1 a 0 pwl(0 0 1m 2 2m 0)
R1 a 0 1k
.tran 2u 2m
";

fn run_ok(deck: &str) -> (Vec<Plot>, String) {
    run(deck, &AtomicBool::new(false)).unwrap()
}

fn names(p: &Plot) -> Vec<&str> {
    p.traces.iter().map(|t| t.name.as_str()).collect()
}

#[test]
fn impossible_crossing_warns_and_keeps_the_waveforms() {
    let (plots, log) =
        run_ok("dc\nV1 a 0 1\nR1 a 0 1k\n.dc V1 0 2 0.1\n.meas dc bad when v(a)=3\n.end");
    assert!(plots.iter().all(|p| p.axis != "Measurement"));
    assert!(plots
        .iter()
        .any(|p| p.traces.iter().any(|t| t.name == "v(a)")));
    assert!(
        log.contains("Warning: .meas dc bad failed: WHEN: out of interval; no value reported"),
        "{log}"
    );
}

#[test]
fn out_of_range_events_keep_the_other_measures() {
    let (plots, log) = run_ok(&format!(
        "{RAMP}.meas tran width trig v(a) val=1 rise=1 targ v(a) val=1 fall=1
.meas tran never when v(a)=5 rise=1
.meas tran late find v(a) at=3m
.meas tran empty max v(a) from=1.5m to=1m
.meas tran dead param='never*2'
.meas tran peak max v(a)
.meas tran twice param='peak*2'
.end"
    ));
    let measured = plots.last().unwrap();
    assert_eq!(measured.axis, "Measurement");
    assert_eq!(names(measured), ["width", "peak", "twice"]);
    let values: Vec<f64> = measured.traces.iter().map(|t| t.values[0]).collect();
    assert!((values[0] - 0.001).abs() < 1e-10, "{values:?}");
    assert!((values[1] - 2.).abs() < 1e-9, "{values:?}");
    assert!((values[2] - 4.).abs() < 1e-9, "{values:?}");
    assert!(plots[0].traces.iter().any(|t| t.name == "v(a)"));
    for failed in ["never", "late", "empty", "dead"] {
        assert!(
            log.contains(&format!("Warning: .meas tran {failed} failed: ")),
            "{failed} missing from {log}"
        );
    }
    assert!(log.contains("late failed: AT: out of interval"), "{log}");
    assert!(
        log.contains("dead failed: depends on the failed measurement never"),
        "{log}"
    );
    assert!(!log.contains("width failed") && !log.contains("peak failed"));
}

#[test]
fn every_measure_failing_still_returns_the_waveforms() {
    let (plots, log) = run_ok(&format!("{RAMP}.meas tran never when v(a)=5 rise=1\n.end"));
    assert!(!plots.is_empty());
    assert!(plots.iter().all(|p| p.axis != "Measurement"));
    assert!(log.contains("Warning: .meas tran never failed"), "{log}");
}

#[test]
fn failed_repeat_keeps_the_numbering_of_later_results() {
    let (plots, _) = run_ok(&format!(
        "{RAMP}.meas tran m when v(a)=5 rise=1\n.meas tran m max v(a)\n.end"
    ));
    assert_eq!(names(plots.last().unwrap()), ["m#2"]);
}

#[test]
fn one_faulty_measure_does_not_stop_the_others() {
    let prefix = format!("{RAMP}.meas tran good max v(a)\n.meas tran never when v(a)=5 rise=1\n");
    for (card, needle) in [
        (".meas tran bad max v(nosuch)", "nosuch"),
        (".meas tran bad when v(a)=v(nosuch)", "nosuch"),
        (".meas tran bad param='ghost*2'", "ghost"),
        (".meas tran bad param='ghost*never'", "ghost"),
        (".meas tran bad max v(a) from", ""),
        (".meas tran bad param='1/0'", ""),
    ] {
        let (plots, log) = run_ok(&format!("{prefix}{card}\n.end"));
        assert_eq!(names(plots.last().unwrap()), ["good"], "{card}");
        assert!(log.contains("bad") && log.contains(needle), "{card}: {log}");
    }
}

#[test]
fn cancellation_is_not_a_warning() {
    let deck = format!("{RAMP}.meas tran never when v(a)=5 rise=1\n.end");
    let err = run(&deck, &AtomicBool::new(true)).unwrap_err();
    assert!(err.contains("cancel"), "{err}");
}

#[test]
fn sp_measures_read_s_parameters_and_warn_beyond_the_sweep() {
    let (plots, log) = run_ok(
        "RF
V1 in 0 DC 0 AC 1 portnum 1 z0 50
R1 in out 50
C1 out 0 10p
V2 out2 0 DC 0 portnum 2 z0 50
R2 out out2 0.001
.sp dec 3 1meg 1g
.meas sp peak max vm(s_2_1)
.meas sp db find vdb(s_2_1) at=10meg
.meas sp phase find vp(s_2_1) at=1.5meg
.meas sp beyond find vm(s_2_1) at=10g
.end",
    );
    let sp = &plots[0];
    let trace = |n: &str| &sp.traces.iter().find(|t| t.name == n).unwrap().values;
    let (mag, phase) = (trace("s_2_1"), trace("phase(s_2_1)"));
    let measured = plots.last().unwrap();
    assert_eq!(names(measured), ["peak", "db", "phase"]);
    let value = |k: usize| measured.traces[k].values[0];
    let peak = mag.iter().copied().fold(f64::MIN, f64::max);
    assert!((value(0) - peak).abs() < 1e-12, "{} vs {peak}", value(0));
    let db = 20. * mag[3].log10();
    assert!((value(1) - db).abs() < 1e-6, "{} vs {db}", value(1));
    let w = (1.5e6 - sp.x[0]) / (sp.x[1] - sp.x[0]);
    let rad = (phase[0] + w * (phase[1] - phase[0])).to_radians();
    assert!((value(2) - rad).abs() < 1e-9, "{} vs {rad}", value(2));
    assert!(
        log.contains("Warning: .meas sp beyond failed: AT: out of interval"),
        "{log}"
    );
}
