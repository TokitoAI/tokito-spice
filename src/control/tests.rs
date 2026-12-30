use super::*;

fn simulate(body: &str) -> Result<(Vec<Plot>, String), String> {
    let deck =
        format!("amp\nv1 in 0 1 ac 1\nr1 in out 1k\nr2 out 0 1k\nc1 out 0 1u\n{body}\n.end\n");
    run(&deck, &AtomicBool::new(false))
}

fn trace<'a>(plot: &'a Plot, name: &str) -> &'a [f64] {
    &plot
        .traces
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("missing {name}"))
        .values
}

// ngspice 42, same divider and command block as the tests below.
#[test]
fn dc_vectors_match_ngspice() {
    let (plots,log)=simulate(".control\ndc v1 0 2 1\nlet y = v(out)*2\nprint y mean(y) vecmax(y) avg(y) deriv(y) integ(y)\nplot v(in,out)\nquit\n.endc").unwrap();
    for (name, want) in [
        ("y", [0., 1., 2.]),
        ("avg(y)", [0., 0.5, 1.]),
        ("deriv(y)", [1.; 3]),
        ("integ(y)", [0., 0.5, 2.]),
        ("v(in,out)", [0., 0.5, 1.]),
    ] {
        assert_eq!(trace(&plots[0], name), &want);
    }
    assert!(log.contains("mean(y) = 1.000000e+00"));
    assert!(log.contains("vecmax(y) = 2.000000e+00"));
}

#[test]
fn ac_vectors_match_ngspice() {
    let (plots,_)=simulate(".control\nac lin 3 100 200\nlet gain = v(out) / v(in)\nplot db(gain) ph(out) vr(out) vi(out)\n.endc").unwrap();
    for (name, want) in [
        ("db(gain)", [-6.42938, -6.89155, -7.46567]),
        ("ph(out)", [-0.304396, -0.440375, -0.560982]),
        ("vr(out)", [0.4550849, 0.4091432, 0.3584784]),
        ("vi(out)", [-0.142969, -0.192804, -0.225239]),
    ] {
        for (y, w) in trace(&plots[0], name).iter().zip(want) {
            assert!((y - w).abs() < 1e-5, "{name} {y} {w}");
        }
    }
}

#[test]
fn controls_follow_requested_analyses() {
    let (plots,log)=simulate(".op\n.dc v1 0 2 1\n.control\nset noaskquit\nrun\nlet d = 2 * (out + 1e-3)\nprint d[1] length(d)\ndisplay\n.endc").unwrap();
    assert_eq!(plots.len(), 2);
    assert_eq!(trace(&plots[1], "d"), [0.002, 1.002, 2.002]);
    assert!(log.contains("d[1] = 1.002000e+00"));
    let (plots, _) =
        simulate(".control\nsave v(out)\nop\nlet dcval = out\ntran 1u 50u\nplot out^2\n.endc")
            .unwrap();
    assert_eq!(trace(&plots[0], "dcval"), [0.5]);
    assert!(trace(&plots[1], "out^2")
        .iter()
        .all(|v| (*v - 0.25).abs() < 1e-8));
}

#[test]
fn refuses_script_execution_and_invalid_expressions() {
    for cmd in [
        "shell touch file",
        "source file",
        "write foo",
        "wrdata x",
        "repeat 3",
        "if 1",
        "while 1",
        "print out > file",
        "echo $curplot",
        "print `foo`",
        "print out | cat",
        "print v(out)/0",
        "let bad = out[3]",
        "let bad = no_such_vector",
        "let x = sqrt(-1)",
        "let x = 1 2",
        "print v(out",
        "plot",
    ] {
        assert!(
            simulate(&format!(".control\nop\n{cmd}\n.endc")).is_err(),
            "{cmd}"
        );
    }
    for text in [
        ".control\nop",
        ".control\n.endc",
        ".control\nop\n.control\n.endc",
        ".control\nop\nquit\nop\n.endc",
    ] {
        assert!(simulate(text).is_err());
    }
    assert!(simulate(&format!(
        ".control\nop\nprint {}out{}\n.endc",
        "(".repeat(70),
        ")".repeat(70)
    ))
    .is_err());
    assert!(simulate(&format!(".control\nop\n{}\n.endc", "display\n".repeat(130))).is_err());
}

#[test]
fn print_all_includes_values_and_control_must_be_top_level() {
    let (_, log) = simulate(".control\nop\nprint all\n.endc").unwrap();
    assert!(log.contains("v(out) = 5.000000e-01"));
    assert!(simulate(".subckt test a b\n.control\nrun\n.endc\n.ends\n.op").is_err());
    assert!(simulate(".op\n.end\n.control\nrun\n.endc").is_err());
}

#[test]
fn measure_on_the_active_sweep_feeds_the_next_expression() {
    let (plots,log)=simulate(".control\ndc v1 0 4 1\nmeas dc peak max v(out)\nmeasure dc half find v(out) at=2\nlet norm = v(out)/peak\nprint peak half\n.endc").unwrap();
    assert!(log.contains("peak = 2.000000e+00"));
    assert!(log.contains("half = 1.000000e+00"));
    assert_eq!(trace(&plots[0], "norm"), &[0., 0.25, 0.5, 0.75, 1.]);
    assert!(
        simulate(".control\ndc v1 0 4 1\nmeas tran peak max v(out)\n.endc")
            .unwrap_err()
            .contains("active")
    );
}

#[test]
fn cumulative_alterations_and_reset_match_ngspice47() {
    let deck = "alterations
V1 in 0 DC 1
R1 in out 1k
R2 out 0 1k
D1 in 0 rect
.model rect d(is=1e-14 n=2)
.control
op
alter r2=3k
alter v1 dc = 0.5
altermod @rect[is]=1e-10
op
reset
op
.endc
.end";
    let (plots, _) = run(deck, &AtomicBool::new(false)).unwrap();
    assert_eq!(plots.len(), 3);
    for (i, (volts, amps)) in [(0.5, -5.02486e-4), (0.375, -1.26576e-4), (0.5, -5.02486e-4)]
        .into_iter()
        .enumerate()
    {
        assert!((trace(&plots[i], "v(out)")[0] - volts).abs() < 1e-9);
        assert!((trace(&plots[i], "i(v1)")[0] - amps).abs() < 1e-9);
    }
}
#[test]
fn altered_values_are_validated_and_never_injected() {
    for cmd in [
        "alter v1 ac=1",
        "alter missing=1",
        "alter r1=1 .include foo",
        "altermod x level=1",
        "altermod @missing[is]=1",
        "alter @r1[other]=2",
    ] {
        assert!(
            simulate(&format!(".control\nop\n{cmd}\nop\n.endc")).is_err(),
            "{cmd}"
        );
    }
    let (plots, _) = simulate(".op\n.control\nalter @r1[resistance]=4k\nrun\n.endc").unwrap();
    assert!((trace(&plots[0], "v(out)")[0] - 0.2).abs() < 1e-9);
}

#[test]
fn numeric_foreach_rebuilds_each_analysis_without_host_substitution() {
    let (plots,_)=simulate(".control\nforeach v 1 2\nalter v1=$v\nforeach load 1k 3k\nalter r2 = $load\nop\nend\nend\n.endc").unwrap();
    assert_eq!(plots.len(), 4);
    for (plot, want) in plots.iter().zip([0.5, 0.75, 1., 1.5]) {
        assert!((trace(plot, "v(out)")[0] - want).abs() < 1e-10);
    }
    for s in [
        "foreach r 1k\nalter r2=$HOME\nop\nend",
        "foreach x 1\nop",
        "foreach x 1\nshell run\nend",
        "foreach x 1\nforeach x 2\nop\nend\nend",
        "foreach x 1 2 3 4 5\nforeach y 1 2 3 4 5\nop\nend\nend",
    ] {
        assert!(simulate(&format!(".control\n{s}\n.endc")).is_err(), "{s}");
    }
}

#[test]
fn reset_commits_parameters_and_clears_temperature_and_device_changes() {
    let deck = "temperature state
.param rr=1k
.temp 10
v1 in 0 1
r1 in 0 {rr+temper}
v2 b 0 1
r2 b 0 1k tc=1m
.op
.control
run
set temp=77
run
alterparam rr=2k
run
reset
run
set temp=-20
alter v1=2
run
reset
run
.endc
.end";
    let (plots, _) = run(deck, &AtomicBool::new(false)).unwrap();
    assert_eq!(plots.len(), 6);
    for (i, t) in [10., 77., 77., 10., -20., 10.].into_iter().enumerate() {
        let r = if i < 3 { 1000. } else { 2000. };
        let v = if i == 4 { 2. } else { 1. };
        assert!((trace(&plots[i], "i(v1)")[0] + v / (r + t)).abs() < 1e-12);
        assert!((trace(&plots[i], "i(v2)")[0] + 1. / (1000. + t - 27.)).abs() < 1e-12);
    }
}

#[test]
fn scoped_parameter_updates_header_and_local_arguments_on_all_instances() {
    let deck = "scoped parameters
.param scale=1
.param factor={scale+1}
.subckt load a x=6
.param y=5
r1 a 0 {x+y+factor}
.ends
xa a load y=7 x=9
xb b load
v1 a 0 1
v2 b 0 1
.control
op
alterparam scale=2
alterparam load x=15
alterparam load y=13
reset
op
.endc
.end";
    let (plots, _) = run(deck, &AtomicBool::new(false)).unwrap();
    for (i, ra, rb) in [(0, 18., 13.), (1, 31., 31.)] {
        assert!((trace(&plots[i], "i(v1)")[0] + 1. / ra).abs() < 1e-12);
        assert!((trace(&plots[i], "i(v2)")[0] + 1. / rb).abs() < 1e-12);
    }
}

#[test]
fn altered_parameters_rebuild_conditionals_and_temperature_settings() {
    let deck = "conditional sweep
.param def=20 sel=1
.temp {def}
v1 n 0 1
.if(sel>0)
r1 n 0 {1000+temper}
.elseif(sel=0)
r2 n 0 {2000+temper}
.endif
.control
op
alterparam def=55
alterparam sel=0
reset
op
.endc
.end";
    let (plots, _) = run(deck, &AtomicBool::new(false)).unwrap();
    for (p, r) in plots.iter().zip([1020., 2055.]) {
        assert!((trace(p, "i(v1)")[0] + 1. / r).abs() < 1e-12);
    }
}

#[test]
fn repeated_sweeps_replay_draws_and_rebind_analysis_arguments() {
    let deck = "numeric controls
.param draw=agauss(1000,10,1) rr=1k stop=50
vin in 0 1
r1 in 0 {draw+rr+temper}
.dc temp 0 {stop} 50
.control
run
alterparam rr=2k
alterparam stop=100
reset
run
.endc
.end";
    let (plots, _) = run(deck, &AtomicBool::new(false)).unwrap();
    assert_eq!(plots[0].x, [0., 50.]);
    assert_eq!(plots[1].x, [0., 50., 100.]);
    let draw = -1. / trace(&plots[0], "i(vin)")[0] - 1000.;
    for (p, rr) in plots.iter().zip([1000., 2000.]) {
        for (amps, t) in trace(p, "i(vin)").iter().zip(&p.x) {
            assert!((-1. / amps - rr - t - draw).abs() < 1e-9);
        }
    }
}

#[test]
fn control_edits_are_numeric_scoped_and_bounded() {
    for text in [
        "alterparam rr=2k\nop",
        "alterparam rr=2k+1\nreset\nop",
        "alterparam missing=1\nreset\nop",
        "alterparam missing rr=1\nreset\nop",
        "alterparam rr=1e999\nreset\nop",
        "alterparam rr=$home\nreset\nop",
        "set temp=-273.15\nop",
        "set temp=nan\nop",
        "set temp=27 > file\nop",
        "set temp=27\nsource file\nop",
    ] {
        assert!(
            simulate(&format!(".param rr=1k\n.control\n{text}\n.endc")).is_err(),
            "{text}"
        );
    }
    assert!(simulate(&format!(
        ".op\n.dc v1 0 1 1\n.control\n{}.endc",
        "run\n".repeat(9)
    ))
    .is_err());
}

#[test]
fn graphics_options_keep_unscaled_vectors() {
    let (plots, log) = simulate(".control\nac lin 3 100 300\nlet z = v(in)/-i(v1)\nplot abs(z) ylog\nplot xlog v(out) xlimit 150 250 title 'RC response'\n.endc").unwrap();
    let (plain, _) = simulate(
        ".control\nac lin 3 100 300\nlet z = v(in)/-i(v1)\nplot abs(z)\nplot v(out)\n.endc",
    )
    .unwrap();
    assert_eq!(plots, plain);
    assert!(log.contains("ylog") && log.contains("xlimit 150 250"));
    for cmd in ["xlog", "out xlim 1", "out title 'unfinished", "bogus ylog"] {
        assert!(simulate(&format!(".control\nop\nplot {cmd}\n.endc")).is_err());
    }
    let (plots, _) = simulate(".control\nop\nlet ylog = 3*out\nplot ylog\n.endc").unwrap();
    assert_eq!(trace(&plots[0], "ylog"), [1.5]);
}

#[test]
fn repeat_expands_nested_numeric_runs_without_host_commands() {
    let (plots, _) = simulate(".control\nrepeat 2\nforeach supply 1 2\nalter v1 = $supply\nop\nend\nend\nremcirc\nquit 0\n.endc").unwrap();
    assert_eq!(plots.len(), 4);
    for (p, want) in plots.iter().zip([0.5, 1., 0.5, 1.]) {
        assert_eq!(trace(p, "v(out)"), [want]);
    }
    for body in [
        "repeat 0\nop\nend",
        "repeat 2 3\nop\nend",
        "repeat 17\nop\nend",
        "repeat 2\nshell foo\nend",
        "op\nremcirc\nop",
        "repeat 1\nrepeat 1\nrepeat 1\nrepeat 1\nrepeat 1\nop\nend\nend\nend\nend\nend",
    ] {
        assert!(
            simulate(&format!(".control\n{body}\n.endc")).is_err(),
            "{body}"
        );
    }
}

#[test]
fn cancellation_stops_loop_expansion_before_it_finishes() {
    // An unbounded run keeps no count ceiling, so only the cancel flag can
    // end this expansion. Stop it from another thread once it is running.
    let deck = "amp\nv1 in 0 1\nr1 in out 1k\n.control\nrepeat 4000000000\nforeach v 1 2\nlet x = $v\nend\nend\n.endc\n.end\n";
    let cancel = AtomicBool::new(false);
    let mut budget = crate::budget_with(&cancel, Limits::Unbounded);
    let error = std::thread::scope(|scope| {
        scope.spawn(|| {
            std::thread::sleep(std::time::Duration::from_millis(50));
            cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        });
        prepare(deck, &mut budget).err()
    });
    assert_eq!(error.as_deref(), Some("Simulation cancelled."));
}

#[test]
fn measurement_work_is_resource() {
    let flag = AtomicBool::new(false);
    let mut b = new_budget(&flag);
    b.context.running = true;
    assert_eq!(
        measurement_work(1, 2, &mut b).unwrap_err(),
        "Control vector work limit exceeded"
    );
    assert!(matches!(
        b.context.fatal,
        Some(Stop::Resource { requested: 2, .. })
    ));
}

#[test]
fn prepared_transient_rebinds_model_geometry_and_temperature() {
    let deck = "inverter
.param width=2u
vdd v 0 3
vin g 0 pulse(0 2 1n 1n 1n 4n 10n)
r1 v out 10k
m1 out g 0 0 nm w={width} l=1u
.model nm nmos(level=1 kp=100u vto=0.6 tox=10n)
c1 out 0 1p
.save v(out)
.tran 0.2n 10n
";
    let controls = ".control
run
altermod @nm[kp]=200u
run
set temp=80
run
reset
run
alterparam width=3u
reset
run
.endc
.end";
    let cancel = AtomicBool::new(false);
    let (plots, _) = run(&format!("{deck}{controls}"), &cancel).unwrap();
    let edited = deck.replace("kp=100u", "kp=200u");
    let cases = [
        deck.to_owned(),
        edited.clone(),
        format!("{edited}.temp 80\n"),
        deck.to_owned(),
        deck.replace("width=2u", "width=3u"),
    ];
    assert_eq!(plots.len(), cases.len());
    // ngspice 47, v(out) at 10 ns for each independently bound deck.
    let final_volts = [
        2.513914548,
        2.027829127,
        2.176462920,
        2.513914548,
        2.270871837,
    ];
    for (i, case) in cases.iter().enumerate() {
        let (expected, _) = run(&format!("{case}.end"), &cancel).unwrap();
        assert_eq!(plots[i].x, expected[0].x);
        assert_eq!(plots[i].traces, expected[0].traces);
        let last = trace(&plots[i], "v(out)").last().unwrap();
        assert!((last - final_volts[i]).abs() < 1e-8, "case {i}: {last}");
        if matches!(i, 1 | 2 | 4) {
            assert_ne!(plots[i].traces, plots[0].traces);
        }
    }
}
