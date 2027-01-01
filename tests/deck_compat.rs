//! Cards ngspice 47 reads with a warning, or in a form Tokito once refused.
//! Every expected value was read from ngspice 47.

use std::sync::atomic::AtomicBool;
use tokito_spice::{run, Plot};

fn sim(deck: &str) -> (Vec<Plot>, String) {
    run(deck, &AtomicBool::new(false)).unwrap_or_else(|e| panic!("{e}\n{deck}"))
}

#[track_caller]
fn values(plot: &Plot, expected: &[(&str, f64)]) {
    for (name, want) in expected {
        let t = plot.traces.iter().find(|t| t.name == *name);
        let got = t.unwrap_or_else(|| panic!("no {name}")).values[0];
        let close = (got - want).abs() <= 1e-4 * want.abs().max(1e-6);
        assert!(close, "{name} = {got}, not {want}");
    }
}

#[test]
fn current_of_any_device_in_an_expression() {
    let (plots, _) = sim("i of devices
v1 1 0 2
r1 1 2 1k
r2 2 0 1k
d1 1 3 dd
r3 3 0 1k
.model dd d
b1 4 0 v=1000*i(r1)+i(d1)*1k
x1 1 5 s
r5 5 0 1k
.subckt s a b
r1 a b 3k
b1 q 0 v=1k*i( r1 )
r9 q 0 1
.ends
e1 6 0 1 0 2
r6 6 0 1k
b2 7 0 v=i(e1)*1k
.op
.end
");
    values(
        &plots[0],
        &[
            ("v(4)", 2.3373463186211048),
            ("v(1_vmeas_0)", 2.),
            ("v(x1.a_vmeas_2)", 2.),
            ("v(x1.q)", 0.5),
            ("v(7)", -4.),
            ("i(v_r1)", 0.001),
            ("i(v_d1)", 0.0013373463186211049),
            ("i(v.x1.v_r1)", 0.0005),
        ],
    );
    assert!(!plots[0].traces.iter().any(|t| t.name.contains("v_e1")));
}

#[test]
fn malformed_nested_current_probes_return_an_error() {
    for (device, outer, expression) in [
        ("r1", "i(r1", "i(i(r1))"),
        ("rload", "i(i(rload", "i(i(i(rload)))"),
    ] {
        let deck = format!(
            "nested current probes\nv1 a 0 2\n{device} a 0 1k\n{outer} a 0 0\nb1 b 0 v={expression}\n.op\n.end\n"
        );
        assert!(run(&deck, &AtomicBool::new(false)).is_err(), "{expression}");
    }
}

#[test]
fn sibling_current_probes_in_grouped_expressions() {
    let (plots, _) = sim(
        "sibling current probes\nv1 a 0 2\nr1 a 0 1k\nr2 a 0 2k\nb1 b 0 v=1k*(i( r1 )+2*i(r2))\n.op\n.end\n",
    );
    values(
        &plots[0],
        &[("v(b)", 4.), ("i(v_r1)", 0.002), ("i(v_r2)", 0.001)],
    );
}

#[test]
fn unknown_model_parameters_are_named_and_ignored() {
    let (plots, log) = sim("model cards
v1 1 0 5
r1 1 2 1k
a1 2 3 g1
.model g1 gain(gain=2 nonsense=4)
r3 3 0 1k
d1 2 0 dm
.model dm d(is=1e-14 roff=5 vfwd=0.7)
q1 1 2 4 qm
r4 4 0 1k
.model qm npn(bf=50 bogus=3)
.op
.end
");
    values(
        &plots[0],
        &[
            ("v(2)", 0.6928852396343567),
            ("v(3)", 1.3857704792687133),
            ("v(4)", 0.020153538774281037),
        ],
    );
    for key in ["nonsense", "roff", "vfwd", "bogus"] {
        let warning = format!("unrecognized parameter {key} is ignored");
        assert!(log.contains(&warning), "{key}: {log}");
    }
}

#[test]
fn initial_conditions_inside_a_subcircuit() {
    for uic in ["", " uic"] {
        let (plots, _) = sim(&format!(
            "ic in subckt
.subckt s a count 10
.ic v(a)=2 v(m)=1
r1 a m 1k
c1 m 0 1u
.ends s count 10
x1 o 0 0 s
r2 o 0 1k
c2 o 0 1u
.tran 1u 10u{uic}
.meas tran p find v(o) at=5u
.meas tran q find v(x1.m) at=5u
.end
"
        ));
        values(plots.last().unwrap(), &[("p", 1.98509), ("q", 1.00495)]);
    }
}

#[test]
fn table_points_and_model_cards_need_no_balanced_parentheses() {
    let (plots, _) = sim("table parens
v1 a 0 2
g1 0 b TABLE {V(a,0)} ((-1,-1n)(0,0)(3.4k,1n))(3.5k,1))
r1 b 0 rm 1e12
.model rm r tc1=0 )
g2 0 c TABLE {V(a,0)} ((-3.5k,-1)((-3.4k,-1n)(0,0)(1,1n))
r2 c 0 1e12
g3 0 d TABLE {V(a,0)} = (-1,-1)(0,0)(4,1))
r3 d 0 1
.op
.end
");
    values(
        &plots[0],
        &[("v(b)", 0.5882353), ("v(c)", 1e3), ("v(d)", 0.5)],
    );
}

#[test]
fn faulty_output_cards_do_not_stop_the_run() {
    let (plots, log) = sim("outputs
v1 1 0 1
r1 1 0 1
.probe i(xyz) i(r1) i(r1:9) p(q) hh) i(())
.op
.print pz all
.print op v(9)
.print dc v(1)
.save i(r9)
.meas tran t max v(1)
.ic v(nix)=3
.endc
.end
");
    values(&plots[0], &[("i(r1)", 1.)]);
    for part in [
        "xyz", "hh)", "no .pz", "`9`", "No .dc", "r9", "nix", ".endc",
    ] {
        assert!(log.contains(part), "{part} missing in {log}");
    }
}

#[test]
fn every_family_ignores_model_keys_ngspice_does_not_know() {
    for (kind, level, pins) in [
        ("npn", "4", "1 2 0"),
        ("npn", "8", "1 2 0"),
        ("nhfet", "5", "1 2 0"),
        ("nhfet", "6", "1 2 0"),
        ("nmos", "4", "1 2 0 0"),
        ("nmos", "5", "1 2 0 0"),
        ("nmos", "8", "1 2 0 0"),
        ("nmos", "54", "1 2 0 0"),
        ("nmos", "55", "1 2 0 0"),
        ("nmos", "58", "1 2 0 0"),
        ("nmos", "68", "1 2 0 0"),
        ("nmos", "73", "1 2 0 0"),
    ] {
        let letter = match kind {
            "npn" => 'q',
            "nhfet" => 'z',
            _ => 'm',
        };
        let size = match (letter, level) {
            ('q', _) => "",
            (_, "73") => "l=5u w=10u",
            _ => "l=1u w=10u",
        };
        let needed = match level {
            "4" if letter == 'm' => " vfb=-.8 phi=.7 k1=.6 muz=500 tox=.02 vdd=5",
            "5" if letter == 'm' => " vfb=-.8 phi=.7 k1=.6 mu0=500 tox=.02 vdd=5 vgg=5 vbb=5",
            _ => "",
        };
        let deck = |key: &str| {
            format!(
                "unknown model key
v1 1 0 .5
v2 2 0 .1
{letter}1 {pins} dev {size}
.model dev {kind}(level={level}{needed}{key})
.op
.end
"
            )
        };
        let (plain, _) = sim(&deck(""));
        let (extra, log) = sim(&deck(" zork=3"));
        let solution = |plots: &[Plot]| -> Vec<Vec<f64>> {
            plots[0].traces.iter().map(|t| t.values.clone()).collect()
        };
        assert_eq!(solution(&plain), solution(&extra), "{kind} {level}");
        assert!(
            log.contains("unrecognized parameter zork is ignored"),
            "{kind} {level}: {log}"
        );
    }
}

#[test]
fn other_cards_inside_a_subcircuit() {
    let deck = |card: &str| {
        format!(
            "cards in a subcircuit\nv1 1 0 1\nx1 1 2 s\nx2 2 0 s\n\
             .subckt s a b\nr1 a b 1k\n{card}\n.ends\n.op\n.end\n"
        )
    };
    // ngspice copies an analysis to every instance and runs each copy.
    let (plots, _) = sim(&deck(".dc v1 0 1 0.5"));
    let sweeps = plots.iter().filter(|p| p.x.len() == 3).count();
    assert_eq!((plots.len(), sweeps), (3, 2));
    let (plots, _) = sim(&deck(".temp 50"));
    values(&plots[0], &[("v(2)", 0.5)]);
    // The temperature of an instance also reaches `temper` outside it.
    let (plots, _) = sim(
        "nested temperature\nv1 1 0 1\nr1 1 0 r={1k*(1+0.01*(temper-27))}\nx1 1 0 s hot=60\n\
         .subckt s a b hot=1\nr9 a b 1meg\n.temp {hot+40}\n.ends\n.op\n.end\n",
    );
    values(&plots[0], &[("i(v1)", -5.790_346_820_809_249e-4)]);
    let (_, log) = sim(&deck(".probe i(r1)"));
    assert!(log.contains(".probe card in a subcircuit"), "{log}");
}

#[test]
fn many_measured_currents_are_found_quickly() {
    use std::fmt::Write;
    let mut deck = String::from("many currents\nv1 1 0 1\n");
    for i in 0..1000 {
        let _ = writeln!(deck, "r{i} 1 0 1k");
    }
    for block in 0..50 {
        let sum: Vec<_> = (0..1000).map(|i| format!("i(r{i})")).collect();
        let rows: Vec<_> = sum.chunks(100).map(|row| row.join("+")).collect();
        let _ = writeln!(deck, "b{block} b{block} 0 v={}", rows.join("\n++"));
    }
    deck.push_str(".foo\n.end\n");
    let start = std::time::Instant::now();
    let error = run(&deck, &AtomicBool::new(false)).unwrap_err();
    assert!(error.contains(".foo"), "{error}");
    assert!(start.elapsed().as_secs() < 5, "{:?}", start.elapsed());
}
