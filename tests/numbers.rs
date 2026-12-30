//! How a number next to a parameter is read. Every expected value was read from
//! ngspice 47.

use std::sync::atomic::AtomicBool;
use tokito_spice::{run, Plot};

const PARAMS: &str = "t\n.param k=5 _a=5\n.func f(z)={1e + z}\n";

fn plots(deck: &str) -> Result<Vec<Plot>, String> {
    run(deck, &AtomicBool::new(false)).map(|(plots, _)| plots)
}

/// `v(out)` at the operating point, or `None` when the deck is rejected.
fn out(cards: &str) -> Option<f64> {
    let plots = plots(&format!("{PARAMS}{cards}\nr1 out 0 1k\n.op\n.end\n")).ok()?;
    let trace = plots[0].traces.iter().find(|t| t.name == "v(out)").unwrap();
    Some(trace.values[0])
}

/// The last measurement of a short transient in which `v(vp)` and `m1` are 1.
fn measured(card: &str) -> Option<f64> {
    let deck = format!(
        "{PARAMS}v1 vp 0 pulse(0 1 0 1n 1n 1 2)\nr1 vp 0 1k\n.tran 1u 10u\n\
         .meas tran m1 find v(vp) at=5u\n.meas tran res {card}\n.end\n"
    );
    let plots = plots(&deck).ok()?;
    let last = plots.last()?;
    let trace = last.traces.iter().find(|t| t.name == "res")?;
    Some(trace.values[0])
}

#[track_caller]
fn same(text: &str, got: Option<f64>, want: Option<f64>) {
    let equal = match (got, want) {
        (Some(a), Some(b)) => (a - b).abs() <= 1e-9 * b.abs(),
        (a, b) => a.is_none() && b.is_none(),
    };
    assert!(equal, "{text}: {got:?} instead of {want:?}");
}

#[test]
fn conditions_keep_their_spaces() {
    for (condition, want) in [
        ("1e + k == 6", Some(1.)),
        ("1e+k == 1000", Some(1.)),
        ("1e + 3 == 4", Some(1.)),
        ("1e+3 == 1000", Some(1.)),
        ("(1e + k)*2 == 12", Some(1.)),
        ("f(5) == 100000", Some(1.)),
        ("1e+ 3 == 1000", None),
    ] {
        let first = format!(".if ({condition})\nv1 out 0 1\n.else\nv1 out 0 2\n.endif");
        same(condition, out(&first), want);
        let second = format!(
            ".if (0)\nv1 out 0 3\n.elseif ({condition})\nv1 out 0 1\n.else\nv1 out 0 2\n.endif"
        );
        same(condition, out(&second), want);
    }
}

#[test]
fn a_substituted_value_does_not_extend_a_number() {
    for text in [
        "1e+{k}", "1d+{k}", "1e-{k}", "1e+'k'", "1e+_a", "1{k}", "1e+3{k}", "{k}{k}", "{1_a}",
        "{k}k", "{k}1",
    ] {
        same(text, out(&format!("b1 out 0 v={text}")), None);
    }
    same("1e + {k}", out("b1 out 0 v=1e + {k}"), Some(6.));
    same("2*{k}", out("b1 out 0 v=2*{k}"), Some(10.));
}

#[test]
fn parameters_count_underscores_and_brackets_as_unit_letters() {
    for (text, want) in [
        ("{1e+_a}", 1.),
        ("{1_a}", 1.),
        ("{2_a+k}", 7.),
        ("{1k_a*2}", 2e3),
        ("{1[a]}", 1.),
        ("{1e+_}", 1.),
    ] {
        same(text, out(&format!("v1 out 0 {text}")), Some(want));
    }
    same("{1_a5}", out("v1 out 0 {1_a5}"), None);
}

#[test]
fn measured_expressions_are_closed_up() {
    for (card, want) in [
        ("param='1e + k'", Some(1e3)),
        ("param='1e+ k'", Some(1e3)),
        ("param={1e + k}", Some(1e3)),
        ("param='1e + 3'", Some(1e3)),
        ("param='1e+_a'", Some(1.)),
        ("param='k + 1e + 2'", Some(105.)),
        ("param='m1 + k'", Some(6.)),
        ("param='1e + m1'", None),
        ("find par('1d3+v(vp)') at=5u", Some(1001.)),
        ("find par('1e +2*v(vp)') at=5u", Some(100.)),
        ("when par('1e + 2*v(vp)')=50", Some(5e-10)),
        (
            "when v(vp)=par('1e - 2*v(vp) + 0.5')",
            Some(0.5 / 0.99 * 1e-9),
        ),
    ] {
        same(card, measured(card), want);
    }
    // Spaces before the `=` once shifted the split and panicked.
    measured("param(    )='1'");
    measured("param='1' (a + b + c + d)=1");
}

#[test]
fn source_keywords_are_not_node_names() {
    let deck = |card: &str, node: &str| format!("v1 in 0 1\nr0 {node} 0 1\n{card}");
    for letter in ["e", "g"] {
        for word in ["value", "table"] {
            for card in [
                format!("{word} 0 in 0 2"),
                format!("out {word} in 0 2"),
                format!("out 0 {word} 0 2"),
                format!("out 0 in {word} 2"),
                format!("out 0 in 0 {word}"),
            ] {
                let card = format!("{letter}1 {card}");
                same(&card, out(&deck(&card, word)), None);
            }
        }
        let card = format!("{letter}1 out 0 poly 0 2");
        same(&card, out(&deck(&card, "poly")), Some(0.));
        let inside =
            format!("v1 in 0 1\nx1 in out s\n.subckt s in out\nr0 poly 0 1\n{card}\n.ends");
        same(&inside, out(&inside), None);
        for word in ["value", "table"] {
            for card in [
                format!("{word} 0 in 0 2"),
                format!("out {word} in 0 2"),
                format!("out 0 in {word} 2"),
            ] {
                let inside = format!(
                    "v1 in 0 1\nx1 in out s\n.subckt s in out\nr0 {word} 0 1\n{letter}1 {card}\n.ends"
                );
                same(&inside, out(&inside), None);
            }
            for gain in [
                word.to_string(),
                format!("{{{word}}}"),
                format!("{{ {word} }}"),
                format!("' {word} '"),
                format!("{{1+{word}}}"),
                format!("{{{word}==2}}"),
                format!("' {word}!=0 ? 2 : 1 '"),
                format!("{{1<=2 ? {word} : 0}}"),
            ] {
                let card = format!(".param {word}=2\nv1 in 0 1\n{letter}1 out 0 in 0 {gain}");
                same(&card, out(&card), None);
            }
            for name in [format!(".{word}"), format!("-{word}")] {
                let card = format!("v1 in 0 1\n{letter}{name} out 0 in 0 2");
                same(&card, out(&card), None);
                let inside = format!(
                    "v1 in 0 1\nx1 in out s\n.subckt s in out\n{letter}{name} out 0 in 0 2\n.ends"
                );
                same(&inside, out(&inside), None);
            }
            let card = "v1 in 0 1\ne1 out 0 in 0 {1<=2 ? 2 : 0}";
            same(card, out(card), Some(2.));
            let card = format!(
                "v1 in 0 1\nx.{word} in out s\n.subckt s in out\n{letter}1 out 0 in 0 2\nr1 out 0 1\n.ends"
            );
            let gain = if letter == "e" { 2. } else { -2000. / 1001. };
            same(&card, out(&card), Some(gain));
            let card = format!(".param my{word}=2\nv1 in 0 1\ne1 out 0 in 0 {{my{word}}}");
            same(&card, out(&card), Some(2.));
        }
    }
}
