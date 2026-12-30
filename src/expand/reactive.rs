//! Capacitors and inductors whose value depends on the solution.
use super::{behaves, split_trailing_params, take_tokens, Card};

/// Replaces `C n1 n2 c={expression}`, `C n1 n2 q={expression}` and
/// `L n1 n2 l={expression}` by the linear elements and the behavioural source
/// that ngspice uses for them.
pub(super) fn install(cards: &mut Vec<Card>, warnings: &mut Vec<String>) {
    let mut out = Vec::with_capacity(cards.len());
    for card in cards.drain(..) {
        match lower(&card, warnings) {
            Some(texts) => out.extend(texts.into_iter().map(|text| Card {
                line: card.line,
                text,
            })),
            None => out.push(card),
        }
    }
    *cards = out;
}

fn lower(card: &Card, warnings: &mut Vec<String>) -> Option<Vec<String>> {
    let letter = card.text.chars().next().filter(|c| "cl".contains(*c))?;
    let (head, rest) = take_tokens(&card.text, 3).ok()?;
    let rest = rest.trim_start();
    let keyed = |key: char| {
        let rest = rest.strip_prefix(key)?.trim_start().strip_prefix('=')?;
        (!rest.starts_with('=')).then_some(rest)
    };
    let charge = (letter == 'c').then(|| keyed('q')).flatten();
    let bare = Some(rest).filter(|r| r.starts_with(['{', '\'']));
    let (value, tail) = split_trailing_params(charge.or_else(|| keyed(letter)).or(bare)?);
    if charge.is_none() && !behaves(value) {
        return None;
    }
    let (mut m, mut drift) = ("1", String::new());
    let mut words = Vec::new();
    let assignments = super::tokenize(tail).ok()?;
    for word in &assignments {
        match word.split_once('=') {
            Some(("m", v)) => m = v.trim_matches(['{', '}', '\'']),
            Some(("tc1" | "tc2", _)) => drift += &format!(" {word}"),
            _ => words.push(word.as_str()),
        }
    }
    if !words.is_empty() {
        warnings.push(format!(
            "Line {}: `{}` is ignored on {}, whose value is an expression",
            card.line,
            words.join(" "),
            head[0]
        ));
    }
    let value = value
        .trim()
        .trim_start_matches(['{', '\''])
        .trim_end_matches(['}', '\'']);
    let (name, a, b) = (&head[0], &head[1], &head[2]);
    Some(if letter == 'l' {
        // A unit inductor carries the current and gives its derivative.
        vec![
            format!("f{name} {name}_int2 0 b{name} -1"),
            format!("l{name} {name}_int2 0 1"),
            format!("b{name} {b} {a} v={{v({name}_int2)*({value})/({m})}}{drift}"),
        ]
    } else if charge.is_some() {
        vec![
            format!("g{name} {a} {b} {name}_int1 0 {{{m}}}"),
            format!("l{name} {name}_int1 0 1"),
            format!("b{name} 0 {name}_int1 i={{{value}}}{drift} reciproctc=1"),
        ]
    } else {
        // A unit capacitor on a copy of the voltage gives its derivative.
        vec![
            format!("g{name} {name}_int1 0 {b} {a} {{({m})*1e9}}"),
            format!("r{name} {name}_int1 0 1e-9"),
            format!("c{name} {name}_int1 {name}_int2 1e-6"),
            format!("vcurrmeas{name} {name}_int2 0 0"),
            format!("r{name}par {b} {a} 1e15"),
            format!("b{name} {a} {b} i={{1e6*i(vcurrmeas{name})*({value})}}{drift} reciproctc=1"),
        ]
    })
}
