//! `m=` on a subcircuit instance.
use super::{scopes, tokenize, Card};
use std::collections::{BTreeMap, BTreeSet};

/// Gives a subcircuit that is instantiated with `m=` a parameter `m`, and
/// passes it to every device in it that can be multiplied. As in ngspice, cards
/// are visited in deck order and an `m=` already on a device is
/// superseded.
pub(super) fn install(cards: &mut [Card], warnings: &mut Vec<String>) {
    let scopes = scopes(cards);
    let mut definitions = BTreeMap::new();
    // Scopes with a parameter `m` of their own.
    let mut parameter = BTreeSet::new();
    for (i, card) in cards.iter().enumerate() {
        let mut words = card.text.split_ascii_whitespace();
        match words.next() {
            Some(".subckt") => {
                if let Some(name) = words.next() {
                    definitions.insert((scopes[i], name.to_string()), i);
                }
                if assigns(&card.text) {
                    parameter.insert(i + 1);
                }
            }
            Some(".param") if assigns(&card.text) => {
                parameter.insert(scopes[i]);
            }
            _ => (),
        }
    }
    // The definition that an X card names, from its own scope outwards.
    let called = |at: usize, text: &str| {
        let name = target(text)?;
        let mut scope = scopes[at];
        loop {
            if let Some(&found) = definitions.get(&(scope, name.clone())) {
                return Some(found);
            }
            scope = scopes[scope.checked_sub(1)?];
        }
    };
    for at in 0..cards.len() {
        if !cards[at].text.starts_with('x') || !assigns(&cards[at].text) {
            continue;
        }
        let Some(definition) = called(at, &cards[at].text) else {
            continue;
        };
        let body = definition + 1;
        if !parameter.insert(body) {
            continue;
        }
        cards[definition].text.push_str(" m=1");
        // Like ngspice, stop at the first `.ends`, also when it closes a nested
        // definition. The devices after it stay as they are.
        let end = cards[body..]
            .iter()
            .position(|card| card.text.starts_with(".ends"))
            .map_or(cards.len(), |k| body + k);
        // A definition before it is multiplied too, unless it has its own `m`.
        for k in body..end {
            if !cards[k].text.starts_with(".subckt") || !parameter.insert(k + 1) {
                continue;
            }
            cards[k].text.push_str(" m=1");
            for (at, card) in cards.iter_mut().enumerate() {
                let plain = card.text.starts_with('x') && !assigns(&card.text);
                if scopes[at] == body && plain && called(at, &card.text) == Some(k) {
                    card.text.push_str(" m={m}");
                }
            }
        }
        for card in &mut cards[body..end] {
            if !takes_multiplier(&card.text) {
                continue;
            }
            if assigns(&card.text) {
                warnings.push(format!(
                    "Line {}: the multiplier of the enclosing subcircuit replaces `m`",
                    card.line
                ));
            }
            card.text.push_str(" m={m}");
        }
    }
}

fn assigns(text: &str) -> bool {
    tokenize(text).is_ok_and(|t| t.iter().any(|t| t.starts_with("m=")))
}

/// The subcircuit name of an X card.
fn target(text: &str) -> Option<String> {
    let toks = tokenize(text).ok()?;
    let stop = toks
        .iter()
        .position(|t| t.starts_with("params:") || t.contains('='))
        .unwrap_or(toks.len());
    (stop > 1).then(|| toks[stop - 1].clone())
}

fn takes_multiplier(text: &str) -> bool {
    match text.as_bytes()[0] {
        b'b' => !text
            .split_ascii_whitespace()
            .nth(3)
            .is_some_and(|kind| kind.starts_with('v')),
        c => c.is_ascii_alphabetic() && !b"vehaknopstuwy".contains(&c),
    }
}
