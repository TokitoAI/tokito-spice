//! `i(device)` in expressions for devices without a branch of their own.
use super::{Budget, Card};
use std::collections::{BTreeMap, BTreeSet};

/// Rewrites `i(name)` to `i(v_name)` and puts a zero volt source `v_name` in
/// series with the first node of `name`, in the same scope. Voltage sources
/// and linear E and H sources already have a branch and stay as they are.
pub(super) fn install(cards: &mut Vec<Card>, budget: &mut Budget<'_>) -> Result<(), String> {
    let scopes = super::scopes(cards);
    let mut devices = BTreeMap::new();
    for (i, (card, scope)) in cards.iter().zip(&scopes).enumerate() {
        let name = card.text.split_ascii_whitespace().next().unwrap_or("");
        devices.entry((*scope, name.to_string())).or_insert(i);
    }
    let mut probes: Vec<Option<String>> = vec![None; cards.len()];
    let mut serial = 0;
    for at in 0..cards.len() {
        if cards[at].text.starts_with('.') {
            continue;
        }
        budget.tick(1 + cards[at].text.len())?;
        let mut measured = BTreeSet::new();
        for name in requests(&cards[at].text) {
            let request = (scopes[at], name);
            let device = devices.get(&request).copied();
            let Some(device) = device.filter(|&d| !has_branch(&cards[d].text)) else {
                continue;
            };
            let name = request.1;
            if probes[device].is_none() {
                let nodes = cards[device].text[name.len()..].trim_start();
                let (node, rest) = nodes.split_once(' ').unwrap_or((nodes, ""));
                let inner = format!("{node}_vmeas_{serial}");
                probes[device] = Some(format!("v_{name} {node} {inner} 0"));
                cards[device].text = format!("{name} {inner} {rest}");
            }
            serial += 1;
            measured.insert(name);
        }
        if !measured.is_empty() {
            cards[at].text = rename(&cards[at].text, &measured);
        }
    }
    let mut out = Vec::with_capacity(cards.len());
    for (card, probe) in cards.drain(..).zip(probes) {
        let line = card.line;
        out.push(card);
        out.extend(probe.map(|text| Card { line, text }));
    }
    *cards = out;
    Ok(())
}

fn has_branch(text: &str) -> bool {
    let linear = !text.contains('=')
        && !text
            .split_ascii_whitespace()
            .nth(3)
            .is_some_and(|w| w.starts_with("poly"));
    text.starts_with('v') || text.starts_with(['e', 'h']) && linear
}

/// Byte ranges of the names in `i(name)`.
fn places(text: &str) -> Vec<std::ops::Range<usize>> {
    let mut found = Vec::new();
    for (i, _) in text.match_indices("i(") {
        let before = text.as_bytes()[..i].last().copied().unwrap_or(b'i');
        let starts = b" +-*/()<>?:|&^!%\\{='".contains(&before)
            && !(before == b'%' && text.starts_with('a'));
        if !starts {
            continue;
        }
        let start = i + 2;
        let argument = &text[start..];
        // An opening parenthesis makes this argument invalid. Skipping it
        // keeps the name ranges disjoint while still scanning inner probes.
        if let Some(end) = argument
            .find(['(', ')'])
            .filter(|&end| argument.as_bytes()[end] == b')')
        {
            found.push(start..start + end);
        }
    }
    found
}

fn requests(text: &str) -> Vec<String> {
    places(text)
        .into_iter()
        .map(|r| text[r].trim().to_string())
        .filter(|n| !n.is_empty() && !n.starts_with('v'))
        .collect()
}

fn rename(text: &str, measured: &BTreeSet<String>) -> String {
    let mut out = String::new();
    let mut from = 0;
    for r in places(text) {
        let name = text[r.clone()].trim();
        if measured.contains(name) {
            out.push_str(&text[from..r.start]);
            out.push_str("v_");
            out.push_str(name);
            from = r.end;
        }
    }
    out + &text[from..]
}
