//! Deck preprocessor: comments, continuations, `.param`, `.func`, `.if`, `.global`,
//! `.subckt` flattening and expression substitution.
//!
//! The result is a flat list of lower-case logical lines (title and `.end` removed) in which
//! every `{...}` / `'...'` / bare parameter has been replaced by a number, every subcircuit
//! instance has been replaced by its devices, and every `.model` card has been hoisted to the
//! front (order of everything else is preserved).
//!
//! Naming follows ngspice's `listing expand`: device `r1` inside instance `x1` becomes
//! `r.x1.r1` (so `i(v.x1.vs)` works), internal node `n` becomes `x1.n`, nested instances give
//! `x1.x2.n`, `gnd` is ground, `.global` nodes are never prefixed, and a model `m` declared
//! inside `x1` is emitted per instance as `x1:m` (`x1:x2:m` when nested). Differences from
//! ngspice that cannot change results: models of nested instances use `:` throughout where
//! ngspice mixes `.` and `:`, and devices inside locally defined `.subckt`s are named
//! `d.x1.xn.d9` where ngspice prints `d.x1.d.xn.d9`.
//!
//! Scoping: parameters and `.func` definitions are dynamic (a callee sees its callers'
//! parameters, which is how ngspice's symbol stack behaves and what nested decks rely on);
//! subcircuit definitions and models are lexical. Overrides on an `X` card are evaluated in
//! the caller's scope; header defaults and body `.param`s in the instance's scope, lazily, so
//! forward references work and cycles are reported.
//!
//! Deliberate deviations from ngspice (all refusals or strictly more precise results):
//! redefining a parameter, function, model, subcircuit or device is an error;
//! `laplace`, `.include`, `.lib`, `.control` and unknown directives or
//! device letters are refused; random functions require a local parameter stream; `.param`, `.func`, `.subckt` and
//! `.global` inside `.if` are refused; text glued to `{...}` (`{q}e-14`) is refused where
//! ngspice silently splits it; `inline comments` (`;`, ` $`, `//`) are removed as ngspice does.
//!
//! `.meas` / `.measure` cards are passed on (see `measure.rs`): vector names and `par(..)` /
//! `param=..` expressions stay verbatim, `{..}` groups and parameters after `=` become numbers.
//!
//! Work is bounded: input size and lines, 32 KiB per logical line, 8 MiB expanded text,
//! 4096 devices, 16384 instances, nesting depth 32, parameter chains of 128, `.func`
//! expansion depth and size, 150k evaluations and 16 MiB of rescanned text.
use crate::{behavior, expr, expr::Numbers, Budget, Limits};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;

const MAX_DECK_BYTES: usize = 1 << 20;
const MAX_PHYSICAL_LINES: usize = 20_000;
const MAX_LOGICAL_BYTES: usize = 32_768;
const MAX_EXPANDED_BYTES: usize = 8 << 20;
const MAX_DEVICES: usize = 4096;
const MAX_INSTANCES: usize = 16_384;
const MAX_CARDS_PROCESSED: usize = 400_000;
const MAX_EVALUATIONS: usize = 150_000;
const MAX_SCANNED_BYTES: usize = 16 << 20;
const MAX_NESTING: usize = 32;
const MAX_IF_DEPTH: usize = 32;
const MAX_PARAM_CHAIN: usize = 128;
const MAX_FUNC_DEPTH: usize = 32;
const MAX_EXPR_BYTES: usize = 32_768;
const MAX_NAME_BYTES: usize = 256;

#[derive(Debug, Clone)]
struct Card {
    line: usize,
    text: String,
}

struct Func {
    args: Vec<String>,
    body: String,
}

#[derive(Default)]
struct Def {
    name: String,
    ports: Vec<String>,
    header: Vec<(String, String)>,
    params: Vec<(String, String)>,
    funcs: BTreeMap<String, Func>,
    models: BTreeSet<String>,
    mos_families: BTreeSet<String>,
    children: BTreeMap<String, usize>,
    parent: Option<usize>,
    body: Vec<Card>,
}

enum PState {
    Literal(String),
    Pending(String),
    Active,
    Done(f64),
}

struct Frame {
    def: usize,
    path: String,
    ports: HashMap<String, String>,
    params: HashMap<String, PState>,
}

#[cfg(test)]
pub(crate) fn expand<'a>(
    deck: &str,
    budget: &'a mut Budget<'_>,
    stream: Option<&'a mut crate::variation::Stream>,
) -> Result<Vec<String>, String> {
    let template = Template::new(deck, budget)?;
    template
        .bind(budget, stream, Some(27.))
        .map(|(lines, _)| lines)
}

mod currents;
mod instruments;
mod multiplicity;
mod reactive;

/// The subcircuit definition around each card: the index of its `.subckt` card
/// plus one, or 0 at the top level.
fn scopes(cards: &[Card]) -> Vec<usize> {
    let mut open = vec![0];
    let mut out = Vec::with_capacity(cards.len());
    for (i, card) in cards.iter().enumerate() {
        out.push(open[open.len() - 1]);
        match first_word(&card.text) {
            ".subckt" => open.push(i + 1),
            ".ends" if open.len() > 1 => {
                open.pop();
            }
            _ => (),
        }
    }
    out
}

/// Keep the lexical definitions for a DC sweep. Rebinding creates fresh
/// parameter frames, including overrides on nested subcircuit instances.
pub(super) struct Template {
    pub(super) changes: Vec<crate::control::Change>,
    edits: BTreeMap<usize, BTreeMap<String, f64>>,
    pub(super) warnings: Vec<String>,
    pub(super) instruments: instruments::Instruments,
    defs: Vec<Def>,
    globals: BTreeSet<String>,
}

impl Template {
    pub(super) fn new(deck: &str, budget: &mut Budget<'_>) -> Result<Self, String> {
        budget.tick(1)?;
        let mut cards = logical_cards(deck, budget)?;
        let mut warnings = Vec::new();
        let instruments = instruments::install(&mut cards, budget, &mut warnings)?;
        multiplicity::install(&mut cards, &mut warnings);
        currents::install(&mut cards, budget)?;
        reactive::install(&mut cards, &mut warnings);
        let mut globals = BTreeSet::new();
        let defs = structure(cards, &mut globals, &mut warnings, budget.limits)?;
        unknown_arguments(&defs, &mut warnings);
        Ok(Self {
            defs,
            globals,
            instruments,
            changes: Vec::new(),
            edits: BTreeMap::new(),
            warnings,
        })
    }

    /// Resolve parameter edits against the original lexical definitions,
    /// before lazy parameter evaluation and before flattening any X cards.
    pub(super) fn configure(
        &mut self,
        state: &crate::control::State,
        b: &mut Budget<'_>,
    ) -> Result<(), String> {
        self.changes.clone_from(&state.changes);
        self.edits.clear();
        for edit in &state.parameters {
            b.tick(self.defs.len())?;
            let fail = |what: &str| format!("Line {}: alterparam {what} {}", edit.line, edit.name);
            let id = if let Some(scope) = &edit.scope {
                let mut ids = self
                    .defs
                    .iter()
                    .enumerate()
                    .skip(1)
                    .filter(|(_, d)| d.name == *scope);
                let (id, _) = ids.next().ok_or_else(|| fail("unknown subcircuit for"))?;
                if ids.next().is_some() {
                    return Err(fail("ambiguous subcircuit for"));
                }
                id
            } else {
                0
            };
            let def = &self.defs[id];
            b.tick(def.header.len() + def.params.len())?;
            if !def
                .header
                .iter()
                .chain(&def.params)
                .any(|(name, _)| name == &edit.name)
            {
                return Err(fail("unknown parameter"));
            }
            self.edits
                .entry(id)
                .or_default()
                .insert(edit.name.clone(), edit.value);
        }
        Ok(())
    }
    pub(super) fn bind<'a>(
        &self,
        budget: &'a mut Budget<'_>,
        stream: Option<&'a mut crate::variation::Stream>,
        temperature: Option<f64>,
    ) -> Result<(Vec<String>, bool), String> {
        let defs = &self.defs;
        let mut ex = Expander {
            edits: &self.edits,
            constants: HashMap::new(),
            stream,
            defs,
            globals: &self.globals,
            temperature: temperature.unwrap_or(27.),
            uses_temperature: false,
            frames: Vec::new(),
            budget,
            cards: Vec::new(),
            models: Vec::new(),
            bytes: 0,
            devices: 0,
            instances: 0,
            processed: 0,
            scanned: 0,
            evals: 0,
            instance_paths: HashSet::new(),
            names: HashSet::new(),
            model_names: HashSet::new(),
            param_depth: 0,
            only_settings: temperature.is_none(),
            nested_settings: (defs.iter().skip(1))
                .any(|d| d.body.iter().any(|c| sets(first_word(&c.text)))),
            orders: HashMap::new(),
        };
        ex.frames.push(Frame {
            def: 0,
            path: String::new(),
            ports: HashMap::new(),
            params: defs[0]
                .params
                .iter()
                .map(|(k, v)| (k.clone(), PState::Pending(v.clone())))
                .collect(),
        });
        if let Some(values) = self.edits.get(&0) {
            for (k, v) in values {
                ex.frames[0].params.insert(k.clone(), PState::Done(*v));
            }
        }
        // During the settings pass resolve only dependencies of .temp and
        // .options. Other expressions may be undefined at 27 degrees.
        if temperature.is_some() {
            ex.eager_params(0)?;
        }
        ex.run_body(0)?;
        let mut out = ex.models;
        out.extend(ex.cards);
        if temperature.is_some() {
            for change in &self.changes {
                ex.budget.tick(out.len())?;
                change.apply(&mut out, ex.budget)?;
            }
        }
        Ok((out, ex.uses_temperature))
    }
}

// ---------------------------------------------------------------------------------------
// Physical lines to logical cards
// ---------------------------------------------------------------------------------------

fn strip_comment(line: &str) -> &str {
    let b = line.as_bytes();
    for i in 0..b.len() {
        let hit = match b[i] {
            b';' => true,
            b'$' => i == 0 || b[i - 1].is_ascii_whitespace(),
            b'/' => b.get(i + 1) == Some(&b'/'),
            _ => false,
        };
        if hit {
            return &line[..i];
        }
    }
    line
}

fn first_word(text: &str) -> &str {
    // The opening parenthesis may immediately follow a conditional.
    if text.starts_with(".if(") {
        return ".if";
    }
    if text.starts_with(".elseif(") {
        return ".elseif";
    }
    text.split_ascii_whitespace().next().unwrap_or("")
}

fn logical_cards(deck: &str, budget: &mut Budget<'_>) -> Result<Vec<Card>, String> {
    if budget.limits.exceeds(deck.len(), MAX_DECK_BYTES) {
        return Err("The deck is larger than 1 MiB".into());
    }
    let lines = deck.lines().take(MAX_PHYSICAL_LINES + 1).count();
    if budget.limits.exceeds(lines, MAX_PHYSICAL_LINES) {
        return Err(format!("The deck has more than {MAX_PHYSICAL_LINES} lines"));
    }
    if deck.trim().is_empty() {
        return Err("The deck is empty; the first line must be a title".into());
    }
    let mut cards: Vec<Card> = Vec::new();
    for (index, raw) in deck.lines().enumerate() {
        if index % 512 == 0 {
            budget.tick(1)?;
        }
        let line = index + 1;
        if index == 0 {
            continue; // the title
        }
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('*') {
            continue;
        }
        let body = strip_comment(trimmed).trim();
        // Preserve the four gate selector literals without admitting
        // arbitrary quoted expressions or file paths.
        let gate;
        let body = if let Some((prefix, suffix)) = body.split_once('"').filter(|(p, _)| {
            p.trim_end_matches([' ', '\t', '='])
                .to_ascii_lowercase()
                .ends_with("model")
                && (p.to_ascii_lowercase().contains("multi_input_pwl")
                    || p.starts_with('+')
                        && cards
                            .last()
                            .is_some_and(|c| c.text.contains("multi_input_pwl")))
        }) {
            let (kind, rest) = suffix
                .split_once('"')
                .ok_or_else(|| format!("line {line}: missing gate selector quote"))?;
            if !matches!(
                kind.to_ascii_lowercase().as_str(),
                "and" | "or" | "nand" | "nor"
            ) {
                return Err(format!("line {line}: invalid gate selector"));
            }
            gate = format!("{}={kind}{rest}", prefix.trim_end_matches([' ', '\t', '=']));
            &gate
        } else {
            body
        };
        // A LUT truth table is a bit string, never a numeric expression.
        let lut;
        let body = if let Some((pre, tail)) = body.split_once('"').filter(|(pre, _)| {
            pre.trim_end_matches([' ', '\t', '='])
                .to_ascii_lowercase()
                .ends_with("table_values")
                && (pre.starts_with('+') || pre.to_ascii_lowercase().starts_with(".model "))
        }) {
            let (bits, rest) = tail
                .split_once('"')
                .ok_or_else(|| format!("line {line}: unterminated lookup table"))?;
            if bits.is_empty()
                || !bits
                    .bytes()
                    .all(|b| matches!(b, b'0' | b'1' | b'x' | b'X' | b'z' | b'Z' | b'u' | b'U'))
            {
                return Err(format!("line {line}: invalid LUT bits"));
            }
            lut = format!("{}={bits}{rest}", pre.trim_end_matches([' ', '\t', '=']));
            &lut
        } else {
            body
        };
        // CIDER file names are metadata only. Before ordinary tokenization,
        // discard the entire literal without expanding or resolving its value.
        let redacted;
        let body = if body.matches('"').count() == 2 {
            let (prefix, tail) = body.split_once('"').unwrap();
            let (_, suffix) = tail.split_once('"').unwrap();
            let k = prefix.to_ascii_lowercase();
            if suffix.is_empty() && k.trim().starts_with('d') && k.ends_with(" ic.file=")
                || k.trim() == "+ output rootfile="
                    && (suffix.is_empty() || suffix.starts_with(char::is_whitespace))
                    && cards.last().is_some_and(|p| {
                        matches!(
                            p.text.split_whitespace().nth(2),
                            Some("numd" | "nbjt" | "numbjt")
                        )
                    })
            {
                redacted = format!("{}1{suffix}", k.replace(" ic.file=", " cideric="));
                &redacted
            } else {
                body
            }
        } else {
            body
        };
        let data_line = body.starts_with(['X', 'x'])
            || [".param", ".subckt"].iter().any(|w| {
                body.split_whitespace()
                    .next()
                    .is_some_and(|k| k.eq_ignore_ascii_case(w))
            });
        for c in body.chars() {
            let bad = match c {
                '\t' => None,
                '`' => Some("backticks are not supported".to_string()),
                '"' if !data_line => Some("double quotes are not supported".to_string()),
                c if !c.is_ascii() => Some(format!("non-ASCII character U+{:04X}", c as u32)),
                c if c.is_ascii_control() => Some(format!("control character U+{:04X}", c as u32)),
                _ => None,
            };
            if let Some(why) = bad {
                return Err(format!("line {line}: {why}"));
            }
        }
        if body.is_empty() {
            continue;
        }
        if let Some(more) = body.strip_prefix('+') {
            let prev = cards
                .last_mut()
                .ok_or_else(|| format!("line {line}: `+` continuation with no card to continue"))?;
            if (more.trim_start().starts_with('*')
                || more
                    .split_whitespace()
                    .next()
                    .is_some_and(|word| word.eq_ignore_ascii_case("title")))
                && prev.text.starts_with(".model ")
                && matches!(
                    prev.text.split_whitespace().nth(2),
                    Some("numd" | "numos" | "nbjt" | "numbjt" | "nbjt2")
                )
            {
                continue;
            }
            prev.text.push(' ');
            prev.text
                .push_str(&more.trim().replace('\t', " ").to_ascii_lowercase());
            if budget.limits.exceeds(prev.text.len(), MAX_LOGICAL_BYTES) {
                return Err(format!(
                    "line {}: the statement is longer than {MAX_LOGICAL_BYTES} bytes",
                    prev.line
                ));
            }
        } else {
            cards.push(Card {
                line,
                text: body.replace('\t', " ").to_ascii_lowercase(),
            });
        }
    }
    for card in &mut cards {
        if let Some(text) = loose_parentheses(&card.text) {
            card.text = text;
        }
    }
    if let Some(pos) = cards.iter().position(|c| first_word(&c.text) == ".end") {
        if cards[pos].text != ".end" {
            return Err(format!(
                "line {}: `.end` takes no arguments",
                cards[pos].line
            ));
        }
        if let Some(extra) = cards.get(pos + 1) {
            return Err(format!(
                "line {}: nothing but comments and blank lines may follow `.end`",
                extra.line
            ));
        }
        cards.truncate(pos);
    }
    Ok(cards)
}

// ---------------------------------------------------------------------------------------
// Tokens
// ---------------------------------------------------------------------------------------

/// Parentheses only separate the parameters of a `.model` card and the points
/// of an E or G `TABLE`. ngspice does not count them there, so a card where
/// they do not balance is read without them.
fn loose_parentheses(text: &str) -> Option<String> {
    let from = if first_word(text) == ".model" {
        0
    } else if text.starts_with(['e', 'g']) && text.contains(" table") {
        text.rfind(['}', '\''])? + 1
    } else {
        return None;
    };
    let (mut depth, mut balanced) = (0i32, true);
    let (mut braces, mut quoted) = (0i32, false);
    let mut out = text[..from].to_string();
    for c in text[from..].chars() {
        match c {
            '\'' => quoted = !quoted,
            '{' => braces += 1,
            '}' => braces -= 1,
            '(' | ')' if !quoted && braces == 0 => {
                depth += if c == '(' { 1 } else { -1 };
                balanced &= depth >= 0;
                out.push(' ');
                continue;
            }
            _ => (),
        }
        out.push(c);
    }
    (!balanced || depth != 0).then_some(out)
}

/// Splits on whitespace and top-level commas. `(..)`, `{..}`, `[..]` and `'..'` groups stay
/// intact, and `name = value` is glued back into `name=value`.
fn tokenize(text: &str) -> Result<Vec<String>, String> {
    let mut toks = Vec::new();
    let mut cur = String::new();
    let mut stack: Vec<char> = Vec::new();
    let mut quoted = false;
    for c in text.chars() {
        if quoted {
            cur.push(c);
            quoted = c != '\'';
            continue;
        }
        match c {
            '\'' => {
                quoted = true;
                cur.push(c);
            }
            '(' | '{' | '[' => {
                stack.push(c);
                cur.push(c);
            }
            ')' | '}' | ']' => {
                let want = match c {
                    ')' => '(',
                    '}' => '{',
                    _ => '[',
                };
                if stack.pop() != Some(want) {
                    return Err(format!("Unbalanced `{c}`"));
                }
                cur.push(c);
            }
            c if (c.is_ascii_whitespace() || c == ',') && stack.is_empty() => {
                if !cur.is_empty() {
                    toks.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if quoted {
        return Err("Unterminated `'` quote".into());
    }
    if let Some(open) = stack.last() {
        return Err(format!("Unbalanced `{open}`"));
    }
    if !cur.is_empty() {
        toks.push(cur);
    }
    glue(toks)
}

fn ends_with_assign(t: &str) -> bool {
    t.ends_with('=') && !["==", "<=", ">=", "!="].iter().any(|o| t.ends_with(o))
}

fn glue(toks: Vec<String>) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = Vec::with_capacity(toks.len());
    let mut i = 0;
    while i < toks.len() {
        let mut cur = toks[i].clone();
        if cur == "=" || (cur.starts_with('=') && !cur.starts_with("==")) {
            let prev = out.pop().ok_or("`=` must follow a name")?;
            cur = format!("{prev}{cur}");
        }
        while ends_with_assign(&cur) {
            i += 1;
            let next = toks.get(i).ok_or("`=` must be followed by a value")?;
            cur.push_str(next);
        }
        out.push(cur);
        i += 1;
    }
    Ok(out)
}

/// First `n` tokens of `text` and the untouched remainder.
fn take_tokens(text: &str, n: usize) -> Result<(Vec<String>, &str), String> {
    let b = text.as_bytes();
    let mut toks = Vec::new();
    let mut i = 0;
    while toks.len() < n {
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= b.len() {
            return Err(format!("Expected at least {n} fields"));
        }
        let start = i;
        while i < b.len() && !b[i].is_ascii_whitespace() {
            i += 1;
        }
        toks.push(text[start..i].to_string());
    }
    Ok((toks, &text[i..]))
}

fn is_ident(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty() && ident_start(b[0]) && b.iter().all(|&c| ident_char(c))
}

fn ident_start(c: u8) -> bool {
    c.is_ascii_alphabetic() || c == b'_'
}

fn ident_char(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

/// Whether the value of a resistor, capacitor or inductor depends on the solution.
fn behaves(value: &str) -> bool {
    ["v(", "i(", "time"].iter().any(|word| {
        value.match_indices(word).any(|(i, _)| {
            !value[..i].ends_with(|c: char| c.is_ascii_alphanumeric() || c == '_' || c == '.')
        })
    })
}

fn is_node_name(s: &str, limits: Limits) -> bool {
    !s.is_empty()
        && !limits.exceeds(s.len(), MAX_NAME_BYTES)
        && s.bytes().all(|c| {
            c.is_ascii_alphanumeric()
                || matches!(
                    c,
                    b'_' | b'.'
                        | b':'
                        | b'#'
                        | b'['
                        | b']'
                        | b'<'
                        | b'>'
                        | b'!'
                        | b'~'
                        | b'@'
                        | b'%'
                        | b'$'
                        | b'/'
                        | b'+'
                        | b'-'
                )
        })
}

/// End of a number in text that still has names to expand: a sign after the
/// exponent marker belongs to it only when digits follow.
fn number_end(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    if b.get(i) == Some(&b'.') {
        i += 1;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
    }
    if matches!(b.get(i), Some(b'e')) {
        let mut j = i + 1;
        if matches!(b.get(j), Some(b'+' | b'-')) {
            j += 1;
        }
        if b.get(j).is_some_and(u8::is_ascii_digit) {
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            i = j;
        }
    }
    while i < b.len() && b[i].is_ascii_alphabetic() {
        i += 1;
    }
    i
}

fn starts_number(b: &[u8], i: usize) -> bool {
    b[i].is_ascii_digit() || (b[i] == b'.' && b.get(i + 1).is_some_and(u8::is_ascii_digit))
}

/// Index of the delimiter closing the one opened at `open`.
fn matching(b: &[u8], open: usize) -> Option<usize> {
    let (o, c) = match b[open] {
        b'(' => (b'(', b')'),
        b'{' => (b'{', b'}'),
        _ => return None,
    };
    let mut depth = 0usize;
    for (k, &ch) in b.iter().enumerate().skip(open) {
        if ch == o {
            depth += 1;
        } else if ch == c {
            depth -= 1;
            if depth == 0 {
                return Some(k);
            }
        }
    }
    None
}

fn split_args(text: &str) -> Vec<&str> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut start = 0;
    for (k, c) in text.char_indices() {
        match c {
            '(' | '{' => depth += 1,
            ')' | '}' => depth -= 1,
            ',' if depth == 0 => {
                out.push(text[start..k].trim());
                start = k + 1;
            }
            _ => {}
        }
    }
    out.push(text[start..].trim());
    out
}

/// Removes one pair of `{}` or `''` that encloses the entire text.
fn unwrap_whole(text: &str) -> &str {
    let t = text.trim();
    let b = t.as_bytes();
    if b.len() >= 2 {
        if b[0] == b'{' && matching(b, 0) == Some(b.len() - 1) {
            return t[1..t.len() - 1].trim();
        }
        if b[0] == b'\'' && b[b.len() - 1] == b'\'' && !t[1..t.len() - 1].contains('\'') {
            return t[1..t.len() - 1].trim();
        }
    }
    t
}

/// Braces and quotes around sub-expressions become plain parentheses.
fn group_to_parens(text: &str) -> String {
    let mut open = true;
    text.chars()
        .map(|c| match c {
            '{' => '(',
            '}' => ')',
            '\'' => {
                let r = if open { '(' } else { ')' };
                open = !open;
                r
            }
            c => c,
        })
        .collect()
}

/// The text of a braced or quoted expression as ngspice reads it.
fn closed_up(text: &str) -> String {
    compact(&group_to_parens(text))
}

/// Appends a value in place of its name or group. It stays a word of its own,
/// so neither `1e+{k}` nor `{k}meg` becomes one number. `next` is the text
/// after the name or group.
fn push_value(out: &mut String, v: f64, next: Option<&u8>) {
    let word = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '.');
    if out.ends_with(word) {
        out.push(' ');
    }
    out.push_str(&fmt_paren(v));
    if next.is_some_and(|&c| word(c as char)) {
        out.push(' ');
    }
}

/// Drops whitespace that cannot separate two words, so an expression is a single token.
fn compact(text: &str) -> String {
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '.';
    let chars: Vec<char> = text.trim().chars().collect();
    let mut out = String::with_capacity(chars.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_whitespace() {
            while i < chars.len() && chars[i].is_ascii_whitespace() {
                i += 1;
            }
            if out.chars().last().is_some_and(word) && chars.get(i).copied().is_some_and(word) {
                out.push(' ');
            }
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn fmt_num(v: f64) -> String {
    if v == 0.0 {
        "0".into()
    } else if (1e-4..1e12).contains(&v.abs()) {
        format!("{v}")
    } else {
        format!("{v:e}")
    }
}

/// Position of the first `=` outside parentheses, braces and quotes.
fn meas_assign(tok: &str) -> Option<usize> {
    let (mut depth, mut quoted) = (0i32, false);
    for (i, c) in tok.char_indices() {
        match c {
            '\'' => quoted = !quoted,
            '(' | '{' if !quoted => depth += 1,
            ')' | '}' if !quoted => depth -= 1,
            '=' if !quoted && depth == 0 => return Some(i),
            _ => {}
        }
    }
    None
}

fn fmt_paren(v: f64) -> String {
    if v < 0.0 {
        format!("({})", fmt_num(v))
    } else {
        fmt_num(v)
    }
}

// ---------------------------------------------------------------------------------------
// Pass 1: subcircuit and declaration structure
// ---------------------------------------------------------------------------------------

/// Also allowed inside a subcircuit. ngspice copies each card to every
/// instance, so an analysis runs once for each of them. Only `.ic`, `.nodeset`
/// and `.save` see the nodes of the instance.
const DIRECTIVES: [&str; 25] = [
    ".op", ".dc", ".sp", ".ac", ".tran", ".pss", ".noise", ".tf", ".pz", ".sens", ".disto",
    ".temp", ".options", ".option", ".opt", ".ic", ".nodeset", ".save", ".four", ".fourier",
    ".plot", ".print", ".meas", ".measure", ".width",
];

fn refused_directive(name: &str) -> String {
    match name {
        ".include" | ".inc" | ".lib" | ".libr" | ".hdl" | ".osdi" | ".use" | ".sp" => format!(
            "`{name}`: loading other files is not supported; paste the models into the deck"
        ),
        ".control" | ".endc" => format!("`{name}`: ngspice control scripts are not supported"),
        ".probe" => {
            format!("`{name}`: output post-processing is not supported; use .save")
        }
        ".csparam" | ".title" | ".macro" | ".eom" => format!("`{name}` is not supported"),
        _ => format!("`{name}` is not a supported directive"),
    }
}

fn check_card_kind(word: &str, limits: Limits) -> Result<(), String> {
    if word.starts_with('.') {
        if DIRECTIVES.contains(&word) {
            return Ok(());
        }
        return Err(refused_directive(word));
    }
    match word.as_bytes()[0] {
        b'r' | b'c' | b'l' | b'v' | b'i' | b'd' | b'q' | b'j' | b'z' | b'm' | b's' | b'w'
        | b'e' | b'g' | b'f' | b'h' | b'b' | b'k' | b't' | b'o' | b'u' | b'y' | b'p' | b'a'
        | b'x' => {
            if is_node_name(word, limits) {
                Ok(())
            } else {
                Err(format!("`{word}` is not a valid device name"))
            }
        }
        c if c.is_ascii_alphabetic() => Err(format!(
            "`{word}`: device type `{}` is not supported",
            c as char
        )),
        _ => Err(format!("`{word}` is not a device or directive")),
    }
}

fn assignments(toks: &[String]) -> Result<Vec<(String, String)>, String> {
    let mut out: Vec<(String, String)> = Vec::new();
    for t in toks {
        let (k, v) = t
            .split_once('=')
            .filter(|(k, v)| is_ident(k) && !v.is_empty() && !v.starts_with('='))
            .ok_or_else(|| {
                format!(
                    "Expected name=value but found `{t}` (wrap expressions with spaces in braces)"
                )
            })?;
        // The last assignment wins, as in ngspice.
        out.retain(|(n, _)| n != k);
        out.push((k.to_string(), v.to_string()));
    }
    Ok(out)
}

/// Splits `params:` markers off, returning plain tokens.
fn drop_params_marker(toks: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for t in toks {
        if let Some(rest) = t.strip_prefix("params:") {
            if !rest.is_empty() {
                out.push(rest.to_string());
            }
        } else {
            out.push(t.clone());
        }
    }
    out
}

fn parse_func(text: &str, limits: Limits) -> Result<(String, Func), String> {
    let rest = text.trim_start_matches(".func").trim();
    let open = rest
        .find('(')
        .ok_or("Expected `.func name(args) {expression}`")?;
    let name = rest[..open].trim();
    if !is_ident(name) {
        return Err(format!("`{name}` is not a valid function name"));
    }
    if expr::is_builtin(name) {
        return Err(format!(
            "`{name}` is a built-in function and cannot be redefined"
        ));
    }
    let b = rest.as_bytes();
    let close = matching(b, open).ok_or("Unbalanced parentheses in .func")?;
    let args: Vec<String> = split_args(&rest[open + 1..close])
        .into_iter()
        .map(str::to_string)
        .collect();
    for (k, a) in args.iter().enumerate() {
        if !is_ident(a) || args[..k].contains(a) {
            return Err(format!("`{a}` is not a valid, unique argument name"));
        }
    }
    let body = rest[close + 1..].trim();
    let body = body.strip_prefix('=').unwrap_or(body);
    let body = unwrap_whole(body);
    if body.is_empty() {
        return Err(format!("`.func {name}` has no body"));
    }
    if limits.exceeds(body.len(), MAX_EXPR_BYTES) {
        return Err(format!("`.func {name}` body is too long"));
    }
    Ok((
        name.to_string(),
        Func {
            args,
            body: compact(body),
        },
    ))
}

fn structure(
    cards: Vec<Card>,
    globals: &mut BTreeSet<String>,
    warnings: &mut Vec<String>,
    limits: Limits,
) -> Result<Vec<Def>, String> {
    let mut defs = vec![Def::default()];
    let mut stack = vec![0usize];
    let mut ifs = vec![0usize];
    let mut open_lines = vec![0usize];
    for card in cards {
        let cur = *stack.last().unwrap_or(&0);
        let in_if = ifs.last().copied().unwrap_or(0) > 0;
        let line = card.line;
        let at = |e: String| format!("line {line}: {e}");
        let word = first_word(&card.text).to_string();
        match word.as_str() {
            ".subckt" => {
                if in_if {
                    return Err(at("`.subckt` is not allowed inside `.if`".into()));
                }
                if stack.len() > MAX_NESTING {
                    return Err(at(format!(
                        "`.subckt` blocks are nested deeper than {MAX_NESTING}"
                    )));
                }
                let toks = drop_params_marker(&tokenize(&card.text).map_err(&at)?);
                let name = toks
                    .get(1)
                    .ok_or_else(|| at("`.subckt` needs a name".into()))?;
                if !is_node_name(name, limits) || name.contains('=') {
                    return Err(at(format!("`{name}` is not a valid subcircuit name")));
                }
                let split = toks
                    .iter()
                    .skip(2)
                    .position(|t| t.contains('='))
                    .map_or(toks.len(), |p| p + 2);
                let ports: Vec<String> = toks[2..split].to_vec();
                for (k, p) in ports.iter().enumerate() {
                    if !is_node_name(p, limits) || p == "0" || ports[..k].contains(p) {
                        return Err(at(format!(
                            "`{p}` is not a valid, unique subcircuit port (ground cannot be a port)"
                        )));
                    }
                }
                let header = assignments(&toks[split..]).map_err(&at)?;
                if defs[cur].children.contains_key(name) {
                    return Err(at(format!(
                        "subcircuit `{name}` is defined twice in the same scope"
                    )));
                }
                let id = defs.len();
                defs.push(Def {
                    name: name.clone(),
                    ports,
                    header,
                    parent: Some(cur),
                    ..Def::default()
                });
                defs[cur].children.insert(name.clone(), id);
                stack.push(id);
                ifs.push(0);
                open_lines.push(line);
            }
            ".ends" => {
                if stack.len() == 1 {
                    return Err(at("`.ends` without a matching `.subckt`".into()));
                }
                if in_if {
                    return Err(at("`.if` is not closed before `.ends`".into()));
                }
                let toks: Vec<&str> = card.text.split_ascii_whitespace().collect();
                // ngspice pops a lexical scope. An optional trailing name
                // is descriptive, even when a vendor left an old name in it.
                let label = toks[1..].join(" ");
                if !label.is_empty() && label != defs[cur].name {
                    warnings.push(format!(
                        "Line {line}: .ends {label} closes .subckt {} by position",
                        defs[cur].name
                    ));
                }
                stack.pop();
                ifs.pop();
                open_lines.pop();
            }
            ".param" | ".func" | ".global" if in_if => {
                return Err(at(format!("`{word}` is not allowed inside `.if`")));
            }
            ".param" => {
                let toks = tokenize(&card.text).map_err(&at)?;
                if toks.len() < 2 {
                    return Err(at("`.param` needs at least one name=value".into()));
                }
                for (k, v) in assignments(&toks[1..]).map_err(&at)? {
                    let d = &mut defs[cur];
                    d.params.retain(|(n, _)| *n != k);
                    d.params.push((k, v));
                }
            }
            ".func" => {
                let (name, f) = parse_func(&card.text, limits).map_err(&at)?;
                if defs[cur].funcs.insert(name.clone(), f).is_some() {
                    return Err(at(format!(
                        "function `{name}` is defined twice in the same scope"
                    )));
                }
            }
            ".global" => {
                let toks: Vec<&str> = card.text.split_ascii_whitespace().skip(1).collect();
                if toks.is_empty() {
                    return Err(at("`.global` needs at least one node".into()));
                }
                for n in toks {
                    if !is_node_name(n, limits) {
                        return Err(at(format!("`{n}` is not a valid node name")));
                    }
                    if n != "0" && n != "gnd" {
                        globals.insert(n.to_string());
                    }
                }
            }
            ".model" => {
                let toks = tokenize(&card.text).map_err(&at)?;
                if toks.len() < 3 || !is_node_name(&toks[1], limits) || toks[1].contains('=') {
                    return Err(at("Expected `.model name type [parameters]`".into()));
                }
                if let Some(family) = crate::parse::bin_family(&toks[1]) {
                    defs[cur].mos_families.insert(family.to_owned());
                }
                defs[cur].models.insert(toks[1].clone());
                defs[cur].body.push(card);
            }
            ".if" | ".elseif" | ".else" | ".endif" => {
                let depth = ifs.last_mut().ok_or("internal: empty if stack")?;
                match word.as_str() {
                    ".if" => {
                        *depth += 1;
                        if *depth > MAX_IF_DEPTH {
                            return Err(at(format!(
                                "`.if` blocks are nested deeper than {MAX_IF_DEPTH}"
                            )));
                        }
                    }
                    ".endif" if *depth > 0 => *depth -= 1,
                    ".elseif" | ".else" | ".endif" if *depth == 0 => {
                        return Err(at(format!("`{word}` without a matching `.if`")));
                    }
                    _ => {}
                }
                if (word == ".else" || word == ".endif") && card.text != word {
                    return Err(at(format!("`{word}` takes no arguments")));
                }
                if (word == ".if" || word == ".elseif") && card.text == word {
                    return Err(at(format!("`{word}` needs a condition")));
                }
                defs[cur].body.push(card);
            }
            ".endc" => warnings.push(at("a misplaced `.endc` is ignored".into())),
            _ => {
                check_card_kind(&word, limits).map_err(&at)?;
                defs[cur].body.push(card);
            }
        }
    }
    if stack.len() > 1 {
        let id = stack[stack.len() - 1];
        return Err(format!(
            "line {}: `.subckt {}` is never closed with `.ends`",
            open_lines[open_lines.len() - 1],
            defs[id].name
        ));
    }
    if ifs[0] != 0 {
        return Err("`.if` is never closed with `.endif`".into());
    }
    Ok(defs)
}

/// Position of the first argument of an X card, after the subcircuit name.
fn arguments(toks: &[String]) -> usize {
    toks.iter()
        .enumerate()
        .skip(1)
        .find(|(_, t)| t.starts_with("params:") || t.contains('='))
        .map_or(toks.len(), |(k, _)| k)
}

/// Lexical lookup: nested definitions of the subcircuit `scope` first, then outward.
fn lookup(defs: &[Def], mut scope: usize, sub: &str) -> Option<usize> {
    loop {
        if let Some(&id) = defs[scope].children.get(sub) {
            return Some(id);
        }
        scope = defs[scope].parent?;
    }
}

/// Warns about X card arguments that the subcircuit does not declare.
fn unknown_arguments(defs: &[Def], warnings: &mut Vec<String>) {
    for (scope, card) in defs
        .iter()
        .enumerate()
        .flat_map(|(scope, d)| d.body.iter().map(move |c| (scope, c)))
        .filter(|(_, c)| c.text.starts_with('x'))
    {
        let Ok(toks) = tokenize(&card.text) else {
            continue;
        };
        let stop = arguments(&toks);
        let Some(def) = lookup(defs, scope, &toks[stop - 1]).map(|id| &defs[id]) else {
            continue;
        };
        let known = || def.header.iter().chain(&def.params);
        if known().next().is_none() {
            continue;
        }
        for (k, _) in assignments(&drop_params_marker(&toks[stop..])).unwrap_or_default() {
            if !known().any(|(n, _)| *n == k) {
                warnings.push(format!(
                    "Line {}: subcircuit `{}` has no parameter `{k}`; `{}` ignores it",
                    card.line, def.name, toks[0]
                ));
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// Pass 2: expansion
// ---------------------------------------------------------------------------------------

struct Expander<'d, 'c, 'b> {
    edits: &'d BTreeMap<usize, BTreeMap<String, f64>>,
    temperature: f64,
    uses_temperature: bool,
    constants: HashMap<String, f64>,
    stream: Option<&'c mut crate::variation::Stream>,
    defs: &'d [Def],
    globals: &'d BTreeSet<String>,
    frames: Vec<Frame>,
    budget: &'c mut Budget<'b>,
    cards: Vec<String>,
    models: Vec<String>,
    bytes: usize,
    devices: usize,
    instances: usize,
    processed: usize,
    scanned: usize,
    evals: usize,
    instance_paths: HashSet<String>,
    names: HashSet<String>,
    model_names: HashSet<String>,
    param_depth: usize,
    /// Whether this pass reads only the cards that set the temperature.
    only_settings: bool,
    /// Whether a subcircuit has such a card.
    nested_settings: bool,
    /// What [`Expander::argument_order`] found for a definition.
    orders: HashMap<usize, Rc<[(String, String)]>>,
}

/// Whether a card can set the temperature.
fn sets(word: &str) -> bool {
    matches!(word, ".temp" | ".option" | ".opt" | ".options")
}

struct IfState {
    parent: bool,
    taken: bool,
    live: bool,
    seen_else: bool,
}

/// Devices whose current can control a source.
const CURRENTS: &[u8] = b"vehlb";

const SOURCE_WORDS: [&str; 17] = [
    "dc", "ac", "pulse", "sin", "exp", "pwl", "sffm", "am", "trnoise", "trrandom", "external",
    "distof1", "distof2", "r", "td", "off", "on",
];

impl Expander<'_, '_, '_> {
    fn level(&self) -> usize {
        self.frames.len() - 1
    }

    fn emit(&mut self, text: String, model: bool) -> Result<(), String> {
        self.bytes += text.len() + 1;
        if self.budget.limits.exceeds(self.bytes, MAX_EXPANDED_BYTES) {
            return Err("The expanded deck is larger than 8 MiB".into());
        }
        if model {
            self.models.push(text);
        } else {
            self.cards.push(text);
        }
        Ok(())
    }

    fn add_device(&mut self, name: &str, text: String) -> Result<(), String> {
        if !self.names.insert(name.to_string()) {
            return Err(format!("Device `{name}` is defined twice"));
        }
        self.devices += 1;
        if self.budget.limits.exceeds(self.devices, MAX_DEVICES) {
            return Err(format!(
                "The deck expands to more than {MAX_DEVICES} devices"
            ));
        }
        self.emit(text, false)
    }

    /// Bounds the total text scanned, since subcircuit bodies are re-scanned per instance.
    fn charge(&mut self, bytes: usize) -> Result<(), String> {
        self.scanned += bytes;
        if self.budget.limits.exceeds(self.scanned, MAX_SCANNED_BYTES) {
            return Err("The deck needs too much expansion work".into());
        }
        Ok(())
    }

    fn eager_params(&mut self, level: usize) -> Result<(), String> {
        let mut names: Vec<String> = self.frames[level].params.keys().cloned().collect();
        names.sort();
        for n in names {
            self.param_value(&n, level)?;
        }
        Ok(())
    }

    /// The parameters of a definition with their defaults, in the order in which
    /// ngspice sets them at a call: a parameter follows the ones that its
    /// default reads. The last of two declarations counts.
    fn argument_order(&mut self, def: usize) -> Result<Rc<[(String, String)]>, String> {
        if let Some(order) = self.orders.get(&def) {
            return Ok(order.clone());
        }
        let d = &self.defs[def];
        let all: Vec<_> = d.header.iter().chain(&d.params).collect();
        let last: HashMap<&str, usize> = all
            .iter()
            .enumerate()
            .map(|(i, (k, _))| (k.as_str(), i))
            .collect();
        let reads: Vec<Vec<usize>> = all
            .iter()
            .enumerate()
            .map(|(i, (_, text))| {
                let words = text.split(|c: char| !(c.is_ascii() && ident_char(c as u8)));
                words
                    .filter_map(|w| last.get(w).copied())
                    .filter(|&j| j != i)
                    .collect()
            })
            .collect();
        let mut level = vec![0_usize; all.len()];
        for round in 0.. {
            self.budget.tick(all.len())?;
            let mut changed = None;
            for i in 0..all.len() {
                let deep = reads[i].iter().map(|&j| level[j] + 1).max().unwrap_or(0);
                if deep > level[i] {
                    level[i] = deep;
                    changed = Some(i);
                }
            }
            match changed {
                None => break,
                Some(i) if round > all.len() => {
                    let name = &all[i].0;
                    return Err(format!("Parameter `{name}` is defined in terms of itself"));
                }
                _ => (),
            }
        }
        let mut order: Vec<usize> = last.into_values().collect();
        order.sort_by_key(|&i| (level[i], i));
        let order: Rc<[_]> = order.into_iter().map(|i| all[i].clone()).collect();
        self.orders.insert(def, order.clone());
        Ok(order)
    }

    /// Sets the parameters of the new innermost instance one after another, plain
    /// numbers first. Like in ngspice, a value sees the parameters of the
    /// instance that are already set, and those of the caller for the others.
    fn set_arguments(
        &mut self,
        def: usize,
        order: &[(String, String)],
        given: &HashMap<String, String>,
    ) -> Result<(), String> {
        let level = self.level();
        // ngspice promotes local .param declarations into the
        // subcircuit argument list. A scoped alterparam changes every
        // instance argument, including explicitly supplied values.
        let edits = self.edits.get(&def);
        let value = |name: &str, default| given.get(name).map_or(default, String::as_str);
        let mut later = Vec::new();
        for (name, default) in order {
            let text = value(name, default.as_str());
            let known = edits.and_then(|e| e.get(name)).copied();
            let bare = [('{', '}'), ('\'', '\'')]
                .iter()
                .find_map(|&(a, b)| text.strip_prefix(a)?.strip_suffix(b));
            match known.or_else(|| crate::number(bare.unwrap_or(text)).ok()) {
                Some(v) => {
                    let params = &mut self.frames[level].params;
                    params.insert(name.clone(), PState::Done(v));
                }
                None => later.push((name, text)),
            }
        }
        for (name, text) in later {
            let state = match self.model_literal(text, level) {
                Ok(Some(data)) => Ok(PState::Literal(data)),
                Ok(None) => self.numeric(text, level).map(PState::Done),
                Err(e) => Err(e),
            };
            let state = match state {
                Ok(state) => state,
                // This pass needs few of the values. The next one reports the error.
                Err(_) if self.only_settings => PState::Pending(text.to_string()),
                Err(e) => return Err(format!("parameter `{name}`: {e}")),
            };
            self.frames[level].params.insert(name.clone(), state);
        }
        Ok(())
    }

    // ----- parameters and functions -------------------------------------------------------

    // String data is restricted to LUT symbols and finite numeric arrays.
    // A parameter can never supply a new card, path or assignment.
    fn model_literal(&mut self, text: &str, level: usize) -> Result<Option<String>, String> {
        if let Some(raw) = text.strip_prefix('"').and_then(|t| t.strip_suffix('"')) {
            if !raw.is_empty() && raw.bytes().all(|c| b"01uxz".contains(&c)) {
                return Ok(Some(raw.into()));
            }
            if let Some(items) = raw.strip_prefix('[').and_then(|t| t.strip_suffix(']')) {
                if !items.trim().is_empty()
                    && items.split_whitespace().all(|s| crate::number(s).is_ok())
                {
                    return Ok(Some(raw.into()));
                }
            }
            return Err("Expected a quoted logic table or numeric vector".into());
        }
        let mut rest = text;
        let mut value = String::new();
        while !rest.is_empty() {
            let name = if let Some(tail) = rest.strip_prefix('{') {
                let Some((name, next)) = tail.split_once('}') else {
                    return Ok(None);
                };
                rest = next;
                name
            } else {
                let end = rest.find('{').unwrap_or(rest.len());
                let name = &rest[..end];
                rest = &rest[end..];
                name
            };
            if !is_ident(name) {
                return Ok(None);
            }
            let Some(lv) = (0..=level)
                .rev()
                .find(|&i| self.frames[i].params.contains_key(name))
            else {
                return Ok(None);
            };
            if matches!(self.frames[lv].params[name], PState::Pending(_)) {
                self.param_value(name, lv)?;
            }
            let PState::Literal(s) = &self.frames[lv].params[name] else {
                return Ok(None);
            };
            if self
                .budget
                .limits
                .exceeds(value.len() + s.len(), MAX_LOGICAL_BYTES)
            {
                return Err("Parameter string too long".into());
            }
            value.push_str(s);
        }
        if value.is_empty() {
            return Ok(None);
        }
        self.charge(value.len())?;
        Ok(Some(value))
    }

    fn param_value(&mut self, name: &str, level: usize) -> Result<Option<f64>, String> {
        let mut lv = level;
        while !self.frames[lv].params.contains_key(name) {
            if lv == 0 {
                return Ok(None);
            }
            lv -= 1;
        }
        let text = match self.frames[lv].params.get(name) {
            Some(PState::Literal(_)) => return Ok(None),
            Some(PState::Done(v)) => return Ok(Some(*v)),
            Some(PState::Active) => {
                return Err(format!("Parameter `{name}` is defined in terms of itself"))
            }
            Some(PState::Pending(t)) => t.clone(),
            None => return Ok(None),
        };
        if self.param_depth >= MAX_PARAM_CHAIN {
            return Err(format!(
                "Parameter definitions are chained more than {MAX_PARAM_CHAIN} deep at `{name}`"
            ));
        }
        self.frames[lv]
            .params
            .insert(name.to_string(), PState::Active);
        self.param_depth += 1;
        if let Some(data) = self.model_literal(&text, lv)? {
            self.param_depth -= 1;
            self.frames[lv]
                .params
                .insert(name.to_string(), PState::Literal(data));
            return Ok(None);
        }
        let r = self.numeric(&text, lv);
        self.param_depth -= 1;
        let v = r.map_err(|e| format!("parameter `{name}`: {e}"))?;
        self.frames[lv]
            .params
            .insert(name.to_string(), PState::Done(v));
        Ok(Some(v))
    }

    fn numeric_name(&mut self, name: &str, level: usize) -> Result<Option<f64>, String> {
        let value = self.param_value(name, level)?;
        if name == "temper" && value.is_none() {
            self.uses_temperature = true;
            Ok(Some(self.temperature))
        } else {
            Ok(value)
        }
    }

    /// Evaluates `text` (optionally wrapped in braces or quotes) in the scope at `level`.
    fn numeric(&mut self, text: &str, level: usize) -> Result<f64, String> {
        self.numeric_as(&closed_up(text), level, Numbers::Param)
    }

    fn numeric_as(&mut self, text: &str, level: usize, kind: Numbers) -> Result<f64, String> {
        self.budget.tick(1)?;
        self.evals += 1;
        if self.budget.limits.exceeds(self.evals, MAX_EVALUATIONS) {
            return Err("The deck needs too many parameter evaluations".into());
        }
        self.charge(text.len() * 3)?;
        // Repeated subcircuit instances share literal arithmetic. Exclude
        // every identifier, including functions that can draw random samples.
        // Count each request against the work limits even on cache hits.
        let constant = text
            .bytes()
            .all(|ch| !ch.is_ascii_alphabetic() && ch != b'_');
        if constant {
            if let Some(&v) = self.constants.get(text) {
                return Ok(v);
            }
        }
        let inlined = self.inline_funcs(text, level, 0, &mut Vec::new())?;
        let mut known = HashMap::new();
        for n in expr::free_names(&inlined, kind, self.budget.limits)? {
            if let Some(v) = self.numeric_name(&n, level)? {
                known.insert(n, v);
            }
        }
        let result = expr::eval_param_with(
            &inlined,
            kind,
            |n| known.get(n).copied(),
            self.stream.as_deref_mut(),
            self.budget.limits,
        )?;
        if constant && self.constants.len() < 4096 {
            self.constants.insert(text.into(), result);
        }
        Ok(result)
    }

    fn find_func(&self, name: &str, level: usize) -> Option<&Func> {
        let defs = self.defs;
        (0..=level)
            .rev()
            .find_map(|lv| defs[self.frames[lv].def].funcs.get(name))
    }

    /// Replaces calls of user `.func` definitions by their parenthesised bodies.
    fn inline_funcs(
        &self,
        text: &str,
        level: usize,
        depth: usize,
        active: &mut Vec<String>,
    ) -> Result<String, String> {
        if depth > MAX_FUNC_DEPTH {
            return Err(format!(
                "`.func` calls are nested deeper than {MAX_FUNC_DEPTH}"
            ));
        }
        let b = text.as_bytes();
        let mut out = String::with_capacity(text.len());
        let mut i = 0;
        while i < b.len() {
            if starts_number(b, i) {
                let e = number_end(b, i);
                out.push_str(&text[i..e]);
                i = e;
            } else if ident_start(b[i]) {
                let s = i;
                while i < b.len() && ident_char(b[i]) {
                    i += 1;
                }
                let name = &text[s..i];
                let mut j = i;
                while j < b.len() && b[j] == b' ' {
                    j += 1;
                }
                if b.get(j) == Some(&b'(') {
                    let close =
                        matching(b, j).ok_or_else(|| format!("Unbalanced `(` after `{name}`"))?;
                    if name == "v" || name == "i" {
                        out.push_str(&text[s..=close]);
                        i = close + 1;
                        continue;
                    }
                    // The numparam evaluator initializes the other operand
                    // of a single-argument min/max call to unity.
                    if matches!(name, "min" | "max")
                        && split_args(&text[j + 1..close]).len() == 1
                        && self.find_func(name, level).is_none()
                    {
                        out.push_str(name);
                        out.push_str("(1,");
                        i = j + 1;
                        continue;
                    }
                    if let Some(f) = self.find_func(name, level) {
                        if active.iter().any(|a| a == name) {
                            return Err(format!("Function `{name}` calls itself"));
                        }
                        let args = split_args(&text[j + 1..close]);
                        if args.len() != f.args.len() {
                            return Err(format!(
                                "`{name}` takes {} argument(s), got {}",
                                f.args.len(),
                                args.len()
                            ));
                        }
                        let mut done = Vec::with_capacity(args.len());
                        for a in args {
                            done.push(self.inline_funcs(a, level, depth + 1, active)?);
                        }
                        let body = substitute_formals(&f.body, &f.args, &done, self.budget.limits)?;
                        active.push(name.to_string());
                        let expanded = self.inline_funcs(&body, level, depth + 1, active)?;
                        active.pop();
                        out.push('(');
                        out.push_str(&expanded);
                        out.push(')');
                        if self.budget.limits.exceeds(out.len(), MAX_EXPR_BYTES) {
                            return Err("Expression is too large after `.func` expansion".into());
                        }
                        i = close + 1;
                        continue;
                    }
                }
                out.push_str(name);
            } else {
                out.push(b[i] as char);
                i += 1;
            }
        }
        Ok(out)
    }

    /// Rewrites a behavioural expression: user functions and parameters are replaced by their
    /// values, `v(..)`/`i(..)` references are mapped into the current instance, and
    /// everything else (functions, `time`, `temper`, `hertz`, numbers) is left for the
    /// evaluator.
    fn behavioural(&mut self, text: &str, level: usize) -> Result<String, String> {
        self.budget.tick(1)?;
        // ngspice closes up braced text, so there a spaced sign can still
        // belong to the exponent before it.
        let whole = unwrap_whole(text);
        let t = if whole.len() == text.trim().len() {
            whole.to_string()
        } else {
            compact(whole)
        };
        let t = self.inline_funcs(&t, level, 0, &mut Vec::new())?;
        let b = t.as_bytes();
        let mut out = String::with_capacity(t.len());
        let mut i = 0;
        while i < b.len() {
            if starts_number(b, i) {
                let (mantissa, e) = expr::literal_end(b, i, Numbers::Source);
                out.push_str(&expr::spell(&t[i..e], mantissa - i, Numbers::Source));
                i = e;
            } else if ident_start(b[i]) {
                let s = i;
                while i < b.len() && ident_char(b[i]) {
                    i += 1;
                }
                let name = &t[s..i];
                let mut j = i;
                while j < b.len() && b[j] == b' ' {
                    j += 1;
                }
                if b.get(j) == Some(&b'(') {
                    if name == "v" || name == "i" {
                        let close = t[j..]
                            .find(')')
                            .map(|k| j + k)
                            .ok_or_else(|| format!("Missing `)` after `{name}(`"))?;
                        out.push_str(&self.map_accessor(name, &t[j + 1..close])?);
                        i = close + 1;
                    } else {
                        out.push_str(name);
                    }
                } else if let Some(v) = self.param_value(name, level)? {
                    push_value(&mut out, v, b.get(i));
                } else {
                    out.push_str(name);
                }
            } else if b[i] == b'{' {
                let close = matching(b, i).ok_or("Unbalanced `{`")?;
                let v = self.numeric_as(&closed_up(&t[i + 1..close]), level, Numbers::Source)?;
                push_value(&mut out, v, b.get(close + 1));
                i = close + 1;
            } else if b[i] == b'\'' {
                let close = t[i + 1..]
                    .find('\'')
                    .map(|k| i + 1 + k)
                    .ok_or("Unterminated `'`")?;
                let v = self.numeric_as(&closed_up(&t[i + 1..close]), level, Numbers::Source)?;
                push_value(&mut out, v, b.get(close + 1));
                i = close + 1;
            } else if b[i] == b'@' && self.frames.len() > 1 {
                return Err(
                    "`@device[param]` references are not supported inside a .subckt".into(),
                );
            } else {
                out.push(b[i] as char);
                i += 1;
            }
            if self.budget.limits.exceeds(out.len(), MAX_EXPR_BYTES) {
                return Err("Expression is too large".into());
            }
        }
        Ok(compact(&out))
    }

    fn map_accessor(&self, kind: &str, inner: &str) -> Result<String, String> {
        let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
        if parts.iter().any(|p| p.is_empty()) || parts.len() > if kind == "v" { 2 } else { 1 } {
            return Err(format!("Invalid {kind}({inner}) reference"));
        }
        let mapped: Result<Vec<String>, String> = parts
            .iter()
            .map(|p| {
                if kind == "v" {
                    self.map_node(p)
                } else if p.as_bytes()[0].is_ascii_alphabetic()
                    && is_node_name(p, self.budget.limits)
                {
                    Ok(self.device_name(p))
                } else {
                    Err(format!("`{p}` is not a device name"))
                }
            })
            .collect();
        Ok(format!("{kind}({})", mapped?.join(",")))
    }

    // ----- names ------------------------------------------------------------------------

    fn map_node(&self, name: &str) -> Result<String, String> {
        if !is_node_name(name, self.budget.limits) {
            return Err(format!("`{name}` is not a valid node name"));
        }
        if name == "0" || name == "gnd" {
            return Ok("0".into());
        }
        let frame = &self.frames[self.level()];
        if let Some(actual) = frame.ports.get(name) {
            return Ok(actual.clone());
        }
        if frame.path.is_empty() || self.globals.contains(name) {
            return Ok(name.to_string());
        }
        Ok(format!("{}.{name}", frame.path))
    }

    fn device_name(&self, name: &str) -> String {
        let path = &self.frames[self.level()].path;
        if path.is_empty() {
            name.to_string()
        } else {
            format!("{}.{path}.{name}", &name[..1])
        }
    }

    fn find_model(&self, name: &str) -> Option<String> {
        self.scoped_model(name, false)
    }

    // Keep the family in its lexical frame until expansion has resolved
    // geometry expressions, subcircuit arguments and scale options.
    fn scoped_model(&self, name: &str, mos: bool) -> Option<String> {
        let mut idx = self.level();
        loop {
            let frame = &self.frames[idx];
            let def = &self.defs[frame.def];
            if def.models.contains(name) || (mos && def.mos_families.contains(name)) {
                return Some(if frame.path.is_empty() {
                    name.to_string()
                } else {
                    format!("{}:{name}", frame.path.replace('.', ":"))
                });
            }
            let parent = def.parent?;
            idx = (0..idx).rev().find(|&j| self.frames[j].def == parent)?;
        }
    }

    fn model_name(&self, tok: &str) -> Result<String, String> {
        self.find_model(tok)
            .ok_or_else(|| format!("Model `{tok}` is not defined"))
    }

    // ----- value substitution -----------------------------------------------------------

    /// Substitutes braces, quotes and bare parameter values after `=` inside one token.
    fn scan(&mut self, s: &str, level: usize) -> Result<String, String> {
        let b = s.as_bytes();
        let mut out = String::with_capacity(s.len());
        let mut i = 0;
        while i < b.len() {
            match b[i] {
                b'{' | b'\'' => {
                    let close = if b[i] == b'{' {
                        matching(b, i).ok_or("Unbalanced `{`")?
                    } else {
                        s[i + 1..]
                            .find('\'')
                            .map(|k| i + 1 + k)
                            .ok_or("Unterminated `'`")?
                    };
                    if i > 0 && !matches!(b[i - 1], b' ' | b'(' | b'[' | b',' | b'=') {
                        return Err(format!(
                            "Text directly before `{{`/`'` in `{s}`; put the whole expression inside the braces"
                        ));
                    }
                    if let Some(data) = self.model_literal(&s[i + 1..close], level)? {
                        out.push_str(&data);
                    } else {
                        let v = self.numeric(&s[i + 1..close], level)?;
                        out.push_str(&fmt_num(v));
                    }
                    i = close + 1;
                    if i < b.len() && !matches!(b[i], b' ' | b')' | b']' | b',') {
                        return Err(format!(
                            "Unexpected text after `}}` in `{s}`; put the whole expression inside the braces"
                        ));
                    }
                }
                b'}' => return Err("Unbalanced `}`".into()),
                b'=' if b.get(i + 1) == Some(&b'=') => {
                    out.push_str("==");
                    i += 2;
                }
                b'=' => {
                    out.push('=');
                    i += 1;
                    if i > 1 && matches!(b[i - 2], b'<' | b'>' | b'!') {
                        continue;
                    }
                    let mut k = i;
                    if matches!(b.get(k), Some(b'+' | b'-')) {
                        k += 1;
                    }
                    if k < b.len() && ident_start(b[k]) {
                        let mut depth = 0i32;
                        let mut e = i;
                        while e < b.len() {
                            match b[e] {
                                b'(' => depth += 1,
                                b')' if depth == 0 => break,
                                b')' => depth -= 1,
                                b' ' | b',' if depth == 0 => break,
                                _ => {}
                            }
                            e += 1;
                        }
                        let run = &s[i..e];
                        let bare = run.trim_start_matches(['+', '-']);
                        if let Some(value) = self.model_literal(run, level)? {
                            out.push_str(&value);
                        } else if is_ident(bare) {
                            match self.numeric_name(bare, level)? {
                                Some(v) => out.push_str(&fmt_num(if run.starts_with('-') {
                                    -v
                                } else {
                                    v
                                })),
                                None => out.push_str(run),
                            }
                        } else {
                            let v = self.numeric(run, level)?;
                            out.push_str(&fmt_num(v));
                        }
                        i = e;
                    }
                }
                c => {
                    out.push(c as char);
                    i += 1;
                }
            }
        }
        Ok(out)
    }

    /// A positional value slot: a bare parameter name is replaced, anything else is scanned.
    fn positional(&mut self, tok: &str, level: usize) -> Result<String, String> {
        if is_ident(tok) && !SOURCE_WORDS.contains(&tok) {
            if let Some(v) = self.numeric_name(tok, level)? {
                return Ok(fmt_num(v));
            }
            return Ok(tok.to_string());
        }
        self.scan(tok, level)
    }

    /// Independent source tokens: bare parameter words are replaced anywhere except where a
    /// source keyword, function name or `name=` key stands.
    fn source_token(&mut self, tok: &str, level: usize) -> Result<String, String> {
        let t = self.scan(tok, level)?;
        let b = t.as_bytes();
        let mut out = String::with_capacity(t.len());
        let mut i = 0;
        while i < b.len() {
            if starts_number(b, i) {
                let (_, e) = expr::literal_end(b, i, Numbers::Source);
                out.push_str(&t[i..e]);
                i = e;
            } else if ident_start(b[i]) {
                let s = i;
                while i < b.len() && ident_char(b[i]) {
                    i += 1;
                }
                let name = &t[s..i];
                let keyed = b.get(i) == Some(&b'=') || b.get(i) == Some(&b'(');
                if keyed || SOURCE_WORDS.contains(&name) {
                    out.push_str(name);
                } else {
                    match self.param_value(name, level)? {
                        Some(v) => out.push_str(&fmt_num(v)),
                        None => out.push_str(name),
                    }
                }
            } else {
                out.push(b[i] as char);
                i += 1;
            }
        }
        Ok(out)
    }

    // ----- cards --------------------------------------------------------------------------

    fn run_body(&mut self, def: usize) -> Result<(), String> {
        let defs = self.defs;
        let mut ifs: Vec<IfState> = Vec::new();
        for card in &defs[def].body {
            self.processed += 1;
            if self
                .budget
                .limits
                .exceeds(self.processed, MAX_CARDS_PROCESSED)
            {
                return Err("The deck needs too much expansion work".into());
            }
            self.budget.tick(1)?;
            self.charge(card.text.len())?;
            let word = first_word(&card.text);
            let result = match word {
                ".if" | ".elseif" | ".else" | ".endif" => self.conditional(card, word, &mut ifs),
                _ if ifs.last().is_some_and(|s| !s.live) => Ok(()),
                _ if self.only_settings
                    && !sets(word)
                    && !(self.nested_settings && word.starts_with('x')) =>
                {
                    Ok(())
                }
                _ => self.process(card),
            };
            result.map_err(|e| {
                if e.starts_with("line ") {
                    e
                } else {
                    let path = &self.frames[self.level()].path;
                    if path.is_empty() {
                        format!("line {}: {e}", card.line)
                    } else {
                        format!("line {} (in `{path}`): {e}", card.line)
                    }
                }
            })?;
        }
        if !ifs.is_empty() {
            return Err("`.if` is not closed with `.endif`".into());
        }
        Ok(())
    }

    fn conditional(
        &mut self,
        card: &Card,
        word: &str,
        ifs: &mut Vec<IfState>,
    ) -> Result<(), String> {
        let level = self.level();
        // ngspice accepts a single equality sign in .if / .elseif conditions.
        // Leave expression and assignment grammar elsewhere unchanged.
        let text = card.text[word.len()..].trim();
        let mut condition = String::with_capacity(text.len());
        for (i, ch) in text.char_indices() {
            if ch == '='
                && !condition.ends_with(['<', '>', '!', '='])
                && !text[i + 1..].starts_with('=')
            {
                condition.push('=');
            }
            condition.push(ch);
        }
        // A spaced sign stays an operator here: `1e + 3` is 4, not 1000.
        let cond_text = group_to_parens(&condition);
        match word {
            ".if" => {
                let parent = ifs.last().is_none_or(|s| s.live);
                let c = parent && self.numeric_as(&cond_text, level, Numbers::Param)? != 0.0;
                ifs.push(IfState {
                    parent,
                    taken: c,
                    live: c,
                    seen_else: false,
                });
            }
            ".elseif" => {
                let st = ifs.last().ok_or("`.elseif` without `.if`")?;
                if st.seen_else {
                    return Err("`.elseif` after `.else`".into());
                }
                let (parent, taken) = (st.parent, st.taken);
                let c =
                    parent && !taken && self.numeric_as(&cond_text, level, Numbers::Param)? != 0.0;
                if let Some(st) = ifs.last_mut() {
                    st.live = c;
                    st.taken |= c;
                }
            }
            ".else" => {
                let st = ifs.last_mut().ok_or("`.else` without `.if`")?;
                if st.seen_else {
                    return Err("`.else` appears twice".into());
                }
                st.seen_else = true;
                st.live = st.parent && !st.taken;
                st.taken = true;
            }
            _ => {
                ifs.pop().ok_or("`.endif` without `.if`")?;
            }
        }
        Ok(())
    }

    fn process(&mut self, card: &Card) -> Result<(), String> {
        let word = first_word(&card.text);
        if word == ".model" {
            return self.model_card(card);
        }
        if word.starts_with('.') {
            return self.directive(card);
        }
        self.device(card)
    }

    fn model_card(&mut self, card: &Card) -> Result<(), String> {
        let level = self.level();
        let toks = tokenize(&card.text)?;
        let name = self.model_name(&toks[1])?;
        if !self.model_names.insert(name.clone()) {
            return Err(format!("Model `{name}` is defined twice"));
        }
        let mut out = vec![".model".to_string(), name];
        for t in &toks[2..] {
            out.push(self.scan(t, level)?);
        }
        self.emit(out.join(" "), true)
    }

    fn directive(&mut self, card: &Card) -> Result<(), String> {
        let level = self.level();
        let toks = tokenize(&card.text)?;
        if matches!(toks[0].as_str(), ".meas" | ".measure") {
            let text = self.meas_card(&toks, level)?;
            return self.emit(text, false);
        }
        let mut out = vec![match toks[0].as_str() {
            ".option" | ".opt" => ".options".to_string(),
            d => d.to_string(),
        }];
        for t in &toks[1..] {
            let mut t = self.scan(t, level)?;
            if matches!(out[0].as_str(), ".ic" | ".nodeset" | ".save") {
                t = self.local_vector(&t)?;
            }
            out.push(t);
        }
        self.emit(out.join(" "), false)
    }

    /// The flat name of `v(node)`, `v(a,b)` or `i(device)` in a subcircuit.
    fn local_vector(&self, text: &str) -> Result<String, String> {
        let level = self.level();
        let inner = text.split_once('(').and_then(|(f, r)| {
            let (names, tail) = r.split_once(')')?;
            Some((f, names, tail))
        });
        let Some((f, names, tail)) = inner.filter(|_| level > 0) else {
            return Ok(text.into());
        };
        let names = names
            .split(',')
            .map(|n| match f {
                "i" => Ok(self.device_name(n.trim())),
                _ => self.map_node(n.trim()),
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(format!("{f}({}){tail}", names.join(",")))
    }

    /// `.meas` cards keep vector names and `par('..')` / `param='..'` expressions verbatim:
    /// only `{..}` groups and parameter names after `=` become numbers here, and a
    /// `param=` expression just has its known parameters filled in (it also sees the
    /// results of other measurements, which only exist after the analysis).
    fn meas_card(&mut self, toks: &[String], level: usize) -> Result<String, String> {
        let is_param = toks
            .get(3)
            .is_some_and(|t| t.starts_with("param") || t.starts_with("expr"));
        let mut out = vec![".meas".to_string()];
        for (k, t) in toks.iter().enumerate().skip(1) {
            out.push(if k < 3 {
                t.clone()
            } else if is_param {
                self.meas_expression(t, level)?
            } else {
                self.meas_word(t, level)?
            });
        }
        Ok(out.join(" "))
    }

    fn meas_value(&mut self, rhs: &str, level: usize) -> Result<String, String> {
        let b = rhs.as_bytes();
        let group = match b.first() {
            Some(b'{') => matching(b, 0).filter(|&c| c + 1 == b.len()),
            Some(b'\'') if b.len() >= 2 && b[b.len() - 1] == b'\'' => Some(b.len() - 1),
            _ => None,
        };
        if let Some(close) = group {
            let v = self.numeric(&rhs[1..close], level)?;
            return Ok(fmt_num(v));
        }
        let bare = rhs.trim_start_matches(['+', '-']);
        if is_ident(bare) {
            if let Some(v) = self.param_value(bare, level)? {
                return Ok(fmt_num(if rhs.starts_with('-') { -v } else { v }));
            }
        }
        Ok(rhs.to_string())
    }

    fn meas_word(&mut self, tok: &str, level: usize) -> Result<String, String> {
        let tok = compact(tok);
        let tok = tok.as_str();
        match meas_assign(tok) {
            Some(i) => Ok(format!(
                "{}={}",
                &tok[..i],
                self.meas_value(&tok[i + 1..], level)?
            )),
            None if tok.starts_with(['{', '\'']) => self.meas_value(tok, level),
            None => Ok(tok.to_string()),
        }
    }

    fn meas_expression(&mut self, tok: &str, level: usize) -> Result<String, String> {
        let Some(i) = meas_assign(tok) else {
            return Ok(tok.to_string());
        };
        let (name, value) = tok.split_at(i + 1);
        let tok = self.inline_funcs(&compact(value), level, 0, &mut Vec::new())?;
        let b = tok.as_bytes();
        let mut out = compact(name);
        let mut k = 0;
        while k < b.len() {
            let c = b[k];
            if c.is_ascii_digit() || (c == b'.' && b.get(k + 1).is_some_and(u8::is_ascii_digit)) {
                let (_, end) = expr::literal_end(b, k, Numbers::Param);
                out.push_str(&tok[k..end.max(k + 1)]);
                k = end.max(k + 1);
            } else if ident_start(c) {
                let mut end = k;
                while end < b.len() && ident_char(b[end]) {
                    end += 1;
                }
                let name = &tok[k..end];
                let call = b[end..].iter().find(|c| **c != b' ') == Some(&b'(');
                match (
                    call,
                    if call {
                        None
                    } else {
                        self.param_value(name, level)?
                    },
                ) {
                    (false, Some(v)) => push_value(&mut out, v, b.get(end)),
                    _ => out.push_str(name),
                }
                k = end;
            } else {
                out.push(c as char);
                k += 1;
            }
        }
        Ok(out)
    }

    fn node_count(&self, letter: u8, toks: &[String]) -> Result<usize, String> {
        let need = |n: usize| {
            if toks.len() > n {
                Ok(())
            } else {
                Err(format!("`{}` has too few fields", toks[0]))
            }
        };
        Ok(match letter {
            b'r' | b'c' | b'l' | b'v' | b'i' | b'd' | b'f' | b'h' | b'w' => 2,
            b'j' | b'z' | b'u' => 3,
            // MOS devices have three (VDMOS) through seven (SOI)
            // nodes before the model name.
            b'm' => {
                need(4)?;
                (4..=8)
                    .find(|&i| {
                        toks.get(i)
                            .is_some_and(|name| self.find_model(name).is_some())
                    })
                    .map_or(4, |i| i - 1)
            }
            b's' | b't' | b'o' => 4,
            b'p' | b'y' => {
                let first_param = toks
                    .iter()
                    .position(|t| t.contains('='))
                    .unwrap_or(toks.len());
                first_param
                    .checked_sub(2)
                    .ok_or("CPL needs two terminal groups and a model")?
            }
            b'q' => {
                need(4)?;
                let three = self.find_model(&toks[4]).is_some();
                let four = toks.get(5).is_some_and(|t| self.find_model(t).is_some());
                match (three, four) {
                    (true, true) => {
                        return Err(format!(
                            "Cannot tell whether `{}` has a substrate node: `{}` and `{}` are both model names",
                            toks[0], toks[4], toks[5]
                        ))
                    }
                    (true, false) => 3,
                    (false, true) => 4,
                    (false, false) if toks.get(6).is_some_and(|t| self.find_model(t).is_some()) => 5,
                    (false, false) => {
                        return Err(format!(
                            "No defined model found for `{}` (looked at `{}`{})",
                            toks[0],
                            toks[4],
                            toks.get(5).map_or(String::new(), |t| format!(" and `{t}`"))
                        ))
                    }
                }
            }
            b'e' | b'g' => {
                need(3)?;
                let t = toks[3].as_str();
                if behavior::linear(toks) {
                    if t == "poly" && self.frames.len() > 1 {
                        return Err(format!(
                            "`{}`: a control node called `poly` cannot be used inside a .subckt",
                            toks[0]
                        ));
                    }
                    return Ok(4);
                }
                if ["table", "laplace", "freq"]
                    .iter()
                    .any(|k| behavior::is_word(t, k))
                {
                    return Err(format!(
                        "`{}`: `{t}` controlled sources are not supported",
                        toks[0]
                    ));
                }
                if ["value=", "vol=", "cur="].iter().any(|p| t.starts_with(p)) {
                    2
                } else {
                    4
                }
            }
            _ => 0,
        })
    }

    fn device(&mut self, card: &Card) -> Result<(), String> {
        let level = self.level();
        let first = first_word(&card.text);
        let letter = first.as_bytes()[0];
        if matches!(letter, b't' | b'o') && card.text.split(',').any(|part| part.trim().is_empty())
        {
            return Err("ic takes one to four values without empty fields".into());
        }
        if letter == b'a' {
            let tokens = crate::mixed::tokens(&card.text)?;
            if tokens.len() < 3 {
                return Err(format!("{first}: missing ports or model"));
            }
            let mut out = vec![self.device_name(first)];
            let mut named_source = false;
            let mut vector = false;
            for tok in &tokens[1..tokens.len() - 1] {
                if tok.starts_with('%') {
                    named_source = tok == "%vnam";
                } else if tok == "[" {
                    vector = true;
                } else if tok == "]" {
                    vector = false;
                    named_source = false;
                }
                out.push(
                    if matches!(tok.as_str(), "[" | "]" | "null") || tok.starts_with('%') {
                        tok.clone()
                    } else if named_source {
                        named_source = vector;
                        self.control_name(tok, CURRENTS)?
                    } else if let Some(n) = tok.strip_prefix('~') {
                        format!("~{}", self.map_node(n)?)
                    } else {
                        self.map_node(tok)?
                    },
                );
            }
            out.push(self.model_name(tokens.last().unwrap())?);
            // Preserve the supply from this instance's lexical scope
            // until the parser can identify mixed-domain connections.
            if let Some(v) = self.param_value("vcc", level)? {
                out.push(format!("__bridge_vcc={v}"));
            }
            return self.emit(out.join(" "), true);
        }
        if letter == b'r' {
            let (head, rest) =
                take_tokens(&card.text, 3).map_err(|_| "A resistor needs two nodes")?;
            let assignment = rest
                .trim_start()
                .strip_prefix('r')
                .and_then(|r| r.trim_start().strip_prefix('='));
            let positional = Some(rest.trim_start()).filter(|r| r.starts_with(['{', '\'']));
            if let Some(rhs) = assignment.or(positional) {
                let (value, tail) = split_trailing_params(rhs);
                if behaves(value) {
                    // inpcom lowers these to a current source. Preserve the
                    // caller's node scope, not the raw subcircuit labels.
                    let name = self.device_name(&format!("b{}", head[0]));
                    let pos = self.map_node(&head[1])?;
                    let neg = self.map_node(&head[2])?;
                    let value = self.behavioural(value, level)?;
                    let tail = self.scan(tail, level)?;
                    let line = format!(
                        "{name} {pos} {neg} i=v({pos},{neg})/({value}) reciproctc=1 {tail}"
                    );
                    return self.add_device(&name, line);
                }
            }
        }
        if letter == b'b' {
            return self.behavioural_source(card, level);
        }
        let toks = tokenize(&card.text)?;
        match letter {
            b'x' => return self.instance(&toks),
            b'k' => return self.coupling(&toks, level),
            b'e' | b'g' | b'f' | b'h' => {
                // VALUE, TABLE and POLY forms become ordinary cards.
                if let Ok((_, rest)) = take_tokens(&card.text, 3) {
                    if let Some(cards) = behavior::lower(&toks, rest, self)? {
                        for (name, text) in cards {
                            self.add_device(&name, text)?;
                        }
                        return Ok(());
                    }
                }
            }
            _ => {}
        }
        let n = self.node_count(letter, &toks)?;
        if toks.len() < 1 + n {
            return Err(format!("`{}` has too few nodes", toks[0]));
        }
        let name = self.device_name(&toks[0]);
        let mut out = vec![name.clone()];
        for t in &toks[1..1 + n] {
            out.push(self.map_node(t)?);
        }
        let rest = &toks[1 + n..];
        let need_rest = |what: &str| {
            if rest.is_empty() {
                Err(format!("`{}` is missing its {what}", toks[0]))
            } else {
                Ok(())
            }
        };
        match letter {
            b'r' | b'c' | b'l' => {
                need_rest("value")?;
                // The value and the model name may come in either order.
                for t in rest {
                    if !t.contains('=') && self.find_model(t).is_some() {
                        out.push(self.model_name(t)?);
                    } else {
                        out.push(self.positional(t, level)?);
                    }
                }
            }
            b'd' | b'q' | b'j' | b'z' | b'm' | b's' | b'o' | b'u' | b'p' | b'y' => {
                need_rest("model")?;
                let name = &rest[0];
                out.push(
                    self.scoped_model(name, letter == b'm')
                        .ok_or_else(|| format!("Model `{name}` is not defined"))?,
                );
                for t in &rest[1..] {
                    out.push(self.positional(t, level)?);
                }
            }
            b'w' => {
                need_rest("controlling source")?;
                out.push(self.control_name(&rest[0], CURRENTS)?);
                let model = rest
                    .get(1)
                    .ok_or_else(|| format!("`{}` is missing its model", toks[0]))?;
                out.push(self.model_name(model)?);
                for t in &rest[2..] {
                    out.push(self.positional(t, level)?);
                }
            }
            b'v' | b'i' => {
                for t in rest {
                    out.push(self.source_token(t, level)?);
                }
            }
            b't' => {
                for t in rest {
                    out.push(self.scan(t, level)?);
                }
            }
            b'e' | b'g' if n == 4 => {
                need_rest("gain")?;
                for t in rest {
                    out.push(self.positional(t, level)?);
                }
            }
            b'e' | b'g' => {
                let (key, value) = rest[0].split_once('=').unwrap_or((&rest[0], ""));
                let expr = self.behavioural(value, level)?;
                out.push(format!("{key}={expr}"));
                for t in &rest[1..] {
                    if !t.contains('=') {
                        return Err(format!(
                            "`{}`: unexpected `{t}`; wrap behavioural expressions in braces",
                            toks[0]
                        ));
                    }
                    out.push(self.scan(t, level)?);
                }
            }
            b'f' | b'h' => {
                need_rest("controlling source")?;
                out.push(self.control_name(&rest[0], CURRENTS)?);
                if rest.len() < 2 {
                    return Err(format!("`{}` is missing its gain", toks[0]));
                }
                for t in &rest[1..] {
                    out.push(self.positional(t, level)?);
                }
            }
            _ => return Err(format!("Unsupported device `{}`", toks[0])),
        }
        self.add_device(&name, out.join(" "))
    }

    fn control_name(&self, tok: &str, letters: &[u8]) -> Result<String, String> {
        if !letters.contains(&tok.as_bytes()[0]) || !is_node_name(tok, self.budget.limits) {
            return Err(format!(
                "`{tok}` must name a {} device",
                letters
                    .iter()
                    .map(|&c| (c as char).to_string())
                    .collect::<Vec<_>>()
                    .join("/")
            ));
        }
        Ok(self.device_name(tok))
    }

    fn coupling(&mut self, toks: &[String], level: usize) -> Result<(), String> {
        if toks.len() < 4 {
            return Err(format!(
                "`{}` needs two inductor names and a coupling value",
                toks[0]
            ));
        }
        let name = self.device_name(&toks[0]);
        let mut out = vec![name.clone()];
        for t in &toks[1..toks.len() - 1] {
            out.push(self.control_name(t, b"l")?);
        }
        out.push(self.positional(&toks[toks.len() - 1], level)?);
        self.add_device(&name, out.join(" "))
    }

    fn behavioural_source(&mut self, card: &Card, level: usize) -> Result<(), String> {
        let (head, rest) = take_tokens(&card.text, 3)?;
        let name = self.device_name(&head[0]);
        let n1 = self.map_node(&head[1])?;
        let n2 = self.map_node(&head[2])?;
        let r = rest.trim_start();
        let key = r
            .as_bytes()
            .first()
            .copied()
            .filter(|c| matches!(c, b'v' | b'i'));
        let after = key
            .and_then(|_| r[1..].trim_start().strip_prefix('='))
            .ok_or_else(|| format!("`{}` needs `v=expression` or `i=expression`", head[0]))?;
        let key = key.map_or('v', |c| c as char);
        let (expr_text, tail) = split_trailing_params(after);
        let expr = self.behavioural(expr_text, level)?;
        if expr.is_empty() {
            return Err(format!("`{}` has an empty expression", head[0]));
        }
        let mut out = vec![name.clone(), n1, n2, format!("{key}={expr}")];
        for t in tokenize(tail)? {
            out.push(self.scan(&t, level)?);
        }
        self.add_device(&name, out.join(" "))
    }

    fn instance(&mut self, toks: &[String]) -> Result<(), String> {
        let level = self.level();
        let stop = arguments(toks);
        if stop < 2 {
            return Err(format!("`{}` is missing its subcircuit name", toks[0]));
        }
        let sub = &toks[stop - 1];
        let given = assignments(&drop_params_marker(&toks[stop..]))?;
        let defs = self.defs;
        let found = lookup(defs, self.frames[level].def, sub)
            .ok_or_else(|| format!("Subcircuit `{sub}` is not defined"))?;
        let def = &defs[found];
        if self.frames.iter().any(|f| f.def == found) {
            return Err(format!("Subcircuit `{sub}` instantiates itself"));
        }
        if self.frames.len() > MAX_NESTING {
            return Err(format!("Subcircuits are nested deeper than {MAX_NESTING}"));
        }
        self.instances += 1;
        if self.budget.limits.exceeds(self.instances, MAX_INSTANCES) {
            return Err(format!(
                "The deck expands to more than {MAX_INSTANCES} subcircuit instances"
            ));
        }
        let actual = &toks[1..stop - 1];
        if actual.len() != def.ports.len() {
            return Err(format!(
                "`{}` connects {} node(s) but subcircuit `{sub}` has {} port(s)",
                toks[0],
                actual.len(),
                def.ports.len()
            ));
        }
        let mut ports = HashMap::new();
        for (p, a) in def.ports.iter().zip(actual) {
            let node = self.map_node(a)?;
            if p == "gnd" && node != "0" {
                return Err("A gnd subcircuit port must connect to ground".into());
            }
            ports.insert(p.clone(), node);
        }
        let mut overrides = HashMap::new();
        for (k, v) in given {
            if !def.header.iter().chain(&def.params).any(|(n, _)| *n == k) {
                // ngspice reports this only when there are no parameters at all.
                // `unknown_arguments` has warned about the others.
                if def.header.is_empty() && def.params.is_empty() {
                    return Err(format!("Subcircuit `{sub}` has no parameter `{k}`"));
                }
                continue;
            }
            overrides.insert(k, v);
        }
        let order = self.argument_order(found)?;
        let path = if self.frames[level].path.is_empty() {
            toks[0].clone()
        } else {
            format!("{}.{}", self.frames[level].path, toks[0])
        };
        if !self.instance_paths.insert(path.clone()) {
            return Err(format!("Instance `{}` is defined twice", toks[0]));
        }
        self.frames.push(Frame {
            def: found,
            path,
            ports,
            params: HashMap::new(),
        });
        self.set_arguments(found, &order, &overrides)?;
        self.run_body(found)?;
        self.frames.pop();
        Ok(())
    }
}

impl behavior::Scope for Expander<'_, '_, '_> {
    fn limits(&self) -> Limits {
        self.budget.limits
    }
    fn node(&self, name: &str) -> Result<String, String> {
        self.map_node(name)
    }
    fn source(&self, name: &str) -> Result<String, String> {
        self.control_name(name, CURRENTS)
    }
    fn device(&self, name: &str) -> String {
        self.device_name(name)
    }
    fn number(&mut self, token: &str) -> Result<String, String> {
        let level = self.level();
        self.positional(token, level)
    }
    fn expression(&mut self, text: &str) -> Result<String, String> {
        let level = self.level();
        self.behavioural(text, level)
    }
}

/// Splits a behavioural source's `v=` expression from trailing `tc1=...`-style parameters.
pub(super) fn split_trailing_params(after: &str) -> (&str, &str) {
    const KEYS: [&str; 8] = [
        "tc1",
        "tc2",
        "temp",
        "dtemp",
        "m",
        "ic",
        "reciproctc",
        "reciprocm",
    ];
    let b = after.as_bytes();
    let mut depth = 0i32;
    let mut quoted = false;
    for (i, &c) in b.iter().enumerate() {
        match c {
            b'\'' => quoted = !quoted,
            b'(' | b'{' if !quoted => depth += 1,
            b')' | b'}' if !quoted => depth -= 1,
            b' ' if depth == 0 && !quoted => {
                let rest = after[i..].trim_start();
                let end = rest
                    .bytes()
                    .position(|c| !ident_char(c))
                    .unwrap_or(rest.len());
                let tail = rest[end..].trim_start();
                if KEYS.contains(&&rest[..end]) && tail.starts_with('=') && !tail.starts_with("==")
                {
                    return (&after[..i], &after[i..]);
                }
            }
            _ => {}
        }
    }
    (after, "")
}

fn substitute_formals(
    body: &str,
    formals: &[String],
    args: &[String],
    limits: Limits,
) -> Result<String, String> {
    let b = body.as_bytes();
    let mut out = String::with_capacity(body.len());
    let mut i = 0;
    while i < b.len() {
        if starts_number(b, i) {
            let e = number_end(b, i);
            out.push_str(&body[i..e]);
            i = e;
        } else if ident_start(b[i]) {
            let s = i;
            while i < b.len() && ident_char(b[i]) {
                i += 1;
            }
            let name = &body[s..i];
            let mut j = i;
            while j < b.len() && b[j] == b' ' {
                j += 1;
            }
            let call = b.get(j) == Some(&b'(');
            if call && (name == "v" || name == "i") {
                if let Some(close) = matching(b, j) {
                    out.push_str(&body[s..=close]);
                    i = close + 1;
                    continue;
                }
            }
            match formals.iter().position(|f| f == name) {
                // A single word is pasted as it is, so it can complete an
                // exponent in the body. An expression needs its own group.
                Some(k) if !call && args[k].bytes().all(|c| ident_char(c) || c == b'.') => {
                    out.push_str(&args[k]);
                }
                Some(k) if !call => {
                    out.push('(');
                    out.push_str(&args[k]);
                    out.push(')');
                    if limits.exceeds(out.len(), MAX_EXPR_BYTES) {
                        return Err("Expression is too large after `.func` expansion".into());
                    }
                }
                _ => out.push_str(name),
            }
        } else {
            out.push(b[i] as char);
            i += 1;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;

    fn budget(cancel: &AtomicBool) -> Budget<'_> {
        Budget {
            context: Default::default(),
            cancel,
            start: Instant::now(),
            limits: crate::Limits::Bounded,
            work: 8_000_000_000,
            left: 8_000_000,
            notes: Vec::new(),
        }
    }
    fn run(deck: &str) -> Result<Vec<String>, String> {
        let cancel = AtomicBool::new(false);
        expand(deck, &mut budget(&cancel), None)
    }
    fn ok(deck: &str) -> Vec<String> {
        run(deck).unwrap_or_else(|e| panic!("{e}\n{deck}"))
    }
    fn err(deck: &str) -> String {
        match run(deck) {
            Ok(v) => panic!("expected an error, got {v:#?}\n{deck}"),
            Err(e) => e,
        }
    }

    #[test]
    fn title_comments_continuations_case_and_end() {
        let out = ok("My Title\n* comment\nR1 In 0 1K\n  \nV1 IN 0\n+ DC 5 ; inline\nr2 a b 2\n\n+ tc1=3\n.END\n* trailer\n");
        assert_eq!(out, ["r1 in 0 1k", "v1 in 0 dc 5", "r2 a b 2 tc1=3"]);
    }

    #[test]
    fn comments_between_continuations_follow_ngspice() {
        assert_eq!(ok("t\nr9 1 2 100\n* inline\n+ 200\n"), ["r9 1 2 100 200"]);
        assert_eq!(
            ok("t\nr1 a 0 1 $ note\nr2 a 0 2 // note\n"),
            ["r1 a 0 1", "r2 a 0 2"]
        );
        assert_eq!(ok("t\nr1 a 0 1\n; whole line\n$ also\n"), ["r1 a 0 1"]);
        assert_eq!(
            ok("t\nr1 a$b 0 1\n"),
            ["r1 a$b 0 1"],
            "`$` inside a word is not a comment"
        );
    }

    #[test]
    fn end_handling_and_empty_decks() {
        assert!(err("t\nr1 a 0 1\n.end x").contains(".end"));
        assert!(err("t\nr1 a 0 1\n.end\nr2 a 0 1").contains("line 4"));
        assert_eq!(ok("t\nr1 a 0 1"), ["r1 a 0 1"], "missing .end is tolerated");
        assert!(ok("t\n.end\n").is_empty());
        assert!(ok("t\n.end\n* nothing\n\n").is_empty());
        assert!(err("").contains("empty"));
        assert!(err("\n\n").contains("empty"));
        assert!(err("t\n+ x").contains("continuation"));
    }

    #[test]
    fn scoped_logic_table_and_array_literals() {
        let out = ok(r#"logic
.param and="0001" or="0111" both=or{and} delays="[1n 2n]"
.subckt child i o tab="0000" arr={delays}
.model m d_genlut table_values=tab input_delay={arr}
.ends
x1 in out child tab=both
.end"#);
        assert!(
            out.iter()
                .any(|s| s.contains("table_values=01110001 input_delay=[1n 2n]")),
            "{out:?}"
        );
        for text in ["file=foo", "[1 -]", "1 .end", "[1 2] out=3"] {
            let deck = format!("bad\n.param data=\"{text}\"\n.end");
            assert!(run(&deck).is_err());
        }
    }
    #[test]
    fn params_expressions_and_forward_references() {
        let out = ok("t\n.param a=2 b={a*3} c=late\n.param late=7\nr1 in n1 {b}\nr2 n1 0 'a+c'\nR3 n1 n2 b\nm1 n2 n1 0 0 nm w=a l=1u\n.model nm nmos level=1 vto={a/4} kp=1e-5\n");
        assert_eq!(
            out,
            [
                ".model nm nmos level=1 vto=0.5 kp=1e-5",
                "r1 in n1 6",
                "r2 n1 0 9",
                "r3 n1 n2 6",
                "m1 n2 n1 0 0 nm w=2 l=1u"
            ]
        );
    }

    #[test]
    fn parameter_errors() {
        assert!(err("t\n.param a={b}\n.param b={a}\nr1 x 0 1").contains("itself"));
        assert!(err("t\n.param a={a+1}\nr1 x 0 1").contains("itself"));
        assert_eq!(
            ok("t\n.param a=1\n.param a=2 a=3\nr1 x 0 {a}"),
            ["r1 x 0 3"]
        );
        assert!(err("t\n.param a={1/0}\nr1 x 0 1").contains("Division by zero"));
        assert!(err("t\n.param a={missing}\nr1 x 0 1").contains("Unknown name"));
        assert!(err("t\n.param a\nr1 x 0 1").contains("name=value"));
        assert!(err("t\n.param\nr1 x 0 1").contains("name=value"));
        assert!(err("t\n.param a = 2 * 3\nr1 x 0 1").contains("name=value"));
        assert!(err("t\n.param 1a=3\nr1 x 0 1").contains("name=value"));
        assert!(err("t\nr1 x 0 {zz}").contains("Unknown name"));
        assert!(err("t\nr1 x 0 {1+}").contains("line 2"));
        assert!(err("t\nr1 x 0 {1").contains("Unbalanced"));
        assert!(err("t\n.model dm d(is={1}e-14)\n").contains("after"));
        assert!(err("t\nr1 x 0 1{2}").contains("before"));
        assert!(err("t\nr1 x 0 {2}k").contains("after"));
        let long: String = (0..200)
            .map(|i| format!(".param p{i}={{p{}+1}}\n", i + 1))
            .collect();
        assert!(err(&format!("t\n{long}.param p200=1\nr1 x 0 {{p0}}")).contains("chained"));
    }

    #[test]
    fn param_spacing_and_assignment_forms() {
        let out = ok(
            "t\n.param a = 2 b= 3 c =4\n.param d={a+b+c},e=5\nr1 x 0 {d}\nr2 x 0 {e}\nr3 x 0 r=a\n",
        );
        assert_eq!(out, ["r1 x 0 9", "r2 x 0 5", "r3 x 0 r=2"]);
        let out = ok("t\n.param w=2\nm1 d g 0 0 nm w = w l ={w*2}\n.model nm nmos\n");
        assert_eq!(out[1], "m1 d g 0 0 nm w=2 l=4");
    }

    #[test]
    fn number_formatting_round_trips() {
        let out = ok("t\n.param a={1/3} b={1e-14} c={2.5e15} d={-0.0005} e={0.1+0.2} f={1e-4} g={123456789012}\nr1 x 0 {a}\nr2 x 0 {b}\nr3 x 0 {c}\nr4 x 0 {d}\nr5 x 0 {e}\nr6 x 0 {f}\nr7 x 0 {g}\n");
        let want = [
            1.0 / 3.0,
            1e-14,
            2.5e15,
            -0.0005,
            0.1 + 0.2,
            1e-4,
            123456789012.0,
        ];
        for (line, want) in out.iter().zip(want) {
            let got: f64 = line.split(' ').nth(3).unwrap().parse().unwrap();
            assert_eq!(got, want, "{line}");
        }
    }

    #[test]
    fn functions_and_conditionals() {
        let out = ok("t\n.param sel=1 w=3\n.func dbl(x) {2*x}\n.func addp(a,b) a+b+w\n.func tri(x,y,z) {x*y+z}\nr1 a 0 {dbl(w)}\nr2 a 0 {addp(1,2)}\nr3 a 0 {tri(1,2,3)}\nb1 a 0 v={dbl(v(a))+addp(1,2)}\n.if (sel==1)\nr4 a 0 11\n.elseif (sel==2)\nr4 a 0 22\n.else\nr4 a 0 33\n.endif\n.if (w>5)\nr5 a 0 1\n.endif\n");
        assert_eq!(
            out,
            [
                "r1 a 0 6",
                "r2 a 0 6",
                "r3 a 0 5",
                "b1 a 0 v=(2*(v(a)))+(1+2+3)",
                "r4 a 0 11"
            ]
        );
    }

    #[test]
    fn nested_and_chained_conditionals() {
        let deck = |s: i32, t: i32| {
            format!("t\n.param s={s} t={t}\n.if (s==1)\n.if (t==1)\nr1 a 0 11\n.else\nr1 a 0 12\n.endif\n.elseif (s==2)\nr1 a 0 20\n.if (t==1)\nr2 a 0 21\n.endif\n.else\nr1 a 0 30\n.endif\n")
        };
        assert_eq!(ok(&deck(1, 1)), ["r1 a 0 11"]);
        assert_eq!(ok(&deck(1, 2)), ["r1 a 0 12"]);
        assert_eq!(ok(&deck(2, 1)), ["r1 a 0 20", "r2 a 0 21"]);
        assert_eq!(ok(&deck(2, 2)), ["r1 a 0 20"]);
        assert_eq!(ok(&deck(3, 1)), ["r1 a 0 30"]);
        // a dead branch is never evaluated
        assert_eq!(
            ok("t\n.if (1)\nr1 a 0 1\n.else\nr1 a 0 {1/0}\n.endif\n"),
            ["r1 a 0 1"]
        );
        assert_eq!(
            ok("t\n.if (0)\n.if (1/0)\nr1 a 0 1\n.endif\n.endif\nr2 a 0 2\n"),
            ["r2 a 0 2"]
        );
        assert_eq!(ok("t\n.if {1}\nr1 a 0 1\n.endif\n"), ["r1 a 0 1"]);
    }

    #[test]
    fn conditional_errors() {
        assert!(err("t\n.if (1)\nr1 a 0 1\n").contains("endif"));
        assert!(err("t\n.endif\n").contains(".if"));
        assert!(err("t\n.else\n").contains(".if"));
        assert!(err("t\n.elseif (1)\n").contains(".if"));
        assert!(err("t\n.if (1)\n.else\n.else\n.endif").contains("twice"));
        assert!(err("t\n.if (1)\n.else\n.elseif (1)\n.endif").contains("after"));
        assert!(err("t\n.if\n.endif").contains("condition"));
        assert!(err("t\n.if (1)\n.param a=1\n.endif").contains("inside `.if`"));
        assert!(err("t\n.if (1)\n.subckt s a\n.ends\n.endif").contains("inside `.if`"));
        assert!(err("t\n.if (x)\n.endif").contains("Unknown name"));
        assert!(err("t\n.if (1\n.endif").contains("line 2"));
        assert!(err("t\n.endif x\n").contains("without"));
        let deep: String = ".if (1)\n".repeat(40) + &".endif\n".repeat(40);
        assert!(err(&format!("t\n{deep}")).contains("nested deeper"));
    }

    #[test]
    fn subcircuit_naming_matches_ngspice() {
        let deck = "t1\nVdrive in 0 1\nXamp in feedback out opamp gain=5\nRtop out feedback 2k\nRbottom feedback 0 1k\n.subckt opamp plus minus output gain=100000\n.param g2={gain*2}\n.model dm d(is=1e-14)\nEamp output 0 plus minus {g2}\nRint plus int 1k\nCint int gnd 1p\nD1 int 0 dm\nFx int 0 Vs 2\nVs int2 0 0\nKk1 Lx Ly 0.5\nLx a b 1m\nLy c d 1m\nBz int 0 v={v(plus,minus)*gain + i(vs)}\nXin plus minus sub2\n.ends opamp\n.subckt sub2 a b\nR1 a b 1\n.ends\n.op\n.end\n";
        assert_eq!(
            ok(deck),
            [
                ".model xamp:dm d(is=1e-14)",
                "vdrive in 0 1",
                "e.xamp.eamp out 0 in feedback 10",
                "r.xamp.rint in xamp.int 1k",
                "c.xamp.cint xamp.int 0 1p",
                "d.xamp.d1 xamp.int 0 xamp:dm",
                "f.xamp.fx xamp.int 0 v.xamp.vs 2",
                "v.xamp.vs xamp.int2 0 0",
                "k.xamp.kk1 l.xamp.lx l.xamp.ly 0.5",
                "l.xamp.lx xamp.a xamp.b 1m",
                "l.xamp.ly xamp.c xamp.d 1m",
                "b.xamp.bz xamp.int 0 v=v(in,feedback)*5+i(v.xamp.vs)",
                "r.xamp.xin.r1 in feedback 1",
                "rtop out feedback 2k",
                "rbottom feedback 0 1k",
                ".op"
            ]
        );
    }

    #[test]
    fn nested_overrides_and_dynamic_scope() {
        let out = ok("t\n.param a=2\nx1 n1 n2 outer p=3\n.subckt outer a b p=1\n.param q={p*2}\nr1 a m {q}\nx2 m b inner\n.model mm d(is={q})\n.ends\n.subckt inner a b\nr1 a b {q+p}\n.ends\n");
        assert_eq!(
            out,
            [
                ".model x1:mm d(is=6)",
                "r.x1.r1 n1 x1.m 6",
                "r.x1.x2.r1 x1.m n2 9"
            ],
            "inner sees the caller's q and p"
        );
    }

    #[test]
    fn header_defaults_see_overrides_and_overrides_use_caller_scope() {
        let deck = "t\n.param w=2\n.global vcc\n.subckt a1 p q params: w=5 k={w*2}\nr1 p vcc {w}\nr2 p q {k}\nx7 p q a2 w={w+1}\n.ends a1\n.subckt a2 p q w=100\nrr p q {w}\n.ends\nx1 1 2 a1 w=9\nx2 1 2 a1\nx3 1 2 a1 w={w}\n+ k=4\n";
        assert_eq!(
            ok(deck),
            [
                "r.x1.r1 1 vcc 9",
                "r.x1.r2 1 2 18",
                "r.x1.x7.rr 1 2 10",
                "r.x2.r1 1 vcc 5",
                "r.x2.r2 1 2 10",
                "r.x2.x7.rr 1 2 6",
                "r.x3.r1 1 vcc 2",
                "r.x3.r2 1 2 4",
                "r.x3.x7.rr 1 2 3"
            ]
        );
    }

    #[test]
    fn local_models_and_nested_definitions_are_scoped() {
        let deck = "t\n.model dd0 d\n.subckt a1 p q\n.model dd d(is=1e-14)\n.subckt nest x y\n.model dd d(is=2e-14)\nd9 x y dd\nd8 x y dd0\n.ends\nd1 p q dd\nxn p q nest\n.ends a1\nx1 1 2 a1\nx2 1 2 a1\n";
        assert_eq!(
            ok(deck),
            [
                ".model dd0 d",
                ".model x1:dd d(is=1e-14)",
                ".model x1:xn:dd d(is=2e-14)",
                ".model x2:dd d(is=1e-14)",
                ".model x2:xn:dd d(is=2e-14)",
                "d.x1.d1 1 2 x1:dd",
                "d.x1.xn.d9 1 2 x1:xn:dd",
                "d.x1.xn.d8 1 2 dd0",
                "d.x2.d1 1 2 x2:dd",
                "d.x2.xn.d9 1 2 x2:xn:dd",
                "d.x2.xn.d8 1 2 dd0"
            ]
        );
        assert!(
            err("t\n.subckt a p\n.subckt n x\nr1 x 0 1\n.ends\n.ends\nxn 1 n\n")
                .contains("not defined")
        );
        let out =
            ok("t\n.subckt a p\n.model m d\n.subckt n x\nd1 x 0 m\n.ends\nxn p n\n.ends\nx1 1 a\n");
        assert_eq!(
            out,
            [".model x1:m d", "d.x1.xn.d1 1 0 x1:m"],
            "a child uses its parent's model"
        );
    }

    #[test]
    fn local_functions_and_if_inside_instances() {
        let out = ok("t\n.param sel=1 w=3\nx1 a 0 s1 sel=2\nx2 a 0 s1 sel=3\n.subckt s1 p q sel=1\n.func loc(x) {x+sel}\nr1 p q {loc(1)}\n.if (sel==2)\nr2 p q 22\n.else\nr2 p q 33\n.endif\n.ends\n");
        assert_eq!(
            out,
            [
                "r.x1.r1 a 0 3",
                "r.x1.r2 a 0 22",
                "r.x2.r1 a 0 4",
                "r.x2.r2 a 0 33"
            ]
        );
    }

    #[test]
    fn global_ground_and_port_mapping() {
        let out = ok("t\n.global vcc VDD\nr5 vcc x 1\nx1 a b s\n.subckt s p q\nr1 p vcc 1\nr2 q vdd 1\nr3 p int 1\nr4 int gnd 1\nr5 q 0 1\n.ends\nv1 a gnd 1\n");
        assert_eq!(
            out,
            [
                "r5 vcc x 1",
                "r.x1.r1 a vcc 1",
                "r.x1.r2 b vdd 1",
                "r.x1.r3 a x1.int 1",
                "r.x1.r4 x1.int 0 1",
                "r.x1.r5 b 0 1",
                "v1 a 0 1"
            ]
        );
    }

    #[test]
    fn instance_and_header_forms() {
        let out = ok("t\nx1 a b s params: k=3\nx2 a b s k=1\nx3 a b s\nx4 a b s params:k=7\nx5 a b s k = 4\n.subckt s p q params: k=2\nr1 p q {k}\n.ends\n");
        assert_eq!(
            out,
            [
                "r.x1.r1 a b 3",
                "r.x2.r1 a b 1",
                "r.x3.r1 a b 2",
                "r.x4.r1 a b 7",
                "r.x5.r1 a b 4"
            ]
        );
    }

    #[test]
    fn controlling_sources_and_expressions_inside_instances() {
        let out = ok("t\nx1 in out s\n.subckt s a b\nvs a m 0\nf1 b 0 vs 2\nh1 b 0 vs 3\ne1 b 0 m 0 4\ng1 b 0 value={v(m)*i(vs)}\nb1 b 0 i={i(vs)*v(a,b)+1}\nw1 a b vs sw\n.model sw sw\nl1 a m 1\nl2 m 0 1\nk1 l1 l2 0.9\n.ends\n");
        assert_eq!(
            out,
            [
                ".model x1:sw sw",
                "v.x1.vs in x1.m 0",
                "f.x1.f1 out 0 v.x1.vs 2",
                "h.x1.h1 out 0 v.x1.vs 3",
                "e.x1.e1 out 0 x1.m 0 4",
                "g.x1.g1 out 0 g.x1.g1_int1 0 1",
                "bg.x1.g1 g.x1.g1_int1 0 v=v(x1.m)*i(v.x1.vs)",
                "b.x1.b1 out 0 i=i(v.x1.vs)*v(in,out)+1",
                "w.x1.w1 in out v.x1.vs x1:sw",
                "l.x1.l1 in x1.m 1",
                "l.x1.l2 x1.m 0 1",
                "k.x1.k1 l.x1.l1 l.x1.l2 0.9"
            ]
        );
    }

    #[test]
    fn behavioural_expression_handling() {
        let out = ok("t\n.param gain=4 off={-1}\nb1 o 0 v = v(in) * gain + off - 2 tc1=0.1\nb2 o 0 v='gain*v(in)'\nb3 o 0 i={max(v(a), 0) + table_free}\nb4 o 0 v={sin(2*pi*1k*time)}\n");
        assert_eq!(
            out,
            [
                "b1 o 0 v=v(in)*4+(-1)-2 tc1=0.1",
                "b2 o 0 v=4*v(in)",
                "b3 o 0 i=max(v(a),0)+table_free",
                "b4 o 0 v=sin(2*pi*1k*time)"
            ]
        );
        assert!(err("t\nb1 o 0\n").contains("v=expression"));
        assert!(err("t\nb1 o 0 x=1\n").contains("v=expression"));
        assert!(err("t\nb1 o 0 v=\n").contains("empty"));
        assert!(err("t\nx1 a s\n.subckt s a\nb1 a 0 v=@r1[i]\n.ends\n").contains("@"));
        assert!(ok("t\nb1 o 0 v=@r1[i]\nr1 o 0 1\n")[0].contains("@r1[i]"));
    }

    #[test]
    fn user_functions_nest_but_never_recurse() {
        let out =
            ok("t\n.param w=3\n.func f(x) {x*x}\n.func g(x,y) {f(x)+f(y)+w}\nr1 a 0 {g(2,f(3))}\n");
        assert_eq!(out, ["r1 a 0 88"]);
        assert!(err("t\n.func f(x) {f(x)}\nr1 a 0 {f(1)}").contains("itself"));
        assert!(err("t\n.func f(x) {g(x)}\n.func g(x) {f(x)}\nr1 a 0 {f(1)}").contains("itself"));
        assert!(err("t\n.func f(x) {x}\nr1 a 0 {f(1,2)}").contains("argument"));
        assert!(err("t\n.func sin(x) {x}\nr1 a 0 1").contains("built-in"));
        assert!(err("t\n.func v(x) {x}\nr1 a 0 1").contains("built-in"));
        assert!(err("t\n.func f(x) {x}\n.func f(y) {y}\nr1 a 0 1").contains("twice"));
        assert!(err("t\n.func f(x,x) {x}\n").contains("argument"));
        assert!(err("t\n.func f(x)\n").contains("no body"));
        assert!(err("t\n.func f x {x}\n").contains(".func"));
        assert!(err("t\nr1 a 0 {nosuch(1)}").contains("Unknown function"));
        assert!(err("t\nr1 a 0 {gauss(1,2,3)}").contains("random"));
        // formal arguments do not leak into v(...) references
        let out = ok("t\n.func h(a) {v(a)*a}\nb1 o 0 v={h(2)}\n");
        assert_eq!(out, ["b1 o 0 v=(v(a)*2)"]);
    }

    #[test]
    fn function_expansion_bombs_are_bounded() {
        let mut deck = String::from("t\n.func f0(x) {x+x}\n");
        for i in 1..30 {
            deck += &format!(".func f{i}(x) {{f{}(x)+f{}(x)}}\n", i - 1, i - 1);
        }
        deck += "r1 a 0 {f29(1)}\n";
        let e = err(&deck);
        assert!(
            e.contains("too large") || e.contains("nested deeper"),
            "{e}"
        );
        // one formal used thousands of times with a long argument
        let body = "x+".repeat(10_000) + "x";
        let arg = "1+".repeat(5_000) + "1";
        let deck = format!("t\n.func f(x) {{{body}}}\nr1 a 0 {{f({arg})}}\n");
        assert!(err(&deck).contains("too large"));
    }

    #[test]
    fn subcircuit_errors() {
        assert!(err("t\nx1 a b nosuch\n").contains("not defined"));
        assert!(err("t\nx1 a nosuch\n.subckt s a b\n.ends\n").contains("not defined"));
        assert!(err("t\nx1 a s\n.subckt s a b\n.ends\n").contains("port"));
        assert!(err("t\nx1 a b s\n.subckt s a\n.ends\n").contains("port"));
        assert!(err("t\nx1 a b s q=1\n.subckt s a b\n.ends\n").contains("no parameter"));
        assert!(err("t\nx1\n").contains("subcircuit name"));
        assert!(err("t\n.subckt s a b\nr1 a b 1\n").contains("never closed"));
        assert!(err("t\n.subckt s a\nr1 a 0 1\n.end\n").contains("never closed"));
        assert!(err("t\n.ends\n").contains("without"));
        assert!(err("t\n.subckt s a\n.ends\n.subckt s a\n.ends\n").contains("twice"));
        assert!(err("t\n.subckt s a a\n.ends\n").contains("port"));
        assert!(err("t\n.subckt s 0\n.ends\n").contains("port"));
        assert!(err("t\n.subckt\n.ends\n").contains("name"));
        assert!(err("t\nx1 a b s\nx1 c d s\n.subckt s a b\n.ends\n").contains("twice"));
    }

    #[test]
    fn recursion_and_expansion_bombs() {
        assert!(err("t\nx1 a s\n.subckt s p\nx2 p s\n.ends\n").contains("itself"));
        assert!(
            err("t\nx1 a s\n.subckt s p\nx2 p u\n.ends\n.subckt u p\nx3 p s\n.ends\n")
                .contains("itself")
        );
        // exponential fan-out with no devices stays bounded
        let mut deck = String::from("t\nx0 a s0\n");
        for i in 0..20 {
            deck += &format!(".subckt s{i} p\nxa p s{n}\nxb p s{n}\n.ends\n", n = i + 1);
        }
        deck += ".subckt s20 p\n.ends\n";
        let e = err(&deck);
        assert!(e.contains("instances"), "{e}");
        // device fan-out is bounded by the device cap
        let mut deck = String::from("t\nx0 a s0\n");
        for i in 0..13 {
            deck += &format!(".subckt s{i} p\nxa p s{n}\nxb p s{n}\n.ends\n", n = i + 1);
        }
        deck += ".subckt s13 p\nr1 p 0 1\n.ends\n";
        assert!(err(&deck).contains("4096"));
        // a deep chain trips the nesting cap, not the stack
        let mut deck = String::from("t\nx0 a s0\n");
        for i in 0..200 {
            deck += &format!(".subckt s{i} p\nx1 p s{}\n.ends\n", i + 1);
        }
        deck += ".subckt s200 p\n.ends\n";
        assert!(err(&deck).contains("nested deeper"));
        // deeply nested definitions
        let defs: String = (0..100)
            .map(|i| format!(".subckt d{i} p\n"))
            .collect::<String>()
            + &".ends\n".repeat(100);
        assert!(err(&format!("t\n{defs}")).contains("nested deeper"));
    }

    #[test]
    fn device_errors_and_refusals() {
        for (deck, needle) in [
            ("t\nr1 a 0\n", "value"),
            ("t\nr1 a\n", "nodes"),
            ("t\nd1 a 0 nomodel\n", "not defined"),
            ("t\nd1 a 0\n", "model"),
            ("t\nq1 c b e\n", "few"),
            (
                "t\nq1 c b e nomodel\n.model other npn\n",
                "No defined model",
            ),
            ("t\nm1 d g s b\n", "model"),
            ("t\nn1 a 0 b 0 z0=50\n", "not supported"),
            ("t\ne1 a 0 b 0\n", "gain"),
            ("t\nf1 a 0 r1 2\n", "must name"),
            ("t\nf1 a 0 v1\n", "gain"),
            ("t\nh1 a 0\n", "controlling"),
            ("t\nk1 l1 l2\n", "coupling"),
            ("t\nk1 r1 r2 0.5\n", "must name"),
            ("t\nw1 a b nov m\n", "must name"),
            ("t\nr1 a 0 1\nr1 b 0 2\n", "twice"),
            ("t\n.model m d\n.model m d\n", "twice"),
            ("t\n.model m\n", ".model"),
            ("t\n.model m=1 d\n", ".model"),
            ("t\nr1 a$ 0 1\nr2 {x 0 1", "Unbalanced"),
            ("t\nr1 (a 0 1\n", "Unbalanced"),
            ("t\nr1 a) 0 1\n", "Unbalanced"),
            ("t\nr1 'a 0 1\n", "Unterminated"),
            ("t\n.include foo.lib\n", "files"),
            ("t\n.inc foo.lib\n", "files"),
            ("t\n.lib x\n", "files"),
            ("t\n.control\n", "control"),
            ("t\n.frobnicate\n", "not a supported"),
            ("t\n.csparam x=1\n", "not supported"),
            ("t\n.title x\n", "not supported"),
            ("t\n1abc a 0 1\n", "not a device"),
            ("t\n.end foo\n", ".end"),
            ("t\nr1 a 0 \"x\"\n", "double quotes"),
            ("t\nr1 a 0 1\u{e9}\n", "non-ASCII"),
            ("t\nr1 a 0 1`\n", "backticks"),
            ("t\nr1 a 0 1\u{1}\n", "control character"),
            ("t\nr1 a 0 1\rx\n", "control character"),
        ] {
            let e = err(deck);
            assert!(e.contains(needle), "{deck:?} gave {e:?}, wanted {needle:?}");
        }
    }

    #[test]
    fn transistor_node_counts_follow_models() {
        let out = ok("t\n.model n3 npn\n.model p4 pnp\nq1 c b e n3\nq2 c b e s p4 2\nq3 c b e n3 2\nj1 d g s jm\n.model jm njf\nm1 d g s b nm w={2e-6}\n.model nm nmos\ns1 a b c d sw\n.model sw sw\nd1 a b n3 off\n");
        assert_eq!(
            &out[5..],
            [
                "q1 c b e n3",
                "q2 c b e s p4 2",
                "q3 c b e n3 2",
                "j1 d g s jm",
                "m1 d g s b nm w=2e-6",
                "s1 a b c d sw",
                "d1 a b n3 off"
            ]
        );
        assert!(err("t\n.model m npn\nq1 c b e m m\n").contains("Cannot tell"));
    }

    #[test]
    fn independent_source_forms() {
        let out = ok("t\n.param vdd=5 per=1m vlo=0\nv1 a 0 dc vdd ac 1\nv2 b 0 pulse(vlo {vdd} 0 1u 1u {per/2} per)\nv3 c 0 sin(0 1 1k) ac 1 90\ni1 d 0 pwl(0 0 1m 1 2m vdd) dc 0\nv4 e 0 {vdd*2}\nv5 f 0\n");
        assert_eq!(
            out,
            [
                "v1 a 0 dc 5 ac 1",
                "v2 b 0 pulse(0 5 0 1u 1u 0.0005 0.001)",
                "v3 c 0 sin(0 1 1k) ac 1 90",
                "i1 d 0 pwl(0 0 1m 1 2m 5) dc 0",
                "v4 e 0 10",
                "v5 f 0"
            ]
        );
    }

    #[test]
    fn directives_pass_through_with_substitution() {
        let out = ok("t\n.param tmax=1m n=5 t0=27 vmax=2 tol=1e-4\n.temp {t0+1}\n.OPTION reltol=tol method=gear\n.options itl1=n\n.tran 1u {tmax}\n.dc v1 0 {vmax} 0.1\n.ac dec 10 1 {1k*n}\n.ic v(a)={vmax} v(b)=0\n.nodeset v(c)=vmax\n.save all v(x1.int) i(vs) @r1[i]\n.noise v(out) vin dec 5 10 1k\n.op\n.tf v(out) vin\n");
        assert_eq!(
            out,
            [
                ".temp 28",
                ".options reltol=0.0001 method=gear",
                ".options itl1=5",
                ".tran 1u 0.001",
                ".dc v1 0 2 0.1",
                ".ac dec 10 1 5000",
                ".ic v(a)=2 v(b)=0",
                ".nodeset v(c)=2",
                ".save all v(x1.int) i(vs) @r1[i]",
                ".noise v(out) vin dec 5 10 1k",
                ".op",
                ".tf v(out) vin"
            ]
        );
    }

    #[test]
    fn model_cards_are_hoisted_and_scanned() {
        let out = ok("t\n.param q=3 n=1.5\nd1 a 0 dm\n.model dm D(IS=1e-14 N=n RS={q*2})\n");
        assert_eq!(out, [".model dm d(is=1e-14 n=1.5 rs=6)", "d1 a 0 dm"]);
        let out = ok("t\n.model dm d\n+ (is=1e-14\n+ n=1)\nd1 a 0 dm\n");
        assert_eq!(out[0], ".model dm d (is=1e-14 n=1)");
    }

    #[test]
    fn hierarchical_names_are_usable_in_directives() {
        let out = ok("t\nx1 a s\n.subckt s p\nr1 p int 1\nr2 int 0 1\n.ends\n.save v(x1.int) i(v1)\n.ic v(x1.int)=1\nv1 a 0 1\n");
        assert_eq!(
            out,
            [
                "r.x1.r1 a x1.int 1",
                "r.x1.r2 x1.int 0 1",
                ".save v(x1.int) i(v1)",
                ".ic v(x1.int)=1",
                "v1 a 0 1"
            ]
        );
    }

    #[test]
    fn limits_are_enforced() {
        let cancel = AtomicBool::new(true);
        assert!(expand("t\nr1 a 0 1\n", &mut budget(&cancel), None)
            .unwrap_err()
            .contains("cancelled"));
        assert!(err(&format!("t\n{}", "r1 a 0 1\n".repeat(20_001))).contains("lines"));
        assert!(err(&format!("t\nr1 a 0 1\n* {}\n", "x".repeat(1 << 20))).contains("1 MiB"));
        let long = format!("t\nr1 a 0 1\n{}", "+ 1\n".repeat(17_000));
        assert!(err(&long).contains("longer than"));
        let many: String = (0..4097).map(|i| format!("r{i} a 0 1\n")).collect();
        assert!(err(&format!("t\n{many}")).contains("4096"));
        let ok_many: String = (0..4096).map(|i| format!("r{i} a 0 1\n")).collect();
        assert_eq!(ok(&format!("t\n{ok_many}")).len(), 4096);
        let mut deck = String::from("t\n");
        for i in 0..50 {
            deck += &format!("x{i} a s\n");
        }
        deck += ".subckt s p\nr1 p 0 1\n.ends\n";
        assert_eq!(ok(&deck).len(), 50);
    }

    #[test]
    fn expanded_size_is_bounded() {
        let mut deck = String::from("t\nx0 a s\n.subckt s p\n");
        for i in 0..100 {
            deck += &format!(".model m{i} d(is=1e-14 {})\n", "n=1 ".repeat(1000));
        }
        deck += "r1 p 0 1\n.ends\n";
        for i in 1..300 {
            deck += &format!("x{i} a s\n");
        }
        assert!(err(&deck).contains("8 MiB"));
    }

    #[test]
    fn unused_subcircuits_are_still_checked() {
        assert!(err("t\n.subckt s a\n.control\n.ends\n").contains("control"));
        assert!(err("t\n.subckt s a\nn1 a 0 1\n.ends\n").contains("not supported"));
        assert!(err("t\n.subckt s a\n.if (1)\n.ends\n").contains("not closed"));
        assert_eq!(
            ok("t\n.subckt s a\nr1 a 0 1\n.ends\nr2 a 0 1\n"),
            ["r2 a 0 1"]
        );
    }

    #[test]
    fn errors_carry_line_and_instance_context() {
        let e = err("t\nx1 a s\n.subckt s p\nr1 p 0 {nosuch}\n.ends\n");
        assert!(e.starts_with("line 4 (in `x1`):"), "{e}");
        let e = err("t\nr1 a 0 1\nr2 a 0 {1/0}\n");
        assert!(e.starts_with("line 3:") && e.contains("Division"), "{e}");
        let e = err("t\nx1 a s\n.subckt s p\nx2 p u\n.ends\n.subckt u p\nr1 p 0 {1/0}\n.ends\n");
        assert!(e.starts_with("line 7 (in `x1.x2`):"), "{e}");
        let e = err("t\n.param a=1\n.param b={a/0}\nr1 x 0 1\n");
        assert!(e.contains("parameter `b`"), "{e}");
    }

    #[test]
    fn oracle_style_op_amp_deck() {
        let out = ok("Inverting amp\nVin in 0 DC 1\nXa in 0 out opamp\nR1 in n 1k\nR2 n out 4.7k\n.subckt opamp p m o\nRin p m 1meg\nEa x 0 p m 2e5\nRo x o 75\n.ends\n.dc Vin -1 1 0.5\n");
        assert_eq!(
            out,
            [
                "vin in 0 dc 1",
                "r.xa.rin in 0 1meg",
                "e.xa.ea xa.x 0 in 0 2e5",
                "r.xa.ro xa.x out 75",
                "r1 in n 1k",
                "r2 n out 4.7k",
                ".dc vin -1 1 0.5"
            ]
        );
    }

    #[test]
    fn behavioural_controlled_source_keywords() {
        for deck in [
            "t\ne1 a 0 poly(1) b 0 1 2\n",
            "t\ng1 a 0 poly(2) b 0 c 0 1\n",
            "t\nf1 a 0 poly(1) v1 1 2\n",
            "t\ne1 a 0 table {v(b)} = (0,0) (1,1)\n",
        ] {
            assert!(ok(deck).iter().any(|line| line.starts_with("b")));
        }

        assert_eq!(
            ok("t\n.param k=2\ne1 a 0 vol={v(b)*k}\ng1 a 0 cur='v(b)/1k'\nr1 b 0 1\ne2 c 0 value={k*v(b)}\n"),
            ["e1 a 0 e1_int1 0 1", "be1 e1_int1 0 v=v(b)*2", "g1 a 0 g1_int1 0 1", "bg1 g1_int1 0 v=v(b)/1k", "r1 b 0 1", "e2 c 0 e2_int1 0 1", "be2 e2_int1 0 v=2*v(b)"]
        );
        assert!(err("t\ne1 a 0 vol=v(b) * 2\n").contains("braces"));
    }

    #[test]
    fn repeated_scanning_and_evaluation_are_bounded() {
        let start = Instant::now();
        let long = "1+".repeat(14_900) + "1";
        let mut deck = format!("t\n.subckt s p\nr1 p 0 {{{long}}}\n.ends\n");
        for i in 0..3000 {
            deck += &format!("x{i} a s\n");
        }
        assert!(err(&deck).contains("too much expansion work"));
        let mut deck = String::from("t\n.subckt s p\n");
        for i in 0..2500 {
            deck += &format!(".param p{i}={{1+{i}}}\n");
        }
        deck += "r1 p 0 1\n.ends\n";
        for i in 0..64 {
            deck += &format!("x{i} a s\n");
        }
        assert!(err(&deck).contains("too many parameter evaluations"));
        assert!(start.elapsed().as_secs() < 20, "took {:?}", start.elapsed());
    }

    #[test]
    fn names_past_the_byte_cap_expand_only_unbounded() {
        let net = format!("n{}", "a".repeat(499));
        let device = format!("r{}", "b".repeat(499));
        let sub = format!("s{}", "c".repeat(499));
        let model = format!("m{}", "d".repeat(499));
        let decks = [
            format!("t\nv1 {net} 0 1\n{device} {net} 0 1k\n"),
            format!("t\n.subckt {sub} {net}\nr1 {net} 0 1k\n.ends\nx1 a {sub}\n"),
            format!("t\n.global {net}\nr1 {net} 0 1k\n"),
            format!("t\n.model {model} d(is=1e-14)\nd1 a 0 {model}\n"),
        ];
        let cancel = AtomicBool::new(false);
        for deck in &decks {
            assert!(run(deck).is_err(), "{deck}");
            let mut open = budget(&cancel);
            open.limits = Limits::Unbounded;
            expand(deck, &mut open, None).unwrap_or_else(|e| panic!("{e}\n{deck}"));
        }
        let exact = format!("t\nr1 {} 0 1k\n", "n".repeat(256));
        assert_eq!(ok(&exact).len(), 1);
        assert!(err(&format!("t\nr1 {} 0 1k\n", "n".repeat(257))).contains("not a valid"));
    }

    #[test]
    fn a_500_byte_net_and_device_name_simulate_only_unbounded() {
        let net = format!("n{}", "a".repeat(499));
        let device = format!("r{}", "b".repeat(499));
        let deck = format!("Long names\nv1 {net} 0 1\n{device} {net} 0 1k\n.op\n.end\n");
        let flag = AtomicBool::new(false);
        assert!(crate::run_with(&deck, &flag, Limits::Bounded).is_err());
        let (plots, _) = crate::run_with(&deck, &flag, Limits::Unbounded).unwrap();
        assert!(!plots.is_empty());
    }
}
