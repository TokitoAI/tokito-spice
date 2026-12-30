//! Bounded, numeric changes to a flattened circuit. Only numeric literals
//! enter a card. Every edited deck goes back through the ordinary parser.
use super::*;

#[derive(Clone, Debug)]
pub(crate) struct Change {
    line: usize,
    model: bool,
    target: String,
    field: String,
    value: String,
}
impl Change {
    pub(super) fn parse(line: usize, model: bool, args: &str) -> Result<Self, String> {
        let bad = || {
            format!(
                "Line {line}: expected a device or model, optional parameter and a numeric value"
            )
        };
        let (lhs, rhs) = if let Some((a, b)) = args.split_once('=') {
            (a.trim(), b.trim())
        } else {
            let (a, b) = args.rsplit_once(char::is_whitespace).ok_or_else(bad)?;
            (a.trim(), b)
        };
        let value = number(rhs).map_err(|_| bad())?;
        let (target, field) = if let Some((name, param)) = lhs.split_once('[') {
            (
                name.trim_start_matches('@'),
                param.strip_suffix(']').ok_or_else(bad)?,
            )
        } else {
            lhs.split_once(char::is_whitespace)
                .map_or((lhs, ""), |(a, b)| (a, b.trim()))
        };
        if target.is_empty()
            || !target
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_.:-".contains(&b))
            || !field
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
            || (model && (field.is_empty() || matches!(field, "level" | "version")))
        {
            return Err(bad());
        }
        Ok(Self {
            line,
            model,
            target: target.into(),
            field: field.into(),
            value: format!("{value:e}"),
        })
    }
    pub(crate) fn apply(
        &self,
        lines: &mut [String],
        budget: &mut Budget<'_>,
    ) -> Result<(), String> {
        let err = |msg: &str| format!("Line {}: {} ({})", self.line, msg, self.target);
        let line = lines
            .iter_mut()
            .find(|line| {
                let mut tokens = line.split_ascii_whitespace();
                if self.model && tokens.next() != Some(".model") {
                    return false;
                }
                tokens.next() == Some(self.target.as_str())
            })
            .ok_or_else(|| err("unknown alteration target"))?;
        budget.tick(line.len())?;
        if self.model {
            // Require the field to be explicit. Do not guess a vendor alias
            // or change a model's family, version or bin selection.
            let start = line.split_ascii_whitespace().take(2).last().unwrap();
            let offset = start.as_ptr() as usize - line.as_ptr() as usize + start.len();
            let key = &self.field;
            let span = line[offset..]
                .match_indices(key)
                .find_map(|(pos, _)| {
                    let pos = pos + offset;
                    if !matches!(line.as_bytes()[pos - 1], b' ' | b'\t' | b'(' | b',') {
                        return None;
                    }
                    let tail = line[pos + key.len()..]
                        .trim_start()
                        .strip_prefix('=')?
                        .trim_start();
                    let at = line.len() - tail.len();
                    let token = tail.split([' ', '\t', ',', ')']).next()?;
                    number(token).ok()?;
                    Some(at..at + token.len())
                })
                .ok_or_else(|| err("altermod needs an explicit scalar model parameter"))?;
            line.replace_range(span, &self.value);
        } else {
            let element = self.target.as_bytes()[0];
            let field = self.field.as_str();
            let source = matches!(element, b'v' | b'i');
            let supported = match element {
                b'r' => matches!(field, "" | "r" | "resistance"),
                b'c' => matches!(field, "" | "c" | "capacitance"),
                b'l' => matches!(field, "" | "l" | "inductance"),
                b'v' | b'i' => matches!(field, "" | "dc"),
                _ => false,
            };
            if !supported {
                return Err(err("expected R, C, L or an independent source DC value"));
            }
            let mut tokens = line.split_ascii_whitespace().skip(3);
            let mut token = tokens.next().ok_or_else(|| err("missing element value"))?;
            if source && token == "dc" {
                token = tokens.next().ok_or_else(|| err("missing DC value"))?;
            }
            let token = if source {
                token.strip_prefix("dc=").unwrap_or(token)
            } else {
                token
            };
            if number(token).is_err() {
                return Err(err("expected an explicit scalar element value"));
            }
            let at = token.as_ptr() as usize - line.as_ptr() as usize;
            line.replace_range(at..at + token.len(), &self.value);
        }
        Ok(())
    }
}

// Expand numeric foreach loops before command validation. A variable can
// occupy one complete numeric token, never a command name or a fragment
// of an identifier. No environment or interpreter variables are read.
pub(super) fn commands<'a>(
    deck: &'a str,
    budget: &mut Budget<'_>,
) -> Result<Vec<(usize, Cow<'a, str>)>, String> {
    let limits = budget.limits;
    let mut result = vec![];
    let mut inside = false;
    let mut block = Vec::new();
    for (i, line) in deck.lines().enumerate() {
        budget.poll()?;
        let text = line.split(';').next().unwrap_or("").trim();
        if i != 0 && inside && !text.eq_ignore_ascii_case(".endc") {
            if !text.is_empty() && !text.starts_with('*') {
                if limits.exceeds(block.len() + 1, 128) || limits.exceeds(text.len(), 2048) {
                    return Err(format!("Line {}: .control exceeds limits", i + 1));
                }
                block.push((i, text));
            }
            continue;
        }
        if inside {
            expand(&block, &mut Vec::new(), &mut result, &mut 0, budget)?;
            inside = false;
            block.clear();
        } else if i != 0 && text.eq_ignore_ascii_case(".control") {
            inside = true;
        }
        result.push((i, Cow::Borrowed(line)));
    }
    if inside {
        return Err("Expected .endc".into());
    }
    Ok(result)
}

fn expand<'a>(
    block: &[(usize, &'a str)],
    vars: &mut Vec<(String, String)>,
    result: &mut Vec<(usize, Cow<'a, str>)>,
    work: &mut usize,
    budget: &mut Budget<'_>,
) -> Result<(), String> {
    let limits = budget.limits;
    let mut idx = 0;
    while idx < block.len() {
        // Every expanded command observes cancellation, so a loop whose
        // count or nesting is unbounded can still be stopped.
        budget.poll()?;
        let (line, text) = block[idx];
        idx += 1;
        result
            .try_reserve(1)
            .map_err(|_| "Expanded .control exceeds available memory".to_string())?;
        *work += 1;
        if limits.exceeds(*work, 256) {
            return Err("Expanded .control exceeds command budget".into());
        }
        let mut tokens = text.split_ascii_whitespace();
        let cmd = tokens.next().unwrap();
        if cmd.eq_ignore_ascii_case("end") {
            return Err(format!("Line {}: unexpected end", line + 1));
        }
        let repeat = cmd.eq_ignore_ascii_case("repeat");
        if repeat || cmd.eq_ignore_ascii_case("foreach") {
            let bad = || {
                if repeat {
                    format!(
                        "Line {}: expected repeat with a count of 1–128 and a body ending with end",
                        line + 1
                    )
                } else {
                    format!("Line {}: expected foreach name followed by 1–16 numbers and a body ending with end",line+1)
                }
            };
            let name = tokens.next().ok_or_else(bad)?.to_ascii_lowercase();
            if vars.len() >= 4
                || (!repeat && !name.starts_with(|c: char| c.is_ascii_alphabetic()))
                || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                || (!repeat && vars.iter().any(|v| v.0 == name))
            {
                return Err(bad());
            }
            let mut depth = 1;
            let stop = (idx..block.len())
                .find(|&k| {
                    let t = block[k].1;
                    if t.eq_ignore_ascii_case("end") {
                        depth -= 1;
                    } else if t.split_ascii_whitespace().next().is_some_and(|s| {
                        s.eq_ignore_ascii_case("foreach") || s.eq_ignore_ascii_case("repeat")
                    }) {
                        depth += 1;
                    }
                    depth == 0
                })
                .ok_or_else(bad)?;
            if repeat {
                let n = name.parse::<usize>().map_err(|_| bad())?;
                if n == 0 || limits.exceeds(n, 128) || tokens.next().is_some() || stop == idx {
                    return Err(bad());
                }
                // Count a repeat toward the common nesting bound without
                // exposing a loop variable in the input namespace.
                vars.push((String::new(), String::new()));
                for _ in 0..n {
                    expand(&block[idx..stop], vars, result, work, budget)?;
                }
                vars.pop();
                idx = stop + 1;
                continue;
            }
            let values = tokens.collect::<Vec<_>>();
            if values.is_empty() || limits.exceeds(values.len(), 16) || stop == idx {
                return Err(bad());
            }
            for val in values {
                let v = number(val).map_err(|_| bad())?;
                vars.push((name.clone(), format!("{v:e}")));
                expand(&block[idx..stop], vars, result, work, budget)?;
                vars.pop();
            }
            idx = stop + 1;
        } else if text.contains('$') && !vars.is_empty() {
            let mut line_text = String::new();
            for token in text.split_inclusive(|c: char| c.is_ascii_whitespace() || c == '=') {
                let part = token.trim_end_matches(|c: char| c.is_ascii_whitespace() || c == '=');
                if let Some(name) = part.strip_prefix('$') {
                    let value = vars
                        .iter()
                        .find(|v| !name.is_empty() && v.0.eq_ignore_ascii_case(name))
                        .ok_or_else(|| format!("Line {}: unknown foreach variable", line + 1))?;
                    line_text.push_str(&value.1);
                    line_text.push_str(&token[part.len()..]);
                } else {
                    line_text.push_str(token);
                }
            }
            result.push((line, Cow::Owned(line_text)));
        } else {
            result.push((line, Cow::Borrowed(text)));
        }
    }
    Ok(())
}

/// alterparam edits the definition used at the next reset. It never
/// substitutes text into an expression or a device name.
#[derive(Clone, Debug)]
pub(crate) struct Parameter {
    pub line: usize,
    pub scope: Option<String>,
    pub name: String,
    pub value: f64,
}
impl Parameter {
    pub(super) fn parse(line: usize, args: &str) -> Result<Self, String> {
        let bad = || format!("Line {line}: expected alterparam [subcircuit] name = number");
        let (lhs, rhs) = args.split_once('=').ok_or_else(bad)?;
        let mut fields = lhs.split_whitespace();
        let first = fields.next().ok_or_else(bad)?;
        let (scope, name) = if let Some(second) = fields.next() {
            (Some(first), second)
        } else {
            (None, first)
        };
        if fields.next().is_some()
            || !name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
            || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            || scope.is_some_and(|s| {
                !s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"_.:-".contains(&b))
            })
        {
            return Err(bad());
        }
        Ok(Self {
            line,
            scope: scope.map(String::from),
            name: name.into(),
            value: number(rhs.trim()).map_err(|_| bad())?,
        })
    }
}
#[derive(Default, Clone)]
pub(crate) struct State {
    pub changes: Vec<Change>,
    pub parameters: Vec<Parameter>,
    pub temperature: Option<f64>,
}
impl State {
    pub(super) fn reset(&mut self, edits: &mut Vec<Parameter>) {
        self.changes.clear();
        self.temperature = None;
        for edit in edits.drain(..) {
            self.parameters
                .retain(|p| p.scope != edit.scope || p.name != edit.name);
            self.parameters.push(edit);
        }
    }
}
