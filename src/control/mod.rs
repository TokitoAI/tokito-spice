//! A bounded list of analysis and post-processing requests. Control input
//! never reaches a shell, a file API or a general purpose interpreter.
use super::*;
use std::borrow::Cow;
mod alter;
use alter::Parameter;
pub(crate) use alter::{Change, State};
mod data;
mod presentation;
mod vector;
use data::{canon, fmt_e, IPlot, Vector};
#[cfg(test)]
mod tests;

/// Bytes a bounded run lets the control report grow to.
pub(crate) const REPORT_BYTES: usize = 1_000_000;

#[derive(Default)]
pub(super) struct Plan {
    pub(super) seed: Option<u32>,
    run: bool,
    states: Vec<State>,
    groups: Vec<Vec<(usize, String, String)>>,
}

// Lower explicit analysis commands to normal cards so they pass the same
// expansion, validation, solve and output limits as the rest of the deck.
pub(super) fn prepare<'a>(
    deck: &'a str,
    budget: &mut Budget<'_>,
) -> Result<(Cow<'a, str>, Plan), String> {
    let limits = budget.limits;
    let mut plan = Plan::default();
    if !deck.lines().skip(1).any(|l| {
        l.split_whitespace()
            .next()
            .is_some_and(|s| s.eq_ignore_ascii_case(".control"))
    }) {
        return Ok((Cow::Borrowed(deck), plan));
    }
    let mut clean = String::new();
    let mut state = State::default();
    let mut edits = Vec::new();
    let mut pending = false;
    let (mut inside, mut done, mut quit, mut analyses, mut count) = (false, false, false, false, 0);
    let mut depth = 0usize;
    let mut ended = false;
    let mut removed = false;
    for (i, raw) in alter::commands(deck, budget)? {
        budget.poll()?;
        let raw = raw.as_ref();
        let text = raw
            .split(';')
            .next()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let (cmd, args) = text
            .split_once(char::is_whitespace)
            .map_or((text.as_str(), ""), |(a, b)| (a, b.trim()));
        let err = |msg: &str| format!("Line {}: .control {msg}", i + 1);
        if i == 0 {
            clean.push_str(raw);
            clean.push('\n');
            continue;
        }
        if cmd == ".control" {
            if inside || done || depth != 0 || ended || !args.is_empty() {
                return Err(err("requires one top-level block"));
            }
            inside = true;
        } else if cmd == ".endc" {
            if !inside || !args.is_empty() {
                return Err(err("has an unexpected .endc"));
            }
            inside = false;
            done = true;
        } else if !inside {
            match cmd {
                ".subckt" | ".if" => depth += 1,
                _ if cmd.starts_with(".if(") => depth += 1,
                ".ends" | ".endif" => depth = depth.saturating_sub(1),
                ".end" => ended = true,
                _ => {}
            }
            analyses |= is_analysis(cmd.strip_prefix('.').unwrap_or(""));
            clean.push_str(raw);
            clean.push('\n');
        } else if !cmd.is_empty() && !cmd.starts_with('*') {
            count += 1;
            if limits.exceeds(count, 128) || limits.exceeds(text.len(), 2048) || quit {
                return Err(err("exceeds limits or follows quit"));
            }
            if text.contains(['<', '>', '|', '`', '$', '&', '\\']) {
                return Err(err("does not support redirection or substitution"));
            }
            if (is_analysis(cmd) || cmd == "run") && limits.exceeds(plan.groups.len() + 1, 16) {
                return Err(err("at most 16 analyses"));
            }
            if removed && cmd != "quit" {
                return Err(err("cannot reference a circuit after remcirc"));
            }
            match cmd {
                "remcirc" if args.is_empty() && !plan.groups.is_empty() => removed = true,
                "alterparam" => edits.push(Parameter::parse(i + 1, args)?),
                "set" if matches!(args, "noaskquit" | "nomoremode" | "noacct") => {}
                "set" => {
                    let (_, rhs) = args
                        .split_once('=')
                        .filter(|(k, _)| k.trim() == "temp")
                        .ok_or_else(|| err("unsupported set option"))?;
                    let value = number(rhs.trim())
                        .map_err(|_| err("set temp requires one finite number"))?;
                    if value <= -273.15 {
                        return Err(err("temperature must be above absolute zero"));
                    }
                    state.temperature = Some(value);
                    pending = true;
                }
                "alter" | "altermod" => {
                    state
                        .changes
                        .push(Change::parse(i + 1, cmd == "altermod", args)?);
                    pending = true;
                }
                "reset" if args.is_empty() => {
                    pending = !edits.is_empty();
                    state.reset(&mut edits);
                }
                "setseed" if plan.seed.is_none() && plan.groups.is_empty() => {
                    plan.seed = Some(
                        args.parse::<u32>()
                            .ok()
                            .filter(|s| (1..=i32::MAX as u32).contains(s))
                            .ok_or_else(|| {
                                err("setseed requires an integer from 1 to 2147483647 before run")
                            })?,
                    );
                }
                "run" if args.is_empty() && (plan.run || plan.groups.is_empty()) => {
                    plan.run = true;
                    plan.groups.push(Vec::new());
                    plan.states.push(state.clone());
                    pending = false;
                }
                c if is_analysis(c) && !plan.run => {
                    plan.groups.push(Vec::new());
                    plan.states.push(state.clone());
                    pending = false;
                    clean.push('.');
                    clean.push_str(&text);
                    clean.push('\n');
                }
                "save" if plan.groups.is_empty() && !args.is_empty() => {
                    clean.push('.');
                    clean.push_str(&text);
                    clean.push('\n');
                }
                "quit" if matches!(args, "" | "0") => quit = true,
                "let" | "plot" | "print" | "eprint" | "display" | "meas" | "measure" => {
                    let group = plan
                        .groups
                        .last_mut()
                        .ok_or_else(|| err("needs run or an analysis before vector commands"))?;
                    group.push((i + 1, cmd.into(), args.into()));
                }
                _ => return Err(err(&format!("command `{cmd}` is not supported"))),
            }
        }
    }
    if !edits.is_empty() {
        return Err("alterparam requires reset to apply its changes".into());
    }
    if pending {
        return Err("Expected an analysis after circuit alterations".into());
    }
    if inside || !done || plan.groups.is_empty() {
        return Err("Expected .control, run or an analysis, and .endc".into());
    }
    if analyses && !plan.run {
        return Err("Use run for analysis cards outside .control".into());
    }
    Ok((Cow::Owned(clean), plan))
}

fn is_analysis(cmd: &str) -> bool {
    matches!(
        cmd,
        "op" | "dc" | "ac" | "tran" | "pss" | "tf" | "sens" | "noise" | "pz" | "disto" | "sp"
    )
}

impl Plan {
    pub(super) fn count(&self, width: usize, limits: Limits) -> Result<usize, String> {
        if !self.run && !self.groups.is_empty() && self.groups.len() != width {
            return Err("Ambiguous .control analysis order".into());
        }
        let repeats = if self.run { self.groups.len() } else { 1 };
        width
            .checked_mul(repeats)
            .filter(|n| !limits.exceeds(*n, 16))
            .ok_or_else(|| "Expected at most 16 analyses including repeated runs".into())
    }
    fn group(&self, index: usize, width: usize) -> usize {
        if self.run {
            index / width
        } else {
            index
        }
    }
    pub(super) fn state(&self, index: usize, width: usize) -> Option<&State> {
        self.states.get(self.group(index, width))
    }

    pub(super) fn listing<'a>(
        &self,
        index: usize,
        width: usize,
        c: &Circuit,
        report: &'a mut String,
    ) -> Result<Option<mixed::Listing<'a>>, String> {
        if self.groups.is_empty() || self.run && !(index + 1).is_multiple_of(width) {
            return Ok(None);
        }
        let mut names = Vec::new();
        for (_, cmd, args) in &self.groups[self.group(index, width)] {
            if cmd == "eprint" {
                if args.is_empty() {
                    return Err("eprint needs node names".into());
                }
                names.push(args.as_str());
            }
        }
        if names.is_empty() {
            return Ok(None);
        }
        Ok(Some(mixed::Listing::new(
            &c.mixed,
            &names.join(" "),
            report,
            c.limits,
        )?))
    }

    pub(super) fn apply(
        &self,
        index: usize,
        total: usize,
        kind: &str,
        batch: &mut Vec<Plot>,
        budget: &mut Budget<'_>,
        report: &mut String,
    ) -> Result<(), String> {
        if self.groups.is_empty() || self.run && !(index + 1).is_multiple_of(total) {
            return Ok(());
        }
        if !self.run && total != self.groups.len() {
            return Err("Ambiguous .control analysis order".into());
        }
        let commands = &self.groups[self.group(index, total)];
        if commands.is_empty() {
            return Ok(());
        }
        // A nested DC sweep is a single vector in ngspice. Other analyses
        // can supply heterogeneous result plots, e.g. integrated noise.
        let start = if batch
            .first()
            .is_some_and(|p| p.name.starts_with("DC transfer characteristic"))
        {
            0
        } else {
            batch.len().saturating_sub(1)
        };
        let mut p = IPlot::from_engine(&batch[start..])?;
        let mut work = 8_000_000usize;
        for (line, cmd, args) in commands {
            budget.tick(1)?;
            if cmd == "eprint" {
                if kind != ".tran" {
                    return Err("eprint requires transient analysis".into());
                }
                continue;
            }
            if matches!(cmd.as_str(), "meas" | "measure") {
                let count = p
                    .slots
                    .iter()
                    .filter(|s| s.export)
                    .map(|s| s.data.len())
                    .sum::<usize>();
                work = measurement_work(work, count, budget)?;
                let (name, value, unit) = measure::control(kind, args, &p.to_plots(), budget)
                    .map_err(|e| format!("Line {line}: {cmd}: {e}"))?;
                let key = canon(&name);
                if p.find(&key).is_some() {
                    return Err(format!(
                        "Line {line}: measurement {name} would overwrite an existing vector"
                    ));
                }
                let scalar = Vector::scalar(value);
                print_vector(report, &name, &scalar, budget.limits)?;
                p.put(&key, &name, &unit, scalar, false);
                continue;
            }
            process(&mut p, cmd, args, budget, report, &mut work)
                .map_err(|e| format!("Line {line}: {cmd}: {e}"))?;
        }
        let updated = p.to_plots();
        if updated.is_empty() {
            return Err("No control waveforms remain".into());
        }
        batch.truncate(start);
        batch.extend(updated);
        Ok(())
    }
}

fn measurement_work(work: usize, count: usize, budget: &mut Budget<'_>) -> Result<usize, String> {
    if !budget.limits.bounded() {
        return Ok(work);
    }
    work.checked_sub(count)
        .ok_or_else(|| budget.resource(count, "Control vector work limit exceeded"))
}

fn process(
    p: &mut IPlot,
    cmd: &str,
    args: &str,
    b: &mut Budget<'_>,
    report: &mut String,
    work: &mut usize,
) -> Result<(), String> {
    let args = if cmd == "plot" {
        presentation::expressions(p, args, report, b.limits)?
    } else {
        Cow::Borrowed(args)
    };
    let args = args.as_ref();
    if cmd == "display" || args == "all" && matches!(cmd, "print" | "plot") {
        if cmd == "display" && !args.is_empty() {
            return Err("Expected display without arguments".into());
        }
        if cmd == "plot" {
            return Ok(());
        }
        for s in &p.slots {
            if cmd == "print" {
                if s.export {
                    print_vector(report, &s.shown, &s.data, b.limits)?;
                }
                continue;
            }
            if b.limits.exceeds(report.len(), REPORT_BYTES) {
                return Err("Control log limit exceeded".into());
            }
            report.push_str(&format!("{} ({} samples)\n", s.shown, s.data.len()));
        }
        return Ok(());
    }
    let (target, expr) = if cmd == "let" {
        let (key, expr) = args
            .split_once('=')
            .ok_or("Expected let name = expression")?;
        let key = key.trim();
        if !key.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
            || key.len() > 80
            || !key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            return Err("Invalid vector name".into());
        }
        (Some(key), expr.trim())
    } else {
        (None, args)
    };
    if expr.is_empty() {
        return Err("Missing vector expression".into());
    }
    let mut rest = expr;
    while !rest.is_empty() {
        let (value, tail) = vector::evaluate(p, rest, work, b)?;
        let name = target.unwrap_or_else(|| rest[..rest.len() - tail.len()].trim());
        if target.is_some() && !tail.is_empty() {
            return Err("Unexpected text after expression".into());
        }
        if cmd == "print" {
            print_vector(report, name, &value, b.limits)?;
        }
        let key = canon(name);
        if target.is_some() || p.find(&key).is_none() && p.find(name).is_none() {
            if b.limits.exceeds(p.slots.len() + 1, 4096) {
                return Err("Too many vectors".into());
            }
            b.output(value.len() * (1 + usize::from(value.is_complex())))?;
            p.put(&key, name, "", value, true);
        }
        rest = tail;
    }
    Ok(())
}

fn print_vector(
    report: &mut String,
    name: &str,
    value: &Vector,
    limits: Limits,
) -> Result<(), String> {
    report.push_str(&format!("{name} ="));
    for i in 0..value.len() {
        if limits.exceeds(report.len(), REPORT_BYTES) {
            return Err("Control log limit exceeded".into());
        }
        let (r, j) = value.at(i);
        report.push_str(&format!(" {}", fmt_e(r, 6)));
        if value.is_complex() {
            report.push_str(&format!(",{}", fmt_e(j, 6)));
        }
    }
    report.push('\n');
    Ok(())
}
