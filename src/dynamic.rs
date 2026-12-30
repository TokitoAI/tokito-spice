//! Dynamic operators inside B expressions, also used by E/G VALUE.
//! Each call has a private MNA row. ngspice's ddt is a sampled source:
//! it has no small-signal gain, and uses the previous solution at the
//! new time. idt is an extension with one unit of stored charge per unit
//! of state, so it uses the same integration history as a capacitor.
use crate::{expr, sparse, system, Circuit, Device};
use std::sync::Arc;

pub(super) const PREFIX: &str = "__dyn_state_";

#[derive(Clone, Debug)]
enum Kind {
    Integral(f64),
    Difference {
        samples: [Option<(f64, f64)>; 2],
        trial: f64,
        slope: f64,
    },
}

#[derive(Clone, Debug)]
pub(super) struct State {
    row: usize,
    input: Arc<Device>,
    kind: Kind,
}

/// Rewrite calls from the inside out, keeping commas within v(a,b) and
/// nested functions separate from the optional initial value of idt.
pub(super) fn extract(
    c: &Circuit,
    text: &str,
    base: usize,
    states: &mut Vec<State>,
) -> Result<String, String> {
    if text.contains(PREFIX) {
        return Err("Reserved internal state identifier".into());
    }
    if !text.contains("ddt") && !text.contains("idt") {
        return Ok(text.into());
    }
    expr::free_names(text, expr::Numbers::Source, c.limits)?;
    let mut out = String::new();
    let mut stack = Vec::new();
    for ch in text.chars() {
        match ch {
            '(' => {
                let head = out.trim_end();
                let start = head
                    .rfind(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                    .map_or(0, |i| i + 1);
                let op = match &head[start..] {
                    "ddt" => Some(false),
                    "idt" => Some(true),
                    _ => None,
                };
                stack.push((start, out.len() + 1, op, None));
            }
            ',' => {
                if let Some((_, _, Some(_), comma)) = stack.last_mut() {
                    if comma.replace(out.len()).is_some() {
                        return Err("Too many dynamic operator arguments".into());
                    }
                }
            }
            ')' => {
                let (start, body, op, comma) =
                    stack.pop().ok_or("Unbalanced dynamic expression")?;
                if let Some(integral) = op {
                    let input = out[body..comma.unwrap_or(out.len())].trim();
                    if input.is_empty() {
                        return Err("Dynamic operator requires an expression".into());
                    }
                    let row = base + states.len();
                    if c.limits.exceeds(row + 1, sparse::MAX_SIZE) {
                        return Err("Too many behavioural states".into());
                    }
                    let kind = if integral {
                        let ic = if let Some(j) = comma {
                            expr::eval_with(&out[j + 1..], c.limits, |_| None)?
                        } else {
                            0.
                        };
                        Kind::Integral(ic)
                    } else {
                        if comma.is_some() {
                            return Err("ddt takes one argument".into());
                        }
                        Kind::Difference {
                            samples: [None; 2],
                            trial: 0.,
                            slope: 0.,
                        }
                    };
                    let input = Arc::new(Device {
                        expr: input.into(),
                        behave: Some(crate::asrc::bind(c, input, base..row)?),
                        ..Default::default()
                    });
                    states.push(State { row, input, kind });
                    out.truncate(start);
                    out.push_str(&format!("({PREFIX}{row})"));
                    continue;
                }
            }
            _ => {}
        }
        out.push(ch);
    }
    Ok(out)
}

impl State {
    pub(super) fn input(&self) -> &Device {
        &self.input
    }
}

pub(super) fn initial(c: &Circuit, x: &mut [f64]) {
    for state in &c.dynamic {
        if let Kind::Integral(ic) = state.kind {
            x[state.row] = ic;
        }
    }
}

/// Snapshot the expression once per proposed step. Newton iterations see
/// the same difference. Retrying a rejected step only replaces the trial.
pub(super) fn predict(c: &mut Circuit, x: &[f64]) -> Result<(), String> {
    for i in 0..c.dynamic.len() {
        let state = &c.dynamic[i];
        if matches!(state.kind, Kind::Difference { .. }) {
            let value = system::behavior(c, &state.input, x)?;
            if let Kind::Difference {
                samples,
                trial,
                slope,
            } = &mut c.dynamic[i].kind
            {
                *trial = value;
                *slope = match *samples {
                    [Some((t0, _)), Some((t1, old))] => (value - old) / (t1 - t0),
                    _ => 0.,
                };
            }
        }
    }
    Ok(())
}

pub(super) fn accept(c: &mut Circuit) {
    for state in &mut c.dynamic {
        if let Kind::Difference { samples, trial, .. } = &mut state.kind {
            *samples = [samples[1], Some((c.time, *trial))];
        }
    }
}

pub(super) fn load(
    c: &Circuit,
    x: &[f64],
    y: &mut system::Load,
    jac: bool,
    ac: bool,
) -> Result<(), String> {
    for state in &c.dynamic {
        let i = state.row;
        match state.kind {
            Kind::Integral(_) if ac || c.time > 0. => {
                // d(state)/dt - input = 0, or jω state = input in AC.
                let input = &state.input;
                y.q[i] = x[i];
                y.stamp(i, i, 0., 1.);
                y.f[i] = -if jac {
                    system::gradients(c, input, x, |j, g| y.stamp(i, j, -g, 0.))?
                } else {
                    system::behavior(c, input, x)?
                };
            }
            Kind::Integral(ic) => {
                system::behavior(c, &state.input, x)?;
                y.q[i] = x[i];
                y.f[i] = x[i] - ic;
                y.stamp(i, i, 1., 1.);
            }
            Kind::Difference { slope, .. } => {
                if c.time == 0. {
                    system::behavior(c, &state.input, x)?;
                }
                y.f[i] = x[i] - slope;
                y.stamp(i, i, 1., 0.);
            }
        }
    }
    Ok(())
}

/// Rows of the `idt` states, which integrate like a capacitor charge.
pub(super) fn integrals(c: &Circuit) -> impl Iterator<Item = usize> + '_ {
    c.dynamic
        .iter()
        .filter(|s| matches!(s.kind, Kind::Integral(_)))
        .map(|s| s.row)
}

#[cfg(test)]
mod tests;
