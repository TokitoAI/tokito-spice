//! Iteration state for the Statz MESFET and the two HFET levels.

use super::{agree, gate, pn, vars, Core, Device, Kind, Limits, Phase};
use crate::semi::{Out, D};
use crate::system::Load;

pub(in crate::semi) struct Channel {
    pub(in crate::semi) nodes: [usize; 3],
    pub(in crate::semi) ty: f64,
    pub(in crate::semi) mult: f64,
    pub(in crate::semi) threshold: f64,
    pub(in crate::semi) junction: Option<(f64, f64)>,
    // Level 5 keeps distinct state voltages for its gate capacitances,
    // even when the capacitances and junctions share the same nodes.
    pub(in crate::semi) contacts: Option<[usize; 2]>,
}

fn channel(kind: &Kind) -> Option<Channel> {
    match kind {
        Kind::Fet(m) => m.iteration(),
        Kind::Hfet(m) => Some(m.iteration()),
        _ => None,
    }
}

pub(super) fn covers(kind: &Kind) -> bool {
    channel(kind).is_some()
}

type Bias = [f64; 4];

#[derive(Clone, Default)]
struct Point {
    bias: Bias,
    current: [f64; 2],
    slope: [Bias; 2],
}

impl Point {
    fn predict(&self, bias: Bias) -> [f64; 2] {
        std::array::from_fn(|k| {
            self.current[k]
                + self.slope[k]
                    .iter()
                    .zip(bias.into_iter().zip(self.bias))
                    .map(|(g, (v, old))| g * (v - old))
                    .sum::<f64>()
        })
    }
}

#[derive(Clone, Default)]
pub(super) struct State {
    trial: Point,
    accepted: [Point; 2],
}

impl State {
    pub(super) fn accept(&mut self) {
        self.accepted[1] = std::mem::replace(&mut self.accepted[0], self.trial.clone());
    }
}

impl Channel {
    fn bias(&self, x: &[f64]) -> Bias {
        let [d, g, s] = self.nodes;
        let [cs, cd] = self.contacts.unwrap_or([s, d]);
        [s, d, cs, cd].map(|n| self.ty * (x[g] - x[n]))
    }

    fn place(&self, x: &[f64], bias: Bias) -> Vec<f64> {
        let [d, g, s] = self.nodes;
        let mut at = x.to_vec();
        [at[s], at[d]] = [x[g] - self.ty * bias[0], x[g] - self.ty * bias[1]];
        at
    }

    fn load(&self, kind: &Kind, at: &[D], bias: Bias) -> Out {
        match kind {
            Kind::Fet(m) => m.eval(at, 1., false, None),
            Kind::Hfet(m) => m.eval_iteration(at, self.contacts.map(|_| [bias[2], bias[3]])),
            _ => unreachable!(),
        }
    }
}

pub(super) fn stamp(
    core: &Core,
    d: &Device,
    index: usize,
    x: &[f64],
    limits: &mut Limits,
    y: &mut Load,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let m = channel(&core.kind).expect("covered Z device");
    let held = &mut limits.held[index];
    let state = held.zfet.get_or_insert_with(Box::default);
    let off = d.params.get("off").is_some_and(|&v| v != 0.);
    let raw = m.bias(x);
    let (mut bias, old, limiting) = match limits.phase {
        Phase::Junction => {
            let start = if off { 0. } else { -1. };
            ([start, start, 0., 0.], &state.trial, false)
        }
        Phase::Fix if off => ([0.; 4], &state.trial, false),
        Phase::Resume => {
            let bias = if held.points[0].is_some() {
                state.accepted[0].bias
            } else {
                raw
            };
            (bias, &state.trial, false)
        }
        Phase::Predict(ratio) => {
            let ratio = if matches!(core.kind, Kind::Hfet(_)) {
                limits.hfet_ratio
            } else {
                ratio
            };
            let [last, older] = &state.accepted;
            let ahead =
                std::array::from_fn(|k| (1. + ratio) * last.bias[k] - ratio * older.bias[k]);
            (ahead, last, true)
        }
        _ => (raw, &state.trial, true),
    };
    let predicted = if limiting { old.predict(bias) } else { [0.; 2] };
    let mut clipped = false;
    if limiting {
        for (v, &last) in bias[..2].iter_mut().zip(&old.bias) {
            if let Some((vt, edge)) = m.junction {
                *v = pn(*v, last, vt, edge, &mut clipped);
            }
            *v = gate(*v, last, m.threshold);
        }
    }
    let at = m.place(x, bias);
    let out = m.load(&core.kind, &vars(&at), bias);
    let [drain, gate, source] = m.nodes;
    let contacts = m.contacts.unwrap_or([source, drain]);
    let caps = contacts.map(|pin| -out.q[pin].g[gate]);
    let signs = |row| contacts.map(|pin| f64::from(row == gate) - f64::from(row == pin));
    let history = |k| limits.history.get(2 * index + k).copied().unwrap_or(0.);
    held.charge = [0.; 2];
    let mut point = Point {
        bias,
        ..Point::default()
    };
    for (k, pins) in [[0, drain, contacts[1]], [1, gate, gate]]
        .into_iter()
        .enumerate()
    {
        // Sum both ends of each series resistor to exclude its current.
        for (j, row) in pins.into_iter().enumerate() {
            if pins[..j].contains(&row) {
                continue;
            }
            held.charge[k] += out.q[row].v;
            point.current[k] += out.i[row].v;
            let mut charge = out.q[row];
            if m.contacts.is_some() {
                for (contact, (pin, sign)) in contacts.into_iter().zip(signs(row)).enumerate() {
                    let c = sign * caps[contact];
                    charge.g[pin] += c;
                    // HFET1 uses the contact-voltage deltas only in cghat.
                    if k == 1 {
                        point.slope[k][2 + contact] += limits.rate * c / m.mult;
                    }
                }
            }
            for (branch, pin) in [source, drain].into_iter().enumerate() {
                point.slope[k][branch] -=
                    (out.i[row].g[pin] + limits.rate * charge.g[pin]) / m.mult;
            }
        }
        point.current[k] =
            m.ty * (point.current[k] + limits.rate * held.charge[k] + history(k)) / m.mult;
    }
    held.limited = clipped
        || !agree(predicted[0], point.current[0], limits.tolerance)
        || (predicted[1] - point.current[1]).abs()
            >= limits.tolerance.0 * predicted[1].abs().max(point.current[1].abs())
                + limits.tolerance.1;
    state.trial = point;
    // The channel and its contact capacitors can have different expansion
    // points. Translate each capacitor to the channel expansion point
    // before applying the nodal tangent below.
    let placed = m.bias(&at);
    let mut currents = Vec::with_capacity(x.len());
    let mut charges = Vec::with_capacity(x.len());
    for (i, &row) in d.nodes.iter().enumerate() {
        let (mut current, mut charge) = (out.i[i].v, out.q[i].v);
        if m.contacts.is_some() {
            for (k, sign) in signs(i).into_iter().enumerate() {
                charge += sign * m.ty * caps[k] * (placed[k + 2] - bias[k + 2]);
            }
        }
        for (j, &col) in d.nodes.iter().enumerate() {
            let (g, c) = (out.i[i].g[j], out.q[i].g[j]);
            y.stamp(row, col, g, c);
            current += g * (x[j] - at[j]);
            charge += c * (x[j] - at[j]);
        }
        if !current.is_finite() || !charge.is_finite() {
            return Err(format!("{}: non-finite device response", core.label));
        }
        currents.push(current);
        charges.push(charge);
    }
    Ok((currents, charges))
}
