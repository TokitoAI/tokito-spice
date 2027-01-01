//! Limited iteration of a HICUM/L2 transistor, as in ngspice 47.
//!
//! The device holds the voltage of each junction, the drop on the internal
//! base resistance and its temperature rise. Every other branch follows the
//! nodes.

use super::*;
use crate::semi::hicum::Model;
use crate::semi::vbic::Branches;

/// Slot of the inner base-collector voltage in [`Branches::junctions`].
const COLLECTOR: usize = 1;

/// Largest free change of the temperature rise, in kelvin.
const WARMING: f64 = 1.;

fn model(core: &Core) -> Option<&Model> {
    match &core.kind {
        Kind::Hicum(m) => Some(m),
        _ => None,
    }
}

/// Whether the iteration of ngspice covers this model.
pub(super) fn covers(m: &Model) -> bool {
    m.sound()
}

/// The local voltages that a transient with `uic` starts from. The private
/// nodes stay at zero, as in ngspice: only the held branches read the outer
/// nodes instead, in [`Model::branches`]. Initial voltages on the card are not
/// covered.
pub(super) fn initial(d: &Device, x: &[f64], temp: f64, tnom: f64) -> Option<Vec<f64>> {
    let mut scratch = crate::semi::Scratch::default();
    let core = resolved(d, temp, tnom, &mut scratch).ok()?;
    let m = model(core)?;
    let given = d.params.keys().any(|k| k.starts_with("ic"));
    if d.nodes.len() != core.n() || !covers(m) || given {
        return None;
    }
    Some(d.local(x))
}

/// The branches at `new`, limited against `old`. The thermal and critical
/// voltages are those at the temperature rise `heat` of the last load.
fn near(m: &Model, new: Branches, old: &Branches, heat: f64, limited: &mut bool) -> Branches {
    let (vt, saturation, breakdown) = m.junction(heat);
    let edge = critical(vt, saturation);
    let mut junctions: [f64; 6] = std::array::from_fn(|k| match breakdown {
        // In breakdown the distance to the breakdown voltage is limited.
        Some(knee) if k == COLLECTOR && new.junctions[k] < knee.min(0.) => 0.,
        _ => pn(new.junctions[k], old.junctions[k], vt, edge, limited),
    });
    if let Some(knee) = breakdown {
        let (to, from) = (new.junctions[COLLECTOR], old.junctions[COLLECTOR]);
        if to < knee.min(0.) {
            junctions[COLLECTOR] = knee - pn(knee - to, knee - from, vt, edge, limited);
        }
    }
    Branches {
        junctions,
        heat: warmed(new.heat, old.heat, WARMING, limited),
        ..new
    }
}

/// [`super::stamp`] for a HICUM/L2 transistor.
pub(super) fn stamp(
    d: &Device,
    index: usize,
    x: &[f64],
    (temp, tnom): (f64, f64),
    limits: &mut Limits,
    y: &mut crate::system::Load,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let (phase, tolerance) = (limits.phase, limits.tolerance);
    let held = &mut limits.held[index];
    let mut scratch = crate::semi::Scratch::default();
    let core = resolved(d, temp, tnom, &mut scratch)?;
    let m = model(core).ok_or_else(|| format!("{}: not a HICUM transistor", d.name))?;
    let off = d.params.get("off").is_some_and(|&v| v != 0.);
    let start = phase == Phase::Junction;
    let asleep = off && phase == Phase::Fix;
    let accepted = |point: usize| {
        let (x, _) = held.points[point].as_ref()?;
        Some(m.branches(x, held.cold[point]))
    };
    let present = m.branches(x, false);
    let heat = held.branches.heat;
    let mut limited = false;
    let branches = match (phase, accepted(0), accepted(1)) {
        _ if asleep || off && start => Branches::default(),
        (Phase::Junction, ..) => {
            let (vt, saturation, _) = m.junction(heat);
            m.starting(critical(vt, saturation))
        }
        (Phase::Resume, last, _) => last.unwrap_or(present),
        (Phase::Predict(ratio), Some(last), Some(older)) => {
            let guess = Branches {
                junctions: std::array::from_fn(|k| {
                    (1. + ratio) * last.junctions[k] - ratio * older.junctions[k]
                }),
                // The temperature rise is not extrapolated.
                ..present
            };
            near(m, guess, &last, heat, &mut limited)
        }
        _ => near(m, present, &held.branches, heat, &mut limited),
    };
    let (out, tests) = m.held(x, &branches, asleep || start, core.gmin);
    if asleep {
        // The currents at zero have to hold at the node voltages too.
        limited = !tests
            .iter()
            .all(|&(current, change)| agree(current + change, current, tolerance));
    }
    held.branches = branches;
    held.limited = limited;
    let finite = |of: &[crate::semi::D]| of.iter().all(|v| v.v.is_finite());
    if !finite(&out.i) || !finite(&out.q) {
        return Err(format!("{}: non-finite device response", d.name));
    }
    for (i, &row) in d.nodes.iter().enumerate() {
        for (j, &col) in d.nodes.iter().enumerate() {
            y.stamp(row, col, out.i[i].g[j], out.q[i].g[j]);
        }
    }
    let values = |of: &[crate::semi::D]| of.iter().map(|v| v.v).collect();
    Ok((values(&out.i), values(&out.q)))
}
