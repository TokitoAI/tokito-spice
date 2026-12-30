//! Lossless transmission line (`T` device), after ngspice `tra`.
//!
//! Port 1 is `p1 n1` and port 2 is `p2 n2`. Each port has a private node
//! (`t1#int1`, `t1#int2`) behind a characteristic conductance and a branch
//! current (`t1#i1`, `t1#i2`) flowing into the positive terminal. With
//! `G = 1/z0` the equations are
//!
//! ```text
//! p1:   G (v_p1 - v_int1)               n1: -i1
//! int1: G (v_int1 - v_p1) + i1          row i1: v_int1 - v_n1 = e1
//! ```
//!
//! and the same for port 2. The excitation is
//!
//! * DC: `e1 = (v_p2 - v_n2) + (1 - gmin) z0 i2`, `e2` likewise (the line is a
//!   through connection),
//! * AC: the same with both terms multiplied by `exp(-j w td)`,
//! * transient: `e1 = v2(t - td) + z0 i2(t - td)` and `e2 = v1(t - td) +
//!   z0 i1(t - td)`, read from a table of accepted points by quadratic
//!   Lagrange interpolation. The table starts flat at the operating point (or
//!   at the `ic` values with `uic`), the integrator is told to place a
//!   breakpoint one delay after every change of slope, and the step is
//!   limited so a change is never stepped over.
//!
//! The transient bookkeeping mirrors `traload.c`, `traacct.c` and
//! `tratrunc.c`, quirks included, so accepted time points agree with ngspice.
use super::*;
use matrix::Z;
use system::Load;

/// ngspice `CKTgmin` default; the DC through connection leaks by this factor.
const GMIN: f64 = 1e-12;
/// ngspice `TRAreltol` and `TRAabstol` defaults (they cannot be set in a deck).
const RELTOL: f64 = 1.;
const ABSTOL: f64 = 1.;

/// Instance data of one line. Lives in [`Device::line`].
#[derive(Debug, Clone, Default)]
pub(crate) struct Line {
    pub(crate) z0: f64,
    pub(crate) td: f64,
    /// Initial `v1 i1 v2 i2` used with `uic`.
    pub(crate) ic: [f64; 4],
    /// Transient mode: excitation comes from `input` instead of the DC through connection.
    pub(crate) tran: bool,
    pub(crate) input: [f64; 2],
}

/// Frequency dependent part of the Jacobian, kept next to [`Linear`].
#[derive(Debug, Clone)]
pub(crate) struct AcStamp {
    /// Positive and negative node of both ports and the two branches.
    rows: [usize; 2],
    ports: [usize; 4],
    z0: f64,
    td: f64,
}

pub(crate) fn is_line(d: &Device) -> bool {
    d.name.starts_with('t')
}

/// Splits `t1#i2` into the device name and the port (1 or 2).
fn split_port(name: &str) -> Option<(&str, usize)> {
    let (dev, port) = name.split_once('#')?;
    match port {
        "i1" if dev.starts_with('t') => Some((dev, 1)),
        "i2" if dev.starts_with('t') => Some((dev, 2)),
        _ => None,
    }
}

/// Branch unknown of `t1#i1` / `t1#i2`.
pub(crate) fn port_branch(c: &Circuit, name: &str) -> Option<usize> {
    // ngspice saves every TXL and CPL port current under one raw name.
    // Use the same unambiguous port suffixes as T for independent probes.
    if name.starts_with(['p', 'y']) {
        let (dev, port) = name.split_once("#i").unwrap_or((name, "1"));
        let d = c.devices.iter().find(|d| d.name == dev)?;
        let port = port.parse::<usize>().ok()?.checked_sub(1)?;
        return crate::coupled::port_currents(d).get(port).copied();
    }
    let (dev, port) = split_port(name)?;
    let d = c.devices.iter().find(|d| d.name == dev && is_line(d))?;
    if port == 1 {
        d.branch
    } else {
        d.branch2
    }
}

/// Joins `ic=1, 2` style continuations so every parameter is one token.
fn join_commas(args: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for t in args {
        match out.last_mut() {
            Some(last) if last.ends_with(',') || t.starts_with(',') => last.push_str(t),
            _ => out.push(t.clone()),
        }
    }
    out
}

/// Parses `n1+ n1- n2+ n2- [z0=] [td=] [f=] [nl=] [v1= i1= v2= i2=] [ic=v1,i1,v2,i2]`.
/// Returns the four node names and the instance data.
pub(crate) fn parse(args: &[String]) -> Result<(Vec<String>, Line), String> {
    let usage = "expected `<n1+> <n1-> <n2+> <n2-> z0=<ohms> [td=<s> | f=<Hz> nl=<length>] [ic=v1,i1,v2,i2]`";
    let joined = join_commas(args);
    let mut nodes = Vec::new();
    let mut rest = Vec::new();
    for t in &joined {
        if rest.is_empty() && !t.contains('=') {
            nodes.push(t.clone());
        } else {
            rest.push(t.as_str());
        }
    }
    if nodes.len() != 4 {
        return Err(format!(
            "{usage}; got {} positional fields (bare values are not supported)",
            nodes.len()
        ));
    }
    let number = |what: &str, s: &str| -> Result<f64, String> {
        match crate::number(s) {
            Ok(v) if v.is_finite() => Ok(v),
            _ => Err(format!("parameter `{what}`: `{s}` is not a finite number")),
        }
    };
    let (mut z0, mut td, mut nl, mut f) = (None, None, None, None);
    let mut ic = [0.; 4];
    let mut at = 0;
    while at < rest.len() {
        let a = rest[at];
        at += 1;
        let Some((key, value)) = a.split_once('=') else {
            return Err(format!(
                "`{a}` is not a `name=value` parameter; positional fields must be the four nodes"
            ));
        };
        let canonical = if key == "zo" { "z0" } else { key };
        match canonical {
            "z0" => z0 = Some(number(key, value)?),
            "td" => td = Some(number(key, value)?),
            "nl" => nl = Some(number(key, value)?),
            "f" => f = Some(number(key, value)?),
            "v1" => ic[0] = number(key, value)?,
            "i1" => ic[1] = number(key, value)?,
            "v2" => ic[2] = number(key, value)?,
            "i2" => ic[3] = number(key, value)?,
            "ic" => {
                // The expander splits `ic=a,b,c,d` at the commas.
                let mut parts: Vec<&str> = value.split(',').collect();
                while at < rest.len() && !rest[at].contains('=') {
                    parts.extend(rest[at].split(','));
                    at += 1;
                }
                if parts.is_empty() || parts.len() > 4 || parts.iter().any(|p| p.is_empty()) {
                    return Err("`ic` takes one to four values: v1,i1,v2,i2".into());
                }
                for (slot, p) in ic.iter_mut().zip(parts) {
                    *slot = number("ic", p)?;
                }
            }
            _ => {
                return Err(format!(
                    "parameter `{key}` is not supported on a transmission line (use z0 td f nl v1 i1 v2 i2 ic)"
                ))
            }
        }
    }
    let z0 = z0.ok_or("transmission line z0 must be given")?;
    if z0 <= 0. {
        return Err("z0 must be greater than zero".into());
    }
    let td = match td {
        Some(td) => td,
        None => nl.unwrap_or(0.25) / f.unwrap_or(1e9),
    };
    if !td.is_finite() || td <= 0. {
        return Err("the delay (td, or nl/f) must be greater than zero".into());
    }
    Ok((
        nodes,
        Line {
            z0,
            td,
            ic,
            ..Line::default()
        },
    ))
}

/// Stamps one line into the nonlinear system.
pub(crate) fn load(d: &Device, x: &[f64], y: &mut Load) -> Result<(), String> {
    let [p1, n1, p2, n2, a, b] = d.nodes[..] else {
        return Err(format!("{} has no private nodes", d.name));
    };
    let (Some(i1), Some(i2)) = (d.branch, d.branch2) else {
        return Err(format!("{} has no branch currents", d.name));
    };
    let (z, g) = (d.line.z0, 1. / d.line.z0);
    y.f[p1] += g * (x[p1] - x[a]);
    y.f[n1] -= x[i1];
    y.f[p2] += g * (x[p2] - x[b]);
    y.f[n2] -= x[i2];
    y.f[a] += g * (x[a] - x[p1]) + x[i1];
    y.f[b] += g * (x[b] - x[p2]) + x[i2];
    y.f[i1] += x[a] - x[n1];
    y.f[i2] += x[b] - x[n2];
    for (row, col, v) in [
        (p1, p1, g),
        (p1, a, -g),
        (n1, i1, -1.),
        (p2, p2, g),
        (p2, b, -g),
        (n2, i2, -1.),
        (a, a, g),
        (a, p1, -g),
        (a, i1, 1.),
        (b, b, g),
        (b, p2, -g),
        (b, i2, 1.),
        (i1, a, 1.),
        (i1, n1, -1.),
        (i2, b, 1.),
        (i2, n2, -1.),
    ] {
        y.stamp(row, col, v, 0.);
    }
    if d.line.tran {
        y.f[i1] -= d.line.input[0];
        y.f[i2] -= d.line.input[1];
    } else {
        let leak = (1. - GMIN) * z;
        y.f[i1] -= (x[p2] - x[n2]) + leak * x[i2];
        y.f[i2] -= (x[p1] - x[n1]) + leak * x[i1];
        for (row, col, v) in [
            (i1, p2, -1.),
            (i1, n2, 1.),
            (i1, i2, -leak),
            (i2, p1, -1.),
            (i2, n1, 1.),
            (i2, i1, -leak),
        ] {
            y.stamp(row, col, v, 0.);
        }
    }
    let stamp = AcStamp {
        rows: [i1, i2],
        ports: [p1, n1, p2, n2],
        z0: z,
        td: d.line.td,
    };
    if let Some(l) = &mut y.jac {
        l.lines.push(stamp);
    } else if let Some(l) = &mut y.sparse {
        l.lines.push(stamp);
    }
    y.currents.push(x[i1]);
    Ok(())
}

/// Replaces the DC through connection by `exp(-j w td)` coupling at angular frequency `w`.
pub(crate) fn ac_fixup(mut stamp: impl FnMut(usize, usize, Z), lines: &[AcStamp], w: f64) {
    for s in lines {
        let e = Z::new((w * s.td).cos(), -(w * s.td).sin());
        let one = Z::new(1., 0.);
        let [p1, n1, p2, n2] = s.ports;
        let leak = (1. - GMIN) * s.z0;
        let (i1, i2) = (s.rows[0], s.rows[1]);
        for (row, pos, neg, other) in [(i1, p2, n2, i2), (i2, p1, n1, i1)] {
            let mut add = |col: usize, delta: Z| {
                if col != 0 {
                    stamp(row, col, delta);
                }
            };
            add(pos, one - e);
            add(neg, e - one);
            add(other, Z::new(leak, 0.) - e * s.z0);
        }
    }
}

/// One line's delay table during a transient run.
struct Track {
    device: usize,
    /// `[time, v2 + z0 i2, v1 + z0 i1]`, oldest first. `ngspice` calls the last index the size.
    table: Vec<[f64; 3]>,
}

/// Delay tables of all lines of a circuit.
#[derive(Default)]
pub(crate) struct Lines {
    tracks: Vec<Track>,
}

fn wave(d: &Device, x: &[f64]) -> Option<[f64; 2]> {
    let [p1, n1, p2, n2, ..] = d.nodes[..] else {
        return None;
    };
    let z = d.line.z0;
    Some([
        (x[p2] - x[n2]) + x[d.branch2?] * z,
        (x[p1] - x[n1]) + x[d.branch?] * z,
    ])
}

impl Lines {
    pub(crate) fn new(w: &Circuit) -> Self {
        Self {
            tracks: w
                .devices
                .iter()
                .enumerate()
                .filter(|(_, d)| is_line(d))
                .map(|(device, _)| Track {
                    device,
                    table: Vec::new(),
                })
                .collect(),
        }
    }

    /// `MODEINITTRAN`: flat history from the operating point or from `ic`.
    pub(crate) fn start(&mut self, w: &mut Circuit, x0: &[f64], uic: bool) -> Result<(), String> {
        for tr in &mut self.tracks {
            let d = &mut w.devices[tr.device];
            let input = if uic {
                let [v1, i1, v2, i2] = d.line.ic;
                [v2 + i2 * d.line.z0, v1 + i1 * d.line.z0]
            } else {
                wave(d, x0).ok_or("Invalid transmission line state")?
            };
            let td = d.line.td;
            d.line.tran = true;
            d.line.input = input;
            tr.table = vec![
                [-2. * td, input[0], input[1]],
                [-td, input[0], input[1]],
                [0., input[0], input[1]],
            ];
        }
        Ok(())
    }

    /// `MODEINITPRED`: excitation at `time` by quadratic interpolation of the table at `time - td`.
    pub(crate) fn predict(&self, w: &mut Circuit, time: f64) {
        for tr in &self.tracks {
            let d = &mut w.devices[tr.device];
            let target = time - d.line.td;
            let size = tr.table.len() - 1;
            let mut i = 2;
            while i < size && tr.table[i].t() <= target {
                i += 1;
            }
            let (p, q, r) = (tr.table[i - 2], tr.table[i - 1], tr.table[i]);
            let (t1, t2, t3) = (p.t(), q.t(), r.t());
            if t2 - t1 == 0. || t3 - t2 == 0. || t3 - t1 == 0. {
                continue;
            }
            let f1 = (target - t2) * (target - t3) / ((t1 - t2) * (t1 - t3));
            let f2 = (target - t1) * (target - t3) / ((t2 - t1) * (t2 - t3));
            let f3 = (target - t1) * (target - t2) / ((t2 - t3) * (t1 - t3));
            d.line.input = [
                f1 * p[1] + f2 * q[1] + f3 * r[1],
                f1 * p[2] + f2 * q[2] + f3 * r[2],
            ];
        }
    }

    /// `TRAtrunc`: step bound so a slope change is not stepped over. `old[i]` are the recent steps,
    /// `old[0]` being the one just solved.
    pub(crate) fn limit(&self, w: &Circuit, x: &[f64], time: f64, old: &[f64; 7]) -> f64 {
        let mut step = f64::INFINITY;
        for tr in &self.tracks {
            let d = &w.devices[tr.device];
            let Some(now) = wave(d, x) else { continue };
            let n = tr.table.len() - 1;
            let (last, before) = (tr.table[n], tr.table[n - 1]);
            let slopes = |k: usize| {
                (
                    rise(now[k], last[k + 1]) / old[1],
                    rise(last[k + 1], before[k + 1]) / old[2],
                )
            };
            if changes(slopes(0), slopes(1)) {
                step = step.min(last[0] + d.line.td - time);
            }
        }
        step
    }

    /// `TRAaccept`: drop history older than one delay, append the accepted point
    /// and request a breakpoint one delay after the previous point when the
    /// slope changed. Returns true when `breaks` gained an entry.
    pub(crate) fn accept(
        &mut self,
        w: &Circuit,
        x: &[f64],
        time: f64,
        old: &[f64; 7],
        min_break: f64,
        breaks: &mut Vec<f64>,
    ) -> bool {
        let mut added = false;
        for tr in &mut self.tracks {
            let d = &w.devices[tr.device];
            let td = d.line.td;
            let t = &mut tr.table;
            let mut size = t.len() - 1;
            if time - td > t[2].t() {
                let mut i = 2;
                while i < size && time - td > t[i].t() {
                    i += 1;
                }
                t.drain(..i - 2);
                size = t.len() - 1;
            }
            if time - t[size].t() <= min_break {
                continue;
            }
            let Some(now) = wave(d, x) else { continue };
            t.push([time, now[0], now[1]]);
            let n = t.len() - 1;
            let at = |j: usize, k: usize| t[j][k + 1];
            let slopes = |k: usize| {
                (
                    rise(at(n, k), at(n - 1, k)) / old[0],
                    rise(at(n - 1, k), at(n - 2, k)) / old[1],
                )
            };
            if changes(slopes(0), slopes(1)) {
                let when = t[n - 1].t() + td;
                if when > time + min_break {
                    added |= set_break(breaks, when, min_break);
                }
            }
        }
        if added {
            breaks.retain(|&b| b > time);
        }
        added
    }
}

trait Stamp {
    fn t(&self) -> f64;
}
impl Stamp for [f64; 3] {
    fn t(&self) -> f64 {
        self[0]
    }
}

/// `a - b`, zero when the two differ only by solver roundoff. ngspice repeats
/// bit identical solutions on a flat waveform; without this guard roundoff
/// divided by a tiny step would look like a slope change and trigger breakpoints.
fn rise(a: f64, b: f64) -> f64 {
    let d = a - b;
    if d.abs() <= 1e-14 * a.abs().max(b.abs()) + 1e-17 {
        0.
    } else {
        d
    }
}

/// Derivative changed by more than the tolerance for either wave.
fn changes((d1, d2): (f64, f64), (d3, d4): (f64, f64)) -> bool {
    (d1 - d2).abs() >= RELTOL * d1.abs().max(d2.abs()) + ABSTOL
        || (d3 - d4).abs() >= RELTOL * d3.abs().max(d4.abs()) + ABSTOL
}

/// `CKTsetBreak`: breakpoints closer than `min_break` keep the earlier one.
fn set_break(breaks: &mut Vec<f64>, when: f64, min_break: f64) -> bool {
    let at = breaks.partition_point(|&b| b <= when);
    if at < breaks.len() && breaks[at] - when <= min_break {
        breaks[at] = when;
        return true;
    }
    if at > 0 && when - breaks[at - 1] <= min_break {
        return false;
    }
    breaks.insert(at, when);
    true
}
