//! Junction and channel voltages held between the iterations of ngspice. A
//! circuit with several operating points settles on one of them according to
//! the starting voltages and limits, and a transient ends each iteration
//! within a loose tolerance, so all of these follow ngspice (`devsup.c` and
//! the `load` and `convTest` functions of the devices).

use super::bsim4::Network;
use super::{resolved, vars, Core, Device, Kind, MosPoint, Out};

mod hicum;
mod soi;
pub(super) mod zfet;

/// Which voltages a device takes in an iteration of the search.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Phase {
    /// Fixed starting voltages, whatever the node voltages are.
    Junction,
    /// Node voltages, with `off` devices still held at zero.
    Fix,
    /// Node voltages.
    Float,
    /// The voltages of the last accepted time point, without limits, for the
    /// first step.
    Resume,
    /// Voltages extrapolated from the last two accepted time points, by this
    /// ratio of the new step to the previous one.
    Predict(f64),
}

/// How the devices enter an iteration.
#[derive(Clone)]
pub(crate) struct Limits {
    pub(crate) phase: Phase,
    /// HFET extrapolation uses the second previous timestep.
    pub(crate) hfet_ratio: f64,
    /// One entry per device.
    pub(crate) held: Vec<Held>,
    /// `reltol` and `abstol`.
    pub(crate) tolerance: (f64, f64),
    /// Factor of the charges at the new time, zero for an operating point.
    pub(crate) rate: f64,
    /// Part of the derivative of [`Held::charge`] that earlier points fix.
    pub(crate) history: Vec<f64>,
    /// Analog inputs of the digital devices, in the order of
    /// `Netlist::probes`.
    pub(crate) inputs: Vec<Input>,
}

/// An analog input of a code model, which moves by a limited amount in each
/// iteration (`MIFload`).
#[derive(Clone, Copy, Default)]
pub(crate) struct Input {
    /// Value in the last iteration.
    pub(crate) value: f64,
    /// Value at the last accepted time point.
    accepted: f64,
    limited: bool,
}

impl Input {
    /// `CONVSTEP` and `CONVABSSTEP`.
    const STEP: (f64, f64) = (0.25, 0.1);

    /// An input that starts from the value `v`.
    pub(crate) fn at(v: f64) -> Self {
        Self {
            value: v,
            accepted: v,
            limited: false,
        }
    }

    pub(crate) fn follow(&mut self, x: f64, phase: Phase) {
        let last = self.value;
        self.value = match phase {
            Phase::Resume | Phase::Predict(_) => self.accepted,
            _ => {
                let most = Self::STEP.1.max(Self::STEP.0 * last.abs());
                last + (x - last).clamp(-most, most)
            }
        };
        self.limited = phase == Phase::Float && (x - last).abs() > (self.value - last).abs();
    }

    pub(crate) fn accept(&mut self) {
        self.accepted = self.value;
    }

    pub(crate) fn settled(&self) -> bool {
        !self.limited
    }
}

/// A device in the last iteration.
#[derive(Clone, Default)]
pub(crate) struct Held {
    /// Controlling voltages in the frame of the device polarity:
    /// `vd`, `vbe vbc vsub`, `vgs vds vbs`, or `vgs vgd`.
    /// SOI keeps its `vgs vds vbs` in physical polarity.
    v: [f64; 3],
    /// MOS threshold at those voltages.
    von: f64,
    /// Junction temperature of a heated VDMOS, in degrees Celsius.
    warmth: f64,
    /// Voltages of the networks around a BSIM channel, from its source.
    network: Network<f64>,
    /// Branch voltages of a VBIC.
    branches: super::vbic::Branches,
    /// Whether the device forbids the iteration to end.
    limited: bool,
    /// Expansion point: local voltages, then the two currents that decide
    /// convergence and their slopes.
    at: Vec<f64>,
    current: [f64; 2],
    slope: [Vec<f64>; 2],
    /// Whether the end of the iteration depends on the currents that the next
    /// solution predicts. Only a MOSFET asks for this. A JFET compares with
    /// the last prediction in its load. Diodes and bipolar transistors compare
    /// with the node voltages of the load, which matters only while `off`
    /// holds them at zero.
    foretold: bool,
    /// Charges behind those currents.
    charge: [f64; 2],
    /// Local voltages and Meyer charges of the last two time points, the
    /// latest first.
    points: [Option<(Vec<f64>, [f64; 3])>; 2],
    /// Whether each of these points is a start with `uic`, where the body diode
    /// of a VDMOS has no voltage.
    cold: [bool; 2],
    zfet: Option<Box<zfet::State>>,
    /// State of a switch.
    pub(crate) switch: crate::switch::State,
}

impl Limits {
    /// Charges in the order of [`Limits::history`].
    pub(crate) fn charges(&self) -> Vec<f64> {
        self.held.iter().flat_map(|held| held.charge).collect()
    }
}

impl Held {
    /// Whether a switch at the voltages `x` of the circuit conducts.
    pub(crate) fn conducts(
        &mut self,
        c: &crate::Circuit,
        d: &Device,
        x: &[f64],
        phase: Phase,
    ) -> Result<bool, String> {
        let (state, settled) = crate::switch::trial(c, d, x, phase, self.switch)?;
        self.switch = state;
        self.limited = !settled;
        Ok(state.conducting())
    }

    /// Whether the currents predicted for the local voltages `x` agree with
    /// the currents that the device was loaded with.
    pub(crate) fn settled(&self, x: &[f64], tolerance: (f64, f64)) -> bool {
        let close = |k| agree(self.predicted(k, x), self.current[k], tolerance);
        !self.limited && (!self.foretold || (0..2).all(close))
    }

    fn predicted(&self, k: usize, x: &[f64]) -> f64 {
        let moved = self.slope[k].iter().zip(x.iter().zip(&self.at));
        self.current[k] + moved.map(|(g, (x, at))| g * (x - at)).sum::<f64>()
    }

    /// Notes the voltages `x` of an accepted time point, whose Meyer charges
    /// `d` has.
    pub(crate) fn remember(&mut self, d: &Device, x: &[f64]) {
        let local = d.local(x);
        let meyer = d.meyer_state.as_ref().map_or([0.; 3], |m| m.charge);
        self.cold = [d.initial.is_some(), self.cold[0]];
        self.points.swap(0, 1);
        self.points[0] = Some((local, meyer));
        if let Some(state) = &mut self.zfet {
            state.accept();
        }
    }
}

fn agree(a: f64, b: f64, (rel, abs): (f64, f64)) -> bool {
    (a - b).abs() <= rel * a.abs().max(b.abs()) + abs
}

fn pn(new: f64, old: f64, vt: f64, critical: f64, limited: &mut bool) -> f64 {
    let kept = if new > critical && (new - old).abs() > 2. * vt {
        if old > 0. {
            let arg = (new - old) / vt;
            if arg > 0. {
                old + vt * (2. + (arg - 2.).ln())
            } else {
                old - vt * (2. + (2. - arg).ln())
            }
        } else {
            vt * (new / vt).ln()
        }
    } else {
        let floor = if old > 0. { -old - 1. } else { 2. * old - 1. };
        if new >= 0. || new >= floor {
            return new;
        }
        floor
    };
    *limited = true;
    kept
}

fn gate(new: f64, old: f64, vto: f64) -> f64 {
    let rise = (2. * (old - vto)).abs() + 2.;
    let fall = (old - vto).abs() + 1.;
    if old >= vto + 3.5 {
        if new > old {
            new.min(old + rise)
        } else if new >= vto + 3.5 {
            new.max(old - fall)
        } else {
            new.max(vto + 2.)
        }
    } else if old >= vto {
        if new > old {
            new.min(vto + 4.)
        } else {
            new.max(vto - 0.5)
        }
    } else if new <= old {
        new.max(old - rise)
    } else if new <= vto + 0.5 {
        new.min(old + fall)
    } else {
        vto + 0.5
    }
}

fn drain(new: f64, old: f64) -> f64 {
    if old >= 3.5 {
        if new > old {
            new.min(3. * old + 2.)
        } else if new < 3.5 {
            new.max(2.)
        } else {
            new
        }
    } else if new > old {
        new.min(4.)
    } else {
        new.max(-0.5)
    }
}

/// The temperature `new`, kept near `old` beyond a change of `step`. A
/// temperature that is not a number becomes zero.
fn warmed(new: f64, old: f64, step: f64, limited: &mut bool) -> f64 {
    if old.is_nan() {
        *limited = true;
        return 0.;
    }
    let new = if new.is_nan() {
        *limited = true;
        0.
    } else {
        new
    };
    if new > old + step {
        *limited = true;
        old + step + ((new - old) / step).log10()
    } else if new < old - step {
        *limited = true;
        old - step - ((old - new) / step).log10()
    } else {
        new
    }
}

pub(super) fn critical(vt: f64, saturation: f64) -> f64 {
    vt * (vt / (std::f64::consts::SQRT_2 * saturation)).ln()
}

/// The MOS values that limiting needs.
struct Channel {
    ty: f64,
    vt: f64,
    /// Channel voltages that an operating point starts from.
    start: [f64; 3],
    source: f64,
    drain: f64,
    gi: usize,
    di: usize,
    si: usize,
    bi: usize,
    /// Whether this is a classic level, with Meyer charges.
    classic: bool,
}

fn channel(core: &Core) -> Option<Channel> {
    macro_rules! of {
        ($m:expr) => {
            Channel {
                ty: $m.ty,
                vt: $m.vt,
                start: [$m.ty * $m.tvbi + $m.gamma * $m.tphi.sqrt(), 0., -1.],
                source: critical($m.vt, $m.ssat),
                drain: critical($m.vt, $m.dsat),
                gi: 1,
                di: $m.di,
                si: $m.si,
                bi: 3,
                classic: true,
            }
        };
    }
    match &core.kind {
        Kind::Mos(m) => Some(of!(m)),
        Kind::Mos23(m) => Some(of!(m)),
        Kind::Bsim4(m) => {
            let vt = 300.15 * super::KOQ;
            let edge = critical(vt, 1e-14);
            let [gi, di, si, bi] = m.inner();
            Some(Channel {
                ty: m.ty,
                vt,
                start: [m.ty * m.vth0 + 0.1, 0.1, 0.],
                source: edge,
                drain: edge,
                gi,
                di,
                si,
                bi,
                classic: false,
            })
        }
        _ => None,
    }
}

/// Whether the search covers this device.
pub(crate) fn covers(d: &Device, temp: f64, tnom: f64) -> bool {
    let mut scratch = super::Scratch::default();
    d.cider.is_none()
        && resolved(d, temp, tnom, &mut scratch).is_ok_and(|core| {
            d.nodes.len() == core.n()
                && match &core.kind {
                    Kind::Vbic(m) => m.sound(),
                    Kind::Hicum(m) => hicum::covers(m),
                    Kind::Soi(m) => m.iteration().is_some(),
                    Kind::Fet(_) | Kind::Hfet(_) => zfet::covers(&core.kind),
                    Kind::Dio(_)
                    | Kind::Bjt(_)
                    | Kind::Jfet(_)
                    | Kind::Mos(_)
                    | Kind::Mos23(_)
                    | Kind::Bsim4(_)
                    | Kind::Vdmos(_) => true,
                    _ => false,
                }
        })
}

/// The controlling voltages of [`Held::v`] at the local voltages `x`.
fn controls(core: &Core, x: &[f64]) -> [f64; 3] {
    match &core.kind {
        Kind::Dio(_) => [x[junction(core)] - x[1], 0., 0.],
        Kind::Bjt(m) => {
            let contact = if m.vertical { m.ci } else { m.bi };
            let sub = m.sub.map_or(0., |s| (x[s] - x[contact]) * m.ttype);
            [(x[m.bi] - x[m.ei]) * m.ty, (x[m.bi] - x[m.ci]) * m.ty, sub]
        }
        Kind::Jfet(m) => [(x[1] - x[m.si]) * m.ty, (x[1] - x[m.di]) * m.ty, 0.],
        Kind::Vdmos(m) => m.controls(x),
        _ => channel(core).map_or([0.; 3], |m| {
            [m.gi, m.di, m.bi].map(|node| (x[node] - x[m.si]) * m.ty)
        }),
    }
}

/// The anode of the junction of a diode, behind its series resistance.
fn junction(core: &Core) -> usize {
    if core.ni > 0 {
        2
    } else {
        0
    }
}

/// The voltages that an operating point starts from.
fn starting(core: &Core, d: &Device) -> [f64; 3] {
    match &core.kind {
        Kind::Dio(m) => [m.vcrit, 0., 0.],
        Kind::Bjt(m) => [m.vcrit, 0., 0.],
        Kind::Jfet(_) => [-1., -1., 0.],
        Kind::Vdmos(m) => {
            let given = |name: &str| d.params.get(name).map_or(0., |v| v * m.threshold().0);
            let [vgs, vds, body] = m.starting();
            match [given("icvgs"), given("icvds")] {
                [0., 0.] => [vgs, vds, body],
                [vgs, vds] => [vgs, vds, body],
            }
        }
        _ => channel(core).map_or([0.; 3], |m| {
            let given = |name: &str| d.params.get(name).map_or(0., |v| v * m.ty);
            let ic = [given("icvgs"), given("icvds"), given("icvbs")];
            if ic == [0.; 3] {
                m.start
            } else {
                ic
            }
        }),
    }
}

/// The local voltages that a transient with `uic` starts from: those of the
/// outer nodes `x`, without a drop inside the device, unless the card gives
/// others. As in ngspice, `off` holds an insulated gate device at zero instead.
pub(crate) fn initial(d: &Device, x: &[f64], temp: f64, tnom: f64) -> Option<Vec<f64>> {
    let mut scratch = super::Scratch::default();
    let core = resolved(d, temp, tnom, &mut scratch).ok()?;
    if d.nodes.len() != core.n() {
        return None;
    }
    if matches!(core.kind, Kind::Hicum(_)) {
        return hicum::initial(d, x, temp, tnom);
    }
    let mut local = d.local(x);
    if let Kind::Soi(m) = &core.kind {
        return m.iteration().map(|model| soi::initial(model, d, local));
    }
    let off = d.params.get("off").is_some_and(|&v| v != 0.);
    let given = |name: &str| d.params.get(name).copied();
    if matches!(core.kind, Kind::Fet(_) | Kind::Hfet(_)) {
        let [vds, vgs] = [("icvds", 0), ("icvgs", 1)]
            .map(|(name, node)| given(name).unwrap_or(local[node] - local[2]));
        [local[0], local[1]] = [local[2] + vds, local[2] + vgs];
        return Some(core.owner.iter().map(|&outer| local[outer]).collect());
    }
    if let Kind::Vdmos(m) = &core.kind {
        if let Some(junction) = m.hot() {
            local[junction] = 0.;
        }
        // Without private nodes the drain and gate move against the source.
        let source = local[2];
        let [vds, vgs] = [("icvds", 0), ("icvgs", 1)]
            .map(|(name, node)| given(name).unwrap_or(local[node] - source))
            .map(|v| if off { 0. } else { v });
        let [gate, drain, inner] = m.inner();
        if let Some(charge) = m.recovery() {
            local[charge] = 0.;
        }
        [local[inner], local[gate], local[drain]] = [source, source + vgs, source + vds];
        return Some(local);
    }
    let between = |name: &str, a: usize, b: usize| given(name).unwrap_or(local[a] - local[b]);
    if let Kind::Vbic(m) = &core.kind {
        let be = given("icvbe")
            .or_else(|| given("ic"))
            .unwrap_or(local[1] - local[2]);
        let ce = between("icvce", 0, 2);
        m.start(&mut local, be, ce);
        return Some(local);
    }
    let v = match &core.kind {
        // ngspice reads `ic` of a diode but starts from the node voltages.
        Kind::Dio(_) => [local[0] - local[1], 0., 0.],
        Kind::Bjt(m) => {
            let be = between("icvbe", 1, 2);
            [be, be - between("icvce", 0, 2), 0.].map(|v| v * m.ty)
        }
        Kind::Jfet(m) => {
            let gs = between("icvgs", 1, 2);
            [gs, gs - between("icvds", 0, 2), 0.].map(|v| v * m.ty)
        }
        _ if off => [0.; 3],
        _ => {
            let m = channel(core)?;
            [
                between("icvgs", 1, 2),
                between("icvds", 0, 2),
                between("icvbs", 3, 2),
            ]
            .map(|v| v * m.ty)
        }
    };
    match &core.kind {
        Kind::Dio(_) => local[junction(core)] = local[0],
        Kind::Bjt(m) => [local[m.ci], local[m.bi], local[m.ei]] = [local[0], local[1], local[2]],
        Kind::Jfet(m) => [local[m.di], local[m.si]] = [local[0], local[2]],
        _ => {
            let m = channel(core)?;
            [local[m.di], local[m.si]] = [local[0], local[2]];
        }
    }
    let mut local = placed(core, &local, v);
    if let Kind::Bsim4(m) = &core.kind {
        if let Some(node) = m.deficit() {
            local[node] = 0.;
        }
        spread(m, &mut local, &surrounding(v));
    }
    Some(local)
}

/// The networks around a channel at the voltages `v`, without a drop but at the
/// contacts.
fn surrounding([vgs, vds, vbs]: [f64; 3]) -> Network<f64> {
    let drop = if vds == 0. {
        0.
    } else {
        0.01_f64.copysign(vds)
    };
    Network {
        gates: [vgs; 2],
        bodies: [vbs; 2],
        contacts: [vds + drop, -drop],
    }
}

/// The voltages of the networks around a channel at the local voltages `x`.
fn around(m: &super::bsim4::Bsim4, x: &[f64]) -> Network<f64> {
    let source = x[m.inner()[2]];
    let from = |node: Option<usize>| node.map_or(0., |k| (x[k] - source) * m.ty);
    let nodes = m.network();
    Network {
        gates: nodes.gates.map(from),
        bodies: nodes.bodies.map(from),
        contacts: nodes.contacts.map(from),
    }
}

/// Puts the nodes of the networks around a channel at the voltages `v`.
fn spread(m: &super::bsim4::Bsim4, at: &mut [f64], v: &Network<f64>) {
    let source = at[m.inner()[2]];
    let nodes = m.network();
    let nodes = [nodes.gates, nodes.bodies, nodes.contacts].concat();
    for (node, v) in nodes
        .into_iter()
        .zip([v.gates, v.bodies, v.contacts].concat())
    {
        if let Some(node) = node {
            at[node] = source + v * m.ty;
        }
    }
}

/// Limits the step of the networks around a channel from `old` to `new`, where
/// the drain-source voltage goes from `before` to `now`, limited from `raw`.
/// Returns whether a junction stepped too far, unless the channel has the only
/// body.
fn network_step(
    m: &super::bsim4::Bsim4,
    new: Network<f64>,
    old: Network<f64>,
    [before, raw, now]: [f64; 3],
    von: f64,
) -> (Network<f64>, Option<bool>) {
    let vt = 300.15 * super::KOQ;
    let edge = critical(vt, 1e-14);
    let mut clipped = false;
    let next = Network {
        gates: std::array::from_fn(|k| {
            if before >= 0. {
                gate(new.gates[k], old.gates[k], von)
            } else {
                gate(new.gates[k] - raw, old.gates[k] - before, von) + now
            }
        }),
        bodies: std::array::from_fn(|k| {
            if now >= 0. {
                pn(new.bodies[k], old.bodies[k], vt, edge, &mut clipped)
            } else {
                // Only the body at the source is measured from the limited drain.
                let drain = [raw, now][k];
                pn(
                    new.bodies[k] - drain,
                    old.bodies[k] - before,
                    vt,
                    edge,
                    &mut clipped,
                ) + now
            }
        }),
        contacts: std::array::from_fn(|k| {
            // The source contact lies on the other side of the channel.
            let sign = if (before >= 0.) == (k == 0) { 1. } else { -1. };
            sign * drain(sign * new.contacts[k], sign * old.contacts[k])
        }),
    };
    (next, m.network().bodies[0].map(|_| clipped))
}

/// Limits the step of a gate-source and a drain-source voltage.
fn channel_step([mut vgs, mut vds]: [f64; 2], old: [f64; 2], von: f64) -> [f64; 2] {
    let vgd = vgs - vds;
    if old[1] >= 0. {
        vgs = gate(vgs, old[0], von);
        vds = drain(vgs - vgd, old[1]);
    } else {
        let vgd = gate(vgd, old[0] - old[1], von);
        vds = -drain(vgd - vgs, -old[1]);
        vgs = vgd + vds;
    }
    [vgs, vds]
}

/// Limits the step of the controlling voltages from `old` to `v`.
fn limit(core: &Core, v: [f64; 3], old: [f64; 3], von: f64, clipped: &mut bool) -> [f64; 3] {
    let mut diode =
        |new: f64, old: f64, (vte, vtebrk, bv, edge): (f64, f64, Option<f64>, f64)| match bv {
            Some(bv) if new < (10. * vtebrk - bv).min(0.) => {
                -(pn(-(new + bv), -(old + bv), vtebrk, edge, clipped) + bv)
            }
            _ => pn(new, old, vte, edge, clipped),
        };
    match &core.kind {
        Kind::Dio(m) => [
            diode(v[0], old[0], (m.vte, m.vtebrk, m.bv, m.vcrit)),
            0.,
            0.,
        ],
        Kind::Vdmos(m) => {
            let [vgs, vds] = channel_step([v[0], v[1]], [old[0], old[1]], von);
            [vgs, vds, diode(v[2], old[2], m.junction())]
        }
        Kind::Bjt(m) => {
            let edge = m.iss.map_or(50., |iss| critical(m.vt, iss));
            [
                pn(v[0], old[0], m.vt, m.vcrit, clipped),
                pn(v[1], old[1], m.vt, m.vcrit, clipped),
                pn(v[2], old[2], m.vt, edge, clipped),
            ]
        }
        Kind::Jfet(m) => {
            let vt = m.temp_k * super::KOQ;
            let edge = critical(vt, m.tsat);
            let mut each = |v, old| gate(pn(v, old, vt, edge, clipped), old, m.vto);
            [each(v[0], old[0]), each(v[1], old[1]), 0.]
        }
        _ => {
            let Some(m) = channel(core) else {
                return v;
            };
            let vbs = v[2];
            let vbd = vbs - v[1];
            let [vgs, vds] = channel_step([v[0], v[1]], [old[0], old[1]], von);
            let vbs = if vds >= 0. {
                pn(vbs, old[2], m.vt, m.source, clipped)
            } else {
                // The body-drain voltage of the nodes, not of the limited
                // channel, is the one that ngspice limits.
                pn(vbd, old[2] - old[1], m.vt, m.drain, clipped) + vds
            };
            [vgs, vds, vbs]
        }
    }
}

/// The local voltages `x` with the controlling voltages changed to `v`.
fn placed(core: &Core, x: &[f64], v: [f64; 3]) -> Vec<f64> {
    let mut at = x.to_vec();
    match &core.kind {
        Kind::Dio(_) => at[junction(core)] = x[1] + v[0],
        Kind::Bjt(m) => {
            at[m.ei] = x[m.bi] - v[0] * m.ty;
            at[m.ci] = x[m.bi] - v[1] * m.ty;
            if m.bi != 1 {
                // The junction from the outer base follows the nodes. The base
                // resistance is constant here, so it does not notice.
                at[1] = x[1] + at[m.ci] - x[m.ci];
            }
            if let Some(s) = m.sub {
                at[s] = at[if m.vertical { m.ci } else { m.bi }] + v[2] * m.ttype;
            }
        }
        Kind::Jfet(m) => {
            at[m.si] = x[1] - v[0] * m.ty;
            at[m.di] = x[1] - v[1] * m.ty;
        }
        _ => {
            if let Some(m) = channel(core) {
                for (node, v) in [m.gi, m.di, m.bi].into_iter().zip(v) {
                    at[node] = x[m.si] + v * m.ty;
                }
            }
        }
    }
    at
}

/// The rows whose sums are the two currents that a device tests, if any. A series
/// resistance cancels in the sum over both of its ends.
fn tested(core: &Core) -> [Vec<usize>; 2] {
    let ends = |outer: usize, inner: usize| {
        if outer == inner {
            vec![outer]
        } else {
            vec![outer, inner]
        }
    };
    match &core.kind {
        Kind::Dio(_) => [ends(0, junction(core)), vec![]],
        Kind::Bjt(m) => {
            // The substrate junction is not part of the tested currents. Its
            // own row cancels it.
            let mut rows = [ends(0, m.ci), ends(1, m.bi)];
            rows[usize::from(!m.vertical)].extend(m.sub);
            rows
        }
        Kind::Jfet(m) => [ends(0, m.di), vec![1]],
        Kind::Mos(m) => [ends(0, m.di), vec![3]],
        Kind::Mos23(m) => [ends(0, m.di), vec![3]],
        _ => Default::default(),
    }
}

/// Load a device at its limited voltages, with currents and charges
/// extrapolated along the tangent to the local voltages `x`. Returns the
/// extrapolated currents and charges.
pub(crate) fn stamp(
    d: &Device,
    index: usize,
    x: &[f64],
    (temp, tnom): (f64, f64),
    limits: &mut Limits,
    y: &mut crate::system::Load,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    timed!("limit");
    let (phase, rate) = (limits.phase, limits.rate);
    let held = &mut limits.held[index];
    let mut scratch = super::Scratch::default();
    let core = resolved(d, temp, tnom, &mut scratch)?;
    if let Kind::Soi(m) = &core.kind {
        if let Some(model) = m.iteration() {
            let at = soi::expansion(model, d, x, held, phase);
            let out = core.eval(&vars(&at), 1., false, None);
            return stamp_tangent(d, x, &at, &out, y);
        }
    }
    match &core.kind {
        Kind::Hicum(_) => return hicum::stamp(d, index, x, (temp, tnom), limits, y),
        Kind::Fet(_) | Kind::Hfet(_) if zfet::covers(&core.kind) => {
            return zfet::stamp(core, d, index, x, limits, y);
        }
        _ => {}
    }
    let off = d.params.get("off").is_some_and(|&v| v != 0.);
    let start = matches!(phase, Phase::Junction);
    if let Kind::Vbic(m) = &core.kind {
        return vbic(m, d, held, x, (phase, off, limits.tolerance), y);
    }
    let mut limited = false;
    let present = controls(core, x);
    let mos = channel(core);
    let asleep = off && phase == Phase::Fix;
    let body = matches!(core.kind, Kind::Vdmos(_));
    let cold = held.cold;
    let warm = |mut v: [f64; 3], point: usize| {
        if body && cold[point] {
            v[2] = 0.;
        }
        v
    };
    let hot;
    let core = match &core.kind {
        Kind::Vdmos(m) => {
            if let Some(node) = m.hot() {
                held.warmth = if asleep || start {
                    0.
                } else if phase == Phase::Resume {
                    let last = held.points[0].as_ref();
                    last.map_or(x[node], |(last, _)| last[node])
                } else if let (Phase::Predict(ratio), [Some((last, _)), Some((older, _))]) =
                    (phase, &held.points)
                {
                    let guess = (1. + ratio) * last[node] - ratio * older[node];
                    warmed(guess, last[node], 10., &mut limited)
                } else {
                    warmed(x[node], held.warmth, 10., &mut limited)
                };
            }
            match m.at(held.warmth) {
                Some(at) => {
                    hot = at?;
                    &hot
                }
                None => core,
            }
        }
        _ => core,
    };
    let v = if (asleep || off && start) && !body {
        [0.; 3]
    } else if start {
        starting(core, d)
    } else if phase == Phase::Resume {
        let last = held.points[0].as_ref();
        last.map_or(present, |(last, _)| warm(controls(core, last), 0))
    } else if let (Phase::Predict(ratio), [Some((last, _)), Some((older, _))]) =
        (phase, &held.points)
    {
        let last = warm(controls(core, last), 0);
        let older = warm(controls(core, older), 1);
        let mut guess = [0, 1, 2].map(|k| (1. + ratio) * last[k] - ratio * older[k]);
        if matches!(core.kind, Kind::Bjt(_)) {
            // The substrate junction is not extrapolated.
            guess[2] = present[2];
        }
        limit(core, guess, last, held.von, &mut limited)
    } else {
        limit(core, present, held.v, held.von, &mut limited)
    };
    if let Kind::Vdmos(m) = &core.kind {
        // `off` does not reach the body diode.
        let v = if asleep || off && start {
            [0., 0., v[2]]
        } else {
            v
        };
        held.v = v;
        held.limited = limited;
        held.von = m.threshold().1;
        let history = limits.history.get(2 * index + 1).copied().unwrap_or(0.);
        return vdmos(m, d, held, x, (phase, rate, history), y);
    }
    let mut at = placed(core, x, v);
    if let Kind::Bsim4(m) = &core.kind {
        let state = m.deficit();
        let present = around(m, x);
        let mut step = |new, old, [before, raw]: [f64; 2]| {
            let (next, stepped) = network_step(m, new, old, [before, raw, v[1]], held.von);
            limited = stepped.unwrap_or(limited);
            next
        };
        let network = match (phase, &held.points) {
            _ if off && (asleep || start) => {
                state.inspect(|&k| at[k] = 0.);
                Network::default()
            }
            (Phase::Junction, _) => {
                state.inspect(|&k| at[k] = 0.);
                surrounding(v)
            }
            (Phase::Resume, [Some((last, _)), _]) => {
                state.inspect(|&k| at[k] = last[k]);
                around(m, last)
            }
            (Phase::Predict(ratio), [Some((last, _)), Some((older, _))]) => {
                let ahead = |last: f64, older: f64| (1. + ratio) * last - ratio * older;
                state.inspect(|&k| at[k] = ahead(last[k], older[k]));
                let drains = [last, older].map(|x| controls(core, x)[1]);
                let (last, older) = (around(m, last), around(m, older));
                let pair = |a: [f64; 2], b: [f64; 2]| [0, 1].map(|k| ahead(a[k], b[k]));
                let guess = Network {
                    gates: pair(last.gates, older.gates),
                    bodies: pair(last.bodies, older.bodies),
                    contacts: pair(last.contacts, older.contacts),
                };
                step(guess, last, [drains[0], ahead(drains[0], drains[1])])
            }
            _ => step(present, held.network, [held.v[1], controls(core, x)[1]]),
        };
        held.network = network;
        spread(m, &mut at, &network);
    }
    held.v = v;
    // The base resistance enters at its bias value, without its slopes.
    let mut point = MosPoint::new(core.gmin);
    let local = vars(&at);
    let threshold = Some(&mut point);
    let channel_out = match &core.kind {
        Kind::Mos(m) => Some(m.eval(&local, 1., false, d.meyer_state.as_deref(), None, threshold)),
        Kind::Mos23(m) => Some(m.eval(&local, 1., false, None, threshold)),
        Kind::Bsim4(m) => Some(m.eval(&local, 1., false, false, threshold)),
        _ => None,
    };
    let mut out: Out = if let Some(mut out) = channel_out {
        count!("channel_eval");
        core.shunt(&local, &mut out);
        out
    } else {
        core.eval_mode(&local, 1., false, true, d.meyer_state.as_deref())
    };
    if let (Some(m), Some((von, _))) = (&mos, point.get("von")) {
        held.von = von * m.ty;
    }
    if let (Kind::Bsim4(_), Some((vth, _))) = (&core.kind, point.get("vth")) {
        held.von = vth;
    }
    let classic = mos.as_ref().filter(|m| m.classic);
    if let (Some(m), [Some((_, last)), older]) = (classic, &held.points) {
        for (k, pin) in [m.si, m.di, 3].into_iter().enumerate() {
            let guess = match (phase, older) {
                // The first step has no current through the gate.
                (Phase::Resume, _) => {
                    let slope = out.q[pin].g[1];
                    for (row, sign) in [(1, 1.), (pin, -1.)] {
                        out.q[row].g[1] += sign * slope;
                        out.q[row].g[pin] -= sign * slope;
                    }
                    last[k]
                }
                // The charges are extrapolated like the voltages.
                (Phase::Predict(ratio), Some((_, older))) => {
                    (1. + ratio) * last[k] - ratio * older[k]
                }
                _ => continue,
            };
            let change = (guess - out.track[k]) * m.ty;
            out.q[1].v += change;
            out.q[pin].v -= change;
            out.track[k] = guess;
        }
    }
    let size = d.nodes.len();
    let history = |k| limits.history.get(2 * index + k).copied().unwrap_or(0.);
    let previous = (!held.at.is_empty()).then(|| [0, 1].map(|k| held.predicted(k, &at)));
    for (k, rows) in tested(core).into_iter().enumerate() {
        let mut slope = vec![0.; size];
        let (mut current, mut charge) = (0., 0.);
        for row in rows {
            current += out.i[row].v;
            charge += out.q[row].v;
            for (j, g) in slope.iter_mut().enumerate() {
                *g += out.i[row].g[j] + rate * out.q[row].g[j];
            }
            if let Some(m) = classic.filter(|m| row == m.di || row == 3) {
                // The Meyer charges are not part of the tested currents. Only
                // they couple this row to the gate.
                let gate = rate * out.q[row].g[1];
                slope[1] -= gate;
                slope[row] += gate;
                charge += m.ty * out.track[k + 1];
            }
        }
        held.charge[k] = charge;
        held.current[k] = current + rate * charge + history(k);
        held.slope[k] = slope;
    }
    held.foretold = classic.is_some();
    if let Some(m) = classic.filter(|_| v[1] < 0.) {
        // The prediction of a reversed channel has the wrong sign for the
        // body effect in ngspice.
        let body = held.slope[1][m.di] - held.slope[0][3];
        held.slope[0][3] += 2. * body;
        held.slope[0][m.di] -= 2. * body;
    }
    if matches!(core.kind, Kind::Jfet(_)) {
        // ngspice lets no iteration end that holds a JFET off.
        limited |= asleep;
        limited |= previous
            .is_none_or(|old| !(0..2).all(|k| agree(old[k], held.current[k], limits.tolerance)));
    }
    if asleep && matches!(core.kind, Kind::Dio(_) | Kind::Bjt(_)) {
        // The currents at zero have to hold at the node voltages too.
        held.at.clone_from(&at);
        // ngspice tests the currents of one of the parallel transistors.
        let parallel = match &core.kind {
            Kind::Bjt(m) => m.m,
            _ => 1.,
        };
        limited |= !(0..2).all(|k| {
            let [predicted, current] = [held.predicted(k, x), held.current[k]];
            agree(predicted / parallel, current / parallel, limits.tolerance)
        });
    }
    if matches!(core.kind, Kind::Bsim4(_)) {
        // A BSIM device tests the voltages of this load, not of its solution,
        // so only limits can fail it. A step of the gate counts by its effect.
        let settled = point.tested.iter().all(|current| {
            let moved = current.g.iter().zip(x.iter().zip(&at));
            let change = moved.map(|(g, (x, at))| g * (x - at)).sum::<f64>();
            agree(current.v + change, current.v, limits.tolerance)
        });
        limited = !asleep && (limited || !settled);
    }
    held.limited = limited;
    let stamped = stamp_tangent(d, x, &at, &out, y)?;
    held.at = at;
    Ok(stamped)
}

fn stamp_tangent(
    d: &Device,
    x: &[f64],
    at: &[f64],
    out: &Out,
    y: &mut crate::system::Load,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let mut currents: Vec<f64> = out.i.iter().map(|i| i.v).collect();
    let mut charges: Vec<f64> = out.q.iter().map(|q| q.v).collect();
    for (i, &row) in d.nodes.iter().enumerate() {
        for (j, &col) in d.nodes.iter().enumerate() {
            let (g, c) = (out.i[i].g[j], out.q[i].g[j]);
            y.stamp(row, col, g, c);
            currents[i] += g * (x[j] - at[j]);
            charges[i] += c * (x[j] - at[j]);
        }
        if !currents[i].is_finite() || !charges[i].is_finite() {
            return Err(format!("{}: non-finite device response", d.name));
        }
    }
    Ok((currents, charges))
}

/// [`stamp`] for a VDMOS, whose body diode is limited apart from its channel.
fn vdmos(
    m: &super::vdmos::Vdmos,
    d: &Device,
    held: &mut Held,
    x: &[f64],
    (phase, rate, history): (Phase, f64, f64),
    y: &mut crate::system::Load,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let [vgs, vds, body] = held.v;
    let gate = match (phase, &held.points) {
        // The first step has no current through the gate.
        (Phase::Resume, [Some((_, last)), _]) => Some(([last[0], last[1]], false)),
        // The charges are extrapolated like the voltages.
        (Phase::Predict(ratio), [Some((_, last)), Some((_, older))]) => {
            let guess = |k: usize| (1. + ratio) * last[k] - ratio * older[k];
            Some(([guess(0), guess(1)], true))
        }
        _ => None,
    };
    let channel = [vgs, vds];
    let bias = super::vdmos::Bias {
        channel,
        body,
        gate,
        temperature: held.warmth,
        flows: phase != Phase::Resume,
        rate,
        history,
    };
    let local = vars(x);
    let (out, junction, by_heat) = m.heated(&local, &bias);
    let finite = |of: &[super::D]| of.iter().all(|v| v.v.is_finite());
    if !finite(&out.i) || !finite(&out.q) {
        return Err(format!("{}: non-finite device response", d.name));
    }
    for (i, &row) in d.nodes.iter().enumerate() {
        for (j, &col) in d.nodes.iter().enumerate() {
            y.stamp(row, col, out.i[i].g[j], out.q[i].g[j]);
        }
    }
    let ([gp, dp, sp], (ty, _)) = (m.inner(), m.threshold());
    let (current, [mut by_gate, by_drain]) = m.drain_current(channel);
    if vds >= 0. {
        // The convergence test of ngspice has the wrong sign here.
        by_gate = -by_gate;
    }
    let mut at = x.to_vec();
    at[gp] = x[sp] + vgs * ty;
    at[dp] = x[sp] + vds * ty;
    let mut slope = vec![0.; x.len()];
    slope[gp] = ty * by_gate;
    slope[dp] = ty * by_drain;
    slope[sp] = -ty * (by_gate + by_drain);
    let mut body = vec![0.; x.len()];
    if let Some(node) = m.hot() {
        at[node] = held.warmth;
        slope[node] = by_heat;
        body[node] = junction.slope;
    }
    held.at = at;
    held.current = [current, junction.current];
    held.charge = [0., junction.charge];
    held.slope = [slope, body];
    held.foretold = true;
    let values = |of: &[super::D]| of.iter().map(|v| v.v).collect();
    Ok((values(&out.i), values(&out.q)))
}

/// [`stamp`] for a VBIC, which holds the voltage of every nonlinear branch.
fn vbic(
    m: &super::vbic::Vbic,
    d: &Device,
    held: &mut Held,
    x: &[f64],
    (phase, off, tolerance): (Phase, bool, (f64, f64)),
    y: &mut crate::system::Load,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    use super::vbic::Branches;
    let (vt, edge) = m.junction();
    let mut limited = false;
    let mut near = |new: Branches, old: Branches| Branches {
        junctions: std::array::from_fn(|k| {
            pn(new.junctions[k], old.junctions[k], vt, edge, &mut limited)
        }),
        heat: warmed(new.heat, old.heat, 100., &mut limited),
        ..new
    };
    let asleep = off && phase == Phase::Fix;
    let accepted = |point: usize| {
        let (x, _) = held.points[point].as_ref()?;
        Some(m.branches(x, held.cold[point]))
    };
    let present = m.branches(x, false);
    let branches = match (phase, accepted(0), accepted(1)) {
        (Phase::Junction, ..) if !off => m.starting(),
        (Phase::Junction, ..) => Branches::default(),
        _ if asleep => Branches::default(),
        (Phase::Resume, last, _) => last.unwrap_or(present),
        (Phase::Predict(ratio), Some(last), Some(older)) => {
            let ahead = |last: f64, older: f64| (1. + ratio) * last - ratio * older;
            let guess = Branches {
                junctions: std::array::from_fn(|k| ahead(last.junctions[k], older.junctions[k])),
                drops: std::array::from_fn(|k| ahead(last.drops[k], older.drops[k])),
                // The temperature rise is not extrapolated.
                heat: present.heat,
            };
            near(guess, last)
        }
        _ => near(present, held.branches),
    };
    let (out, tests) = m.held(x, &branches);
    if asleep {
        // The currents at zero have to hold at the node voltages too.
        limited = !tests
            .iter()
            .all(|&(current, change)| agree(current + change, current, tolerance));
    }
    held.branches = branches;
    held.limited = limited;
    let finite = |of: &[super::D]| of.iter().all(|v| v.v.is_finite());
    if !finite(&out.i) || !finite(&out.q) {
        return Err(format!("{}: non-finite device response", d.name));
    }
    for (i, &row) in d.nodes.iter().enumerate() {
        for (j, &col) in d.nodes.iter().enumerate() {
            y.stamp(row, col, out.i[i].g[j], out.q[i].g[j]);
        }
    }
    let values = |of: &[super::D]| of.iter().map(|v| v.v).collect();
    Ok((values(&out.i), values(&out.q)))
}

#[cfg(test)]
mod tests {
    use super::warmed;

    #[test]
    fn a_temperature_that_is_not_a_number_restarts_from_zero() {
        let mut limited = false;
        assert_eq!(warmed(f64::NAN, 5., 10., &mut limited), 0.);
        assert!(limited);
        let mut limited = false;
        assert_eq!(warmed(30., f64::NAN, 10., &mut limited), 0.);
        assert!(limited);
        let mut limited = false;
        assert_eq!(
            warmed(f64::NAN, 50., 10., &mut limited),
            40. - 5_f64.log10()
        );
        assert!(limited);
    }
}
