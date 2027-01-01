//! Semiconductor device evaluation: diode, bipolar (Gummel-Poon), MOSFET level 1
//! (Shichman-Hodges with Meyer capacitances) and junction FET (Sydney University
//! form) models.
//!
//! The equations, parameter names, defaults and temperature scaling follow the
//! behaviour of the classic SPICE3/ngspice `dio`, `bjt`, `mos1` and `jfet`
//! device routines (`*temp`, `*load`, `*noise`); the Rust below is an
//! independent, stateless implementation of those equations.
//!
//! The solver allocates series-resistance nodes as additional circuit unknowns.
//! [`evaluate`] and [`linearize`] stamp currents, charges, derivatives and
//! noise on those nodes as well as the external terminals. The standalone
//! device tests also exercise the reduced DC interface without extra nodes.
//! No permanent shunt is added to a junction.
//!
//! # Interface beyond `evaluate`
//! All `pub(crate)`, all optional:
//! * [`Response::flicker`] / `Response::noise_at`: `1/f^af` noise cannot be
//!   expressed as a frequency independent PSD, so `Response::noise` holds the
//!   white (thermal and shot) part only and flicker is reported separately as
//!   `(a, b, coefficient, exponent)` with `PSD(f) = coefficient / f^exponent`.
//! * [`linearize`]: exact reduced conductance matrix (implicit differentiation
//!   of the internal solve), the low-frequency capacitance matrix of the full
//!   network including its internal nodes, and the exact terminal noise
//!   correlation matrices ([`NoiseMatrix`]).
//! * `node_counts`, `solve_nodes` (tests), `evaluate_full`: the un-reduced device
//!   (terminals plus internal nodes) for hosts that carry internal nodes as
//!   unknowns of their own, retaining the internal RC dynamics.
//!
//! # Known limits (all deliberate and documented)
//! * The reduced test interface eliminates internal nodes at DC. The solver uses
//!   the full network whenever series resistances create internal nodes. `Response::charges` assign the charge
//!   of an internal node to the terminal that owns it (quasi-static limit); the
//!   Jacobian of those charges equals `linearize().c` only for devices without
//!   series resistance. `linearize().c` is the first-order-in-frequency
//!   capacitance of the network *with* its internal nodes (what an AC analysis
//!   reports at low frequency). Noise is referred to the terminals at DC.
//! * Independent noise-source pairs cannot express positive correlations between
//!   terminals (bipolar transistors with `rb`/`re`/`rc`); the pairs drop them
//!   (typically a few 0.1 %). `NoiseMatrix` carries the exact correlations.
//! * The Meyer capacitances are not the derivatives of any charge function.
//!   The charges used here make the *gate column* of the capacitance matrix
//!   exactly Meyer's `(-cgd, cgs + cgd + cgb, -cgs, -cgb)` (outside a 25 mV
//!   window near threshold with `vds` < 25 mV); the drain/source rows follow
//!   from charge conservation and the threshold's body-effect dependence adds a
//!   physical gate-bulk/source transcapacitance (zero when `gamma` = 0).
//! * Gummel-Poon excess phase uses frequency and accepted time history.
//! * The quasi-saturation bipolar model, the separate sidewall diode (`rsw`),
//!   diode level 3, self
//!   heating, soft reverse recovery, MOS levels above 1, safe-operating-area
//!   limits and SPICE `ic`/`uic` handling are rejected or left to the host.
//!
//! # Differences from the reference ngspice-42 batch runs
//! Where ngspice-42 and ngspice master disagree this module follows master:
//! JFET emission coefficient `n` (ignored by 42), reverse-bias recombination
//! current of the diode (`isr`), diode `tlev` = 2 saturation current, the
//! lateral bipolar substrate attached to the *intrinsic* base, MOS flicker noise
//! level 2 unless `nlev` is given.
//! Where ngspice differentiates only part of an equation, the conductances
//! follow it. The operating point search and AC analyses depend on them.
#![allow(
    clippy::too_many_arguments,
    clippy::excessive_precision,
    clippy::needless_range_loop
)]

use crate::{Device, Params};
use std::collections::BTreeMap;
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::sync::{Arc, Mutex};

mod keys;
pub(crate) mod limit;
mod mos23;
mod mos_point;
#[cfg(test)]
mod prepared_tests;
pub(crate) use mos_point::{mos_point, MosPoint};
pub(super) mod vdmos;

mod bsim12;
mod bsim4;
mod soi;
pub(super) use soi::accept_soi;

/// Elementary charge [C].
const Q: f64 = 1.6021766208e-19;
/// Boltzmann constant [J/K].
const KB: f64 = 1.38064852e-23;
/// k/q [V/K].
const KOQ: f64 = KB / Q;
const CTOK: f64 = 273.15;
/// Reference temperature (27 C) in kelvin.
const REFTEMP: f64 = 27.0 + CTOK;
const E: f64 = std::f64::consts::E;
/// Largest exponent argument evaluated exactly; beyond it the exponential is
/// continued linearly (value and slope continuous) so that wild Newton
/// iterates never overflow.
const EXP_MAX: f64 = 80.0;
/// Derivative directions carried by [`D`] (>= local nodes of any device).
const ND: usize = 14;
const MAX_ABS_V: f64 = 1e6;

// ---------------------------------------------------------------------------
// Forward-mode dual numbers.
// ---------------------------------------------------------------------------

// Most devices need the full width. A five-node SOI instance can
// differentiate just its active pins without changing any arithmetic.
type D = Dual<ND>;

/// Value with its gradient with respect to the local node voltages.
#[derive(Clone, Copy, Debug)]
struct Dual<const N: usize> {
    v: f64,
    g: [f64; N],
}

impl<const N: usize> Dual<N> {
    fn c(v: f64) -> Dual<N> {
        Dual { v, g: [0.0; N] }
    }
    fn var(v: f64, i: usize) -> Dual<N> {
        let mut g = [0.0; N];
        g[i] = 1.0;
        Dual { v, g }
    }
    fn chain(self, v: f64, dv: f64) -> Dual<N> {
        let mut g = self.g;
        for x in g.iter_mut() {
            *x *= dv;
        }
        Dual { v, g }
    }
    fn exp(self) -> Dual<N> {
        let e = self.v.exp();
        self.chain(e, e)
    }
    /// Exponential with linear continuation above [`EXP_MAX`].
    fn lexp(self) -> Dual<N> {
        if self.v <= EXP_MAX {
            self.exp()
        } else {
            let e = EXP_MAX.exp();
            self.chain(e * (1.0 + self.v - EXP_MAX), e)
        }
    }
    fn ln(self) -> Dual<N> {
        self.chain(self.v.ln(), 1.0 / self.v)
    }
    fn sqrt(self) -> Dual<N> {
        let s = self.v.sqrt();
        self.chain(s, 0.5 / s)
    }
    fn powf(self, p: f64) -> Dual<N> {
        self.chain(self.v.powf(p), p * self.v.powf(p - 1.0))
    }
    fn tan(self) -> Dual<N> {
        let t = self.v.tan();
        self.chain(t, 1.0 + t * t)
    }
    fn sq(self) -> Dual<N> {
        self * self
    }
    fn maxf(self, x: f64) -> Dual<N> {
        if self.v > x {
            self
        } else {
            Dual::c(x)
        }
    }
    fn minf(self, x: f64) -> Dual<N> {
        if self.v < x {
            self
        } else {
            Dual::c(x)
        }
    }
}

impl<const N: usize> Neg for Dual<N> {
    type Output = Dual<N>;
    fn neg(self) -> Dual<N> {
        let mut g = self.g;
        for x in g.iter_mut() {
            *x = -*x;
        }
        Dual { v: -self.v, g }
    }
}
impl<const N: usize> Add for Dual<N> {
    type Output = Dual<N>;
    fn add(self, o: Dual<N>) -> Dual<N> {
        let mut g = self.g;
        for (a, b) in g.iter_mut().zip(o.g.iter()) {
            *a += *b;
        }
        Dual { v: self.v + o.v, g }
    }
}
impl<const N: usize> Sub for Dual<N> {
    type Output = Dual<N>;
    fn sub(self, o: Dual<N>) -> Dual<N> {
        let mut g = self.g;
        for (a, b) in g.iter_mut().zip(o.g.iter()) {
            *a -= *b;
        }
        Dual { v: self.v - o.v, g }
    }
}
impl<const N: usize> Mul for Dual<N> {
    type Output = Dual<N>;
    fn mul(self, o: Dual<N>) -> Dual<N> {
        let mut g = [0.0; N];
        for (i, x) in g.iter_mut().enumerate() {
            *x = self.g[i] * o.v + self.v * o.g[i];
        }
        Dual { v: self.v * o.v, g }
    }
}
impl<const N: usize> Div for Dual<N> {
    type Output = Dual<N>;
    fn div(self, o: Dual<N>) -> Dual<N> {
        let v = self.v / o.v;
        let mut g = [0.0; N];
        for (i, x) in g.iter_mut().enumerate() {
            *x = (self.g[i] - v * o.g[i]) / o.v;
        }
        Dual { v, g }
    }
}
impl<const N: usize> Add<f64> for Dual<N> {
    type Output = Dual<N>;
    fn add(self, o: f64) -> Dual<N> {
        Dual {
            v: self.v + o,
            g: self.g,
        }
    }
}
impl<const N: usize> Sub<f64> for Dual<N> {
    type Output = Dual<N>;
    fn sub(self, o: f64) -> Dual<N> {
        Dual {
            v: self.v - o,
            g: self.g,
        }
    }
}
impl<const N: usize> Mul<f64> for Dual<N> {
    type Output = Dual<N>;
    fn mul(self, o: f64) -> Dual<N> {
        self.chain(self.v * o, o)
    }
}
impl<const N: usize> Div<f64> for Dual<N> {
    type Output = Dual<N>;
    fn div(self, o: f64) -> Dual<N> {
        self.chain(self.v / o, 1.0 / o)
    }
}
impl<const N: usize> Add<Dual<N>> for f64 {
    type Output = Dual<N>;
    fn add(self, o: Dual<N>) -> Dual<N> {
        o + self
    }
}
impl<const N: usize> Sub<Dual<N>> for f64 {
    type Output = Dual<N>;
    fn sub(self, o: Dual<N>) -> Dual<N> {
        -o + self
    }
}
impl<const N: usize> Mul<Dual<N>> for f64 {
    type Output = Dual<N>;
    fn mul(self, o: Dual<N>) -> Dual<N> {
        o * self
    }
}
impl<const N: usize> Div<Dual<N>> for f64 {
    type Output = Dual<N>;
    fn div(self, o: Dual<N>) -> Dual<N> {
        let v = self / o.v;
        o.chain(v, -v / o.v)
    }
}

// ---------------------------------------------------------------------------
// Parameter handling.
// ---------------------------------------------------------------------------

/// `(canonical name, aliases)`.
type Table = &'static [(&'static str, &'static [&'static str])];

/// Keys of a `.model` card that ngspice reports as unrecognized and ignores.
/// A key ngspice knows is never listed, so one the engine lacks is still refused.
pub(crate) fn unrecognized<'a>(
    kind: &str,
    level: f64,
    version: Option<f64>,
    keys: impl IntoIterator<Item = &'a String>,
) -> Vec<String> {
    if let Some(known) = keys::of(kind, level, version) {
        return keys
            .into_iter()
            .filter(|key| {
                *key != "level"
                    && !key.starts_with('$')
                    && !known.split(' ').any(|name| name == *key)
            })
            .cloned()
            .collect();
    }
    // Model keys, keys refused as unsupported, and the instance keys, which
    // ngspice accepts on a model card as defaults.
    type Known = (
        Table,
        &'static [&'static str],
        Table,
        &'static [&'static str],
    );
    let (model, unsupported, instance, instance_unsupported): Known = match kind {
        "d" => (
            DIODE_MODEL,
            DIODE_UNSUPPORTED,
            DIODE_INST,
            DIODE_INST_UNSUPPORTED,
        ),
        "npn" | "pnp" if matches!(level, 1. | 2.) => {
            (BJT_MODEL, BJT_UNSUPPORTED, BJT_INST, BJT_INST_UNSUPPORTED)
        }
        "njf" | "pjf" if level == 1. => (JFET_MODEL, JFET_UNSUPPORTED, JFET_INST, &[]),
        "njf" | "pjf" | "nmf" | "pmf" | "nhfet" | "phfet" => {
            let Some((model, unsupported)) = fet::model_keys(kind, level) else {
                return Vec::new();
            };
            (model, unsupported, JFET_INST, &["w", "l", "td", "ts"])
        }
        "nmos" | "pmos" if level == 1. => {
            (MOS_MODEL, MOS_UNSUPPORTED, MOS_INST, MOS_INST_UNSUPPORTED)
        }
        "nmos" | "pmos" => {
            let Some((model, unsupported)) = mos23::model_keys(level) else {
                return Vec::new();
            };
            (model, unsupported, MOS_INST, MOS_INST_UNSUPPORTED)
        }
        "vdmosn" | "vdmosp" => (
            vdmos::VDMOS_MODEL,
            vdmos::VDMOS_UNSUPPORTED,
            vdmos::VDMOS_INST,
            vdmos::VDMOS_INST_UNSUPPORTED,
        ),
        _ => return Vec::new(),
    };
    let named = |table: Table, key: &str| {
        table
            .iter()
            .any(|(name, aliases)| *name == key || aliases.contains(&key))
    };
    keys.into_iter()
        .filter(|key| {
            let key = key.as_str();
            // Private keys of the parser start with `$`.
            !(key == "level"
                || key.starts_with('$')
                || named(model, key)
                || unsupported.contains(&key)
                || named(instance, key)
                || instance_unsupported.contains(&key))
        })
        .cloned()
        .collect()
}

/// Validated, alias-resolved parameters of one kind (model or instance).
struct Pm {
    m: BTreeMap<&'static str, f64>,
}

impl Pm {
    /// Resolves names against `table`. Unknown names and names the engine
    /// deliberately does not implement are errors (never silently ignored).
    fn parse(
        params: &Params,
        table: Table,
        unsupported: &[&str],
        what: &str,
    ) -> Result<Pm, String> {
        let mut m = BTreeMap::new();
        for (k, &v) in params {
            let key = k.to_ascii_lowercase();
            if !v.is_finite() {
                return Err(format!("{what}: parameter `{key}` is not finite"));
            }
            let canon = table
                .iter()
                .find(|(n, al)| *n == key || al.contains(&key.as_str()))
                .map(|(n, _)| *n);
            match canon {
                Some(c) => {
                    if m.insert(c, v).is_some() {
                        return Err(format!(
                            "{what}: parameter `{c}` is given more than once (alias `{key}`)"
                        ));
                    }
                }
                None if unsupported.contains(&key.as_str()) => {
                    return Err(format!(
                        "{what}: parameter `{key}` is not supported by the built-in simulator"
                    ))
                }
                None => return Err(format!("{what}: unknown parameter `{key}`")),
            }
        }
        Ok(Pm { m })
    }
    fn get(&self, k: &str) -> Option<f64> {
        self.m.get(k).copied()
    }
    fn has(&self, k: &str) -> bool {
        self.m.contains_key(k)
    }
    fn or(&self, k: &str, d: f64) -> f64 {
        self.get(k).unwrap_or(d)
    }
    /// Integer valued parameter.
    fn int(&self, k: &str, what: &str) -> Result<Option<i64>, String> {
        match self.get(k) {
            None => Ok(None),
            Some(v) if v.fract() == 0.0 && v.abs() < 1e9 => Ok(Some(v as i64)),
            Some(v) => Err(format!(
                "{what}: parameter `{k}` must be an integer, got {v}"
            )),
        }
    }
}

fn need(cond: bool, msg: impl FnOnce() -> String) -> Result<(), String> {
    if cond {
        Ok(())
    } else {
        Err(msg())
    }
}

/// Instance temperature in kelvin: `temp` (Celsius) wins over `temp + dtemp`.
fn instance_kelvin(inst: &Pm, temp_c: f64, what: &str) -> Result<f64, String> {
    let k = match inst.get("temp") {
        Some(t) => t + CTOK,
        None => temp_c + inst.or("dtemp", 0.0) + CTOK,
    };
    need(k.is_finite() && k > 1.0 && k < 1e4, || {
        format!("{what}: instance temperature {k} K is outside (1, 10000) K")
    })?;
    Ok(k)
}

/// Model measurement temperature in kelvin (`tnom` parameter or circuit value).
fn nominal_kelvin(model: &Pm, tnom_c: f64, what: &str) -> Result<f64, String> {
    let k = model.get("tnom").unwrap_or(tnom_c) + CTOK;
    need(k.is_finite() && k > 1.0 && k < 1e4, || {
        format!("{what}: nominal temperature {k} K is outside (1, 10000) K")
    })?;
    Ok(k)
}

/// Junction depletion voltage dependent quantities shared by all junctions.
/// Returns `(charge, capacitance-independent)` through the charge only: the
/// capacitance is its derivative (exact via [`D`]).
/// `cz` zero-bias capacitance, `pb` potential, `m` grading, `fc_pb` the
/// forward-bias knee `FC*PB` and `f1,f2,f3` the standard constants.
fn depletion_charge(v: D, cz: f64, pb: f64, m: f64, fc_pb: f64, f1: f64, f2: f64, f3: f64) -> D {
    if cz == 0.0 {
        return D::c(0.0);
    }
    if v.v < fc_pb {
        let arg = 1.0 - v / pb;
        let sarg = (arg.ln() * -m).exp();
        (1.0 - arg * sarg) * (pb * cz / (1.0 - m))
    } else {
        let czf2 = cz / f2;
        cz * f1 + (f3 * (v - fc_pb) + (v * v - fc_pb * fc_pb) * (m / (2.0 * pb))) * czf2
    }
}

// ---------------------------------------------------------------------------
// Local network description.
// ---------------------------------------------------------------------------

/// One noise current source between local nodes `p -> q`.
/// `white` is a PSD in A^2/Hz; `flick` is `(coefficient, exponent)` with
/// `PSD(f) = coefficient / f^exponent` (and `white == 0`).
#[derive(Clone, Copy, Debug)]
pub(super) struct Src {
    pub p: usize,
    pub q: usize,
    pub white: f64,
    pub flick: Option<(f64, f64)>,
}

/// Quadrature coupling of induced gate and channel noise in HiSIM2.
#[derive(Clone, Copy)]
pub(super) struct GateNoise {
    pub gate: usize,
    pub density: f64,
    pub correlation: f64,
    pub partition: f64,
}

/// A channel noise component correlated with the induced gate current.
/// All indices are local, including intrinsic nodes of the full network.
pub(crate) struct InducedGate {
    pub drain: usize,
    pub gate: usize,
    pub source: usize,
    pub density: f64,
    pub rho: f64,
    pub tau: f64,
}

pub(super) struct BranchNoise {
    pub sources: Vec<Src>,
    pub gate: Option<GateNoise>,
    pub induced: Option<InducedGate>,
}

/// Keep the physical generators separate for log-frequency integration.
/// All internal nodes are already present in the circuit adjoint.
pub(super) fn branch_noise(
    d: &Device,
    v: &[f64],
    temp: f64,
    tnom: f64,
) -> Result<BranchNoise, String> {
    let mut scratch = Scratch::default();
    let core = resolved(d, temp, tnom, &mut scratch)?;
    check_voltages(core, v, core.n())?;
    let mut gate = None;
    let mut induced = None;
    let x = vars(v);
    let out = match &core.kind {
        Kind::Bsim4(m) => m.eval_with_pair(&x, 1., true, false, None, Some(&mut induced)),
        Kind::Hisim(m) => m.noise(&x, &mut gate),
        Kind::Hicum(m) => m.eval(&x, 1., true, true),
        _ => return Err(format!("{}: invalid branch noise model", d.name)),
    };
    Ok(BranchNoise {
        sources: out.src,
        gate,
        induced,
    })
}

/// Node currents (positive into the device, summing to zero), node charges
/// (summing to zero) and noise sources of a device with internal nodes.
struct Out<const N: usize = ND> {
    i: Vec<Dual<N>>,
    q: Vec<Dual<N>>,
    /// The charges ngspice passes to `CKTterr`, in its own scaling. Each one
    /// limits the transient step separately. Their node sums hide changes
    /// that cancel, and add up charges that ngspice controls apart.
    track: Vec<f64>,
    src: Vec<Src>,
}

pub(crate) mod hfet;
mod hicum;
mod hisim;
pub(crate) mod phase;
mod vbic;

pub(crate) mod fet;

enum Kind {
    Hisim(Box<hisim::HiSim>),
    Vbic(Box<vbic::Vbic>),
    Hicum(hicum::Model),
    Hfet(Box<hfet::Hfet>),
    Fet(Box<fet::Fet>),
    Dio(Dio),
    Bjt(Bjt),
    Mos(Mos),
    Mos23(mos23::Mos23),
    Jfet(Jfet),
    Vdmos(vdmos::Vdmos),
    Soi(Box<soi::Soi>),
    Bsim12(Box<bsim12::Legacy>),
    Bsim4(Box<bsim4::Bsim4>),
}

/// A fully parameterised device: terminals first, then internal nodes.
pub(super) struct Core {
    gmin: f64,
    kind: Kind,
    /// Number of external terminals.
    nt: usize,
    /// Number of internal nodes.
    ni: usize,
    /// Terminal that owns each local node (identity for terminals).
    owner: Vec<usize>,
    label: String,
}

/// Immutable size and temperature preprocessing, local to a device and
/// shared by clones of its circuit. Voltages and all dynamic state still
/// enter each evaluation independently.
pub(super) struct Prepared {
    core: Core,
    model: crate::Model,
    instance: Params,
    nodes: Vec<usize>,
    temp: f64,
    tnom: f64,
}

impl std::fmt::Debug for Prepared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Prepared")
            .field("name", &self.core.label)
            .finish_non_exhaustive()
    }
}

impl Prepared {
    fn matches(&self, d: &Device, temp: f64, tnom: f64) -> bool {
        // Distinguish signed zero in the same way as the model equations.
        self.temp.to_bits() == temp.to_bits()
            && self.tnom.to_bits() == tnom.to_bits()
            && self.core.gmin.to_bits() == d.gmin.to_bits()
            && self.core.label == d.name
            && d.nodes.len() == self.core.n()
            && d.internal == self.core.ni
            && self.nodes == d.nodes
            && self.model.kind == d.model.kind
            && self.instance.identical(&d.params)
            && self.model.params.identical(&d.model.params)
    }
}

// Circuit clones share constants but replace their own generation on the
// first load after a sweep, perturbation or restore.
#[derive(Debug)]
pub(super) struct Binding(Mutex<Arc<Prepared>>);

impl Binding {
    fn current(&self) -> Arc<Prepared> {
        self.0.lock().unwrap().clone()
    }
}

impl Clone for Binding {
    fn clone(&self) -> Self {
        Self(Mutex::new(self.current()))
    }
}

impl From<Arc<Prepared>> for Binding {
    fn from(prepared: Arc<Prepared>) -> Self {
        Self(Mutex::new(prepared))
    }
}

pub(super) fn bind(d: &Device, core: Core, temp: f64, tnom: f64) -> Arc<Prepared> {
    Arc::new(Prepared {
        core,
        model: d.model.clone(),
        instance: d.params.clone(),
        nodes: d.nodes.clone(),
        temp,
        tnom,
    })
}

#[derive(Default)]
struct Scratch {
    built: Option<Core>,
    cached: Option<Arc<Prepared>>,
}

fn resolved<'s>(
    d: &Device,
    temp: f64,
    tnom: f64,
    scratch: &'s mut Scratch,
) -> Result<&'s Core, String> {
    let Some(binding) = &d.prepared else {
        return Ok(scratch.built.insert(build(d, temp, tnom)?));
    };
    let generation = binding.current();
    if generation.matches(d, temp, tnom) {
        return Ok(&scratch.cached.insert(generation).core);
    }
    let core = build(d, temp, tnom)?;
    if !generation.core.classic()
        || !core.classic()
        || d.nodes.len() != core.n()
        || d.internal != core.ni
    {
        return Ok(scratch.built.insert(core));
    }
    let prepared = bind(d, core, temp, tnom);
    *binding.0.lock().unwrap() = prepared.clone();
    Ok(&scratch.cached.insert(prepared).core)
}

impl Core {
    fn classic(&self) -> bool {
        matches!(self.kind, Kind::Dio(_) | Kind::Mos(_))
    }

    fn n(&self) -> usize {
        self.nt + self.ni
    }
    /// Evaluate at local node voltages `v` (all derivatives carried).
    /// `lam` scales every series resistance (continuation parameter).
    fn eval(&self, v: &[D], lam: f64, noise: bool, history: Option<&Meyer>) -> Out {
        self.eval_mode(v, lam, noise, false, history)
    }

    fn eval_mode(&self, v: &[D], lam: f64, noise: bool, ac: bool, history: Option<&Meyer>) -> Out {
        timed!("evaluation");
        let mut out = match &self.kind {
            Kind::Dio(m) => m.eval(v, lam, noise),
            Kind::Hisim(m) => m.eval(v, lam, noise),
            Kind::Vbic(m) => m.eval(v, lam, noise, ac),
            Kind::Hicum(m) => m.eval(v, lam, noise, ac),
            Kind::Bjt(m) => m.eval(v, lam, noise, ac),
            Kind::Mos(m) => m.eval(v, lam, noise, history, None, None),
            Kind::Mos23(m) => m.eval(v, lam, noise, None, None),
            Kind::Hfet(m) => m.eval(v, lam, None),
            Kind::Fet(m) => m.eval(v, lam, noise, None),
            Kind::Jfet(m) => m.eval(v, lam, noise),
            Kind::Soi(m) => m.eval(v, lam, noise, self.gmin, ac),
            Kind::Bsim12(m) => m.eval(v, lam, noise, self.gmin),
            Kind::Bsim4(m) => m.eval(v, lam, noise, ac, None),
            Kind::Vdmos(m) => m.eval_mode(v, lam, noise, None, ac),
        };
        self.shunt(v, &mut out);
        out
    }
    fn shunt(&self, v: &[D], out: &mut Out) {
        // Stabilize the intrinsic junctions, behind series resistance. This
        // numerical shunt has no charge or thermal noise of its own.
        if self.gmin > 0. {
            let mut pair = |p: usize, n: usize| {
                let current = (v[p] - v[n]) * self.gmin;
                out.i[p] = out.i[p] + current;
                out.i[n] = out.i[n] - current;
            };
            match &self.kind {
                Kind::Dio(_) => pair(if self.ni > 0 { 2 } else { 0 }, 1),
                Kind::Hicum(m) => m.shunt(v, out, m.junction_gmin(self.gmin)),
                Kind::Bjt(m) => {
                    pair(m.bi, m.ci);
                    pair(m.bi, m.ei);
                    if let Some(sub) = m.sub {
                        pair(sub, if m.vertical { m.ci } else { m.bi });
                    }
                }
                Kind::Jfet(m) => {
                    pair(1, m.di);
                    pair(1, m.si);
                }
                Kind::Soi(_) => {}    // Film and gate shunts are internal.
                Kind::Bsim12(_) => {} // Includes the legacy Norton gmin offset.
                Kind::Mos23(m) => {
                    pair(3, m.di);
                    pair(3, m.si);
                }
                Kind::Hfet(_)
                | Kind::Hisim(_)
                | Kind::Fet(_)
                | Kind::Vbic(_)
                | Kind::Vdmos(_)
                | Kind::Bsim4(_) => {} // Body diodes are stamped internally.
                Kind::Mos(m) => {
                    pair(3, m.di);
                    pair(3, m.si);
                }
            }
        }
    }
    /// Starting point of the internal solve: external values with junction
    /// voltages pre-limited to a sensible forward value.
    fn guess(&self, vext: &[f64]) -> Vec<f64> {
        let mut x: Vec<f64> = self.owner.iter().map(|&o| vext[o]).collect();
        match &self.kind {
            Kind::Dio(m) => m.guess(vext, &mut x),
            Kind::Bjt(m) => m.guess(vext, &mut x),
            Kind::Vdmos(m) => m.guess(vext, &mut x),
            _ => {}
        }
        x
    }
}

fn dev_kind(d: &Device) -> Result<(char, String), String> {
    let first = d
        .name
        .chars()
        .next()
        .ok_or_else(|| "semi: device without a name".to_string())?
        .to_ascii_lowercase();
    Ok((first, d.model.kind.to_ascii_lowercase()))
}

fn build(d: &Device, temp_c: f64, tnom_c: f64) -> Result<Core, String> {
    timed!("build");
    need(temp_c.is_finite() && tnom_c.is_finite(), || {
        "semi: temperature is not finite".to_string()
    })?;
    let (first, kind) = dev_kind(d)?;
    let label = d.name.to_ascii_lowercase();
    count!(match first {
        'm' => "mos_build",
        'd' => "diode_build",
        'q' => "bjt_build",
        _ => "other_build",
    });
    let core = match (first, kind.as_str()) {
        ('d', "d") => build_diode(d, temp_c, tnom_c, &label)?,
        ('q', "npn" | "pnp") if vbic::matches(d) => vbic::build(d,temp_c,&label,kind=="npn")?,
        ('m', "nmos" | "pmos") if matches!(d.model.params.get("level"),Some(68.|73.))=> hisim::build(d,temp_c,tnom_c,&label,kind=="nmos")?,
        ('q', "npn") | ('q', "pnp") => build_bjt(d, temp_c, tnom_c, &label, kind == "npn")?,
        ('m', "nmos") | ('m', "pmos") => {
            let level = d
                .model
                .params
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("level"))
                .map(|(_, &v)| v);
            match level {
                Some(10. | 55. | 56. | 57. | 58.) => soi::build(d, temp_c, tnom_c, &label, kind == "nmos")?,
                Some(4. | 5.) => bsim12::build(d, temp_c, &label, kind == "nmos")?,
                _ if bsim4::is_bsim4(d) => bsim4::build(d,temp_c,tnom_c,&label,kind=="nmos")?,
                Some(2.0) => {
                    mos23::build(d, temp_c, tnom_c, &label, kind == "nmos", mos23::Level::Two)?
                }
                Some(3.0) => {
                    mos23::build(d, temp_c, tnom_c, &label, kind == "nmos", mos23::Level::Three)?
                }
                Some(6.0) => {
                    mos23::build(d, temp_c, tnom_c, &label, kind == "nmos", mos23::Level::Six)?
                }
                Some(9.0) => {
                    mos23::build(d, temp_c, tnom_c, &label, kind == "nmos", mos23::Level::Nine)?
                }
                _ => build_mos(d, temp_c, tnom_c, &label, kind == "nmos")?,
            }
        }
        ('m', "vdmosn") | ('m', "vdmosp") => vdmos::build(d, temp_c, tnom_c, &label, kind == "vdmosn")?,
        ('z', "nhfet" | "phfet" | "nmf" | "pmf") if matches!(d.model.params.get("level"), Some(5. | 6.)) => {
            hfet::build(d, temp_c, tnom_c, &label, kind == "phfet")
        }?,
        ('z', "nmf" | "pmf" | "nhfet" | "phfet") => fet::build(d,temp_c,tnom_c,&label,matches!(kind.as_str(),"nmf"|"nhfet"),false)?,
        ('j', "njf" | "pjf") if d.model.params.iter().any(|(k,v)|k.eq_ignore_ascii_case("level")&&*v==2.) => fet::build(d,temp_c,tnom_c,&label,kind=="njf",true)?,
        ('j', "njf") | ('j', "pjf") => build_jfet(d, temp_c, tnom_c, &label, kind == "njf")?,
        ('d' | 'q' | 'm' | 'j' | 'z', k) => {
            return Err(format!(
                "{label}: model type `{k}` is not supported (supported: d, npn, pnp, nmos, pmos, vdmosn, vdmosp, njf, pjf, nmf, pmf, nhfet, phfet)"
            ))
        }
        (c, _) => {
            return Err(format!(
                "{label}: semiconductor evaluation does not handle device letter `{c}`"
            ))
        }
    };
    Ok(core)
}

// ---------------------------------------------------------------------------
// Diode (level 1).
// ---------------------------------------------------------------------------

const DIODE_MODEL: Table = &[
    ("level", &[]),
    ("is", &["js"]),
    ("jsw", &["isw"]),
    ("tnom", &["tref"]),
    ("rs", &[]),
    ("trs", &["trs1"]),
    ("trs2", &[]),
    ("n", &[]),
    ("ns", &[]),
    ("tt", &[]),
    ("ttt1", &[]),
    ("ttt2", &[]),
    ("cjo", &["cj0", "cj"]),
    ("vj", &["pb"]),
    ("m", &["mj"]),
    ("tm1", &[]),
    ("tm2", &[]),
    ("cjsw", &["cjp"]),
    ("vjsw", &["php"]),
    ("mjsw", &[]),
    ("ikf", &["ik"]),
    ("ikr", &[]),
    ("ikp", &[]),
    ("nbv", &["nz"]),
    ("area", &[]),
    ("pj", &[]),
    ("tlev", &[]),
    ("tlevc", &[]),
    ("eg", &[]),
    ("gap1", &[]),
    ("gap2", &[]),
    ("xti", &[]),
    ("cta", &["ctc"]),
    ("ctp", &[]),
    ("tpb", &["tvj"]),
    ("tphp", &[]),
    ("jtun", &[]),
    ("jtunsw", &[]),
    ("ntun", &[]),
    ("xtitun", &[]),
    ("keg", &[]),
    ("kf", &[]),
    ("af", &[]),
    ("fc", &[]),
    ("fcs", &[]),
    ("bv", &["vb", "vrb", "var"]),
    ("ibv", &["ib"]),
    ("tcv", &["tbv1"]),
    ("isr", &[]),
    ("nr", &[]),
];
/// Diode model parameters of ngspice that are deliberately rejected: separate
/// sidewall diode (`rsw`), soft reverse recovery, self heating, level 3
/// geometry and the safe-operating-area limits.
const DIODE_UNSUPPORTED: &[&str] = &[
    "rsw", "vp", "rth0", "cth0", "lm", "lp", "wm", "wp", "xom", "xoi", "xm", "xp", "fv_max",
    "bv_max", "id_max", "te_max", "pd_max", "cond", "type", "xw",
];
const DIODE_INST: Table = &[
    ("off", &[]),
    ("temp", &[]),
    ("dtemp", &[]),
    ("ic", &[]),
    ("area", &[]),
    ("pj", &["perim"]),
    ("m", &[]),
];
const DIODE_INST_UNSUPPORTED: &[&str] = &["w", "l", "lm", "lp", "wm", "wp", "thermal", "sens_area"];

/// Temperature adjusted diode.
struct Dio {
    vte: f64,
    vtesw: f64,
    vtebrk: f64,
    vterec: f64,
    vtetun: f64,
    csat: f64,
    csatsw: f64,
    ctun: f64,
    ctunsw: f64,
    crec: f64,
    sw: bool,
    sw_own: bool,
    rec: bool,
    tun: bool,
    tunsw: bool,
    /// Temperature adjusted breakdown voltage (positive), if modelled.
    bv: Option<f64>,
    ikf: Option<f64>,
    ikr: Option<f64>,
    ikp: Option<f64>,
    grad: f64,
    jpot: f64,
    jcap: f64,
    depcap: f64,
    f1: f64,
    f2: f64,
    f3: f64,
    swgrad: f64,
    swpot: f64,
    swcap: f64,
    swdep: f64,
    f1sw: f64,
    f2sw: f64,
    f3sw: f64,
    tt: f64,
    /// Series conductance (area and multiplier included); 0 means no `rs`.
    gspr: f64,
    rs_scale: f64,
    kf: f64,
    af: f64,
    m: f64,
    temp_k: f64,
    vcrit: f64,
}

fn build_diode(d: &Device, temp_c: f64, tnom_c: f64, label: &str) -> Result<Core, String> {
    need((d.nodes.len() - d.internal) == 2, || {
        format!(
            "{label}: a diode has 2 terminals, got {}",
            (d.nodes.len() - d.internal)
        )
    })?;
    let mp = Pm::parse(
        &d.model.params,
        DIODE_MODEL,
        DIODE_UNSUPPORTED,
        &format!("{label} model"),
    )?;
    let ip = Pm::parse(&d.params, DIODE_INST, DIODE_INST_UNSUPPORTED, label)?;
    let what = label;
    if let Some(l) = mp.int("level", what)? {
        need(l == 1, || {
            format!("{what}: diode level {l} is not supported (only level 1)")
        })?;
    }
    let t = instance_kelvin(&ip, temp_c, what)?;
    let nom = nominal_kelvin(&mp, tnom_c, what)?;
    let area = ip.get("area").unwrap_or_else(|| mp.or("area", 1.0));
    let pj = ip.get("pj").unwrap_or_else(|| mp.or("pj", 0.0));
    let m = ip.or("m", 1.0);
    need(area > 0.0 && area.is_finite(), || {
        format!("{what}: area must be positive")
    })?;
    need(m >= 0.0 && m.is_finite(), || {
        format!("{what}: multiplier m must be nonnegative and finite")
    })?;
    let m = if m == 0. { crate::DISABLED_DEVICE_M } else { m };
    need(pj >= 0.0, || {
        format!("{what}: perimeter must not be negative")
    })?;

    let is = mp.or("is", 1e-14);
    let jsw = mp.or("jsw", 0.0);
    let n = mp.or("n", 1.0);
    let ns = mp.or("ns", 1.0);
    let nbv = mp.or("nbv", n);
    let ntun = mp.or("ntun", 30.0);
    let nr = mp.or("nr", 2.0);
    let tlev = mp.int("tlev", what)?.unwrap_or(0);
    let tlevc = mp.int("tlevc", what)?.unwrap_or(0);
    need(matches!(tlev, 0..=2), || {
        format!("{what}: tlev must be 0, 1 or 2")
    })?;
    need(matches!(tlevc, 0 | 1), || {
        format!("{what}: tlevc must be 0 or 1")
    })?;
    for (name, v) in [
        ("n", n),
        ("ns", ns),
        ("nbv", nbv),
        ("ntun", ntun),
        ("nr", nr),
    ] {
        need(v > 0.0, || format!("{what}: {name} must be positive"))?;
    }
    need(is >= 0.0 && jsw >= 0.0, || {
        format!("{what}: saturation currents must not be negative")
    })?;
    let vj = mp.or("vj", 1.0);
    let vjsw = mp.or("vjsw", 1.0);
    let mg = mp.or("m", 0.5);
    let mgsw = mp.or("mjsw", 0.33);
    need(vj > 0.0 && vjsw > 0.0, || {
        format!("{what}: junction potentials must be positive")
    })?;
    let fc = mp.or("fc", 0.5);
    let fcs = mp.or("fcs", 0.5);
    need(
        (0.0..1.0).contains(&fc) && (0.0..1.0).contains(&fcs),
        || format!("{what}: fc and fcs must be in [0, 1)"),
    )?;
    let cjo = mp.or("cjo", 0.0);
    let cjsw = mp.or("cjsw", 0.0);
    need(cjo >= 0.0 && cjsw >= 0.0, || {
        format!("{what}: capacitances must not be negative")
    })?;
    let tt = mp.or("tt", 0.0);
    need(tt >= 0.0, || format!("{what}: tt must not be negative"))?;
    let eg_default = if tlev == 2 { 1.16 } else { 1.11 };
    let eg = mp.or("eg", eg_default);
    let xti = mp.or("xti", 3.0);
    let gap1 = mp.or("gap1", 7.02e-4);
    let gap2 = mp.or("gap2", 1108.0);
    let xtitun = mp.or("xtitun", 3.0);
    let keg = mp.or("keg", 1.0);
    let kf = mp.or("kf", 0.0);
    let af = mp.or("af", 1.0);
    need(kf >= 0.0, || format!("{what}: kf must not be negative"))?;

    let vt = KOQ * t;
    let vte = n * vt;
    let vts = ns * vt;
    let vtt = ntun * vt;
    let vtr = nr * vt;
    let vtnom = KOQ * nom;
    let dt = t - nom;
    let ln_ratio = (t / nom).ln();

    let tgrad = mg * (1.0 + mp.or("tm1", 0.0) * dt + mp.or("tm2", 0.0) * dt * dt);
    need(tgrad < 0.9999 && tgrad > -50.0 && mgsw < 0.9999, || {
        format!("{what}: grading coefficient must stay below 1 (m = {tgrad}, mjsw = {mgsw})")
    })?;
    let (egfet, egfet1) = if tlev <= 1 {
        (
            1.16 - (7.02e-4 * t * t) / (t + 1108.0),
            1.16 - (7.02e-4 * nom * nom) / (nom + 1108.0),
        )
    } else {
        (
            eg - (gap1 * t * t) / (t + gap2),
            eg - (gap1 * nom * nom) / (nom + gap2),
        )
    };
    let fact2 = t / REFTEMP;
    let arg = -egfet / (2.0 * KB * t) + 1.1150877 / (KB * (REFTEMP + REFTEMP));
    let pbfact = -2.0 * vt * (1.5 * fact2.ln() + Q * arg);
    let arg1 = -egfet1 / (KB * 2.0 * nom) + 1.1150877 / (2.0 * KB * REFTEMP);
    let fact1 = nom / REFTEMP;
    let pbfact1 = -2.0 * vtnom * (1.5 * fact1.ln() + Q * arg1);

    let czero = cjo * area * m;
    let czero_sw = cjsw * pj * m;
    let (jcap, jpot, swcap, swpot);
    if tlevc == 0 {
        let pbo = (vj - pbfact1) / fact1;
        let gmaold = (vj - pbo) / pbo;
        let c = czero / (1.0 + tgrad * (400e-6 * (nom - REFTEMP) - gmaold));
        jpot = pbfact + fact2 * pbo;
        let gmanew = (jpot - pbo) / pbo;
        jcap = c * (1.0 + tgrad * (400e-6 * (t - REFTEMP) - gmanew));
        let pbo = (vjsw - pbfact1) / fact1;
        let gmaold = (vjsw - pbo) / pbo;
        let c = czero_sw / (1.0 + mgsw * (400e-6 * (nom - REFTEMP) - gmaold));
        swpot = pbfact + fact2 * pbo;
        let gmanew = (swpot - pbo) / pbo;
        swcap = c * (1.0 + mgsw * (400e-6 * (t - REFTEMP) - gmanew));
    } else {
        jpot = vj - mp.or("tpb", 0.0) * (t - REFTEMP);
        jcap = czero * (1.0 + mp.or("cta", 0.0) * (t - REFTEMP));
        swpot = vjsw - mp.or("tphp", 0.0) * (t - REFTEMP);
        swcap = czero_sw * (1.0 + mp.or("ctp", 0.0) * (t - REFTEMP));
    }
    need(jpot > 0.0 && swpot > 0.0, || {
        format!("{what}: temperature adjusted junction potential is not positive")
    })?;

    let area_m = area * m;
    let pj_m = pj * m;
    // temperature scaled saturation currents: (scale, exponent emission, base)
    let scale = |emission: f64, xti_: f64, extra: f64| -> f64 {
        if tlev <= 1 {
            let a1 = ((t / nom) - 1.0) * eg * extra / (emission * vt);
            let a2 = xti_ / emission * ln_ratio;
            (a1 + a2).exp()
        } else {
            let a0 = extra * egfet1 / (emission * vtnom);
            let a1 = extra * egfet / (emission * vt);
            let a2 = xti_ / emission * ln_ratio;
            (a0 - a1 + a2).exp()
        }
    };
    let _ = (vts, vtt, vtr);
    let csat = is * area_m * scale(n, xti, 1.0);
    let csatsw = jsw * pj_m * scale(ns, xti, 1.0);
    let ctun = mp.or("jtun", 0.0) * area_m * scale(ntun, xtitun, keg);
    let ctunsw = mp.or("jtunsw", 0.0) * pj_m * scale(ntun, xtitun, keg);
    let crec = mp.or("isr", 1e-14) * area_m * scale(nr, xti, 1.0);

    let xfc = (1.0 - fc).ln();
    let xfcs = (1.0 - fcs).ln();
    let f1 = jpot * (1.0 - ((1.0 - tgrad) * xfc).exp()) / (1.0 - tgrad);
    let f2 = ((1.0 + tgrad) * xfc).exp();
    let f3 = 1.0 - fc * (1.0 + tgrad);
    let f1sw = swpot * (1.0 - ((1.0 - mgsw) * xfcs).exp()) / (1.0 - mgsw);
    let f2sw = ((1.0 + mgsw) * xfcs).exp();
    let f3sw = 1.0 - fcs * (1.0 + mgsw);

    let total_sat = csat + csatsw;
    let bv = if let Some(bv0) = mp.get("bv") {
        let tbv = if tlev == 0 {
            bv0 - mp.or("tcv", 0.0) * dt
        } else {
            bv0 * (1.0 - mp.or("tcv", 0.0) * dt)
        };
        let cbv = m * mp.or("ibv", 1e-3);
        need(tbv > 0.0 && cbv > 0.0, || {
            format!("{what}: breakdown voltage and current must be positive")
        })?;
        if cbv < total_sat * tbv / vt || total_sat <= 0.0 {
            Some(tbv)
        } else {
            let tol = 1e-9 * cbv;
            let mut xbv = tbv - nbv * vt * (1.0 + cbv / total_sat).ln();
            for _ in 0..25 {
                let a = cbv / total_sat + 1.0 - xbv / vt;
                if a <= 0.0 {
                    break;
                }
                xbv = tbv - nbv * vt * a.ln();
                let xcbv = total_sat * (((tbv - xbv) / (nbv * vt)).exp() - 1.0 + xbv / vt);
                if (xcbv - cbv).abs() <= tol {
                    break;
                }
            }
            Some(xbv)
        }
    } else {
        None
    };

    let rs = mp.or("rs", 0.0);
    need(rs >= 0.0, || format!("{what}: rs must not be negative"))?;
    let factor = 1.0 + mp.or("trs", 0.0) * dt + mp.or("trs2", 0.0) * dt * dt;
    let gspr = if rs != 0.0 {
        need(factor > 0.0, || {
            format!("{what}: temperature adjusted rs is not positive")
        })?;
        area_m / (rs * factor)
    } else {
        0.0
    };
    let ttt = tt * (1.0 + mp.or("ttt1", 0.0) * dt + mp.or("ttt2", 0.0) * dt * dt);
    let knee = |name: &str, scale_: f64| -> Result<Option<f64>, String> {
        match mp.get(name) {
            Some(v) if v != 0.0 => {
                need(v > 0.0, || format!("{what}: {name} must be positive"))?;
                Ok(Some(v * scale_))
            }
            _ => Ok(None),
        }
    };
    let dio = Dio {
        vte,
        vtesw: vts,
        vtebrk: nbv * vt,
        vterec: vtr,
        vtetun: vtt,
        csat,
        csatsw,
        ctun,
        ctunsw,
        crec,
        sw: mp.has("jsw"),
        sw_own: mp.has("ns"),
        rec: mp.has("isr"),
        tun: mp.has("jtun"),
        tunsw: mp.has("jtunsw"),
        bv,
        ikf: knee("ikf", area_m)?,
        ikr: knee("ikr", area_m)?,
        ikp: knee("ikp", pj_m)?,
        grad: tgrad,
        jpot,
        jcap,
        depcap: fc * jpot,
        f1,
        f2,
        f3,
        swgrad: mgsw,
        swpot,
        swcap,
        swdep: fcs * swpot,
        f1sw,
        f2sw,
        f3sw,
        tt: ttt,
        gspr,
        rs_scale: factor / area_m,
        kf,
        af,
        m,
        temp_k: t,
        vcrit: if total_sat > 0.0 {
            (vte * (vte / (std::f64::consts::SQRT_2 * total_sat)).ln()).clamp(0.2, 2.0)
        } else {
            0.8
        },
    };
    let ni = usize::from(gspr > 0.0);
    Ok(Core {
        gmin: d.gmin,
        kind: Kind::Dio(dio),
        nt: 2,
        ni,
        owner: if ni == 1 { vec![0, 1, 0] } else { vec![0, 1] },
        label: label.to_string(),
    })
}

impl Dio {
    /// DC current of the junction (bottom plus sidewall) at junction voltage `vd`.
    fn dc(&self, vd: D) -> (D, D) {
        let vte = self.vte;
        let mut cdsw = D::c(0.0);
        if self.sw && self.sw_own {
            if vd.v >= -3.0 * self.vtesw {
                cdsw = self.csatsw * ((vd / self.vtesw).lexp() - 1.0);
            } else if self.bv.is_none_or(|bv| vd.v >= -bv) {
                let a = (3.0 * self.vtesw) / (vd * E);
                cdsw = -self.csatsw * (a * a * a + 1.0);
            } else if let Some(bv) = self.bv {
                cdsw = -self.csatsw * (-(vd + bv) / self.vtebrk).lexp();
            }
        }
        let rec_const = || -> f64 {
            // recombination current frozen at the -3 vte knee (reverse and breakdown)
            let evd_rec = (-3.0 * vte / self.vterec).exp();
            let cdb_rec = self.crec * (evd_rec - 1.0);
            let t1 = (1.0 + 3.0 * vte / self.jpot).powi(2) + 0.005;
            t1.powf(self.grad / 2.0) * cdb_rec
        };
        let mut cdb;
        if vd.v >= -3.0 * vte {
            let evd = (vd / vte).lexp();
            cdb = self.csat * (evd - 1.0);
            if self.sw && !self.sw_own {
                cdsw = self.csatsw * (evd - 1.0);
            }
            if self.rec {
                let cdb_rec = self.crec * ((vd / self.vterec).lexp() - 1.0);
                let t1 = (1.0 - vd / self.jpot).sq() + 0.005;
                cdb = cdb + cdb_rec * t1.powf(self.grad / 2.0);
            }
        } else if self.bv.is_none_or(|bv| vd.v >= -bv) {
            let a = (3.0 * vte) / (vd * E);
            let a3 = a * a * a;
            cdb = -self.csat * (a3 + 1.0);
            if self.rec {
                cdb = cdb + rec_const();
            }
            if self.sw && !self.sw_own {
                cdsw = -self.csatsw * (a3 + 1.0);
            }
        } else {
            let bv = self.bv.unwrap_or(0.0);
            let evrev = (-(vd + bv) / self.vtebrk).lexp();
            cdb = -self.csat * evrev;
            if self.rec {
                cdb = cdb + rec_const();
            }
            if self.sw && !self.sw_own {
                cdsw = -self.csatsw * evrev;
            }
        }
        if self.tunsw {
            let evd = (-vd / self.vtetun).lexp();
            cdsw = cdsw - self.ctunsw * (evd - 1.0);
        }
        if self.tun {
            let evd = (-vd / self.vtetun).lexp();
            cdb = cdb - self.ctun * (evd - 1.0);
        }
        if vd.v >= -3.0 * vte {
            if let Some(ikf) = self.ikf {
                if cdb.v > 1e-18 {
                    cdb = cdb / ((cdb / ikf).sqrt() + 1.0);
                }
            }
        } else if let Some(ikr) = self.ikr {
            if cdb.v < -1e-18 {
                cdb = cdb / ((cdb / -ikr).sqrt() + 1.0);
            }
        }
        if let Some(ikp) = self.ikp {
            if cdsw.v > 1e-18 {
                cdsw = cdsw / ((cdsw / ikp).sqrt() + 1.0);
            }
        }
        (cdb, cdsw)
    }

    fn charge(&self, vd: D, cd: D) -> D {
        self.tt * cd
            + depletion_charge(
                vd,
                self.jcap,
                self.jpot,
                self.grad,
                self.depcap,
                self.f1,
                self.f2,
                self.f3,
            )
            + depletion_charge(
                vd,
                self.swcap,
                self.swpot,
                self.swgrad,
                self.swdep,
                self.f1sw,
                self.f2sw,
                self.f3sw,
            )
    }

    fn eval(&self, v: &[D], lam: f64, noise: bool) -> Out {
        let internal = self.gspr > 0.0;
        let n = if internal { 3 } else { 2 };
        let ap = if internal { 2 } else { 0 };
        let vd = v[ap] - v[1];
        let (cdb, cdsw) = self.dc(vd);
        let cd = cdb + cdsw;
        let mut i = vec![D::c(0.0); n];
        let mut q = vec![D::c(0.0); n];
        i[ap] = i[ap] + cd;
        i[1] = i[1] - cd;
        if internal {
            let ir = (v[0] - v[ap]) * (self.gspr / lam);
            i[0] = i[0] + ir;
            i[ap] = i[ap] - ir;
        }
        let qd = self.charge(vd, cd);
        q[ap] = q[ap] + qd;
        q[1] = q[1] - qd;
        let track = vec![qd.v];
        let mut src = Vec::new();
        if noise {
            if internal {
                src.push(Src {
                    p: ap,
                    q: 0,
                    white: 4.0 * KB * self.temp_k * self.gspr,
                    flick: None,
                });
            }
            src.push(Src {
                p: ap,
                q: 1,
                white: 2.0 * Q * cd.v.abs(),
                flick: None,
            });
            if self.kf != 0.0 {
                let id = (cd.v / self.m).abs().max(1e-38);
                src.push(Src {
                    p: ap,
                    q: 1,
                    white: 0.0,
                    flick: Some((self.kf * id.powf(self.af) * self.m, 1.0)),
                });
            }
        }
        Out { i, q, track, src }
    }

    fn guess(&self, vext: &[f64], x: &mut [f64]) {
        if self.gspr > 0.0 {
            let vd = (vext[0] - vext[1]).min(self.vcrit);
            x[2] = vext[1] + vd;
        }
    }
}

/// Intrinsic junction data for a model-card RS derivative. The same
/// branch carries the contact current, including gmin and AC charge.
pub(super) struct DiodeContact {
    pub anode: usize,
    pub cathode: usize,
    pub scale: f64,
    pub current: f64,
    pub conductance: f64,
    pub capacitance: f64,
}

pub(super) fn diode_contact(
    d: &Device,
    x: &[f64],
    temp: f64,
    tnom: f64,
) -> Result<DiodeContact, String> {
    let mut scratch = Scratch::default();
    let core = resolved(d, temp, tnom, &mut scratch)?;
    let Kind::Dio(dio) = &core.kind else {
        return Err(format!("{}: expected a diode", d.name));
    };
    need(dio.rs_scale > 0., || {
        format!("{}: temperature adjusted rs is not positive", core.label)
    })?;
    let anode = d.nodes[if core.ni > 0 { 2 } else { 0 }];
    let cathode = d.nodes[1];
    let vd = D::var(x[anode] - x[cathode], 0);
    let (bottom, sidewall) = dio.dc(vd);
    let current = bottom + sidewall;
    let charge = dio.charge(vd, current);
    let current = current + vd * core.gmin;
    Ok(DiodeContact {
        anode,
        cathode,
        scale: dio.rs_scale,
        current: current.v,
        conductance: current.g[0],
        capacitance: charge.g[0],
    })
}

// ---------------------------------------------------------------------------
// Bipolar transistor (Gummel-Poon).
// ---------------------------------------------------------------------------

const BJT_MODEL: Table = &[
    ("level", &[]),
    ("subs", &[]),
    ("tnom", &["tref"]),
    ("is", &[]),
    ("ibe", &[]),
    ("ibc", &[]),
    ("bf", &[]),
    ("nf", &[]),
    ("vaf", &["va"]),
    ("ikf", &["ik"]),
    ("ise", &["c2"]),
    ("ne", &[]),
    ("br", &[]),
    ("nr", &[]),
    ("var", &["vb"]),
    ("ikr", &[]),
    ("isc", &["c4"]),
    ("nc", &[]),
    ("rb", &[]),
    ("irb", &[]),
    ("rbm", &[]),
    ("re", &[]),
    ("rc", &[]),
    ("cje", &[]),
    ("vje", &["pe"]),
    ("mje", &["me"]),
    ("tf", &[]),
    ("xtf", &[]),
    ("vtf", &[]),
    ("itf", &[]),
    ("ptf", &[]),
    ("cjc", &[]),
    ("vjc", &["pc"]),
    ("mjc", &["mc"]),
    ("xcjc", &[]),
    ("tr", &[]),
    ("cjs", &["csub", "ccs"]),
    ("vjs", &["ps"]),
    ("mjs", &["ms"]),
    ("xtb", &[]),
    ("eg", &[]),
    ("xti", &[]),
    ("fc", &[]),
    ("kf", &[]),
    ("af", &[]),
    ("iss", &[]),
    ("ns", &[]),
    ("tlev", &[]),
    ("tlevc", &[]),
    ("tbf1", &[]),
    ("tbf2", &[]),
    ("tbr1", &[]),
    ("tbr2", &[]),
    ("tikf1", &[]),
    ("tikf2", &[]),
    ("tikr1", &[]),
    ("tikr2", &[]),
    ("tirb1", &[]),
    ("tirb2", &[]),
    ("tnc1", &[]),
    ("tnc2", &[]),
    ("tne1", &[]),
    ("tne2", &[]),
    ("tnf1", &[]),
    ("tnf2", &[]),
    ("tnr1", &[]),
    ("tnr2", &[]),
    ("trb1", &["trb"]),
    ("trb2", &[]),
    ("trc1", &["trc"]),
    ("trc2", &[]),
    ("tre1", &["tre"]),
    ("tre2", &[]),
    ("trm1", &[]),
    ("trm2", &[]),
    ("tvaf1", &[]),
    ("tvaf2", &[]),
    ("tvar1", &[]),
    ("tvar2", &[]),
    ("ctc", &[]),
    ("cte", &[]),
    ("cts", &[]),
    ("tvjc", &[]),
    ("tvje", &[]),
    ("tvjs", &[]),
    ("titf1", &[]),
    ("titf2", &[]),
    ("ttf1", &[]),
    ("ttf2", &[]),
    ("ttr1", &[]),
    ("ttr2", &[]),
    ("tmje1", &[]),
    ("tmje2", &[]),
    ("tmjc1", &[]),
    ("tmjc2", &[]),
    ("tmjs1", &[]),
    ("tmjs2", &[]),
    ("tns1", &[]),
    ("tns2", &[]),
    ("nkf", &["nk"]),
    ("tis1", &[]),
    ("tis2", &[]),
    ("tise1", &[]),
    ("tise2", &[]),
    ("tisc1", &[]),
    ("tisc2", &[]),
    ("tiss1", &[]),
    ("tiss2", &[]),
];
/// Quasi-saturation (Kull) model parameters, thermal and SOA limits.
const BJT_UNSUPPORTED: &[&str] = &[
    "rco", "vo", "gamma", "qco", "quasimod", "vg", "cn", "d", "vbe_max", "vbc_max", "vce_max",
    "pd_max", "ic_max", "ib_max", "te_max", "rth0", "type", "npn", "pnp",
];
const BJT_INST: Table = &[
    ("off", &[]),
    ("icvbe", &[]),
    ("icvce", &[]),
    ("ic", &[]),
    ("area", &[]),
    ("areab", &[]),
    ("areac", &[]),
    ("m", &[]),
    ("temp", &[]),
    ("dtemp", &[]),
];
const BJT_INST_UNSUPPORTED: &[&str] = &["sens_area"];

struct Bjt {
    phase: Option<phase::History>,
    ty: f64,
    ttype: f64,
    vertical: bool,
    vt: f64,
    tnf: f64,
    tnr: f64,
    tne: f64,
    tnc: f64,
    tns: f64,
    isbe: f64,
    isbc: f64,
    ise: f64,
    isc: f64,
    iss: Option<f64>,
    bf: f64,
    br: f64,
    inv_vaf: f64,
    inv_var: f64,
    inv_ikf: f64,
    inv_ikr: f64,
    nkf: Option<f64>,
    rbm: f64,
    rbpi: f64,
    irb: f64,
    gc: f64,
    ge: f64,
    tf: f64,
    tr: f64,
    xtf: f64,
    ovtf: f64,
    xjtf: f64,
    czbe: f64,
    pe: f64,
    xme: f64,
    fcpe: f64,
    f1: f64,
    f2: f64,
    f3: f64,
    czbc: f64,
    czbx: f64,
    pc: f64,
    xmc: f64,
    fcpc: f64,
    f5: f64,
    f6: f64,
    f7: f64,
    czsub: f64,
    ps: f64,
    xms: f64,
    m: f64,
    kf: f64,
    af: f64,
    temp_k: f64,
    vcrit: f64,
    /// local index of the collector, base, emitter (prime) nodes
    ci: usize,
    bi: usize,
    ei: usize,
    /// substrate terminal (4 terminal devices only)
    sub: Option<usize>,
}

/// Prepare a private copy for sensitivity analysis, using the same aliases
/// as the model evaluator. The input circuit retains its original spellings
/// and omitted parameters for ordinary solves and later analyses.
pub(super) fn prepare_sensitivity(d: &mut Device, temp: f64, tnom: f64, ac: bool) {
    let level = d.model.params.get("level").copied().unwrap_or(1.);
    let gp = matches!(d.model.kind.as_str(), "npn" | "pnp") && level == 1.;
    let table = match d.model.kind.as_str() {
        "npn" | "pnp" if gp => BJT_MODEL,
        "d" => DIODE_MODEL,
        "njf" | "pjf" if level == 1. => JFET_MODEL,
        "nmos" | "pmos" if level == 1. => MOS_MODEL,
        _ => return,
    };
    let mp = &mut d.model.params;
    for &(name, aliases) in table {
        for alias in aliases {
            if let Some(value) = mp.remove(*alias) {
                mp.insert(name.into(), value);
            }
        }
    }
    if !gp {
        return;
    }
    // The operating point has already been solved. Expose nonzero,
    // continuously variable defaults without introducing new internal nodes.
    let ip = &mut d.params;
    let area = *ip.entry("area".into()).or_insert(1.);
    ip.entry("areab".into()).or_insert(area);
    ip.entry("areac".into()).or_insert(area);
    ip.entry("m".into()).or_insert(1.);
    if !ip.contains_key("dtemp") {
        ip.entry("temp".into()).or_insert(temp);
    }
    for (name, value) in [
        ("tnom", tnom),
        ("is", 1e-16),
        ("bf", 100.),
        ("nf", 1.),
        ("ne", 1.5),
        ("br", 1.),
        ("nr", 1.),
        ("nc", 2.),
        ("eg", 1.11),
        ("xti", 3.),
        ("fc", 0.5),
        ("ns", 1.),
        ("nkf", 0.5),
    ] {
        mp.entry(name.into()).or_insert(value);
    }
    // ngspice differentiates RB with RBM fixed at its resolved value.
    if let Some(&rb) = mp.get("rb") {
        if rb > 0. {
            mp.entry("rbm".into()).or_insert(rb);
        }
    }
    if ac {
        for (name, value) in [
            ("vje", 0.75),
            ("vjc", 0.75),
            ("vjs", 0.75),
            ("mje", 0.33),
            ("mjc", 0.33),
            ("xcjc", 1.),
        ] {
            mp.entry(name.into()).or_insert(value);
        }
    }
}

fn build_bjt(d: &Device, temp_c: f64, tnom_c: f64, label: &str, npn: bool) -> Result<Core, String> {
    if d.model.params.get("level") == Some(&8.) {
        return hicum::build(d, temp_c, tnom_c, label, npn);
    }
    let nt = d.nodes.len() - d.internal;
    need(nt == 3 || nt == 4, || {
        format!("{label}: a bipolar transistor has 3 or 4 terminals, got {nt}")
    })?;
    let what = label;
    let mp = Pm::parse(
        &d.model.params,
        BJT_MODEL,
        BJT_UNSUPPORTED,
        &format!("{label} model"),
    )?;
    let ip = Pm::parse(&d.params, BJT_INST, BJT_INST_UNSUPPORTED, label)?;
    if let Some(l) = mp.int("level", what)? {
        need(l == 1, || {
            format!(
                "{what}: bipolar model level {l} is not supported (supported levels 1, 4, 8 and 9)"
            )
        })?;
    }
    need(
        (mp.or("ptf", 0.).to_radians() * mp.or("tf", 0.)).is_finite(),
        || format!("{what}: non-finite excess phase delay"),
    )?;
    let ty = if npn { 1.0 } else { -1.0 };
    let subs = match mp.int("subs", what)? {
        None => {
            if npn {
                1
            } else {
                -1
            }
        }
        Some(s) => {
            need(s == 1 || s == -1, || {
                format!("{what}: subs must be 1 (vertical) or -1 (lateral)")
            })?;
            s
        }
    };
    let vertical = subs == 1;
    let ttype = ty * subs as f64;
    let t = instance_kelvin(&ip, temp_c, what)?;
    let nom = nominal_kelvin(&mp, tnom_c, what)?;
    let dt = t - nom;
    let area = ip.or("area", 1.0);
    let areab = ip.get("areab").unwrap_or(area);
    let areac = ip.get("areac").unwrap_or(area);
    let m = ip.or("m", 1.0);
    for (name, v) in [("area", area), ("areab", areab), ("areac", areac), ("m", m)] {
        need(v > 0.0 && v.is_finite(), || {
            format!("{what}: {name} must be positive")
        })?;
    }
    let tlev = mp.int("tlev", what)?.unwrap_or(0);
    let tlevc = mp.int("tlevc", what)?.unwrap_or(0);
    need(matches!(tlev, 0 | 1 | 3), || {
        format!("{what}: tlev must be 0, 1 or 3")
    })?;
    need(matches!(tlevc, 0 | 1), || {
        format!("{what}: tlevc must be 0 or 1")
    })?;
    let tc = |n1: &str, n2: &str| 1.0 + mp.or(n1, 0.0) * dt + mp.or(n2, 0.0) * dt * dt;

    let is = mp.or("is", 1e-16);
    let bf = mp.or("bf", 100.0);
    let br = mp.or("br", 1.0);
    let nf = mp.or("nf", 1.0);
    let nr = mp.or("nr", 1.0);
    let ne = mp.or("ne", 1.5);
    let nc = mp.or("nc", 2.0);
    let ns = mp.or("ns", 1.0);
    need(is >= 0.0, || format!("{what}: is must not be negative"))?;
    for (name, v) in [
        ("bf", bf),
        ("br", br),
        ("nf", nf),
        ("nr", nr),
        ("ne", ne),
        ("nc", nc),
        ("ns", ns),
    ] {
        need(v > 0.0, || format!("{what}: {name} must be positive"))?;
    }
    let mut ise = mp.or("ise", 0.0);
    if mp.has("ise") && ise > 1e-4 {
        ise *= is;
    }
    let mut isc = mp.or("isc", 0.0);
    if mp.has("isc") && isc > 1e-4 {
        isc *= is;
    }
    need(ise >= 0.0 && isc >= 0.0, || {
        format!("{what}: leakage currents must not be negative")
    })?;
    let eg = mp.or("eg", 1.11);
    let xti = mp.or("xti", 3.0);
    let xtb = mp.or("xtb", 0.0);
    let both_sat = mp.has("ibe") && mp.has("ibc");

    let rb = mp.or("rb", 0.0);
    let rc = mp.or("rc", 0.0);
    let re = mp.or("re", 0.0);
    need(rb >= 0.0 && rc >= 0.0 && re >= 0.0, || {
        format!("{what}: ohmic resistances must not be negative")
    })?;
    let rbm0 = if mp.has("rbm") { mp.or("rbm", 0.0) } else { rb };
    need(rbm0 >= 0.0 && mp.or("irb", 0.0) >= 0.0, || {
        format!("{what}: rbm and irb must not be negative")
    })?;

    let mut fc = mp.or("fc", 0.5);
    need(fc >= 0.0 && fc.is_finite(), || {
        format!("{what}: fc must not be negative")
    })?;
    if mp.has("fc") && fc > 0.9999 {
        fc = 0.9999;
    }
    let xfc = (1.0 - fc).ln();

    let vt = t * KOQ;
    let vtnom = nom * KOQ;
    let fact1 = nom / REFTEMP;
    let fact2 = t / REFTEMP;
    let egfet = 1.16 - (7.02e-4 * t * t) / (t + 1108.0);
    let arg = -egfet / (2.0 * KB * t) + 1.1150877 / (KB * (REFTEMP + REFTEMP));
    let pbfact = -2.0 * vt * (1.5 * fact2.ln() + Q * arg);
    let egfet1 = 1.16 - (7.02e-4 * nom * nom) / (nom + 1108.0);
    let arg1 = -egfet1 / (2.0 * KB * nom) + 1.1150877 / (KB * (REFTEMP + REFTEMP));
    let pbfact1 = -2.0 * vtnom * (1.5 * fact1.ln() + Q * arg1);

    let inv = |v: Option<f64>, a: &str, b: &str| -> Result<f64, String> {
        match v {
            Some(x) if x != 0.0 => {
                let den = x * tc(a, b);
                need(den != 0.0 && den.is_finite(), || {
                    format!("{what}: temperature adjusted Early/knee parameter is zero")
                })?;
                Ok(1.0 / den)
            }
            _ => Ok(0.0),
        }
    };
    let inv_vaf = inv(mp.get("vaf"), "tvaf1", "tvaf2")?;
    let inv_var = inv(mp.get("var"), "tvar1", "tvar2")?;
    let inv_ikf = inv(mp.get("ikf"), "tikf1", "tikf2")? / area;
    let inv_ikr = inv(mp.get("ikr"), "tikr1", "tikr2")? / area;
    let res_g = |r: f64, a: &str, b: &str| -> Result<f64, String> {
        if r == 0.0 {
            return Ok(0.0);
        }
        let den = r * tc(a, b);
        need(den > 0.0, || {
            format!("{what}: temperature adjusted resistance is not positive")
        })?;
        Ok(area / den)
    };
    let gc = res_g(rc, "trc1", "trc2")?;
    let ge = res_g(re, "tre1", "tre2")?;
    let tbase = rb * tc("trb1", "trb2") / area;
    let tminbase = rbm0 * tc("trm1", "trm2") / area;
    need(tbase >= 0.0 && tminbase >= 0.0, || {
        format!("{what}: temperature adjusted rb is negative")
    })?;
    let irb = mp.or("irb", 0.0) * tc("tirb1", "tirb2") * area;
    let tnf = nf * tc("tnf1", "tnf2");
    let tnr = nr * tc("tnr1", "tnr2");
    let tne = ne * tc("tne1", "tne2");
    let tnc = nc * tc("tnc1", "tnc2");
    let tns = ns * tc("tns1", "tns2");
    need(
        tnf > 0.0 && tnr > 0.0 && tne > 0.0 && tnc > 0.0 && tns > 0.0,
        || format!("{what}: temperature adjusted emission coefficient is not positive"),
    )?;
    let xjtf = mp.or("itf", 0.0) * tc("titf1", "titf2") * area;
    let ttf = mp.or("tf", 0.0) * tc("ttf1", "ttf2");
    let ttr = mp.or("tr", 0.0) * tc("ttr1", "ttr2");
    need(ttf >= 0.0 && ttr >= 0.0, || {
        format!("{what}: transit times must not be negative")
    })?;
    let lim = |x: f64| if x > 0.999 { 0.999 } else { x };
    let xme = lim(mp.or("mje", 0.33) * tc("tmje1", "tmje2"));
    let xmc = lim(mp.or("mjc", 0.33) * tc("tmjc1", "tmjc2"));
    let xms = lim(mp.or("mjs", 0.0) * tc("tmjs1", "tmjs2"));

    let ratlog = (t / nom).ln();
    let ratio1 = t / nom - 1.0;
    let factlog = ratio1 * eg / vt + xti * ratlog;
    let (tsat, besat, bcsat0, subsat0);
    if tlev == 3 {
        let e1 = 1.0 + mp.or("tis1", 0.0) * dt + mp.or("tis2", 0.0) * dt * dt;
        tsat = area * is.powf(e1);
        besat = if both_sat {
            area * mp.or("ibe", 0.0).powf(e1)
        } else {
            tsat
        };
        bcsat0 = if both_sat {
            mp.or("ibc", 0.0).powf(e1)
        } else {
            tsat
        };
        let e2 = 1.0 + mp.or("tiss1", 0.0) * dt + mp.or("tiss2", 0.0) * dt * dt;
        subsat0 = mp.or("iss", 0.0).powf(e2);
    } else {
        let mut factor = factlog.exp();
        tsat = area * is * factor;
        besat = if both_sat {
            area * mp.or("ibe", 0.0) * (factlog / nf).exp()
        } else {
            tsat
        };
        bcsat0 = if both_sat {
            factor = (factlog / nr).exp();
            mp.or("ibc", 0.0) * factor
        } else {
            tsat
        };
        subsat0 = mp.or("iss", 0.0) * factor;
    }
    let bcsat = bcsat0 * if vertical { areab } else { areac };
    let tsubsat = if mp.has("iss") {
        Some(if both_sat {
            subsat0 * if vertical { areac } else { areab }
        } else {
            subsat0 * area
        })
    } else {
        None
    };
    let bfactor = match tlev {
        0 => (ratlog * xtb).exp(),
        1 => 1.0 + xtb * dt,
        _ => 1.0,
    };
    let tbf = if mp.has("tbf1") || mp.has("tbf2") {
        bf * tc("tbf1", "tbf2")
    } else {
        bf * bfactor
    };
    let tbr = if mp.has("tbr1") || mp.has("tbr2") {
        br * tc("tbr1", "tbr2")
    } else {
        br * bfactor
    };
    need(tbf > 0.0 && tbr > 0.0 && bfactor != 0.0, || {
        format!("{what}: temperature adjusted beta is not positive")
    })?;
    let (tbeleak, tbcleak0);
    if tlev == 3 {
        tbeleak = area * ise.powf(1.0 + mp.or("tise1", 0.0) * dt + mp.or("tise2", 0.0) * dt * dt);
        tbcleak0 = isc.powf(1.0 + mp.or("tisc1", 0.0) * dt + mp.or("tisc2", 0.0) * dt * dt);
    } else {
        tbeleak = area * ise * (factlog / ne).exp() / bfactor;
        tbcleak0 = isc * (factlog / nc).exp() / bfactor;
    }
    let tbcleak = tbcleak0 * if vertical { areab } else { areac };

    let junction = |cz: f64,
                    vj: f64,
                    mj: f64,
                    cc: &str,
                    tv: &str,
                    area_scale: f64|
     -> Result<(f64, f64), String> {
        need(vj > 0.0 && cz >= 0.0, || {
            format!("{what}: junction potential must be positive and capacitance not negative")
        })?;
        let (cap, pot);
        if tlevc == 0 {
            let pbo = (vj - pbfact1) / fact1;
            let gmaold = (vj - pbo) / pbo;
            let c = cz / (1.0 + mj * (4e-4 * (nom - REFTEMP) - gmaold));
            pot = fact2 * pbo + pbfact;
            let gmanew = (pot - pbo) / pbo;
            cap = c * (1.0 + mj * (4e-4 * (t - REFTEMP) - gmanew));
        } else {
            cap = cz * (1.0 + mp.or(cc, 0.0) * dt);
            pot = vj - mp.or(tv, 0.0) * dt;
        }
        need(pot > 0.0, || {
            format!("{what}: temperature adjusted junction potential is not positive")
        })?;
        Ok((cap * area_scale, pot))
    };
    let (tbecap, tbepot) = junction(
        mp.or("cje", 0.0),
        mp.or("vje", 0.75),
        xme,
        "cte",
        "tvje",
        area,
    )?;
    let (tbccap, tbcpot) = junction(
        mp.or("cjc", 0.0),
        mp.or("vjc", 0.75),
        xmc,
        "ctc",
        "tvjc",
        if vertical { areab } else { areac },
    )?;
    let (tsubcap, tsubpot) = junction(
        mp.or("cjs", 0.0),
        mp.or("vjs", 0.75),
        xms,
        "cts",
        "tvjs",
        if vertical { areac } else { areab },
    )?;
    let xcjc = mp.or("xcjc", 1.0);
    let czbc = tbccap * xcjc;
    let czbx = tbccap - czbc;

    let vtf = mp.or("vtf", 0.0);
    let ovtf = if mp.has("vtf") && vtf != 0.0 {
        1.0 / (vtf * 1.44)
    } else {
        0.0
    };
    let nkf = mp.get("nkf");
    let kf = mp.or("kf", 0.0);
    need(kf >= 0.0, || format!("{what}: kf must not be negative"))?;

    let sub = if nt == 4 { Some(3) } else { None };
    if sub.is_none() {
        need(!mp.has("iss") && tsubcap == 0.0, || {
            format!(
                "{what}: a 3-terminal transistor ties the substrate to ground, which is outside the \
                 device; give an explicit 4th (substrate) terminal to use iss/cjs"
            )
        })?;
    }
    let mut ni = 0;
    let mut next = nt;
    let mut alloc = |need_node: bool, own: usize, owner: &mut Vec<usize>| -> usize {
        if need_node {
            let k = next;
            next += 1;
            ni += 1;
            owner.push(own);
            k
        } else {
            own
        }
    };
    let mut owner: Vec<usize> = (0..nt).collect();
    let ci = alloc(gc > 0.0, 0, &mut owner);
    let bi = alloc(rb != 0.0, 1, &mut owner);
    let ei = alloc(ge > 0.0, 2, &mut owner);

    let bjt = Bjt {
        phase: d.bjt_phase.as_deref().copied(),
        ty,
        ttype,
        vertical,
        vt,
        tnf,
        tnr,
        tne,
        tnc,
        tns,
        isbe: besat,
        isbc: bcsat,
        ise: tbeleak,
        isc: tbcleak,
        iss: tsubsat,
        bf: tbf,
        br: tbr,
        inv_vaf,
        inv_var,
        inv_ikf,
        inv_ikr,
        nkf,
        rbm: tminbase,
        rbpi: tbase - tminbase,
        irb,
        gc,
        ge,
        tf: ttf,
        tr: ttr,
        xtf: mp.or("xtf", 0.0),
        ovtf,
        xjtf,
        czbe: tbecap,
        pe: tbepot,
        xme,
        fcpe: fc * tbepot,
        f1: tbepot * (1.0 - ((1.0 - xme) * xfc).exp()) / (1.0 - xme),
        f2: ((1.0 + xme) * xfc).exp(),
        f3: 1.0 - fc * (1.0 + xme),
        czbc,
        czbx,
        pc: tbcpot,
        xmc,
        fcpc: fc * tbcpot,
        f5: tbcpot * (1.0 - ((1.0 - xmc) * xfc).exp()) / (1.0 - xmc),
        f6: ((1.0 + xmc) * xfc).exp(),
        f7: 1.0 - fc * (1.0 + xmc),
        czsub: tsubcap,
        ps: tsubpot,
        xms,
        m,
        kf,
        af: mp.or("af", 1.0),
        temp_k: t,
        vcrit: if tsat > 0.0 {
            (vt * (vt / (std::f64::consts::SQRT_2 * tsat)).ln()).clamp(0.2, 2.0)
        } else {
            0.8
        },
        ci,
        bi,
        ei,
        sub,
    };
    Ok(Core {
        gmin: d.gmin,
        kind: Kind::Bjt(bjt),
        nt,
        ni,
        owner,
        label: label.to_string(),
    })
}

/// Exponential junction law with the SPICE reverse-bias tail.
fn junction_current(vj: D, is: f64, vtn: f64) -> D {
    if vj.v >= -3.0 * vtn {
        is * ((vj / vtn).lexp() - 1.0)
    } else {
        let a = (3.0 * vtn) / (vj * E);
        -is * (a * a * a + 1.0)
    }
}

impl Bjt {
    fn base_charge(&self, vbe: D, vbc: D, cbe: D, cbc: D) -> D {
        let q1 = 1.0 / (1.0 - vbc * self.inv_vaf - vbe * self.inv_var);
        if self.inv_ikf == 0.0 && self.inv_ikr == 0.0 {
            q1
        } else {
            let q2 = cbe * self.inv_ikf + cbc * self.inv_ikr;
            let arg = (q2 * 4.0 + 1.0).maxf(0.0);
            let sqarg = if arg.v == 0.0 {
                D::c(1.0)
            } else {
                match self.nkf {
                    None => arg.sqrt(),
                    Some(p) => arg.powf(p),
                }
            };
            q1 * (sqarg + 1.0) * 0.5
        }
    }

    fn eval(&self, v: &[D], lam: f64, noise: bool, ac: bool) -> Out {
        let n = v.len();
        let ty = self.ty;
        let (vc, vb, ve) = (v[0], v[1], v[2]);
        let (vcp, vbp, vep) = (v[self.ci], v[self.bi], v[self.ei]);
        let vbe = (vbp - vep) * ty;
        let vbc = (vbp - vcp) * ty;
        let vbx = (vb - vcp) * ty;
        let vtn_f = self.vt * self.tnf;
        let vtn_r = self.vt * self.tnr;
        let zero = D::c(0.0);

        let cbe = junction_current(vbe, self.isbe, vtn_f);
        let cben = if self.ise == 0.0 {
            zero
        } else {
            junction_current(vbe, self.ise, self.vt * self.tne)
        };
        let cbc = junction_current(vbc, self.isbc, vtn_r);
        let cbcn = if self.isc == 0.0 {
            zero
        } else {
            junction_current(vbc, self.isc, self.vt * self.tnc)
        };
        let vsub = match self.sub {
            Some(s) => {
                let con = if self.vertical { vcp } else { vbp };
                (v[s] - con) * self.ttype
            }
            None => zero,
        };
        let cdsub = match self.iss {
            Some(iss) => junction_current(vsub, iss, self.vt * self.tns),
            None => zero,
        };

        let qb = self.base_charge(vbe, vbc, cbe, cbc);
        let transport = if let Some(history) = self.phase {
            history.forward(cbe / qb) - cbc / qb
        } else {
            (cbe - cbc) / qb
        };
        let cc = transport - cbc / self.br - cbcn;
        let cb = cbe / self.bf + cben + cbc / self.br + cbcn;

        let mut rb_res = self.rbm + self.rbpi / qb;
        if self.irb != 0.0 {
            let a1 = (cb / self.irb).maxf(1e-9);
            // the fitted constants let the angle creep past pi/2 for absurd currents
            // (cb/irb > 1e9); clamp it so the resistance stays positive and tends to rbm
            let a2 = (((a1 * 14.59025 + 1.0).sqrt() - 1.0) / 2.4317 / a1.sqrt())
                .minf(std::f64::consts::FRAC_PI_2 - 1e-4);
            let t = a2.tan();
            rb_res = self.rbm + self.rbpi * 3.0 * (t - a2) / a2 / (t * t);
        }
        // The small-signal series branch uses the conductance at bias.
        // DC Newton and transient loads also need its voltage derivatives.
        let gx = if rb_res.v == 0. {
            zero
        } else if ac {
            D::c(1. / rb_res.v)
        } else {
            1. / rb_res
        };

        // charges
        let mut cbem = cbe;
        if self.tf != 0.0 && vbe.v > 0.0 {
            let mut argtf = zero;
            if self.xtf != 0.0 {
                argtf = D::c(self.xtf);
                if self.ovtf != 0.0 {
                    argtf = argtf * (vbc * self.ovtf).lexp();
                }
                if self.xjtf != 0.0 {
                    let t = cbe / (cbe + self.xjtf);
                    argtf = argtf * t * t;
                }
            }
            cbem = cbe * (argtf + 1.0) / qb;
        }
        let qbe = cbem * self.tf
            + depletion_charge(
                vbe, self.czbe, self.pe, self.xme, self.fcpe, self.f1, self.f2, self.f3,
            );
        let qbc = cbc * self.tr
            + depletion_charge(
                vbc, self.czbc, self.pc, self.xmc, self.fcpc, self.f5, self.f6, self.f7,
            );
        let qbx = depletion_charge(
            vbx, self.czbx, self.pc, self.xmc, self.fcpc, self.f5, self.f6, self.f7,
        );
        let qsub = if self.czsub == 0.0 {
            zero
        } else if vsub.v < 0.0 {
            let arg = 1.0 - vsub / self.ps;
            let sarg = (arg.ln() * -self.xms).exp();
            (1.0 - arg * sarg) * (self.ps * self.czsub / (1.0 - self.xms))
        } else {
            vsub * self.czsub * (vsub * (self.xms / (2.0 * self.ps)) + 1.0)
        };

        let mut i = vec![zero; n];
        let mut q = vec![zero; n];
        i[self.ci] = i[self.ci] + cc * ty;
        i[self.bi] = i[self.bi] + cb * ty;
        i[self.ei] = i[self.ei] - (cc + cb) * ty;
        if let Some(s) = self.sub {
            let con = if self.vertical { self.ci } else { self.bi };
            let cur = cdsub * self.ttype;
            i[s] = i[s] + cur;
            i[con] = i[con] - cur;
            let qs = qsub * self.ttype;
            q[s] = q[s] + qs;
            q[con] = q[con] - qs;
        }
        if self.gc > 0.0 {
            let ir = (vc - vcp) * (self.gc / lam);
            i[0] = i[0] + ir;
            i[self.ci] = i[self.ci] - ir;
        }
        if self.ge > 0.0 {
            let ir = (ve - vep) * (self.ge / lam);
            i[2] = i[2] + ir;
            i[self.ei] = i[self.ei] - ir;
        }
        if gx.v != 0.0 {
            let ir = (vb - vbp) * (gx / lam);
            i[1] = i[1] + ir;
            i[self.bi] = i[self.bi] - ir;
        }
        q[self.bi] = q[self.bi] + (qbe + qbc) * ty;
        q[self.ei] = q[self.ei] - qbe * ty;
        q[self.ci] = q[self.ci] - qbc * ty;
        q[1] = q[1] + qbx * ty;
        q[self.ci] = q[self.ci] - qbx * ty;
        // The outer collector charge `qbx` does not limit the step.
        let track = vec![qbe.v, qbc.v, qsub.v];
        for x in i.iter_mut().chain(q.iter_mut()) {
            *x = *x * self.m;
        }

        let mut src = Vec::new();
        if noise {
            let four_kt = 4.0 * KB * self.temp_k * self.m;
            let mut push = |p: usize, q: usize, white: f64, flick: Option<(f64, f64)>| {
                if p != q {
                    src.push(Src { p, q, white, flick });
                }
            };
            push(self.ci, 0, four_kt * self.gc, None);
            push(self.bi, 1, four_kt * gx.v, None);
            push(self.ei, 2, four_kt * self.ge, None);
            push(self.ci, self.ei, 2.0 * Q * cc.v.abs() * self.m, None);
            push(self.bi, self.ei, 2.0 * Q * cb.v.abs() * self.m, None);
            if self.kf != 0.0 {
                let c = self.m * self.kf * cb.v.abs().max(1e-38).powf(self.af);
                push(self.bi, self.ei, 0.0, Some((c, 1.0)));
            }
        }
        Out { i, q, track, src }
    }

    fn guess(&self, vext: &[f64], x: &mut [f64]) {
        let ty = self.ty;
        let vbe = (ty * (vext[1] - vext[2])).min(self.vcrit);
        let vbc = (ty * (vext[1] - vext[0])).min(self.vcrit);
        let vep = vext[2];
        let vbp = vep + ty * vbe;
        let vcp = vbp - ty * vbc;
        if self.ei >= vext.len() {
            x[self.ei] = vep;
        }
        if self.bi >= vext.len() {
            x[self.bi] = vbp;
        }
        if self.ci >= vext.len() {
            x[self.ci] = vcp;
        }
    }
}

// ---------------------------------------------------------------------------
// MOSFET level 1 (Shichman-Hodges, Meyer capacitances).
// ---------------------------------------------------------------------------

const MOS_MODEL: Table = &[
    ("level", &[]),
    ("vto", &["vt0"]),
    ("kp", &[]),
    ("gamma", &[]),
    ("phi", &[]),
    ("lambda", &[]),
    ("rd", &[]),
    ("rs", &[]),
    ("cbd", &[]),
    ("cbs", &[]),
    ("is", &[]),
    ("pb", &[]),
    ("cgso", &[]),
    ("cgdo", &[]),
    ("cgbo", &[]),
    ("rsh", &[]),
    ("cj", &[]),
    ("mj", &[]),
    ("cjsw", &[]),
    ("mjsw", &[]),
    ("js", &[]),
    ("tox", &[]),
    ("ld", &[]),
    ("u0", &["uo"]),
    ("fc", &[]),
    ("nsub", &[]),
    ("tpg", &[]),
    ("nss", &[]),
    ("tnom", &[]),
    ("kf", &[]),
    ("af", &[]),
    ("nlev", &[]),
    ("gdsnoi", &[]),
];
/// Parameters of the higher MOS levels (not implemented) and flags carried by the type.
const MOS_UNSUPPORTED: &[&str] = &[
    "nfs", "xj", "vmax", "neff", "ucrit", "uexp", "utra", "delta", "theta", "eta", "kappa", "xqc",
    "type", "nmos", "pmos",
];
const MOS_INST: Table = &[
    ("m", &[]),
    ("l", &[]),
    ("w", &[]),
    ("ad", &[]),
    ("as", &[]),
    ("pd", &[]),
    ("ps", &[]),
    ("nrd", &[]),
    ("nrs", &[]),
    ("off", &[]),
    ("icvds", &[]),
    ("icvgs", &[]),
    ("icvbs", &[]),
    ("ic", &[]),
    ("temp", &[]),
    ("dtemp", &[]),
];
const MOS_INST_UNSUPPORTED: &[&str] = &["sens_l", "sens_w"];

struct Mos {
    ty: f64,
    vt: f64,
    beta: f64,
    tphi: f64,
    tvbi: f64,
    gamma: f64,
    lambda: f64,
    gd: f64,
    gs: f64,
    dsat: f64,
    ssat: f64,
    /// Oxide capacitance of the whole channel (`cox * W * Leff * m`).
    c_ox: f64,
    cgso: f64,
    cgdo: f64,
    cgbo: f64,
    /// bulk-drain / bulk-source zero-bias capacitances (bottom, sidewall).
    cbd: (f64, f64),
    cbs: (f64, f64),
    pb: f64,
    mj: f64,
    mjsw: f64,
    depcap: f64,
    f1: f64,
    f2: f64,
    f3: f64,
    f1sw: f64,
    f2sw: f64,
    f3sw: f64,
    kf: f64,
    af: f64,
    /// Noise model level.
    nlev: i64,
    gdsnoi: f64,
    m: f64,
    w: f64,
    leff: f64,
    cox_factor: f64,
    temp_k: f64,
    di: usize,
    si: usize,
}

fn build_mos(
    d: &Device,
    temp_c: f64,
    tnom_c: f64,
    label: &str,
    nmos: bool,
) -> Result<Core, String> {
    need((d.nodes.len() - d.internal) == 4, || {
        format!(
            "{label}: a MOSFET has 4 terminals (d g s b), got {}",
            (d.nodes.len() - d.internal)
        )
    })?;
    let what = label;
    let mp = Pm::parse(
        &d.model.params,
        MOS_MODEL,
        MOS_UNSUPPORTED,
        &format!("{label} model"),
    )?;
    let ip = Pm::parse(&d.params, MOS_INST, MOS_INST_UNSUPPORTED, label)?;
    if let Some(l) = mp.int("level", what)? {
        need(l == 1, || {
            format!("{what}: MOS level {l} is not supported (only levels 1, 2 and 3)")
        })?;
    }
    let ty = if nmos { 1.0 } else { -1.0 };
    let t = instance_kelvin(&ip, temp_c, what)?;
    let nom = nominal_kelvin(&mp, tnom_c, what)?;
    let m = ip.or("m", 1.0);
    let w = ip.or("w", 1e-4);
    let l = ip.or("l", 1e-4);
    let ad = ip.or("ad", 0.0);
    let as_ = ip.or("as", 0.0);
    let pd = ip.or("pd", 0.0);
    let ps = ip.or("ps", 0.0);
    let nrd = ip.or("nrd", 1.0);
    let nrs = ip.or("nrs", 1.0);
    need(m > 0.0 && w > 0.0 && l > 0.0, || {
        format!("{what}: m, w and l must be positive")
    })?;
    need(
        ad >= 0.0 && as_ >= 0.0 && pd >= 0.0 && ps >= 0.0 && nrd >= 0.0 && nrs >= 0.0,
        || format!("{what}: junction areas, perimeters and squares must not be negative"),
    )?;
    let ld = mp.or("ld", 0.0);
    let leff = l - 2.0 * ld;
    need(leff > 0.0, || {
        format!("{what}: effective channel length {leff} is not positive")
    })?;

    // --- model preprocessing (zero-temperature-offset part)
    let vtnom = nom * KOQ;
    let fact1 = nom / REFTEMP;
    let kt1 = KB * nom;
    let egfet1 = 1.16 - (7.02e-4 * nom * nom) / (nom + 1108.0);
    let arg1 = -egfet1 / (kt1 + kt1) + 1.1150877 / (KB * (REFTEMP + REFTEMP));
    let pbfact1 = -2.0 * vtnom * (1.5 * fact1.ln() + Q * arg1);
    let mut phi = mp.or("phi", 0.6);
    need(phi > 0.0, || format!("{what}: phi is not positive"))?;
    let mut kp = mp.or("kp", 2e-5);
    let mut gamma = mp.or("gamma", 0.0);
    let mut vt0 = mp.or("vto", 0.0);
    let tox = mp.or("tox", 0.0);
    need(tox >= 0.0, || format!("{what}: tox must not be negative"))?;
    let cox_factor = if tox == 0.0 {
        0.0
    } else {
        3.9 * 8.854214871e-12 / tox
    };
    if tox != 0.0 {
        if !mp.has("kp") {
            let uo = mp.or("u0", 600.0);
            kp = uo * cox_factor * 1e-4;
        }
        if let Some(nsub) = mp.get("nsub") {
            need(nsub * 1e6 > 1.45e16, || {
                format!("{what}: nsub is below the intrinsic density")
            })?;
            if !mp.has("phi") {
                phi = (2.0 * vtnom * (nsub * 1e6 / 1.45e16).ln()).max(0.1);
            }
            let fermis = ty * 0.5 * phi;
            let mut wkfng = 3.2;
            let gate = mp.int("tpg", what)?.unwrap_or(1);
            if gate != 0 {
                let fermig = ty * gate as f64 * 0.5 * egfet1;
                wkfng = 3.25 + 0.5 * egfet1 - fermig;
            }
            let wkfngs = wkfng - (3.25 + 0.5 * egfet1 + fermis);
            if !mp.has("gamma") {
                gamma = (2.0 * 11.70 * 8.854214871e-12 * Q * nsub * 1e6).sqrt() / cox_factor;
            }
            if !mp.has("vto") {
                let nss = mp.or("nss", 0.0);
                let vfb = wkfngs - nss * 1e4 * Q / cox_factor;
                vt0 = vfb + ty * (gamma * phi.sqrt() + phi);
            }
        }
    } else {
        for k in ["nsub", "tpg", "nss", "u0"] {
            need(!mp.has(k), || {
                format!("{what}: parameter `{k}` only has an effect together with tox")
            })?;
        }
    }
    need(gamma >= 0.0, || {
        format!("{what}: gamma must not be negative")
    })?;
    let lambda = mp.or("lambda", 0.0);
    let fc = mp.or("fc", 0.5);
    need((0.0..1.0).contains(&fc), || {
        format!("{what}: fc must be in [0, 1)")
    })?;
    let pbm = mp.or("pb", 0.8);
    let mj = mp.or("mj", 0.5);
    let mjsw = mp.or("mjsw", 0.5);
    need(pbm > 0.0, || format!("{what}: pb must be positive"))?;
    need(mj < 1.0 && mjsw < 1.0, || {
        format!("{what}: mj and mjsw must be below 1")
    })?;
    need(kp >= 0.0 && kp.is_finite(), || {
        format!("{what}: kp must not be negative")
    })?;

    // --- instance temperature
    let vt = t * KOQ;
    let ratio = t / nom;
    let fact2 = t / REFTEMP;
    let kt = t * KB;
    let egfet = 1.16 - (7.02e-4 * t * t) / (t + 1108.0);
    let arg = -egfet / (kt + kt) + 1.1150877 / (KB * (REFTEMP + REFTEMP));
    let pbfact = -2.0 * vt * (1.5 * fact2.ln() + Q * arg);
    let ratio4 = ratio * ratio.sqrt();
    let tkp = kp / ratio4;
    let phio = (phi - pbfact1) / fact1;
    let tphi = fact2 * phio + pbfact;
    need(tphi > 0.0, || {
        format!("{what}: temperature adjusted phi is not positive")
    })?;
    let tvbi = vt0 - ty * (gamma * phi.sqrt()) + 0.5 * (egfet1 - egfet) + ty * 0.5 * (tphi - phi);
    let tsat = mp.or("is", 1e-14) * (-egfet / vt + egfet1 / vtnom).exp();
    let tsat_dens = mp.or("js", 0.0) * (-egfet / vt + egfet1 / vtnom).exp();
    need(tsat >= 0.0 && tsat_dens >= 0.0, || {
        format!("{what}: junction saturation current is negative")
    })?;
    let pbo = (pbm - pbfact1) / fact1;
    let gmaold = (pbm - pbo) / pbo;
    let capfact = 1.0 / (1.0 + mj * (4e-4 * (nom - REFTEMP) - gmaold));
    let mut tcbd = mp.or("cbd", 0.0) * capfact;
    let mut tcbs = mp.or("cbs", 0.0) * capfact;
    let mut tcj = mp.or("cj", 0.0) * capfact;
    let capfact_sw = 1.0 / (1.0 + mjsw * (4e-4 * (nom - REFTEMP) - gmaold));
    let mut tcjsw = mp.or("cjsw", 0.0) * capfact_sw;
    let tbulkpot = fact2 * pbo + pbfact;
    need(tbulkpot > 0.0, || {
        format!("{what}: temperature adjusted pb is not positive")
    })?;
    let gmanew = (tbulkpot - pbo) / pbo;
    let cf = 1.0 + mj * (4e-4 * (t - REFTEMP) - gmanew);
    tcbd *= cf;
    tcbs *= cf;
    tcj *= cf;
    tcjsw *= 1.0 + mjsw * (4e-4 * (t - REFTEMP) - gmanew);

    let (dsat, ssat) = if tsat_dens == 0.0 || ad == 0.0 || as_ == 0.0 {
        (m * tsat, m * tsat)
    } else {
        (tsat_dens * m * ad, tsat_dens * m * as_)
    };
    let czbd = if mp.has("cbd") {
        tcbd * m
    } else if mp.has("cj") {
        tcj * m * ad
    } else {
        0.0
    };
    let czbdsw = if mp.has("cjsw") { tcjsw * pd * m } else { 0.0 };
    let czbs = if mp.has("cbs") {
        tcbs * m
    } else if mp.has("cj") {
        tcj * m * as_
    } else {
        0.0
    };
    let czbssw = if mp.has("cjsw") { tcjsw * ps * m } else { 0.0 };
    let xfc = (1.0 - fc).ln();
    let cond = |r_given: Option<f64>, squares: f64| -> f64 {
        match r_given {
            Some(r) => {
                if r != 0.0 {
                    m / r
                } else {
                    0.0
                }
            }
            None => match mp.get("rsh") {
                Some(rsh) if rsh != 0.0 && squares != 0.0 => m / (rsh * squares),
                _ => 0.0,
            },
        }
    };
    let rd = mp.get("rd");
    let rs = mp.get("rs");
    need(
        rd.is_none_or(|r| r >= 0.0) && rs.is_none_or(|r| r >= 0.0),
        || format!("{what}: rd and rs must not be negative"),
    )?;
    need(mp.or("rsh", 0.0) >= 0.0, || {
        format!("{what}: rsh must not be negative")
    })?;
    let gd = cond(rd, nrd);
    let gs = cond(rs, nrs);
    let nlev = mp.int("nlev", what)?.unwrap_or(2);
    need((0..=3).contains(&nlev), || {
        format!("{what}: nlev must be 0..3")
    })?;
    let kf = mp.or("kf", 0.0);
    need(kf >= 0.0, || format!("{what}: kf must not be negative"))?;

    let mut ni = 0;
    let mut owner: Vec<usize> = vec![0, 1, 2, 3];
    let mut di = 0;
    let mut si = 2;
    if gd > 0.0 {
        di = 4 + ni;
        ni += 1;
        owner.push(0);
    }
    if gs > 0.0 {
        si = 4 + ni;
        ni += 1;
        owner.push(2);
    }
    let mos = Mos {
        ty,
        vt,
        beta: tkp * m * w / leff,
        tphi,
        tvbi,
        gamma,
        lambda,
        gd,
        gs,
        dsat,
        ssat,
        c_ox: cox_factor * leff * m * w,
        cgso: mp.or("cgso", 0.0) * m * w,
        cgdo: mp.or("cgdo", 0.0) * m * w,
        cgbo: mp.or("cgbo", 0.0) * leff * m,
        cbd: (czbd, czbdsw),
        cbs: (czbs, czbssw),
        pb: tbulkpot,
        mj,
        mjsw,
        depcap: fc * tbulkpot,
        f1: tbulkpot * (1.0 - ((1.0 - mj) * xfc).exp()) / (1.0 - mj),
        f2: ((1.0 + mj) * xfc).exp(),
        f3: 1.0 - fc * (1.0 + mj),
        f1sw: tbulkpot * (1.0 - ((1.0 - mjsw) * xfc).exp()) / (1.0 - mjsw),
        f2sw: ((1.0 + mjsw) * xfc).exp(),
        f3sw: 1.0 - fc * (1.0 + mjsw),
        kf,
        af: mp.or("af", 1.0),
        nlev,
        gdsnoi: mp.or("gdsnoi", 1.0),
        m,
        w,
        leff,
        cox_factor: if cox_factor == 0.0 {
            3.9 * 8.854214871e-12 / 1e-7
        } else {
            cox_factor
        },
        temp_k: t,
        di,
        si,
    };
    need(mos.beta.is_finite() && mos.c_ox.is_finite(), || {
        format!("{what}: parameters overflow")
    })?;
    Ok(Core {
        gmin: d.gmin,
        kind: Kind::Mos(mos),
        nt: 4,
        ni,
        owner,
        label: label.to_string(),
    })
}

/// Meyer gate capacitance model expressed as conservative charges.
///
/// `u` is the gate overdrive `vgs - von` seen from the source side, `vds >= 0`
/// the (source side referenced) channel voltage, `c` the total oxide
/// capacitance and `phi` the surface potential. Returns
/// `(gate-bulk charge G, gate channel charge, drain side charge D)`:
/// * `Qg = G + channel`, `Qb = -G`, `Qd = -D`, `Qs = -(channel - D)`.
///
/// The derivatives reproduce the classic Meyer capacitances (`cgs`, `cgd`, `cgb`,
/// including the 25 mV `vdsat` floor): in particular `dQg/dvgs + dQg/dvgd` in
/// the linear region is the Ward-Dutton gate charge, in saturation `cgs = 2/3 c`.
fn meyer(u: D, vds: D, c: f64, phi: f64) -> (D, D, D) {
    const VS: f64 = 0.025;
    let z = D::c(0.0);
    if c == 0.0 {
        return (z, z, z);
    }
    let g = if u.v <= -phi {
        u * c
    } else if u.v <= 0.0 {
        -(u * u) * (c / (2.0 * phi)) - c * phi * 0.5
    } else {
        D::c(-c * phi * 0.5)
    };
    if u.v <= -phi / 2.0 {
        return (g, z, z);
    }
    // integral of the (voltage independent part of the) gate-source capacitance
    let si = |x: D| -> D {
        if x.v <= 0.0 {
            (x * x - phi * phi / 4.0) * (2.0 * c / (3.0 * phi)) + (x + phi / 2.0) * (2.0 * c / 3.0)
        } else {
            x * (2.0 * c / 3.0) + c * phi / 6.0
        }
    };
    let s_of = |x: D| -> D {
        if x.v <= 0.0 {
            x * (4.0 * c / (3.0 * phi)) + 2.0 * c / 3.0
        } else {
            D::c(2.0 * c / 3.0)
        }
    };
    let vp = if u.v > VS { u } else { D::c(VS) };
    let j = if vds.v < vp.v {
        s_of(u) * (vp - vds).sq() / (vp * 2.0 - vds)
    } else {
        z
    };
    let channel = si(u) + j;
    let g1 = if vds.v < VS {
        1.0 - D::c(VS * VS) / (2.0 * VS - vds).sq()
    } else {
        z
    };
    let x1 = if u.v < VS { u } else { D::c(VS) };
    let mut dd = g1 * si(x1);
    if u.v > VS {
        let a = if vds.v > VS { vds } else { D::c(VS) };
        if u.v > a.v {
            let f = |x: D| {
                let t = x * 2.0 - vds;
                (t * 0.75 - vds * t.ln() * 0.5 + vds.sq() / (t * 4.0)) * (c / 3.0)
            };
            dd = dd + f(u) - f(a);
        }
    }
    (g, channel, dd)
}

impl Mos {
    fn eval(
        &self,
        v: &[D],
        lam: f64,
        noise: bool,
        history: Option<&Meyer>,
        next: Option<&mut Meyer>,
        saved: Option<&mut MosPoint>,
    ) -> Out {
        let n = v.len();
        let ty = self.ty;
        let zero = D::c(0.0);
        let (vd, vg, vs, vb) = (v[0], v[1], v[2], v[3]);
        let (vdp, vsp) = (v[self.di], v[self.si]);
        let vgs = (vg - vsp) * ty;
        let vds = (vdp - vsp) * ty;
        let vbs = (vb - vsp) * ty;
        let vbd = vbs - vds;
        let vgd = vgs - vds;
        let vgb = vgs - vbs;
        let vt = self.vt;

        let junction = |vj: D, sat: f64| -> D {
            if vj.v <= -3.0 * vt {
                D::c(-sat)
            } else {
                sat * ((vj / vt).lexp() - 1.0)
            }
        };
        let cbs = junction(vbs, self.ssat);
        let cbd = junction(vbd, self.dsat);

        let forward = vds.v >= 0.0;
        let mode = if forward { 1.0 } else { -1.0 };
        let (vbx, vgx) = if forward { (vbs, vgs) } else { (vbd, vgd) };
        let vdsx = vds * mode;
        let sarg = if vbx.v <= 0.0 {
            (self.tphi - vbx).sqrt()
        } else {
            // The slope is that of the square root, taken at the continued value.
            let s0 = self.tphi.sqrt();
            let root = (s0 - vbx.v / (s0 + s0)).max(0.0);
            let slope = if root > 0. { -0.5 / root } else { 0. };
            Dual {
                v: root,
                ..vbx * slope
            }
        };
        let von = sarg * self.gamma + self.tvbi * ty;
        let vgst = vgx - von;
        let mut cdrain = zero;
        if vgst.v > 0.0 {
            let betap = (vdsx * self.lambda + 1.0) * self.beta;
            cdrain = if vgst.v <= vdsx.v {
                betap * vgst * vgst * 0.5
            } else {
                betap * vdsx * (vgst - vdsx * 0.5)
            };
        }
        let id_n = cdrain * mode - cbd;
        if let Some(point) = saved {
            let drain = if forward { self.di } else { self.si };
            point.channel(cdrain, ty, 1, drain, Some(3));
            point.put("id", id_n.v - point.gmin * vbd.v, "A");
            point.put("von", ty * von.v, "V");
            point.put("vdsat", ty * vgst.v.max(0.0), "V");
        }
        let is_n = -cdrain * mode - cbs;
        let ib_n = cbs + cbd;

        // charges (n-frame)
        let (src_i, drn_i) = if forward {
            (self.si, self.di)
        } else {
            (self.di, self.si)
        };
        let mut qn = vec![zero; n];
        let track;
        if let Some(history) = history {
            let caps = mos23::meyer_half(vgst.v, vdsx.v, vgst.v, self.tphi, self.c_ox);
            let caps = if forward {
                [caps.0, caps.1, caps.2]
            } else {
                [caps.1, caps.0, caps.2]
            };
            track = history.stamp(
                &mut qn,
                [vgs, vgd, vgb],
                [self.si, self.di, 3],
                caps,
                [self.cgso, self.cgdo, self.cgbo],
                next,
            );
        } else {
            let (gb_q, ch_q, dd_q) = meyer(vgst, vdsx, self.c_ox, self.tphi);

            qn[1] = qn[1] + gb_q + ch_q;
            qn[drn_i] = qn[drn_i] - dd_q;
            qn[3] = qn[3] - gb_q;
            qn[src_i] = qn[src_i] - (ch_q - dd_q);
            let ov_gs = vgs * self.cgso;
            let ov_gd = vgd * self.cgdo;
            let ov_gb = vgb * self.cgbo;
            qn[1] = qn[1] + ov_gs + ov_gd + ov_gb;
            qn[self.si] = qn[self.si] - ov_gs;
            qn[self.di] = qn[self.di] - ov_gd;
            qn[3] = qn[3] - ov_gb;
            track = vec![-qn[self.si].v, -qn[self.di].v, -qn[3].v];
        }
        let jq = |vj: D, c: (f64, f64)| -> D {
            depletion_charge(
                vj,
                c.0,
                self.pb,
                self.mj,
                self.depcap,
                self.f1,
                self.f2,
                self.f3,
            ) + depletion_charge(
                vj,
                c.1,
                self.pb,
                self.mjsw,
                self.depcap,
                self.f1sw,
                self.f2sw,
                self.f3sw,
            )
        };
        let qbs = jq(vbs, self.cbs);
        let qbd = jq(vbd, self.cbd);
        qn[3] = qn[3] + qbs + qbd;
        qn[self.si] = qn[self.si] - qbs;
        qn[self.di] = qn[self.di] - qbd;

        let mut i = vec![zero; n];
        i[self.di] = i[self.di] + id_n * ty;
        i[self.si] = i[self.si] + is_n * ty;
        i[3] = i[3] + ib_n * ty;
        if self.gd > 0.0 {
            let ir = (vd - vdp) * (self.gd / lam);
            i[0] = i[0] + ir;
            i[self.di] = i[self.di] - ir;
        }
        if self.gs > 0.0 {
            let ir = (vs - vsp) * (self.gs / lam);
            i[2] = i[2] + ir;
            i[self.si] = i[self.si] - ir;
        }
        let q: Vec<D> = qn.into_iter().map(|x| x * ty).collect();

        let mut src = Vec::new();
        if noise {
            let kt4 = 4.0 * KB * self.temp_k;
            let mut push = |p: usize, q: usize, white: f64, flick: Option<(f64, f64)>| {
                if p != q {
                    src.push(Src { p, q, white, flick });
                }
            };
            push(self.di, 0, kt4 * self.gd, None);
            push(self.si, 2, kt4 * self.gs, None);
            let gm = (cdrain.g[1] * ty).abs();
            let sid = if self.nlev < 3 {
                2.0 / 3.0 * gm
            } else if vgst.v > 0.0 {
                let alpha = if vgst.v <= vdsx.v {
                    0.0
                } else {
                    1.0 - vdsx.v / vgst.v
                };
                2.0 / 3.0 * self.beta * vgst.v * (1.0 + alpha + alpha * alpha) / (1.0 + alpha)
                    * self.gdsnoi
            } else {
                0.0
            };
            push(self.di, self.si, kt4 * sid, None);
            if self.kf != 0.0 {
                let cd = id_n.v.abs();
                let cox = self.cox_factor;
                let (coef, ex) = match self.nlev {
                    0 => (
                        self.m * self.kf * (cd / self.m).max(1e-38).powf(self.af)
                            / (self.leff * self.leff * cox),
                        1.0,
                    ),
                    1 => (
                        self.m * self.kf * (cd / self.m).max(1e-38).powf(self.af)
                            / (self.w * self.leff * cox),
                        1.0,
                    ),
                    _ => (
                        self.kf * gm * gm / self.m / (self.w * self.leff * cox),
                        self.af,
                    ),
                };
                push(self.di, self.si, 0.0, Some((coef, ex)));
            }
        }
        Out { i, q, track, src }
    }
}

// ---------------------------------------------------------------------------
// Junction FET (Shichman-Hodges with the Sydney University doping tail).
// ---------------------------------------------------------------------------

const JFET_MODEL: Table = &[
    ("level", &[]),
    ("vto", &["vt0"]),
    ("beta", &[]),
    ("lambda", &[]),
    ("rd", &[]),
    ("rs", &[]),
    ("cgs", &[]),
    ("cgd", &[]),
    ("pb", &[]),
    ("is", &[]),
    ("n", &[]),
    ("fc", &[]),
    ("b", &[]),
    ("tnom", &[]),
    ("tcv", &[]),
    ("vtotc", &[]),
    ("bex", &[]),
    ("betatce", &[]),
    ("xti", &[]),
    ("eg", &[]),
    ("kf", &[]),
    ("af", &[]),
    ("nlev", &[]),
    ("gdsnoi", &[]),
];
const JFET_UNSUPPORTED: &[&str] = &["type", "njf", "pjf"];
const JFET_INST: Table = &[
    ("off", &[]),
    ("ic", &[]),
    ("icvds", &["ic-vds"]),
    ("icvgs", &["ic-vgs"]),
    ("area", &[]),
    ("m", &[]),
    ("temp", &[]),
    ("dtemp", &[]),
];

struct Jfet {
    ty: f64,
    vtn: f64,
    /// Saturation current per unit area.
    tsat: f64,
    csat: f64,
    beta: f64,
    lambda: f64,
    b: f64,
    bfac: f64,
    vto: f64,
    gd: f64,
    gs: f64,
    czgs: f64,
    czgd: f64,
    pb: f64,
    fcpb: f64,
    f1: f64,
    f2: f64,
    f3: f64,
    m: f64,
    kf: f64,
    af: f64,
    nlev: i64,
    gdsnoi: f64,
    temp_k: f64,
    di: usize,
    si: usize,
}

fn build_jfet(
    d: &Device,
    temp_c: f64,
    tnom_c: f64,
    label: &str,
    njf: bool,
) -> Result<Core, String> {
    need((d.nodes.len() - d.internal) == 3, || {
        format!(
            "{label}: a JFET has 3 terminals (d g s), got {}",
            (d.nodes.len() - d.internal)
        )
    })?;
    let what = label;
    let mp = Pm::parse(
        &d.model.params,
        JFET_MODEL,
        JFET_UNSUPPORTED,
        &format!("{label} model"),
    )?;
    let ip = Pm::parse(&d.params, JFET_INST, &[], label)?;
    if let Some(l) = mp.int("level", what)? {
        need(l == 1, || {
            format!("{what}: JFET level {l} is not supported (supported levels 1 and 2)")
        })?;
    }
    let ty = if njf { 1.0 } else { -1.0 };
    let t = instance_kelvin(&ip, temp_c, what)?;
    let nom = nominal_kelvin(&mp, tnom_c, what)?;
    let area = ip.or("area", 1.0);
    let m = ip.or("m", 1.0);
    need(area > 0.0 && m > 0.0, || {
        format!("{what}: area and m must be positive")
    })?;
    let pbm = mp.or("pb", 1.0);
    need(pbm > 0.0, || format!("{what}: pb must be positive"))?;
    let vto = mp.or("vto", -2.0);
    let b = mp.or("b", 1.0);
    let n = mp.or("n", 1.0);
    need(n > 0.0, || format!("{what}: n must be positive"))?;
    let mut fc = mp.or("fc", 0.5);
    need(fc >= 0.0, || format!("{what}: fc must not be negative"))?;
    if fc > 0.95 {
        fc = 0.95;
    }
    let beta0 = mp.or("beta", 1e-4);
    need(beta0 >= 0.0, || {
        format!("{what}: beta must not be negative")
    })?;
    let rd = mp.or("rd", 0.0);
    let rs = mp.or("rs", 0.0);
    need(rd >= 0.0 && rs >= 0.0, || {
        format!("{what}: rd and rs must not be negative")
    })?;
    need(mp.or("is", 1e-14) >= 0.0, || {
        format!("{what}: is must not be negative")
    })?;
    need(mp.or("cgs", 0.0) >= 0.0 && mp.or("cgd", 0.0) >= 0.0, || {
        format!("{what}: junction capacitances must not be negative")
    })?;
    need(pbm - vto != 0.0, || {
        format!("{what}: pb must differ from vto")
    })?;
    let nlev = mp.int("nlev", what)?.unwrap_or(2);
    need((0..=3).contains(&nlev), || {
        format!("{what}: nlev must be 0..3")
    })?;
    let kf = mp.or("kf", 0.0);
    need(kf >= 0.0, || format!("{what}: kf must not be negative"))?;

    let vt = t * KOQ;
    let vtnom = nom * KOQ;
    let fact1 = nom / REFTEMP;
    let kt1 = KB * nom;
    let egfet1 = 1.16 - (7.02e-4 * nom * nom) / (nom + 1108.0);
    let arg1 = -egfet1 / (kt1 + kt1) + 1.1150877 / (KB * (REFTEMP + REFTEMP));
    let pbfact1 = -2.0 * vtnom * (1.5 * fact1.ln() + Q * arg1);
    let pbo = (pbm - pbfact1) / fact1;
    let gmaold = (pbm - pbo) / pbo;
    let cjfact = 1.0 / (1.0 + 0.5 * (4e-4 * (nom - REFTEMP) - gmaold));
    let xfc = (1.0 - fc).ln();
    let fact2 = t / REFTEMP;
    let ratio1 = t / nom - 1.0;
    let vtn = vt * n;
    let mut tsat = mp.or("is", 1e-14) * (ratio1 * mp.or("eg", 1.11) / vtn).exp();
    if mp.has("xti") {
        tsat *= (ratio1 + 1.0).powf(mp.or("xti", 3.0));
    }
    let kt = KB * t;
    let egfet = 1.16 - (7.02e-4 * t * t) / (t + 1108.0);
    let arg = -egfet / (kt + kt) + 1.1150877 / (KB * (REFTEMP + REFTEMP));
    let pbfact = -2.0 * vt * (1.5 * fact2.ln() + Q * arg);
    let tpot = fact2 * pbo + pbfact;
    need(tpot > 0.0, || {
        format!("{what}: temperature adjusted pb is not positive")
    })?;
    let gmanew = (tpot - pbo) / pbo;
    let cjfact1 = 1.0 + 0.5 * (4e-4 * (t - REFTEMP) - gmanew);
    let czgs = mp.or("cgs", 0.0) * cjfact * cjfact1 * area;
    let czgd = mp.or("cgd", 0.0) * cjfact * cjfact1 * area;
    let tvto = if mp.has("vtotc") {
        vto + mp.or("vtotc", 0.0) * (t - nom)
    } else {
        vto - mp.or("tcv", 0.0) * (t - nom)
    };
    let tbeta = if mp.has("betatce") {
        beta0 * 1.01f64.powf(mp.or("betatce", 0.0) * (t - nom))
    } else {
        beta0 * (t / nom).powf(mp.or("bex", 0.0))
    };
    let gd = if rd != 0.0 { area / rd } else { 0.0 };
    let gs = if rs != 0.0 { area / rs } else { 0.0 };
    let mut owner: Vec<usize> = vec![0, 1, 2];
    let mut ni = 0;
    let mut di = 0;
    let mut si = 2;
    if gd > 0.0 {
        di = 3 + ni;
        ni += 1;
        owner.push(0);
    }
    if gs > 0.0 {
        si = 3 + ni;
        ni += 1;
        owner.push(2);
    }
    let jfet = Jfet {
        ty,
        vtn,
        tsat,
        csat: tsat * area,
        beta: tbeta * area,
        lambda: mp.or("lambda", 0.0),
        b,
        bfac: (1.0 - b) / (pbm - vto),
        vto: tvto,
        gd,
        gs,
        czgs,
        czgd,
        pb: tpot,
        fcpb: fc * tpot,
        f1: tpot * (1.0 - ((1.0 - 0.5) * xfc).exp()) / (1.0 - 0.5),
        f2: ((1.0 + 0.5) * xfc).exp(),
        f3: 1.0 - fc * (1.0 + 0.5),
        m,
        kf,
        af: mp.or("af", 1.0),
        nlev,
        gdsnoi: mp.or("gdsnoi", 1.0),
        temp_k: t,
        di,
        si,
    };
    need(jfet.beta.is_finite() && jfet.bfac.is_finite(), || {
        format!("{what}: parameters overflow")
    })?;
    Ok(Core {
        gmin: d.gmin,
        kind: Kind::Jfet(jfet),
        nt: 3,
        ni,
        owner,
        label: label.to_string(),
    })
}

/// At fixed intrinsic voltages gate currents are linear in IS. Avoid
/// subtracting two milliamp residuals to measure a sub-attoamp change.
pub(super) fn jfet_is_partial(
    d: &Device,
    x: &[f64],
    temp: f64,
    tnom: f64,
) -> Result<Vec<f64>, String> {
    let Kind::Jfet(m) = build(d, temp, tnom)?.kind else {
        return Err("Expected a JFET".into());
    };
    let mut df = vec![0.; x.len()];
    let gate = d.nodes[1];
    for index in [m.di, m.si] {
        let node = d.nodes[index];
        let v = D::c((x[gate] - x[node]) * m.ty);
        let slope = junction_current(v, m.csat / d.model.params["is"], m.vtn).v * m.ty * m.m;
        df[gate] += slope;
        df[node] -= slope;
    }
    df[0] = 0.;
    Ok(df)
}

impl Jfet {
    fn eval(&self, v: &[D], lam: f64, noise: bool) -> Out {
        let n = v.len();
        let ty = self.ty;
        let zero = D::c(0.0);
        let (vd, vg, vs) = (v[0], v[1], v[2]);
        let (vdp, vsp) = (v[self.di], v[self.si]);
        let vgs = (vg - vsp) * ty;
        let vgd = (vg - vdp) * ty;
        let vds = vgs - vgd;
        let igs = junction_current(vgs, self.csat, self.vtn);
        let igd = junction_current(vgd, self.csat, self.vtn);

        let (b, beta, lambda) = (self.b, self.beta, self.lambda);
        let mut cdrain = zero;
        if vds.v >= 0.0 {
            let vgst = vgs - self.vto;
            if vgst.v > 0.0 {
                let betap = (vds * lambda + 1.0) * beta;
                if vgst.v >= vds.v {
                    let apart = (vgst - vds) * (3.0 * self.bfac) + 2.0 * b;
                    let cpart = vds * (vds * (vds * self.bfac - b) + vgst * apart);
                    cdrain = betap * cpart;
                } else {
                    let bf = vgst * self.bfac;
                    let cpart = vgst * vgst * (bf + b);
                    cdrain = betap * cpart;
                }
            }
        } else {
            let vgdt = vgd - self.vto;
            if vgdt.v > 0.0 {
                let betap = (vds * -lambda + 1.0) * beta;
                if vgdt.v + vds.v >= 0.0 {
                    let apart = (vgdt + vds) * (3.0 * self.bfac) + 2.0 * b;
                    let cpart = vds * (-vds * (vds * -self.bfac - b) + vgdt * apart);
                    cdrain = betap * cpart;
                } else {
                    let bf = vgdt * self.bfac;
                    let cpart = vgdt * vgdt * (bf + b);
                    cdrain = -(betap * cpart);
                }
            }
        }
        let id_n = cdrain - igd;
        let is_n = -cdrain - igs;
        let ig_n = igs + igd;
        let qgs = depletion_charge(
            vgs, self.czgs, self.pb, 0.5, self.fcpb, self.f1, self.f2, self.f3,
        );
        let qgd = depletion_charge(
            vgd, self.czgd, self.pb, 0.5, self.fcpb, self.f1, self.f2, self.f3,
        );

        let mut i = vec![zero; n];
        let mut q = vec![zero; n];
        i[self.di] = i[self.di] + id_n * ty;
        i[self.si] = i[self.si] + is_n * ty;
        i[1] = i[1] + ig_n * ty;
        q[1] = q[1] + (qgs + qgd) * ty;
        q[self.si] = q[self.si] - qgs * ty;
        q[self.di] = q[self.di] - qgd * ty;
        let track = vec![qgs.v, qgd.v];
        if self.gd > 0.0 {
            let ir = (vd - vdp) * (self.gd / lam);
            i[0] = i[0] + ir;
            i[self.di] = i[self.di] - ir;
        }
        if self.gs > 0.0 {
            let ir = (vs - vsp) * (self.gs / lam);
            i[2] = i[2] + ir;
            i[self.si] = i[self.si] - ir;
        }
        for x in i.iter_mut().chain(q.iter_mut()) {
            *x = *x * self.m;
        }

        let mut src = Vec::new();
        if noise {
            let kt4 = 4.0 * KB * self.temp_k;
            let mut push = |p: usize, q: usize, white: f64, flick: Option<(f64, f64)>| {
                if p != q {
                    src.push(Src { p, q, white, flick });
                }
            };
            push(self.di, 0, kt4 * self.gd * self.m, None);
            push(self.si, 2, kt4 * self.gs * self.m, None);
            let gm = (cdrain.g[1] * ty).abs();
            let sid = if self.nlev < 3 {
                2.0 / 3.0 * self.m * gm
            } else {
                let vgst = vgs.v - self.vto;
                if vgst > 0.0 {
                    let alpha = if vgst >= vds.v {
                        1.0 - vds.v / vgst
                    } else {
                        0.0
                    };
                    2.0 / 3.0 * beta * self.m * vgst * (1.0 + alpha + alpha * alpha) / (1.0 + alpha)
                        * self.gdsnoi
                } else {
                    0.0
                }
            };
            push(self.di, self.si, kt4 * sid, None);
            if self.kf != 0.0 {
                let c = self.m * self.kf * id_n.v.abs().max(1e-38).powf(self.af);
                push(self.di, self.si, 0.0, Some((c, 1.0)));
            }
        }
        Out { i, q, track, src }
    }
}

// ---------------------------------------------------------------------------
// Elimination of internal nodes, linearisation, noise, public interface.
// ---------------------------------------------------------------------------

/// Gaussian elimination with partial pivoting; `None` when singular.
fn solve_dense(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for c in 0..n {
        let mut p = c;
        for r in c + 1..n {
            if a[r][c].abs() > a[p][c].abs() {
                p = r;
            }
        }
        if !a[p][c].is_finite() || a[p][c].abs() < 1e-300 {
            return None;
        }
        a.swap(c, p);
        b.swap(c, p);
        for r in c + 1..n {
            let f = a[r][c] / a[c][c];
            if f != 0.0 {
                for k in c..n {
                    let x = a[c][k];
                    a[r][k] -= f * x;
                }
                let x = b[c];
                b[r] -= f * x;
            }
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let mut s = b[r];
        for k in r + 1..n {
            s -= a[r][k] * x[k];
        }
        x[r] = s / a[r][r];
        if !x[r].is_finite() {
            return None;
        }
    }
    Some(x)
}

fn vars(x: &[f64]) -> Vec<D> {
    x.iter().enumerate().map(|(k, &v)| D::var(v, k)).collect()
}

/// Sum of squared internal node residuals; `f64::INFINITY` when not finite.
fn residual(core: &Core, out: &Out) -> f64 {
    let mut s = 0.0;
    for k in core.nt..core.n() {
        let r = out.i[k].v;
        if !r.is_finite() {
            return f64::INFINITY;
        }
        s += r * r;
    }
    s
}

/// Damped Newton iteration on the internal nodes at resistance scale `lam`.
/// `x` holds the external voltages in its first `nt` entries.
fn newton(core: &Core, history: Option<&Meyer>, lam: f64, x: &mut [f64]) -> bool {
    let (nt, ni) = (core.nt, core.ni);
    let guarded = x[..nt].iter().any(|v| v.abs() > MAX_ABS_V);
    let valid = |x: &[f64]| !guarded || valid_voltages(core, x);
    if !valid(x) {
        return false;
    }
    let mut out = core.eval(&vars(x), lam, false, history);
    let mut norm = residual(core, &out);
    for _ in 0..120 {
        if !norm.is_finite() {
            return false;
        }
        if norm == 0.0 {
            return true;
        }
        let mut jac = vec![vec![0.0; ni]; ni];
        let mut rhs = vec![0.0; ni];
        for k in 0..ni {
            rhs[k] = -out.i[nt + k].v;
            for l in 0..ni {
                jac[k][l] = out.i[nt + k].g[nt + l];
            }
        }
        let dx = match solve_dense(jac, rhs) {
            Some(d) => d,
            None => return false,
        };
        let xmax = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let dmax = dx.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        if dmax <= 1e-13 * (1.0 + xmax) {
            for k in 0..ni {
                x[nt + k] += dx[k];
            }
            return valid(x);
        }
        let mut t = 1.0;
        loop {
            let mut xn = x.to_vec();
            for k in 0..ni {
                xn[nt + k] += t * dx[k];
            }
            if valid(&xn) {
                let on = core.eval(&vars(&xn), lam, false, history);
                let nn = residual(core, &on);
                if nn.is_finite() && (nn <= norm * (1.0 - 1e-4 * t) || nn < 1e-300) {
                    x.copy_from_slice(&xn);
                    out = on;
                    norm = nn;
                    break;
                }
            }
            t *= 0.5;
            if t < 1e-9 {
                return false;
            }
        }
    }
    false
}

/// Voltages of all local nodes for the given external voltages.
fn solve_internal(core: &Core, history: Option<&Meyer>, vext: &[f64]) -> Result<Vec<f64>, String> {
    let mut x = core.guess(vext);
    if core.ni == 0 {
        return Ok(x);
    }
    if newton(core, history, 1.0, &mut x) {
        return Ok(x);
    }
    // Source stepping: at zero excitation every node is at zero volts; ramp the
    // external voltages up, tracking the solution with the previous one as start.
    let n = core.n();
    let mut x_ok = vec![0.0; n];
    let mut alpha: f64 = 0.0;
    let mut dalpha: f64 = 0.1;
    for _ in 0..600 {
        let next = (alpha + dalpha).min(1.0);
        let mut xt = x_ok.clone();
        for k in 0..core.nt {
            xt[k] = vext[k] * next;
        }
        if newton(core, history, 1.0, &mut xt) {
            x_ok = xt;
            alpha = next;
            if alpha >= 1.0 {
                return Ok(x_ok);
            }
            dalpha = (dalpha * 1.6).min(0.5);
        } else {
            dalpha *= 0.5;
            if dalpha < 1e-7 {
                break;
            }
        }
    }
    // Resistance continuation: with vanishing resistances the internal nodes
    // equal the external ones, then grow the resistances back to nominal.
    let mut x: Vec<f64> = core.owner.iter().map(|&o| vext[o]).collect();
    let mut cur = 1e-9;
    if newton(core, history, cur, &mut x) {
        let mut step: f64 = 10.0;
        for _ in 0..400 {
            let next = (cur * step).min(1.0);
            let mut xt = x.clone();
            if newton(core, history, next, &mut xt) {
                x = xt;
                cur = next;
                if cur >= 1.0 {
                    return Ok(x);
                }
                step = (step * 1.5).min(1e3);
            } else {
                step = step.sqrt();
                if step < 1.000001 {
                    break;
                }
            }
        }
    }
    Err(format!(
        "{}: internal node solve failed to converge",
        core.label
    ))
}

/// Terminal current and charge response of a device.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Response {
    /// Terminal currents, positive into the device, in terminal order (sum zero).
    pub currents: Vec<f64>,
    /// Terminal charges (sum zero): the capacitive current is `dq/dt`.
    pub charges: Vec<f64>,
    /// Charges that limit the transient step, as listed by [`Out::track`].
    pub track: Vec<f64>,
    /// White (thermal and shot) noise current sources `(a, b, PSD [A^2/Hz])`
    /// between terminals, referred to the terminals with the internal network
    /// at DC. Independent of frequency.
    pub noise: Vec<(usize, usize, f64)>,
    /// `1/f` noise sources `(a, b, coefficient, exponent)`:
    /// `PSD(f) = coefficient / f^exponent`.
    pub flicker: Vec<(usize, usize, f64, f64)>,
}

#[cfg(test)]
impl Response {
    /// All noise current sources at frequency `f` (Hz): white plus flicker.
    pub(crate) fn noise_at(&self, f: f64) -> Vec<(usize, usize, f64)> {
        let mut v = self.noise.clone();
        if f > 0.0 {
            for &(a, b, c, e) in &self.flicker {
                v.push((a, b, c / f.powf(e)));
            }
        }
        v
    }
}

/// Exact correlation matrices of the terminal short-circuit noise currents
/// (A^2/Hz, internal network evaluated at DC). Unlike the independent source
/// pairs of [`Response`] they keep every correlation between terminals.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct NoiseMatrix {
    /// White (thermal and shot) part.
    pub white: Vec<Vec<f64>>,
    /// One matrix per `1/f` source: `(exponent, matrix at 1 Hz)`, the PSD at
    /// `f` is `matrix / f^exponent`.
    pub flicker: Vec<(f64, Vec<Vec<f64>>)>,
}

/// Response with exact reduced small-signal matrices.
///
/// `g` is the exact Jacobian of the terminal currents. `c` is the capacitance
/// matrix to first order in frequency of the full network, i.e. what an AC
/// analysis of the device with its internal nodes yields at low frequency
/// (`[I S] C [I T]^T` with the internal network eliminated); it equals the
/// Jacobian of `Response::charges` when the device has no series resistances.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Linearization {
    pub response: Response,
    /// `dI_i/dV_j` (conductances) between terminals.
    pub g: Vec<Vec<f64>>,
    /// Low frequency capacitances between terminals.
    pub c: Vec<Vec<f64>>,
    pub noise_matrix: NoiseMatrix,
}

fn pairs_from(n: &[Vec<f64>]) -> Vec<(usize, usize, f64)> {
    let mut v = Vec::new();
    for a in 0..n.len() {
        for b in a + 1..n.len() {
            let s = -0.5 * (n[a][b] + n[b][a]);
            if s > 0.0 && s.is_finite() {
                v.push((a, b, s));
            }
        }
    }
    v
}

/// Short-circuit terminal currents of a unit current source `p -> q`
/// with the external terminals at AC ground and the internal network at DC.
fn short_circuit(core: &Core, out: &Out, p: usize, q: usize) -> Result<Vec<f64>, String> {
    let (nt, ni) = (core.nt, core.ni);
    let mut inj = vec![0.0; core.n()];
    inj[p] -= 1.0;
    inj[q] += 1.0;
    let mut h: Vec<f64> = inj[..nt].to_vec();
    if ni > 0 {
        let mut a = vec![vec![0.0; ni]; ni];
        let mut b = vec![0.0; ni];
        for k in 0..ni {
            b[k] = -inj[nt + k];
            for l in 0..ni {
                a[k][l] = out.i[nt + k].g[nt + l];
            }
        }
        let x = solve_dense(a, b)
            .ok_or_else(|| format!("{}: singular internal network", core.label))?;
        for (e, he) in h.iter_mut().enumerate() {
            for l in 0..ni {
                *he += out.i[e].g[nt + l] * x[l];
            }
        }
    }
    Ok(h)
}

fn noise_sources(core: &Core, out: &Out) -> Result<NoiseMatrix, String> {
    let nt = core.nt;
    let mut white = vec![vec![0.0; nt]; nt];
    let mut flick = Vec::new();
    for s in &out.src {
        if !(s.white.is_finite() && s.white >= 0.0) {
            return Err(format!("{}: invalid noise density", core.label));
        }
        let h = short_circuit(core, out, s.p, s.q)?;
        if let Some((coef, exp)) = s.flick {
            if !coef.is_finite() || coef < 0.0 {
                return Err(format!("{}: invalid flicker noise coefficient", core.label));
            }
            let mut m = vec![vec![0.0; nt]; nt];
            for a in 0..nt {
                for b in 0..nt {
                    m[a][b] = coef * h[a] * h[b];
                }
            }
            flick.push((exp, m));
        } else if s.white > 0.0 {
            for a in 0..nt {
                for b in 0..nt {
                    white[a][b] += s.white * h[a] * h[b];
                }
            }
        }
    }
    Ok(NoiseMatrix {
        white,
        flicker: flick,
    })
}

fn run(
    d: &Device,
    v: &[f64],
    temp: f64,
    tnom: f64,
    jac: bool,
    ac: bool,
) -> Result<Linearization, String> {
    if d.internal > 0 {
        let full = if ac {
            full_response(d, v, temp, tnom, true)?
        } else {
            evaluate_full(d, v, temp, tnom)?
        };
        // Assemble each independent current source as S * (e_a - e_b)(e_a - e_b)^T.
        // The circuit adjoint then propagates the noise through the same
        // frequency-dependent internal network as the signal.
        let n = v.len();
        let stamp = |m: &mut Vec<Vec<f64>>, a: usize, b: usize, p: f64| {
            m[a][a] += p;
            m[b][b] += p;
            m[a][b] -= p;
            m[b][a] -= p;
        };
        let mut white = vec![vec![0.; n]; n];
        for &(a, b, p) in &full.noise {
            stamp(&mut white, a, b, p);
        }
        let flicker = full
            .flicker
            .iter()
            .map(|&(a, b, p, e)| {
                let mut m = vec![vec![0.; n]; n];
                stamp(&mut m, a, b, p);
                (e, m)
            })
            .collect();
        return Ok(Linearization {
            response: Response {
                currents: full.currents,
                charges: full.charges,
                track: full.track,
                noise: full.noise,
                flicker: full.flicker,
            },
            g: full.g,
            c: full.c,
            noise_matrix: NoiseMatrix { white, flicker },
        });
    }
    let mut scratch = Scratch::default();
    let core = resolved(d, temp, tnom, &mut scratch)?;
    let nt = core.nt;
    need(v.len() == nt && (d.nodes.len() - d.internal) == nt, || {
        format!(
            "{}: expected {} terminal voltages, got {}",
            core.label,
            nt,
            v.len()
        )
    })?;
    check_voltages(core, v, nt)?;
    let n = core.n();
    let x = solve_internal(core, d.meyer_state.as_deref(), v)?;
    let mut out = core.eval_mode(
        &vars(&x),
        1.0,
        true,
        ac && matches!(core.kind, Kind::Soi(_) | Kind::Hicum(_)),
        d.meyer_state.as_deref(),
    );

    // terminal currents
    let mut cur: Vec<f64> = out.i[..nt].iter().map(|c| c.v).collect();
    if cur.iter().any(|c| !c.is_finite()) {
        return Err(format!("{}: non-finite terminal current", core.label));
    }
    // The current of a series resistor carries the round-off of the (large)
    // node voltage; the internal node's KCL residual is exactly the
    // difference to the accurately computed intrinsic currents behind it.
    for k in nt..n {
        cur[core.owner[k]] += out.i[k].v;
    }
    let sum: f64 = cur.iter().sum();
    if sum != 0.0 {
        // distribute the round-off of the internal KCL onto the dominant terminal
        let k = (0..nt)
            .max_by(|&a, &b| cur[a].abs().total_cmp(&cur[b].abs()))
            .unwrap_or(0);
        cur[k] -= sum;
    }
    // terminal charges: internal node charge belongs to its owning terminal
    let mut chg = vec![0.0; nt];
    for k in 0..n {
        chg[core.owner[k]] += out.q[k].v;
    }
    if chg.iter().any(|c| !c.is_finite()) {
        return Err(format!("{}: non-finite terminal charge", core.label));
    }
    let qsum: f64 = chg.iter().sum();
    if qsum != 0.0 {
        let k = (0..nt)
            .max_by(|&a, &b| chg[a].abs().total_cmp(&chg[b].abs()))
            .unwrap_or(0);
        chg[k] -= qsum;
    }
    let nm = noise_sources(core, &out)?;
    let noise = pairs_from(&nm.white);
    let mut flicker = Vec::new();
    for (exp, m) in &nm.flicker {
        for (a, b, c) in pairs_from(m) {
            flicker.push((a, b, c, *exp));
        }
    }
    let response = Response {
        currents: cur,
        charges: chg,
        track: std::mem::take(&mut out.track),
        noise,
        flicker,
    };
    if !jac {
        return Ok(Linearization {
            response,
            g: Vec::new(),
            c: Vec::new(),
            noise_matrix: nm,
        });
    }
    // Implicit differentiation of the internal solve.
    let ni = core.ni;
    let (gf, cf) = node_matrices(&out, n);
    let mut t_mat = vec![vec![0.0; nt]; ni]; // dv_int/dv_ext = -Gii^-1 Gie
    let mut s_mat = vec![vec![0.0; ni]; nt]; // -Gei Gii^-1
    if ni > 0 {
        let gii: Vec<Vec<f64>> = (0..ni)
            .map(|k| (0..ni).map(|l| gf[nt + k][nt + l]).collect())
            .collect();
        let gii_t: Vec<Vec<f64>> = (0..ni)
            .map(|k| (0..ni).map(|l| gf[nt + l][nt + k]).collect())
            .collect();
        for j in 0..nt {
            let b: Vec<f64> = (0..ni).map(|k| -gf[nt + k][j]).collect();
            let col = solve_dense(gii.clone(), b)
                .ok_or_else(|| format!("{}: singular internal network", core.label))?;
            for k in 0..ni {
                t_mat[k][j] = col[k];
            }
            let b: Vec<f64> = (0..ni).map(|k| -gf[j][nt + k]).collect();
            let row = solve_dense(gii_t.clone(), b)
                .ok_or_else(|| format!("{}: singular internal network", core.label))?;
            s_mat[j][..ni].copy_from_slice(&row[..ni]);
        }
    }
    // P = [I; T] (n x nt), Left = [I S] (nt x n)
    let p = |l: usize, j: usize| -> f64 {
        if l < nt {
            f64::from(l == j)
        } else {
            t_mat[l - nt][j]
        }
    };
    let left = |e: usize, k: usize| -> f64 {
        if k < nt {
            f64::from(k == e)
        } else {
            s_mat[e][k - nt]
        }
    };
    let mut g = vec![vec![0.0; nt]; nt];
    let mut c = vec![vec![0.0; nt]; nt];
    for e in 0..nt {
        for j in 0..nt {
            let mut sg = 0.0;
            for l in 0..n {
                sg += gf[e][l] * p(l, j);
            }
            g[e][j] = sg;
            // first order in jw: [I S] C [I; T]
            let mut sc = 0.0;
            for k in 0..n {
                let lk = left(e, k);
                if lk == 0.0 {
                    continue;
                }
                for l in 0..n {
                    sc += lk * cf[k][l] * p(l, j);
                }
            }
            c[e][j] = sc;
        }
    }
    need(
        g.iter()
            .chain(c.iter())
            .all(|r| r.iter().all(|x| x.is_finite())),
        || format!("{}: non-finite small-signal matrix", core.label),
    )?;
    Ok(Linearization {
        response,
        g,
        c,
        noise_matrix: nm,
    })
}

// When all private nodes participate in the global solve, stamp the
// derivatives directly. Noise covariance is assembled by the noise
// analysis only, never during a Newton or transient iteration.
pub(super) fn stamp_private(
    d: &Device,
    v: &[f64],
    temp: f64,
    tnom: f64,
    ac: bool,
    y: &mut crate::system::Load,
) -> Result<Response, String> {
    let mut scratch = Scratch::default();
    let core = resolved(d, temp, tnom, &mut scratch)?;
    check_voltages(core, v, core.n())?;
    if let (Kind::Soi(m), Ok(pins)) = (&core.kind, <&[f64; 5]>::try_from(v)) {
        let local: [Dual<5>; 5] = std::array::from_fn(|j| Dual::var(pins[j], j));
        return stamp_out(d, core, m.eval(&local, 1., false, core.gmin, ac), y);
    }
    let out = core.eval_mode(&vars(v), 1., false, ac, d.meyer_state.as_deref());
    stamp_out(d, core, out, y)
}

fn stamp_out<const N: usize>(
    d: &Device,
    core: &Core,
    out: Out<N>,
    y: &mut crate::system::Load,
) -> Result<Response, String> {
    for (i, &row) in d.nodes.iter().enumerate() {
        if !out.i[i].v.is_finite() || !out.q[i].v.is_finite() {
            return Err(format!("{}: non-finite device response", core.label));
        }
        if y.sparse.is_some() || y.jac.is_some() {
            for (j, &col) in d.nodes.iter().enumerate() {
                y.stamp(row, col, out.i[i].g[j], out.q[i].g[j]);
            }
        }
    }
    Ok(Response {
        currents: out.i.iter().map(|x| x.v).collect(),
        charges: out.q.iter().map(|x| x.v).collect(),
        track: out.track,
        noise: vec![],
        flicker: vec![],
    })
}
fn node_matrices(out: &Out, n: usize) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let g = (0..n)
        .map(|k| (0..n).map(|l| out.i[k].g[l]).collect())
        .collect();
    let c = (0..n)
        .map(|k| (0..n).map(|l| out.q[k].g[l]).collect())
        .collect();
    (g, c)
}

pub(super) struct Layout {
    pub labels: Vec<String>,
    pub binding: Option<Core>,
}

pub(crate) fn internal_labels(
    d: &Device,
    temp: f64,
    tnom: f64,
    readback: impl FnMut(usize, usize, f64),
) -> Result<Layout, String> {
    let core = build(d, temp, tnom)?;
    let mut labels = vec![String::new(); core.ni];
    let mut mark = |nodes: &[(usize, &str)]| {
        for &(pin, role) in nodes {
            // A zero series resistance aliases the contact to an existing
            // terminal, whose original name must remain visible.
            if let Some(i) = pin.checked_sub(core.nt) {
                if labels[i].is_empty() {
                    labels[i] = format!("{}#{role}", d.name);
                }
            }
        }
    };
    match &core.kind {
        Kind::Soi(m) => {
            if let Some(index) = m.body.and_then(|pin| pin.checked_sub(core.nt)) {
                labels[index] = format!("{}#body", d.name);
            }
        }
        Kind::Vbic(m) => mark(&m.signal_nodes()),
        Kind::Fet(m) => mark(&m.signal_nodes()),
        Kind::Vdmos(m) => m.labels(&d.name, core.nt, &mut labels),
        Kind::Hisim(m) => m.label_nodes(&d.name, &mut labels, readback),
        Kind::Bsim4(m) => m.label_nodes(&d.name, &mut labels),
        Kind::Hicum(m) => m.label_nodes(&d.name, core.nt, &mut labels),
        _ => {}
    }
    // An unheated SOI film also has immutable size/temperature data.
    // Heated devices rebuild after each accepted temperature update.
    let cache_soi = matches!(core.kind, Kind::Soi(_)) && d.model.params.get("shmod") != Some(&1.);
    let binding =
        (core.classic() || matches!(core.kind, Kind::Bsim4(_)) || cache_soi).then_some(core);
    Ok(Layout { labels, binding })
}

#[cfg(test)]
/// Number of external terminals and of internal nodes of a device (internal
/// nodes exist when series resistances are non-zero).
pub(crate) fn node_counts(d: &Device, temp: f64, tnom: f64) -> Result<(usize, usize), String> {
    let core = build(d, temp, tnom)?;
    Ok((core.nt, core.ni))
}

/// Operating point of the internal nodes: the full local node voltage vector
/// (terminals first, then internal nodes) for external voltages `v`.
#[cfg(test)]
pub(crate) fn solve_nodes(d: &Device, v: &[f64], temp: f64, tnom: f64) -> Result<Vec<f64>, String> {
    let core = build(d, temp, tnom)?;
    check_voltages(&core, v, core.nt)?;
    solve_internal(&core, d.meyer_state.as_deref(), v)
}

fn check_voltages(core: &Core, v: &[f64], expect: usize) -> Result<(), String> {
    need(v.len() == expect, || {
        format!(
            "{}: expected {} node voltages, got {}",
            core.label,
            expect,
            v.len()
        )
    })?;
    need(valid_voltages(core, v), || {
        format!(
            "{}: node voltage is not finite or exceeds {MAX_ABS_V} V",
            core.label
        )
    })
}

// With only reverse leakage and gmin, a current-driven diode can
// settle far beyond the usual voltage range. The series contact is linear.
fn valid_voltages(core: &Core, v: &[f64]) -> bool {
    if v.iter().all(|x| x.abs() <= MAX_ABS_V) {
        return true;
    }
    let Kind::Dio(diode) = &core.kind else {
        return false;
    };
    if diode.bv.is_some() || diode.tun || diode.tunsw || !v.iter().all(|x| x.is_finite()) {
        return false;
    }
    let junction = match v {
        [anode, cathode] => anode - cathode,
        [anode, cathode, intrinsic] if (anode - intrinsic).is_finite() => intrinsic - cathode,
        _ => return false,
    };
    junction.is_finite() && junction <= 0.
}

/// Un-reduced device response on all local nodes (terminals then internal nodes),
/// for simulators that carry the internal nodes as unknowns of their own.
/// `currents[k]` is the current drawn from node `k` by the device (the internal
/// ones must be balanced by the caller's solution), `charges[k]` the charge
/// stored at node `k`, `g`/`c` the exact node Jacobians of both, and the noise
/// sources are exact pairs between local nodes (no network reduction).
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct FullResponse {
    pub currents: Vec<f64>,
    pub charges: Vec<f64>,
    pub track: Vec<f64>,
    pub g: Vec<Vec<f64>>,
    pub c: Vec<Vec<f64>>,
    pub noise: Vec<(usize, usize, f64)>,
    pub flicker: Vec<(usize, usize, f64, f64)>,
}

pub(crate) fn evaluate_full(
    d: &Device,
    v: &[f64],
    temp: f64,
    tnom: f64,
) -> Result<FullResponse, String> {
    full_response(d, v, temp, tnom, false)
}

fn full_response(
    d: &Device,
    v: &[f64],
    temp: f64,
    tnom: f64,
    ac: bool,
) -> Result<FullResponse, String> {
    let mut scratch = Scratch::default();
    let core = resolved(d, temp, tnom, &mut scratch)?;
    let n = core.n();
    check_voltages(core, v, n)?;
    let out = core.eval_mode(&vars(v), 1.0, true, ac, d.meyer_state.as_deref());
    let currents: Vec<f64> = out.i.iter().map(|x| x.v).collect();
    let charges: Vec<f64> = out.q.iter().map(|x| x.v).collect();
    need(
        currents.iter().chain(charges.iter()).all(|x| x.is_finite()),
        || format!("{}: non-finite device response", core.label),
    )?;
    let (g, c) = node_matrices(&out, n);
    let mut noise = Vec::new();
    let mut flicker = Vec::new();
    for s in &out.src {
        match s.flick {
            Some((coef, e)) => flicker.push((s.p, s.q, coef, e)),
            None if s.white > 0.0 => noise.push((s.p, s.q, s.white)),
            None => {}
        }
    }
    Ok(FullResponse {
        currents,
        charges,
        track: out.track,
        g,
        c,
        noise,
        flicker,
    })
}

/// Evaluate a diode, bipolar transistor, MOSFET or JFET.
///
/// `v` are the local terminal voltages in `d.nodes` order, `temp` the circuit
/// temperature and `tnom` the nominal (measurement) temperature, both in Celsius.
pub(crate) fn evaluate(d: &Device, v: &[f64], temp: f64, tnom: f64) -> Result<Response, String> {
    run(d, v, temp, tnom, false, false).map(|l| l.response)
}

/// [`evaluate`] plus the exact reduced conductance and capacitance matrices.
/// Refuses a noise analysis of a device whose noise equations are unknown.
pub(crate) fn check_noise(d: &Device, temp: f64, tnom: f64) -> Result<(), String> {
    let mut scratch = Scratch::default();
    let core = resolved(d, temp, tnom, &mut scratch)?;
    match &core.kind {
        Kind::Bsim4(m) if m.bsim3_noise == Some(0) => {
            Err(format!("{}: unsupported BSIM3 noimod", core.label))
        }
        _ => Ok(()),
    }
}

pub(crate) fn linearize(
    d: &Device,
    v: &[f64],
    temp: f64,
    tnom: f64,
) -> Result<Linearization, String> {
    run(d, v, temp, tnom, true, false)
}

pub(crate) fn linearize_ac(
    d: &Device,
    v: &[f64],
    temp: f64,
    tnom: f64,
) -> Result<Linearization, String> {
    run(d, v, temp, tnom, true, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Model;

    const VT27: f64 = KB * (27.0 + CTOK) / Q;

    fn params(p: &[(&str, f64)]) -> Params {
        p.iter().map(|(k, v)| (k.to_string(), *v)).collect()
    }

    fn dev(
        name: &str,
        kind: &str,
        nt: usize,
        model: &[(&str, f64)],
        inst: &[(&str, f64)],
    ) -> Device {
        Device {
            name: name.into(),
            nodes: (1..=nt).collect(),
            model: Model {
                kind: kind.into(),
                params: params(model),
            },
            params: params(inst),
            ..Default::default()
        }
    }

    #[test]
    fn bsim_preprocessing_is_per_instance_and_rechecks_physical_inputs() {
        for level in [8., 14., 49., 54.] {
            let mut d = dev(
                "m1",
                "nmos",
                4,
                &[("level", level), ("vth0", 0.5)],
                &[("l", 1e-6), ("w", 10e-6)],
            );
            let layout = internal_labels(&d, 25., 27., |_, _, _| {}).unwrap();
            d.internal = layout.labels.len();
            d.nodes.extend(5..5 + d.internal);
            d.prepared = layout.binding.map(|core| bind(&d, core, 25., 27.).into());
            let cached = d.prepared.as_ref().unwrap().current();
            let clone = d.clone();
            let mut scratch = Scratch::default();
            assert!(std::ptr::eq(
                resolved(&clone, 25., 27., &mut scratch).unwrap(),
                &cached.core
            ));
            let compare = |device: &Device, temp: f64, tnom: f64| {
                let mut fresh = device.clone();
                fresh.prepared = None;
                let mut v = vec![0.; device.nodes.len()];
                v[0] = 1.;
                v[1] = 0.85;
                assert_eq!(
                    evaluate_full(device, &v, temp, tnom).unwrap(),
                    evaluate_full(&fresh, &v, temp, tnom).unwrap()
                );
                v[1] = 1.1;
                assert_eq!(
                    linearize_ac(device, &v, temp, tnom).unwrap(),
                    linearize_ac(&fresh, &v, temp, tnom).unwrap()
                );
            };
            compare(&d, 25., 27.);
            for (temp, tnom) in [(85., 27.), (25., 55.)] {
                assert!(!cached.matches(&d, temp, tnom));
                compare(&d, temp, tnom);
            }
            for i in 0..5 {
                let mut other = d.clone();
                match i {
                    0 => *other.params.get_mut("w").unwrap() *= 2.,
                    1 => *other.model.params.get_mut("vth0").unwrap() += 0.1,
                    2 => other.model.kind = "pmos".into(),
                    3 => other.gmin = 1e-9,
                    _ => {
                        other.params.insert("m".into(), 3.);
                    }
                }
                assert!(!cached.matches(&other, 25., 27.));
                compare(&other, 25., 27.);
            }
            assert!(cached.matches(&d, 25., 27.));
        }
    }

    #[test]
    fn soi_active_pin_gradients_match_full_width() {
        for level in [56., 57., 58.] {
            let mut d = dev(
                "mtest",
                "nmos",
                4,
                &[("level", level)],
                &[("l", 1e-6), ("w", 10e-6)],
            );
            let layout = internal_labels(&d, 27., 27., |_, _, _| {}).unwrap();
            d.internal = layout.labels.len();
            assert_eq!(d.internal, 1);
            d.nodes.push(5);
            d.prepared = layout.binding.map(|core| bind(&d, core, 27., 27.).into());
            let core = &d.prepared.as_ref().unwrap().current().core;
            let Kind::Soi(m) = &core.kind else {
                unreachable!()
            };
            for bias in [[1., 1.2, 0., -0.2, 0.1], [0., 0.4, 0.8, -0.2, 0.1]] {
                let local: [Dual<5>; 5] = std::array::from_fn(|k| Dual::var(bias[k], k));
                let wide = core.eval_mode(&vars(&bias), 1., false, false, None);
                let narrow = m.eval(&local, 1., false, core.gmin, false);
                for (x, y) in wide
                    .i
                    .iter()
                    .chain(&wide.q)
                    .zip(narrow.i.iter().chain(&narrow.q))
                {
                    assert_eq!(x.v.to_bits(), y.v.to_bits());
                    assert_eq!(x.g[..5], y.g);
                }
            }
        }
    }

    #[test]
    fn bsim_preprocessing_with_private_nodes() {
        let mut d = dev(
            "m1",
            "nmos",
            4,
            &[("level", 54.), ("rsh", 5.)],
            &[("nrd", 1.), ("nrs", 1.)],
        );
        let layout = internal_labels(&d, 27., 27., |_, _, _| {}).unwrap();
        d.internal = layout.labels.len();
        assert_eq!(d.internal, 2);
        d.nodes.extend([5, 6]);
        d.prepared = layout.binding.map(|core| bind(&d, core, 27., 27.).into());
        let cache = d.prepared.as_ref().unwrap().current();
        assert!(cache.matches(&d, 27., 27.));
        let volts = [1., 1., 0., 0., 0.97, 0.01];
        let actual = linearize(&d, &volts, 27., 27.).unwrap();
        d.prepared = None;
        assert_eq!(actual, linearize(&d, &volts, 27., 27.).unwrap());
    }

    fn close(a: f64, b: f64, rel: f64, abs: f64) -> bool {
        (a - b).abs() <= rel * a.abs().max(b.abs()) + abs
    }

    fn assert_close(what: &str, a: f64, b: f64, rel: f64, abs: f64) {
        assert!(
            close(a, b, rel, abs),
            "{what}: {a:e} vs {b:e} (rel {rel:e}, abs {abs:e})"
        );
    }

    /// Deterministic xorshift generator for randomized checks.
    struct Rng(u64);
    impl Rng {
        fn unit(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn range(&mut self, lo: f64, hi: f64) -> f64 {
            lo + (hi - lo) * self.unit()
        }
    }

    fn ev(d: &Device, v: &[f64]) -> Response {
        evaluate(d, v, 27.0, 27.0).unwrap_or_else(|e| panic!("evaluate failed: {e}"))
    }

    fn lin(d: &Device, v: &[f64]) -> Linearization {
        linearize(d, v, 27.0, 27.0).unwrap_or_else(|e| panic!("linearize failed: {e}"))
    }

    fn err(d: &Device, v: &[f64]) -> String {
        match evaluate(d, v, 27.0, 27.0) {
            Ok(_) => panic!("expected an error"),
            Err(e) => e,
        }
    }

    // ---- generated from ngspice-42 batch runs (see gen_refs.py): do not edit by hand ----
    struct Ref {
        name: &'static str,
        letter: char,
        kind: &'static str,
        model: &'static [(&'static str, f64)],
        inst: &'static [(&'static str, f64)],
        v: &'static [f64],
        temp: f64,
        tnom: f64,
        i: &'static [f64],
        g: &'static [&'static [f64]],
        c: &'static [&'static [f64]],
        check: u8,
    }

    #[rustfmt::skip]
const REFS: &[Ref] = &[
    Ref { name: "d_fwd", letter: 'd', kind: "d", model: &[("is", 1e-14), ("n", 1.05), ("rs", 10.0), ("cjo", 2e-12), ("vj", 0.7), ("m", 0.4), ("tt", 5e-09), ("fc", 0.6)], inst: &[], v: &[0.62, 0.0], temp: 50.0, tnom: 27.0, i: &[0.0003275506325916, -0.0003275506325915991], g: &[&[0.0100739076224565, -0.01007390762245652], &[-0.01007390762245653, 0.0100739076224565]], c: &[&[4.851395231186734e-11, -4.851395231186734e-11], &[-4.851395231186733e-11, 4.851395231186734e-11]], check: 7 },
    Ref { name: "d_fwd_big", letter: 'd', kind: "d", model: &[("is", 1e-14), ("n", 1.05), ("rs", 10.0), ("cjo", 2e-12), ("vj", 0.7), ("m", 0.4), ("tt", 5e-09), ("fc", 0.6)], inst: &[], v: &[1.6, 0.0], temp: 50.0, tnom: 27.0, i: &[0.082173041706998, -0.0821730417069979], g: &[&[0.0965640081745336, -0.09656400817453357], &[-0.09656400817453356, 0.0965640081745338]], c: &[&[1.65952196405688e-11, -1.6595219640568898e-11], &[-1.6595219640568753e-11, 1.6595219640566097e-11]], check: 7 },
    Ref { name: "d_fwd_depl", letter: 'd', kind: "d", model: &[("is", 1e-14), ("n", 1.05), ("rs", 0.5), ("cjo", 2e-12), ("vj", 0.7), ("m", 0.4), ("tt", 5e-09), ("fc", 0.6)], inst: &[], v: &[0.55, 0.0], temp: 27.0, tnom: 27.0, i: &[6.23976438052232e-06, -6.239764380661772e-06], g: &[&[0.00022973010702243, -0.0002297301070224915], &[-0.0002297301070224915, 0.000229730107022492]], c: &[&[4.56897959373893e-12, -4.568979593738924e-12], &[-4.568979593738924e-12, 4.56897959373893e-12]], check: 7 },
    Ref { name: "d_rev", letter: 'd', kind: "d", model: &[("is", 1e-14), ("n", 1.05), ("rs", 10.0), ("cjo", 2e-12), ("vj", 0.7), ("m", 0.4), ("tt", 5e-09), ("fc", 0.6)], inst: &[], v: &[-3.0, 0.0], temp: 27.0, tnom: 27.0, i: &[-9.992007221626409e-15, 9.999990027186e-15], g: &[&[-0.0, -4.178059866182103e-18], &[-4.178059866182103e-18, 4.1780598661821e-18]], c: &[], check: 3 },
    Ref { name: "d_rev_swap", letter: 'd', kind: "d", model: &[("is", 1e-14), ("n", 1.05), ("rs", 10.0), ("cjo", 2e-12), ("vj", 0.7), ("m", 0.4), ("tt", 5e-09), ("fc", 0.6)], inst: &[], v: &[1.0, 2.5], temp: 27.0, tnom: 27.0, i: &[-1.001976279724204e-14, 9.99992021748801e-15], g: &[&[-0.0, -6.477279805085183e-18], &[-6.477279805085182e-18, 6.47727980508518e-18]], c: &[], check: 3 },
    Ref { name: "d_bv", letter: 'd', kind: "d", model: &[("is", 1e-14), ("n", 1.0), ("rs", 2.0), ("bv", 20.0), ("ibv", 0.001), ("cjo", 1e-12)], inst: &[], v: &[-20.4, 0.0], temp: 27.0, tnom: 27.0, i: &[-0.1364267752495714, 0.136426775249575], g: &[&[0.456706866463468, -0.4567068664634678], &[-0.4567068664634678, 0.456706866463469]], c: &[&[1.6310888236133124e-15, -1.631088823613314e-15], &[-1.631088823613314e-15, 1.63108882361336e-15]], check: 7 },
    Ref { name: "d_bv_nbv", letter: 'd', kind: "d", model: &[("is", 1e-14), ("n", 1.0), ("bv", 12.0), ("ibv", 0.002), ("nbv", 1.5), ("tcv", 0.001)], inst: &[], v: &[-12.5, 0.0], temp: 70.0, tnom: 27.0, i: &[-414.6255450528843, 414.625545052884], g: &[&[9347.77072101015, -9347.77072101015], &[-9347.77072101015, 9347.77072101015]], c: &[&[-0.0, -0.0], &[-0.0, -0.0]], check: 7 },
    Ref { name: "d_sw", letter: 'd', kind: "d", model: &[("is", 1e-14), ("jsw", 2e-15), ("cjo", 1e-12), ("cjsw", 3e-13), ("mjsw", 0.4), ("vjsw", 0.6), ("rs", 5.0)], inst: &[("area", 2.0), ("pj", 3.0), ("m", 2.0)], v: &[0.5, 0.0], temp: 27.0, tnom: 27.0, i: &[1.29171787882632e-05, -1.291717878823583e-05], g: &[], c: &[], check: 1 },
    Ref { name: "d_sw_own", letter: 'd', kind: "d", model: &[("is", 1e-14), ("jsw", 2e-14), ("ns", 1.3), ("cjo", 1e-12), ("cjsw", 3e-13)], inst: &[("pj", 3.0)], v: &[0.45, 0.0], temp: 60.0, tnom: 27.0, i: &[6.50526497256119e-06, -6.505264972561192e-06], g: &[&[0.000223813401240932, -0.0002238134012409323], &[-0.0002238134012409323, 0.000223813401240932]], c: &[&[2.5182274442806374e-12, -2.5182274442806386e-12], &[-2.5182274442806386e-12, 2.5182274442806374e-12]], check: 7 },
    Ref { name: "d_sw_rev", letter: 'd', kind: "d", model: &[("is", 1e-14), ("jsw", 2e-14), ("ns", 1.3), ("cjo", 1e-12), ("cjsw", 3e-13)], inst: &[("pj", 3.0)], v: &[-2.0, 0.0], temp: 27.0, tnom: 27.0, i: &[-6.999958765467016e-14, 6.99995876546702e-14], g: &[&[6.18517994756063e-19, -6.185179947560626e-19], &[-6.185179947560626e-19, 6.18517994756063e-19]], c: &[&[1.2036648111253307e-12, -1.2036648111253305e-12], &[-1.2036648111253305e-12, 1.2036648111253307e-12]], check: 7 },
    Ref { name: "d_knee", letter: 'd', kind: "d", model: &[("is", 1e-14), ("ikf", 0.002), ("ikr", 1e-06), ("rs", 1.0)], inst: &[], v: &[0.7, 0.0], temp: 27.0, tnom: 27.0, i: &[0.00200309095446405, -0.002003090954464125], g: &[&[0.0507853527319237, -0.05078535273192378], &[-0.05078535273192378, 0.0507853527319238]], c: &[&[-0.0, -0.0], &[-0.0, -0.0]], check: 7 },
    Ref { name: "d_knee_r", letter: 'd', kind: "d", model: &[("is", 1e-14), ("ikf", 0.002), ("ikr", 1e-12)], inst: &[], v: &[-2.0, 0.0], temp: 27.0, tnom: 27.0, i: &[-9.090883860309567e-15, 9.09088386030957e-15], g: &[&[3.78459029777249e-20, -3.784590297772489e-20], &[-3.784590297772489e-20, 3.78459029777249e-20]], c: &[&[-0.0, -0.0], &[-0.0, -0.0]], check: 7 },
    Ref { name: "d_rec", letter: 'd', kind: "d", model: &[("is", 1e-14), ("isr", 1e-12), ("nr", 2.0), ("cjo", 1e-12), ("vj", 0.7), ("m", 0.5)], inst: &[], v: &[0.35, 0.0], temp: 27.0, tnom: 27.0, i: &[8.14609805501401e-09, -8.146098055014006e-09], g: &[], c: &[], check: 1 },
    Ref { name: "d_tun", letter: 'd', kind: "d", model: &[("is", 1e-14), ("jtun", 1e-13), ("ntun", 25.0), ("xtitun", 2.0), ("keg", 1.1), ("jtunsw", 1e-14), ("jsw", 1e-15)], inst: &[("pj", 2.0)], v: &[-0.3, 0.0], temp: 45.0, tnom: 27.0, i: &[-2.355114432479004e-13, 2.355114432479e-13], g: &[&[3.04875072941908e-13, -3.04875072941908e-13], &[-3.04875072941908e-13, 3.04875072941908e-13]], c: &[&[-0.0, -0.0], &[-0.0, -0.0]], check: 7 },
    Ref { name: "d_temp1", letter: 'd', kind: "d", model: &[("is", 1e-14), ("n", 1.2), ("eg", 1.11), ("xti", 3.0), ("cjo", 1e-12), ("tt", 1e-09), ("ttt1", 0.001), ("ttt2", 1e-06), ("tm1", 0.002), ("tm2", 1e-06), ("trs1", 0.002), ("trs2", 1e-06), ("rs", 4.0), ("tnom", 30.0)], inst: &[], v: &[0.6, 0.0], temp: 95.0, tnom: 27.0, i: &[5.85751963125269e-05, -5.857519631253378e-05], g: &[&[0.00152796676856987, -0.00152796676856985], &[-0.00152796676856985, 0.00152796676856985]], c: &[&[3.3979939033343343e-12, -3.3979939033343388e-12], &[-3.3979939033343388e-12, 3.3979939033343343e-12]], check: 7 },
    Ref { name: "d_tlev1", letter: 'd', kind: "d", model: &[("is", 1e-14), ("tlev", 1.0), ("tlevc", 1.0), ("cta", 0.002), ("tpb", 0.001), ("cjo", 1e-12), ("cjsw", 1e-13), ("ctp", 0.001), ("tphp", 0.002), ("jsw", 1e-15), ("tcv", 0.002), ("bv", 15.0)], inst: &[("pj", 1.0)], v: &[0.4, 0.0], temp: 80.0, tnom: 27.0, i: &[5.73797778510297e-06, -5.737977785102969e-06], g: &[&[0.000188550531247798, -0.0001885505312477984], &[-0.0001885505312477984, 0.000188550531247798]], c: &[&[1.5833139044516896e-12, -1.5833139044516892e-12], &[-1.5833139044516892e-12, 1.5833139044516896e-12]], check: 7 },
    Ref { name: "d_dtemp", letter: 'd', kind: "d", model: &[("is", 1e-14), ("n", 1.1)], inst: &[("dtemp", 12.0)], v: &[0.58, 0.0], temp: 27.0, tnom: 27.0, i: &[1.62483793426511e-05, -1.624837934265111e-05], g: &[&[0.000549137731295309, -0.0005491377312953092], &[-0.0005491377312953092, 0.000549137731295309]], c: &[&[-0.0, -0.0], &[-0.0, -0.0]], check: 7 },
    Ref { name: "d_itemp", letter: 'd', kind: "d", model: &[("is", 1e-14), ("n", 1.1)], inst: &[("temp", 77.0)], v: &[0.58, 0.0], temp: 27.0, tnom: 27.0, i: &[0.000155276605737371, -0.0001552766057373715], g: &[&[0.00467828292589209, -0.004678282925892086], &[-0.004678282925892086, 0.00467828292589209]], c: &[&[-0.0, -0.0], &[-0.0, -0.0]], check: 7 },
    Ref { name: "q_fa", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("bf", 120.0), ("vaf", 60.0), ("var", 30.0), ("ikf", 0.005), ("ikr", 0.001), ("ise", 2e-14), ("ne", 1.6), ("isc", 1e-13), ("nc", 1.8), ("br", 3.0), ("nf", 1.01), ("nr", 1.02), ("rb", 80.0), ("rbm", 20.0), ("irb", 0.001), ("re", 2.0), ("rc", 15.0), ("cje", 2e-12), ("vje", 0.8), ("mje", 0.4), ("cjc", 1e-12), ("vjc", 0.6), ("mjc", 0.35), ("xcjc", 0.6), ("tf", 3e-10), ("xtf", 2.0), ("vtf", 3.0), ("itf", 0.01), ("tr", 5e-09), ("cjs", 3e-12), ("vjs", 0.5), ("mjs", 0.3), ("iss", 1e-15), ("fc", 0.55)], inst: &[], v: &[3.0, 0.75, 0.0, -2.0], temp: 27.0, tnom: 27.0, i: &[0.00179522906162385, 2.13284347677211e-05, -0.001816557496390582, -9.999998108791292e-16], g: &[], c: &[], check: 1 },
    Ref { name: "q_fa_hi", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("bf", 120.0), ("vaf", 60.0), ("var", 30.0), ("ikf", 0.005), ("ikr", 0.001), ("ise", 2e-14), ("ne", 1.6), ("isc", 1e-13), ("nc", 1.8), ("br", 3.0), ("nf", 1.01), ("nr", 1.02), ("rb", 80.0), ("rbm", 20.0), ("irb", 0.001), ("re", 2.0), ("rc", 15.0), ("cje", 2e-12), ("vje", 0.8), ("mje", 0.4), ("cjc", 1e-12), ("vjc", 0.6), ("mjc", 0.35), ("xcjc", 0.6), ("tf", 3e-10), ("xtf", 2.0), ("vtf", 3.0), ("itf", 0.01), ("tr", 5e-09), ("cjs", 3e-12), ("vjs", 0.5), ("mjs", 0.3), ("iss", 1e-15), ("fc", 0.55)], inst: &[], v: &[3.0, 0.88, 0.0, -2.0], temp: 27.0, tnom: 27.0, i: &[0.0139546941042797, 0.000446376450736904, -0.01440107055501566, -9.999997884455278e-16], g: &[], c: &[], check: 1 },
    Ref { name: "q_sat", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("bf", 120.0), ("vaf", 60.0), ("var", 30.0), ("ikf", 0.005), ("ikr", 0.001), ("ise", 2e-14), ("ne", 1.6), ("isc", 1e-13), ("nc", 1.8), ("br", 3.0), ("nf", 1.01), ("nr", 1.02), ("rb", 80.0), ("rbm", 20.0), ("irb", 0.001), ("re", 2.0), ("rc", 15.0), ("cje", 2e-12), ("vje", 0.8), ("mje", 0.4), ("cjc", 1e-12), ("vjc", 0.6), ("mjc", 0.35), ("xcjc", 0.6), ("tf", 3e-10), ("xtf", 2.0), ("vtf", 3.0), ("itf", 0.01), ("tr", 5e-09), ("cjs", 3e-12), ("vjs", 0.5), ("mjs", 0.3), ("iss", 1e-15), ("fc", 0.55)], inst: &[], v: &[0.2, 0.8, 0.0, 0.0], temp: 27.0, tnom: 27.0, i: &[0.00472614797278939, 0.000115048929457908, -0.0048411969022463, -9.891917261118565e-16], g: &[], c: &[], check: 1 },
    Ref { name: "q_rev", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("bf", 120.0), ("vaf", 60.0), ("var", 30.0), ("ikf", 0.005), ("ikr", 0.001), ("ise", 2e-14), ("ne", 1.6), ("isc", 1e-13), ("nc", 1.8), ("br", 3.0), ("nf", 1.01), ("nr", 1.02), ("rb", 80.0), ("rbm", 20.0), ("irb", 0.001), ("re", 2.0), ("rc", 15.0), ("cje", 2e-12), ("vje", 0.8), ("mje", 0.4), ("cjc", 1e-12), ("vjc", 0.6), ("mjc", 0.35), ("xcjc", 0.6), ("tf", 3e-10), ("xtf", 2.0), ("vtf", 3.0), ("itf", 0.01), ("tr", 5e-09), ("cjs", 3e-12), ("vjs", 0.5), ("mjs", 0.3), ("iss", 1e-15), ("fc", 0.55)], inst: &[], v: &[0.0, 0.75, 3.0, -1.0], temp: 27.0, tnom: 27.0, i: &[-0.0007954103433877789, 0.0002556143208287, 0.000539796022559935, -9.999775528770757e-16], g: &[], c: &[], check: 1 },
    Ref { name: "q_cut", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("bf", 120.0), ("vaf", 60.0), ("var", 30.0), ("ikf", 0.005), ("ikr", 0.001), ("ise", 2e-14), ("ne", 1.6), ("isc", 1e-13), ("nc", 1.8), ("br", 3.0), ("nf", 1.01), ("nr", 1.02), ("rb", 80.0), ("rbm", 20.0), ("irb", 0.001), ("re", 2.0), ("rc", 15.0), ("cje", 2e-12), ("vje", 0.8), ("mje", 0.4), ("cjc", 1e-12), ("vjc", 0.6), ("mjc", 0.35), ("xcjc", 0.6), ("tf", 3e-10), ("xtf", 2.0), ("vtf", 3.0), ("itf", 0.01), ("tr", 5e-09), ("cjs", 3e-12), ("vjs", 0.5), ("mjs", 0.3), ("iss", 1e-15), ("fc", 0.55)], inst: &[], v: &[3.0, 0.1, 0.0, -2.0], temp: 27.0, tnom: 27.0, i: &[1.49380507963315e-13, 1.04151062774172e-13, -2.525211226605147e-13, -9.999998139183395e-16], g: &[], c: &[], check: 1 },
    Ref { name: "q_cut_rev", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("bf", 120.0), ("vaf", 60.0), ("var", 30.0), ("ikf", 0.005), ("ikr", 0.001), ("ise", 2e-14), ("ne", 1.6), ("isc", 1e-13), ("nc", 1.8), ("br", 3.0), ("nf", 1.01), ("nr", 1.02), ("rb", 80.0), ("rbm", 20.0), ("irb", 0.001), ("re", 2.0), ("rc", 15.0), ("cje", 2e-12), ("vje", 0.8), ("mje", 0.4), ("cjc", 1e-12), ("vjc", 0.6), ("mjc", 0.35), ("xcjc", 0.6), ("tf", 3e-10), ("xtf", 2.0), ("vtf", 3.0), ("itf", 0.01), ("tr", 5e-09), ("cjs", 3e-12), ("vjs", 0.5), ("mjs", 0.3), ("iss", 1e-15), ("fc", 0.55)], inst: &[], v: &[3.0, -2.0, 0.0, -5.0], temp: 27.0, tnom: 27.0, i: &[1.01335606572661e-13, -1.203412369754631e-13, 2.00080919059653e-14, -9.999999545699072e-16], g: &[], c: &[], check: 1 },
    Ref { name: "q_fwd_fwd", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("bf", 120.0), ("vaf", 60.0), ("var", 30.0), ("ikf", 0.005), ("ikr", 0.001), ("ise", 2e-14), ("ne", 1.6), ("isc", 1e-13), ("nc", 1.8), ("br", 3.0), ("nf", 1.01), ("nr", 1.02), ("rb", 80.0), ("rbm", 20.0), ("irb", 0.001), ("re", 2.0), ("rc", 15.0), ("cje", 2e-12), ("vje", 0.8), ("mje", 0.4), ("cjc", 1e-12), ("vjc", 0.6), ("mjc", 0.35), ("xcjc", 0.6), ("tf", 3e-10), ("xtf", 2.0), ("vtf", 3.0), ("itf", 0.01), ("tr", 5e-09), ("cjs", 3e-12), ("vjs", 0.5), ("mjs", 0.3), ("iss", 1e-15), ("fc", 0.55)], inst: &[], v: &[0.6, 0.85, 0.0, 0.0], temp: 27.0, tnom: 27.0, i: &[0.0100327628820153, 0.000272773706066255, -0.01030553658808055, -9.997439058274232e-16], g: &[], c: &[], check: 1 },
    Ref { name: "q_temp", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("bf", 120.0), ("vaf", 60.0), ("var", 30.0), ("ikf", 0.005), ("ikr", 0.001), ("ise", 2e-14), ("ne", 1.6), ("isc", 1e-13), ("nc", 1.8), ("br", 3.0), ("nf", 1.01), ("nr", 1.02), ("rb", 80.0), ("rbm", 20.0), ("irb", 0.001), ("re", 2.0), ("rc", 15.0), ("cje", 2e-12), ("vje", 0.8), ("mje", 0.4), ("cjc", 1e-12), ("vjc", 0.6), ("mjc", 0.35), ("xcjc", 0.6), ("tf", 3e-10), ("xtf", 2.0), ("vtf", 3.0), ("itf", 0.01), ("tr", 5e-09), ("cjs", 3e-12), ("vjs", 0.5), ("mjs", 0.3), ("iss", 1e-15), ("fc", 0.55), ("eg", 1.12), ("xti", 3.2), ("xtb", 1.3), ("tnom", 30.0)], inst: &[], v: &[3.0, 0.62, 0.0, -2.0], temp: 85.0, tnom: 27.0, i: &[0.000479226034482805, 3.83302291447583e-06, -0.000483059056164006, -1.233302241772692e-12], g: &[], c: &[], check: 1 },
    Ref { name: "q_area", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("bf", 120.0), ("vaf", 60.0), ("var", 30.0), ("ikf", 0.005), ("ikr", 0.001), ("ise", 2e-14), ("ne", 1.6), ("isc", 1e-13), ("nc", 1.8), ("br", 3.0), ("nf", 1.01), ("nr", 1.02), ("rb", 80.0), ("rbm", 20.0), ("irb", 0.001), ("re", 2.0), ("rc", 15.0), ("cje", 2e-12), ("vje", 0.8), ("mje", 0.4), ("cjc", 1e-12), ("vjc", 0.6), ("mjc", 0.35), ("xcjc", 0.6), ("tf", 3e-10), ("xtf", 2.0), ("vtf", 3.0), ("itf", 0.01), ("tr", 5e-09), ("cjs", 3e-12), ("vjs", 0.5), ("mjs", 0.3), ("iss", 1e-15), ("fc", 0.55)], inst: &[("area", 2.5), ("areab", 1.5), ("areac", 3.5), ("m", 2.0)], v: &[3.0, 0.72, 0.0, -2.0], temp: 40.0, tnom: 27.0, i: &[0.0068952890568974, 7.73474232531463e-05, -0.006972636480116956, -3.372391768052292e-14], g: &[], c: &[], check: 1 },
    Ref { name: "q_simple3", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("bf", 100.0), ("vaf", 80.0), ("br", 2.0), ("cje", 1e-12), ("cjc", 2e-12), ("tf", 1e-10)], inst: &[], v: &[5.0, 0.7, 0.0], temp: 27.0, tnom: 27.0, i: &[0.000597512791040176, 5.67034677092024e-06, -0.000603183137811098], g: &[&[7.08793346429036e-06, 0.0230941959745541, -0.02310128390801835], &[-1.02054232951444e-22, 0.000219229266031016, -0.0002192292660310164], &[-7.087933464290355e-06, -0.02331342524058508, 0.0233205131740494]], c: &[&[1.0658940988241795e-12, -1.06589409882418e-12, -0.0], &[-1.0651853054777523e-12, 4.991832895914657e-12, -3.9266475904369074e-12], &[-7.087933464277856e-16, -3.92593879709048e-12, 3.9266475904369074e-12]], check: 7 },
    Ref { name: "q_simple3b", letter: 'q', kind: "npn", model: &[("is", 5e-15), ("bf", 150.0), ("vaf", 80.0), ("br", 2.0)], inst: &[], v: &[0.0, 0.6, 3.0], temp: 27.0, tnom: 27.0, i: &[-8.859452311539779e-05, 2.96799072396434e-05, 5.89146158757542e-05], g: &[&[0.00342453568998295, -0.003424535689982954, -0.0], &[-0.001147496712785262, 0.00114749671278526, -7.010816809506612e-23], &[-0.002277038977197692, 0.00227703897719769, -0.0]], c: &[&[-0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0]], check: 7 },
    Ref { name: "q_rb_only", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("bf", 100.0), ("rb", 300.0), ("cje", 1e-12)], inst: &[], v: &[5.0, 1.5, 0.0], temp: 27.0, tnom: 27.0, i: &[0.215453444125556, 0.00215453444125432, -0.2176079785668099], g: &[&[2.31722044198967e-20, 0.320507812408184, -0.3205078124081826], &[-9.083703396108306e-24, 0.00320507812408184, -0.003205078124081843], &[-2.316312071650061e-20, -0.323712890532266, 0.323712890532265]], c: &[&[-4.681015296697642e-31, -6.609249225867505e-12, 6.609249225867495e-12], &[1.8731668094966477e-34, 2.6447737298189212e-15, -2.64477372981891e-15], &[4.679142129888147e-31, 6.606604452137693e-12, -6.606604452137671e-12]], check: 7 },
    Ref { name: "q_re_only", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("bf", 100.0), ("re", 10.0)], inst: &[], v: &[5.0, 0.9, 0.0], temp: 27.0, tnom: 27.0, i: &[0.011988090197753, 0.000119880901976523, -0.01210797109972963], g: &[&[2.92425875734755e-22, 0.081582364463087, -0.08158236446308706], &[-2.4895916375574e-22, 0.00081582364463087, -0.0008158236446308705], &[-4.346671197901543e-23, -0.08239818810771793, 0.0823981881077179]], c: &[&[-0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0]], check: 7 },
    Ref { name: "q_rc_only", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("bf", 100.0), ("rc", 40.0)], inst: &[], v: &[0.5, 0.75, 0.0], temp: 27.0, tnom: 27.0, i: &[0.00391878706421066, 3.91947621099366e-05, -0.003957981826320602], g: &[&[5.22421999195333e-07, 0.15150658216697, -0.1515071045889688], &[-2.612109995962532e-07, 0.00151694696377883, -0.001516685752779238], &[-2.612109995962532e-07, -0.1530235291307485, 0.153023790341748]], c: &[&[-0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0]], check: 7 },
    Ref { name: "q_pnp", letter: 'q', kind: "pnp", model: &[("is", 1e-15), ("bf", 120.0), ("vaf", 60.0), ("var", 30.0), ("ikf", 0.005), ("ikr", 0.001), ("ise", 2e-14), ("ne", 1.6), ("isc", 1e-13), ("nc", 1.8), ("br", 3.0), ("nf", 1.01), ("nr", 1.02), ("rb", 80.0), ("rbm", 20.0), ("irb", 0.001), ("re", 2.0), ("rc", 15.0), ("cje", 2e-12), ("vje", 0.8), ("mje", 0.4), ("cjc", 1e-12), ("vjc", 0.6), ("mjc", 0.35), ("xcjc", 0.6), ("tf", 3e-10), ("xtf", 2.0), ("vtf", 3.0), ("itf", 0.01), ("tr", 5e-09), ("cjs", 3e-12), ("vjs", 0.5), ("mjs", 0.3), ("iss", 2e-15), ("fc", 0.55)], inst: &[], v: &[-3.0, -0.75, 0.0, 2.0], temp: 27.0, tnom: 27.0, i: &[-1.003364058504985e-13, -0.02462980068338345, -2.000727057070214e-14, 0.0246298006835037], g: &[], c: &[], check: 1 },
    Ref { name: "q_pnp_sat", letter: 'q', kind: "pnp", model: &[("is", 1e-15), ("bf", 120.0), ("vaf", 60.0), ("var", 30.0), ("ikf", 0.005), ("ikr", 0.001), ("ise", 2e-14), ("ne", 1.6), ("isc", 1e-13), ("nc", 1.8), ("br", 3.0), ("nf", 1.01), ("nr", 1.02), ("rb", 80.0), ("rbm", 20.0), ("irb", 0.001), ("re", 2.0), ("rc", 15.0), ("cje", 2e-12), ("vje", 0.8), ("mje", 0.4), ("cjc", 1e-12), ("vjc", 0.6), ("mjc", 0.35), ("xcjc", 0.6), ("tf", 3e-10), ("xtf", 2.0), ("vtf", 3.0), ("itf", 0.01), ("tr", 5e-09), ("cjs", 3e-12), ("vjs", 0.5), ("mjs", 0.3), ("iss", 2e-15), ("fc", 0.55)], inst: &[], v: &[-0.1, -0.8, 0.0, 0.0], temp: 27.0, tnom: 27.0, i: &[-0.0003913469045806672, -0.001239687724274383, 0.000399059627793413, 0.00123197500106164], g: &[], c: &[], check: 1 },
    Ref { name: "q_pnp_vert", letter: 'q', kind: "pnp", model: &[("is", 1e-15), ("bf", 120.0), ("vaf", 60.0), ("var", 30.0), ("ikf", 0.005), ("ikr", 0.001), ("ise", 2e-14), ("ne", 1.6), ("isc", 1e-13), ("nc", 1.8), ("br", 3.0), ("nf", 1.01), ("nr", 1.02), ("rb", 80.0), ("rbm", 20.0), ("irb", 0.001), ("re", 2.0), ("rc", 15.0), ("cje", 2e-12), ("vje", 0.8), ("mje", 0.4), ("cjc", 1e-12), ("vjc", 0.6), ("mjc", 0.35), ("xcjc", 0.6), ("tf", 3e-10), ("xtf", 2.0), ("vtf", 3.0), ("itf", 0.01), ("tr", 5e-09), ("cjs", 3e-12), ("vjs", 0.5), ("mjs", 0.3), ("iss", 2e-15), ("fc", 0.55), ("subs", 1.0)], inst: &[], v: &[-3.0, -0.75, 0.0, 2.0], temp: 27.0, tnom: 27.0, i: &[-0.001795229061624881, -2.132843476772284e-05, 0.00181655749639058, 1.99999962175826e-15], g: &[], c: &[], check: 1 },
    Ref { name: "q_npn_lat", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("bf", 120.0), ("vaf", 60.0), ("var", 30.0), ("ikf", 0.005), ("ikr", 0.001), ("ise", 2e-14), ("ne", 1.6), ("isc", 1e-13), ("nc", 1.8), ("br", 3.0), ("nf", 1.01), ("nr", 1.02), ("rb", 80.0), ("rbm", 20.0), ("irb", 0.001), ("re", 2.0), ("rc", 15.0), ("cje", 2e-12), ("vje", 0.8), ("mje", 0.4), ("cjc", 1e-12), ("vjc", 0.6), ("mjc", 0.35), ("xcjc", 0.6), ("tf", 3e-10), ("xtf", 2.0), ("vtf", 3.0), ("itf", 0.01), ("tr", 5e-09), ("cjs", 3e-12), ("vjs", 0.5), ("mjs", 0.3), ("iss", 1e-15), ("fc", 0.55), ("subs", -1.0)], inst: &[], v: &[3.0, 0.75, 0.0, -2.0], temp: 27.0, tnom: 27.0, i: &[1.00336405850499e-13, 0.0244086148401813, 2.00072229688567e-14, -0.02440861484030155], g: &[], c: &[], check: 1 },
    Ref { name: "q_nkf", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("bf", 100.0), ("ikf", 0.001), ("nkf", 0.7), ("ikr", 0.002), ("vaf", 50.0)], inst: &[], v: &[3.0, 0.8, 0.0], temp: 27.0, tnom: 27.0, i: &[0.00203872056656634, 0.000270829961207577, -0.002309550527773919], g: &[&[3.90559495510602e-05, 0.0260831477930456, -0.02612220374259669], &[-2.978819015680534e-21, 0.0104709387288441, -0.01047093872884414], &[-3.905594955106021e-05, -0.03655408652188977, 0.0365931424714408]], c: &[&[-0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0]], check: 7 },
    Ref { name: "q_sepsat", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("ibe", 2e-15), ("ibc", 3e-15), ("bf", 100.0), ("nf", 1.1), ("nr", 1.05), ("vaf", 50.0)], inst: &[], v: &[3.0, 0.7, 0.0], temp: 27.0, tnom: 27.0, i: &[0.000101312103829031, 9.6856695515398e-07, -0.0001022806707841856], g: &[&[1.93713391636773e-06, 0.0035589446791852, -0.003560881813101567], &[-8.659895446928381e-21, 3.40428471615829e-05, -3.404284716158285e-05], &[-1.937133916367719e-06, -0.003592987526346782, 0.00359492466026315]], c: &[&[-0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0]], check: 7 },
    Ref { name: "q_tlev1", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("bf", 120.0), ("vaf", 60.0), ("var", 30.0), ("ikf", 0.005), ("ikr", 0.001), ("ise", 2e-14), ("ne", 1.6), ("isc", 1e-13), ("nc", 1.8), ("br", 3.0), ("nf", 1.01), ("nr", 1.02), ("rb", 80.0), ("rbm", 20.0), ("irb", 0.001), ("re", 2.0), ("rc", 15.0), ("cje", 2e-12), ("vje", 0.8), ("mje", 0.4), ("cjc", 1e-12), ("vjc", 0.6), ("mjc", 0.35), ("xcjc", 0.6), ("tf", 3e-10), ("xtf", 2.0), ("vtf", 3.0), ("itf", 0.01), ("tr", 5e-09), ("cjs", 3e-12), ("vjs", 0.5), ("mjs", 0.3), ("iss", 1e-15), ("fc", 0.55), ("tlev", 1.0), ("tlevc", 1.0), ("cte", 0.001), ("ctc", 0.002), ("cts", 0.001), ("tvje", 0.001), ("tvjc", 0.002), ("tvjs", 0.001), ("xtb", 1.0), ("trb1", 0.002), ("trc1", 0.001), ("tre1", 0.001), ("trm1", 0.001), ("tirb1", 0.001), ("tnf1", 0.0001), ("tvaf1", 0.001), ("tikf1", 0.001), ("tmje1", 0.0001), ("ttf1", 0.001), ("titf1", 0.001)], inst: &[], v: &[3.0, 0.65, 0.0, -2.0], temp: 70.0, tnom: 27.0, i: &[0.000710882130088797, 1.65438956922781e-07, -0.0007110475687221887, -3.235497348037792e-13], g: &[], c: &[], check: 1 },
    Ref { name: "q_tlev3", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("bf", 100.0), ("tlev", 3.0), ("tis1", 0.001), ("tis2", 1e-06), ("ise", 1e-14), ("tise1", 0.001), ("isc", 1e-13), ("tisc1", 0.001), ("tbf1", 0.002), ("tbr1", 0.001), ("vaf", 60.0)], inst: &[], v: &[3.0, 0.62, 0.0], temp: 60.0, tnom: 27.0, i: &[7.66846217606772e-07, 1.30960120419678e-08, -7.799422296487415e-07], g: &[&[1.22931417140982e-08, 2.66990483367711e-05, -2.671134147848517e-05], &[-8.868618254591461e-19, 3.84452524656682e-07, -3.844525246557955e-07], &[-1.229314171321137e-08, -2.708350086142776e-05, 2.7095794003141e-05]], c: &[&[-0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0]], check: 7 },
    Ref { name: "q_dtemp", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("bf", 100.0), ("rb", 50.0)], inst: &[("dtemp", 15.0)], v: &[3.0, 0.8, 0.0], temp: 27.0, tnom: 27.0, i: &[0.0312162451604104, 0.000312162451595054, -0.03152840761200548], g: &[&[1.15174771598656e-18, 0.729937533722187, -0.729937533722187], &[-1.899883406935641e-20, 0.00729937533722187, -0.00729937533722187], &[-1.132748881917207e-18, -0.7372369090594089, 0.737236909059409]], c: &[&[-0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0]], check: 7 },
    Ref { name: "q_rbm_noirb", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("bf", 100.0), ("rb", 200.0), ("rbm", 40.0), ("vaf", 40.0)], inst: &[], v: &[3.0, 1.0, 0.0], temp: 27.0, tnom: 27.0, i: &[0.0865497702354507, 0.000820934951335397, -0.08737070518678625], g: &[], c: &[], check: 1 },
    Ref { name: "q_ise_mult", letter: 'q', kind: "npn", model: &[("is", 2e-15), ("bf", 100.0), ("ise", 100.0), ("isc", 50.0)], inst: &[], v: &[3.0, 0.55, 0.0], temp: 27.0, tnom: 27.0, i: &[3.43565063648935e-06, 3.21224565099119e-07, -3.756875201588469e-06], g: &[&[1.55713602403041e-18, 0.000132830526134681, -0.0001328305261346823], &[-1.553262551333812e-18, 8.7223198820942e-06, -8.722319882092642e-06], &[-3.873472696593047e-21, -0.0001415528460167749, 0.000141552846016775]], c: &[&[-0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0]], check: 7 },
    Ref { name: "m_sat", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.00012), ("gamma", 0.4), ("phi", 0.65), ("lambda", 0.03)], inst: &[("w", 2e-05), ("l", 2e-06)], v: &[3.0, 2.0, 0.3, 0.0], temp: 27.0, tnom: 27.0, i: &[0.000564137578810709, -0.0, -0.0005641375787907091, -2e-14], g: &[&[1.56559920111205e-05, 0.00120979276508027, -0.001473692994587707, 0.000248244237496319], &[-0.0, -0.0, -0.0, -0.0], &[-1.565599201112051e-05, -0.001209792765080268, 0.00147369299458771, -0.000248244237496319], &[-0.0, -0.0, -0.0, -0.0]], c: &[&[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0]], check: 7 },
    Ref { name: "m_lin", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.00012), ("gamma", 0.4), ("phi", 0.65), ("lambda", 0.03)], inst: &[("w", 2e-05), ("l", 2e-06)], v: &[0.2, 2.5, 0.0, -0.5], temp: 27.0, tnom: 27.0, i: &[0.000384743838425259, -0.0, -0.0003847438384052592, -2e-14], g: &[&[0.00181447266638291, 0.00024144, -0.002100941458563222, 4.50287921803083e-05], &[-0.0, -0.0, -0.0, -0.0], &[-0.001814472666382913, -0.0002414400000000003, 0.00210094145856322, -4.502879218030832e-05], &[-0.0, -0.0, -0.0, -0.0]], c: &[&[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0]], check: 7 },
    Ref { name: "m_cut", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.00012), ("gamma", 0.4), ("phi", 0.65), ("lambda", 0.03)], inst: &[("w", 2e-05), ("l", 2e-06)], v: &[1.0, 0.3, 0.0, -1.0], temp: 27.0, tnom: 27.0, i: &[1e-14, -0.0, 1e-14, -2e-14], g: &[&[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0]], c: &[&[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0]], check: 7 },
    Ref { name: "m_rev", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.00012), ("gamma", 0.4), ("phi", 0.65), ("lambda", 0.03)], inst: &[("w", 2e-05), ("l", 2e-06)], v: &[0.0, 2.0, 1.5, 0.0], temp: 27.0, tnom: 27.0, i: &[-0.00105963, -0.0, 0.00105963000001, -1e-14], g: &[&[0.00206502284904128, -0.0016302, -3.042e-05, -0.0004044028490412794], &[-0.0, -0.0, -0.0, -0.0], &[-0.002065022848654656, 0.0016302, 3.042e-05, 0.000404402848654655], &[-3.866240899683827e-13, -0.0, -0.0, 3.86624089968383e-13]], c: &[&[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0]], check: 7 },
    Ref { name: "m_rev_lin", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.00012), ("gamma", 0.4), ("phi", 0.65), ("lambda", 0.03)], inst: &[("w", 2e-05), ("l", 2e-06)], v: &[0.0, 2.8, 0.4, -0.3], temp: 27.0, tnom: 27.0, i: &[-0.0008902127801051645, -0.0, 0.000890212780125165, -2e-14], g: &[&[0.0025944775060701, -0.00048576, -0.002009041657208321, -9.96758488617769e-05], &[-0.0, -0.0, -0.0, -0.0], &[-0.002594477506070098, 0.00048576, 0.00200904165720832, 9.96758488617769e-05], &[-0.0, -0.0, -0.0, -0.0]], c: &[&[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0]], check: 7 },
    Ref { name: "m_bulkfwd", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.00012), ("gamma", 0.4), ("phi", 0.65), ("lambda", 0.03), ("is", 1e-14)], inst: &[("w", 2e-05), ("l", 2e-06)], v: &[1.0, 2.0, 0.0, 0.7], temp: 27.0, tnom: 27.0, i: &[0.00120342970474317, -0.0, -0.006873776476155432, 0.00567034677141229], g: &[], c: &[], check: 1 },
    Ref { name: "m_bulkfwd_pos", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.00012), ("gamma", 0.4), ("phi", 0.65), ("lambda", 0.03), ("is", 1e-14)], inst: &[("w", 2e-05), ("l", 2e-06)], v: &[1.0, 2.0, 0.0, 0.2], temp: 27.0, tnom: 27.0, i: &[0.0010501227727909, -0.0, -0.001050122795583473, 2.27925680278171e-11], g: &[], c: &[], check: 1 },
    Ref { name: "m_caps_sat", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.0001), ("gamma", 0.0), ("phi", 0.65), ("lambda", 0.03), ("cgso", 1e-10), ("cgdo", 2e-10), ("cgbo", 3e-10), ("cj", 0.0001), ("cjsw", 2e-10), ("mj", 0.45), ("mjsw", 0.33), ("pb", 0.8), ("tox", 2e-08), ("rd", 20.0), ("rs", 10.0)], inst: &[("w", 2e-05), ("l", 2e-06), ("ad", 2e-10), ("as", 3e-10), ("pd", 4e-05), ("ps", 5e-05)], v: &[3.0, 2.0, 0.0, 0.0], temp: 27.0, tnom: 27.0, i: &[0.000907554253532478, -0.0, -0.000907554253519518, -1.295933408686801e-14], g: &[&[2.46324713135682e-05, 0.00138553286641153, -0.001410165337721255, -3.838600898858831e-15], &[-5.968619203604197e-22, 8.91955558190898e-21, -1.625102189663611e-20, 7.92832823508755e-21], &[-2.463247131349571e-05, -0.001385532866407759, 0.00141016533798963, -2.683705201205382e-13], &[-6.705401158277817e-17, -3.771538758991736e-15, -2.683705203204943e-13, 2.72209113091069e-13]], c: &[&[1.8714844700487373e-14, -5.1771827114073284e-15, 1.7494724955175698e-15, -1.5287134484597673e-14], &[-4.009863313799483e-15, 5.2087123404264395e-14, -4.747726009033568e-14, -6.000000001292373e-16], &[3.055941732990208e-17, -4.6166607921105483e-14, 8.539284822535978e-14, -3.9256799721584244e-14], &[-1.4735540804017846e-14, -7.433327717515771e-16, -3.9665060630541737e-14, 5.5143934206311144e-14]], check: 7 },
    Ref { name: "m_caps_lin", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.0001), ("gamma", 0.0), ("phi", 0.65), ("lambda", 0.03), ("cgso", 1e-10), ("cgdo", 2e-10), ("cgbo", 3e-10), ("cj", 0.0001), ("cjsw", 2e-10), ("mj", 0.45), ("mjsw", 0.33), ("pb", 0.8), ("tox", 2e-08), ("rd", 20.0), ("rs", 10.0)], inst: &[("w", 2e-05), ("l", 2e-06), ("ad", 2e-10), ("as", 3e-10), ("pd", 4e-05), ("ps", 5e-05)], v: &[0.3, 2.0, 0.0, 0.0], temp: 27.0, tnom: 27.0, i: &[0.000336773105937164, -0.0, -0.0003367731059259445, -1.122084205167884e-14], g: &[&[0.000992084311989806, 0.000282887697345637, -0.001274972009331114, -4.327564880286662e-15], &[-1.645135625196428e-20, 1.60381228395553e-20, -1.266037508454259e-20, 1.30736084969516e-20], &[-0.000992084311986438, -0.0002828876973446765, 0.00127497200966621, -3.350958545090407e-13], &[-3.367377765879518e-15, -9.601739331968052e-16, -3.350958546166425e-13, 3.39423406315719e-13]], c: &[&[5.769690124412041e-14, -3.557883129711183e-14, 2.4973618702118293e-15, -2.4615431817220378e-14], &[-3.5137678314733644e-14, 7.538777348220511e-14, -3.965009516733688e-14, -6.000000001345816e-16], &[1.9432532750974488e-15, -3.9235135268624857e-14, 7.720027452476963e-14, -3.9908392531242255e-14], &[-2.450247620448419e-14, -5.738069164684144e-16, -4.0047541227644606e-14, 6.512382434859718e-14]], check: 11 },
    Ref { name: "m_caps_lin2", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.0001), ("gamma", 0.0), ("phi", 0.65), ("lambda", 0.03), ("cgso", 1e-10), ("cgdo", 2e-10), ("cgbo", 3e-10), ("cj", 0.0001), ("cjsw", 2e-10), ("mj", 0.45), ("mjsw", 0.33), ("pb", 0.8), ("tox", 2e-08), ("rd", 20.0), ("rs", 10.0)], inst: &[("w", 2e-05), ("l", 2e-06), ("ad", 2e-10), ("as", 3e-10), ("pd", 4e-05), ("ps", 5e-05)], v: &[0.9, 2.0, 0.0, -1.0], temp: 27.0, tnom: 27.0, i: &[0.000768472508530557, -0.0, -0.0007684725085105531, -2e-14], g: &[&[0.000438901319076937, 0.000880243942971785, -0.001319145262048716, -5.575674191122757e-21], &[-7.584636400260765e-21, 1.25535555586969e-20, -1.322789987054293e-20, 8.25898071210683e-21], &[-0.0004389013190769314, -0.0008802439429717846, 0.00131914526204871, -8.1511403885882e-21], &[-5.424188305920048e-21, 8.28828386668598e-21, -8.331929428370055e-21, 5.46783386760412e-21]], c: &[&[3.993215730902519e-14, -2.47646372061175e-14, 2.0227389023626554e-15, -1.7190259005270264e-14], &[-2.3665141691298926e-14, 6.960984005542796e-14, -4.5344698364129055e-14, -6e-16], &[6.729984922330778e-16, -4.429360976748725e-14, 7.182354187898162e-14, -2.8202930603727414e-14], &[-1.694001410995926e-14, -5.51593081823247e-16, -2.85015824172152e-14, 4.5993189608997673e-14]], check: 11 },
    Ref { name: "m_caps_cut", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.0001), ("gamma", 0.0), ("phi", 0.65), ("lambda", 0.03), ("cgso", 1e-10), ("cgdo", 2e-10), ("cgbo", 3e-10), ("cj", 0.0001), ("cjsw", 2e-10), ("mj", 0.45), ("mjsw", 0.33), ("pb", 0.8), ("tox", 2e-08), ("rd", 20.0), ("rs", 10.0)], inst: &[("w", 2e-05), ("l", 2e-06), ("ad", 2e-10), ("as", 3e-10), ("pd", 4e-05), ("ps", 5e-05)], v: &[1.0, 0.2, 0.0, 0.0], temp: 27.0, tnom: 27.0, i: &[9.99894611553032e-15, -0.0, 9.23042321418945e-45, -1e-14], g: &[&[-0.0, -7.581982020220947e-22, -0.0, -3.792266871947889e-21], &[-7.581982020220947e-22, 1.42122303375626e-22, -3.316187078740383e-22, 9.47694606520507e-22], &[-0.0, -3.316187078740383e-22, 3.86621290537903e-13, -3.866240965992622e-13], &[-3.79226687194789e-21, 9.47694606520507e-22, -3.866240965992621e-13, 3.86624099443834e-13]], c: &[&[2.4006731020115958e-14, -4e-15, -0.0, -2.0006731020115918e-14], &[-4e-15, 5.972528922599993e-14, -1.9999999999922677e-15, -5.372528922600771e-14], &[-0.0, -1.9999999999922677e-15, 4.199999999967522e-14, -3.9999999999682966e-14], &[-2.0006731020115918e-14, -5.372528922600771e-14, -3.9999999999682966e-14, 1.1373202024580656e-13]], check: 11 },
    Ref { name: "m_caps_dep", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.0001), ("gamma", 0.0), ("phi", 0.65), ("lambda", 0.03), ("cgso", 1e-10), ("cgdo", 2e-10), ("cgbo", 3e-10), ("cj", 0.0001), ("cjsw", 2e-10), ("mj", 0.45), ("mjsw", 0.33), ("pb", 0.8), ("tox", 2e-08), ("rd", 20.0), ("rs", 10.0)], inst: &[("w", 2e-05), ("l", 2e-06), ("ad", 2e-10), ("as", 3e-10), ("pd", 4e-05), ("ps", 5e-05)], v: &[1.0, 0.55, 0.0, 0.0], temp: 27.0, tnom: 27.0, i: &[9.99894611553032e-15, -0.0, 9.23042321418945e-45, -1e-14], g: &[&[-0.0, -7.581982020220947e-22, -0.0, -3.792266871947889e-21], &[-7.581982020220947e-22, 2.96009425905175e-21, -7.064555056552754e-21, 4.8626589995231e-21], &[-0.0, -7.064555056552754e-21, 3.86621290537903e-13, -3.866241005142266e-13], &[-3.79226687194789e-21, 4.8626589995231e-21, -3.866241005142265e-13, 3.86624099443834e-13]], c: &[&[2.4006731020115958e-14, -4e-15, -0.0, -2.0006731020115918e-14], &[-4e-15, 4.7329388406600003e-14, -2.679180163869642e-14, -1.6537586767903576e-14], &[-0.0, -2.679180163869642e-14, 6.679180163828345e-14, -3.999999999958713e-14], &[-2.0006731020115918e-14, -1.6537586767903576e-14, -3.999999999958711e-14, 7.654431778760662e-14]], check: 11 },
    Ref { name: "m_caps_acc", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.0001), ("gamma", 0.0), ("phi", 0.65), ("lambda", 0.03), ("cgso", 1e-10), ("cgdo", 2e-10), ("cgbo", 3e-10), ("cj", 0.0001), ("cjsw", 2e-10), ("mj", 0.45), ("mjsw", 0.33), ("pb", 0.8), ("tox", 2e-08), ("rd", 20.0), ("rs", 10.0)], inst: &[("w", 2e-05), ("l", 2e-06), ("ad", 2e-10), ("as", 3e-10), ("pd", 4e-05), ("ps", 5e-05)], v: &[1.0, -1.5, 0.0, 0.0], temp: 27.0, tnom: 27.0, i: &[9.99894611553032e-15, -0.0, 9.23042321418945e-45, -1e-14], g: &[&[-0.0, -7.581982020220947e-22, -0.0, -3.792266871947888e-21], &[-7.581982020220947e-22, 1.42122303375626e-22, -3.316187078740383e-22, 9.47694606520507e-22], &[-0.0, -3.316187078740383e-22, 3.86621290537903e-13, -3.866240965992622e-13], &[-3.792266871947889e-21, 9.47694606520507e-22, -3.866240965992621e-13, 3.86624099443834e-13]], c: &[&[2.4006731020115958e-14, -4e-15, -0.0, -2.0006731020115918e-14], &[-4e-15, 7.566287599379996e-14, -1.9999999999922677e-15, -6.966287599380773e-14], &[-0.0, -1.9999999999922677e-15, 4.199999999967522e-14, -3.9999999999682966e-14], &[-2.0006731020115918e-14, -6.966287599380773e-14, -3.9999999999682966e-14, 1.296696070136066e-13]], check: 11 },
    Ref { name: "m_caps_rev", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.0001), ("gamma", 0.0), ("phi", 0.65), ("lambda", 0.03), ("cgso", 1e-10), ("cgdo", 2e-10), ("cgbo", 3e-10), ("cj", 0.0001), ("cjsw", 2e-10), ("mj", 0.45), ("mjsw", 0.33), ("pb", 0.8), ("tox", 2e-08), ("rd", 20.0), ("rs", 10.0)], inst: &[("w", 2e-05), ("l", 2e-06), ("ad", 2e-10), ("as", 3e-10), ("pd", 4e-05), ("ps", 5e-05)], v: &[0.0, 2.0, 1.5, 0.0], temp: 27.0, tnom: 27.0, i: &[-0.0008591986021164978, -0.0, 0.000859198602131322, -1.485404310351981e-14], g: &[&[0.00132768189803085, -0.0013036590300345, -2.402286780267139e-05, -1.936721249346918e-13], &[-2.914630779493408e-20, 1.84960638092803e-20, -2.360175443921907e-22, 1.08862615300459e-20], &[-0.001327681897837172, 0.00130365903003969, 2.40228678027588e-05, -5.282984776240763e-15], &[-1.936721251721826e-13, -5.18738138670882e-15, -9.559226577955578e-17, 1.98955098824671e-13]], c: &[&[7.371907303139978e-14, -4.673917067593415e-14, 4.304973089759914e-17, -2.7022952086363277e-14], &[-4.873967601154204e-14, 5.1363238561671766e-14, -2.0235625499357765e-15, -6.000000001939402e-16], &[2.3792475107051176e-15, -3.636132350149021e-15, 2.773768012309647e-14, -2.6480795283652584e-14], &[-2.7358644530562905e-14, -9.879355355885907e-16, -2.575716730405831e-14, 5.410374737020973e-14]], check: 7 },
    Ref { name: "m_caps_rev_lin", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.0001), ("gamma", 0.0), ("phi", 0.65), ("lambda", 0.03), ("cgso", 1e-10), ("cgdo", 2e-10), ("cgbo", 3e-10), ("cj", 0.0001), ("cjsw", 2e-10), ("mj", 0.45), ("mjsw", 0.33), ("pb", 0.8), ("tox", 2e-08), ("rd", 20.0), ("rs", 10.0)], inst: &[("w", 2e-05), ("l", 2e-06), ("ad", 2e-10), ("as", 3e-10), ("pd", 4e-05), ("ps", 5e-05)], v: &[0.0, 2.2, 0.3, 0.0], temp: 27.0, tnom: 27.0, i: &[-0.0003919223067013085, -0.0, 0.000391922306713921, -1.261440203688095e-14], g: &[&[0.00145475718588632, -0.0002788571168983868, -0.001175900068710706, -2.772370506575655e-13], &[-2.130486539347668e-20, 1.74857296836183e-20, -9.798641248215124e-21, 1.36177769580735e-20], &[-0.001454757185609093, 0.000278857116899979, 0.00117590006871741, -8.307983052336664e-15], &[-2.772370507353816e-13, -1.592511588083399e-15, -6.715457768660139e-15, 2.85545020092125e-13]], c: &[&[6.481736220040401e-14, -3.9701307014103074e-14, 2.371463090893209e-15, -2.7487518277194085e-14], &[-4.0165946034510795e-14, 7.526649664343636e-14, -3.450055060869614e-14, -6.000000002293837e-16], &[2.933840267282415e-15, -3.4907399470560416e-14, 6.742232714896959e-14, -3.544876794569167e-14], &[-2.7585256433175584e-14, -6.577901587728273e-16, -3.529323963116673e-14, 6.353628622311517e-14]], check: 11 },
    Ref { name: "m_caps_fwdjn", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.0001), ("gamma", 0.0), ("phi", 0.65), ("lambda", 0.03), ("cgso", 1e-10), ("cgdo", 2e-10), ("cgbo", 3e-10), ("cj", 0.0001), ("cjsw", 2e-10), ("mj", 0.45), ("mjsw", 0.33), ("pb", 0.8), ("tox", 2e-08), ("rd", 20.0), ("rs", 10.0)], inst: &[("w", 2e-05), ("l", 2e-06), ("ad", 2e-10), ("as", 3e-10), ("pd", 4e-05), ("ps", 5e-05)], v: &[0.5, 2.0, 0.0, 0.8], temp: 27.0, tnom: 27.0, i: &[0.000411028058605444, -0.0, -0.008943181810593278, 0.00853215375198779], g: &[&[0.000814352148122741, 0.000399422265875234, -0.0002823428985945389, -0.0009314315154034397], &[-1.738912007614068e-20, 1.04114860351853e-20, -1.084449279911444e-21, 8.06208332086679e-21], &[-0.000189426677884195, -9.291632828304906e-05, 0.0768030262777729, -0.07652068327160566], &[-0.00062492547023855, -0.0003065059375921845, -0.07652068337917838, 0.0774521147870091]], c: &[&[6.558610487102407e-14, -3.35878426438738e-14, 4.496763434748582e-16, -3.2447938570625094e-14], &[-3.301775318007805e-14, 7.497817855511722e-14, -9.621523859193812e-15, -3.233890151584526e-14], &[3.0169236163392534e-16, -9.537260028910218e-15, 6.0148623248903985e-15, 3.220705342385886e-15], &[-3.28700440525799e-14, -3.1853075882333116e-14, 3.156985190828536e-15, 6.156613474408444e-14]], check: 11 },
    Ref { name: "m_caps_body", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.0001), ("gamma", 0.4), ("phi", 0.65), ("lambda", 0.03), ("cgso", 1e-10), ("cgdo", 2e-10), ("cgbo", 3e-10), ("cj", 0.0001), ("cjsw", 2e-10), ("mj", 0.45), ("mjsw", 0.33), ("pb", 0.8), ("tox", 2e-08), ("rd", 20.0), ("rs", 10.0)], inst: &[("w", 2e-05), ("l", 2e-06), ("ad", 2e-10), ("as", 3e-10), ("pd", 4e-05), ("ps", 5e-05)], v: &[3.0, 2.0, 0.0, 0.0], temp: 27.0, tnom: 27.0, i: &[0.000904458893252608, -0.0, -0.0009044588932396614, -1.295090319055644e-14], g: &[&[2.44656662419795e-05, 0.00137850847712282, -0.001742585369272136, 0.000339611225907333], &[-5.968121558044211e-22, 8.89601581692727e-21, -1.615498308681621e-20, 7.85577942569336e-21], &[-2.446566624191515e-05, -0.001378508477119064, 0.00174258536953993, -0.0003396112261789427], &[-6.667970092553059e-17, -3.756911106513033e-15, -2.677859213363642e-13, 2.71609512143803e-13]], c: &[&[1.8714939997853554e-14, -5.33032661054118e-15, 2.1567984489179204e-15, -1.5541411836230268e-14], &[-4.009796521850621e-15, 5.20899361044163e-14, -4.734415273611666e-14, -7.359868464489834e-16], &[3.028116265221873e-17, -4.601699184166509e-14, 8.481865127658772e-14, -3.8831940597574866e-14], &[-1.473542463865512e-14, -7.42617652209982e-16, -3.963129698938904e-14, 5.5109339280254193e-14]], check: 11 },
    Ref { name: "m_pmos", letter: 'm', kind: "pmos", model: &[("level", 1.0), ("vto", -0.8), ("kp", 5e-05), ("lambda", 0.02), ("rd", 20.0), ("rs", 10.0), ("gamma", 0.3), ("phi", 0.7)], inst: &[("w", 4e-05), ("l", 2e-06), ("m", 2.0)], v: &[0.0, 1.0, 3.0, 3.0], temp: 27.0, tnom: 27.0, i: &[-0.001503302222292539, -0.0, 0.00150330222226747, 2.50438012390728e-14], g: &[&[2.79487343039231e-05, 0.00248611131384726, -0.002957406808543267, 0.000443346760392097], &[-0.0, -0.0, -0.0, -0.0], &[-2.794873430382964e-05, -0.002486111313840073, 0.00295740680911294, -0.0004433467609690576], &[-8.080575422854605e-17, -7.1878782640773e-15, -5.696921794328443e-13, 5.7696086345115e-13]], c: &[&[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0]], check: 7 },
    Ref { name: "m_pmos_rev", letter: 'm', kind: "pmos", model: &[("level", 1.0), ("vto", -0.8), ("kp", 5e-05), ("lambda", 0.02)], inst: &[("w", 4e-05), ("l", 2e-06)], v: &[3.0, 1.0, 0.0, 3.0], temp: 27.0, tnom: 27.0, i: &[0.0007632, -0.0, -0.0007632000000100001, 9.99999999999996e-15], g: &[&[0.00128640000038662, -0.001272, -1.44e-05, -3.866240899683827e-13], &[-0.0, -0.0, -0.0, -0.0], &[-0.0012864, 0.001272, 1.44e-05, -0.0], &[-3.866240899683827e-13, -0.0, -0.0, 3.86624089968383e-13]], c: &[&[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0]], check: 7 },
    Ref { name: "m_pmos_caps", letter: 'm', kind: "pmos", model: &[("level", 1.0), ("vto", -0.8), ("kp", 0.0001), ("gamma", 0.0), ("phi", 0.65), ("lambda", 0.03), ("cgso", 1e-10), ("cgdo", 2e-10), ("cgbo", 3e-10), ("cj", 0.0001), ("cjsw", 2e-10), ("mj", 0.45), ("mjsw", 0.33), ("pb", 0.8), ("tox", 2e-08), ("rd", 20.0), ("rs", 10.0)], inst: &[("w", 2e-05), ("l", 2e-06), ("ad", 2e-10), ("as", 3e-10), ("pd", 4e-05), ("ps", 5e-05)], v: &[0.5, 0.0, 3.0, 3.0], temp: 27.0, tnom: 27.0, i: &[-0.002536460751108739, -0.0, 0.00253646075109248, 1.6249353356578e-14], g: &[&[6.91746923226835e-05, 0.00227486046627519, -0.002344035158594475, -3.399065638819691e-15], &[-6.36303530873002e-22, 8.71915194665034e-21, -1.592294508270371e-20, 7.84009666692637e-21], &[-6.917469232258339e-05, -0.002274860466271891, 0.00234403515873607, -1.416099847975275e-13], &[-1.003119973533676e-16, -3.298745449904336e-15, -1.416099851489928e-13, 1.4500904259625e-13]], c: &[&[1.9628851824595237e-14, -5.968146745377884e-15, 2.924857324895771e-15, -1.6585562404113183e-14], &[-4.0276988731125286e-15, 5.173101958194097e-14, -4.7103320708760175e-14, -6.000000000683041e-16], &[8.631530324760068e-17, -4.4978259302395255e-14, 8.346732335955906e-14, -3.8575379360411416e-14], &[-1.5687468254730364e-14, -7.846135341678942e-16, -3.9288859975694646e-14, 5.576094176459295e-14]], check: 7 },
    Ref { name: "m_temp", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.00012), ("gamma", 0.4), ("phi", 0.65), ("lambda", 0.03), ("tnom", 30.0), ("cj", 0.0001), ("pb", 0.9), ("tox", 1e-08), ("rd", 15.0), ("rs", 15.0)], inst: &[("w", 2e-05), ("l", 2e-06), ("ad", 1e-10), ("as", 1e-10), ("pd", 1e-05), ("ps", 1e-05)], v: &[2.0, 1.8, 0.0, -1.0], temp: 85.0, tnom: 27.0, i: &[0.000464584339221946, -0.0, -0.0004645843159558367, -2.326611558693034e-11], g: &[&[1.29326548173464e-05, 0.000943052819859368, -0.001107893402738556, 0.000151907928061827], &[-1.083012350265697e-23, 4.86267129143608e-20, -5.227855002258604e-20, 3.66266723172792e-21], &[-1.293265481736103e-05, -0.000943052819859368, 0.00110789340273855, -0.0001519079280618273], &[-1.424183592997095e-22, 3.7713136966115e-21, -4.054736806539086e-21, 4.25841469227297e-22]], c: &[&[4.8889833062075735e-15, -1.5761478717382183e-15, 1.7014112778711255e-15, -5.01424671234047e-15], &[-1.7863326718440502e-17, 9.078123585932891e-14, -9.055354856464636e-14, -2.098239679641814e-16], &[1.9860904221184105e-17, -8.917446671279464e-14, 9.587141592302616e-14, -6.716810114452677e-15], &[-4.890980883710314e-15, -3.062127479611233e-17, -7.0192786362509056e-15, 1.194088079475732e-14]], check: 11 },
    Ref { name: "m_nsub", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("nsub", 1e+16), ("tox", 1e-07), ("nss", 10000000000.0), ("tpg", 1.0), ("ld", 1e-07), ("u0", 500.0), ("lambda", 0.02)], inst: &[("w", 1e-05), ("l", 2e-06)], v: &[2.0, 2.5, 0.0, -0.5], temp: 27.0, tnom: 27.0, i: &[4.33204985664363e-05, -0.0, -4.332049854643626e-05, -2e-14], g: &[&[8.33086510700697e-07, 9.29682106448886e-05, -0.0001647364787640415, 7.09351816084522e-05], &[-0.0, -0.0, -0.0, -0.0], &[-8.33086510700697e-07, -9.296821064488864e-05, 0.000164736478764042, -7.093518160845216e-05], &[-0.0, -0.0, -0.0, -0.0]], c: &[&[-0.0, -0.0, -0.0, -0.0], &[-0.0, 4.143772559628e-15, -4.143772559628e-15, -0.0], &[-0.0, -4.143772559628e-15, 4.143772559628e-15, -0.0], &[-0.0, -0.0, -0.0, -0.0]], check: 11 },
    Ref { name: "m_nsub_tpg", letter: 'm', kind: "pmos", model: &[("level", 1.0), ("nsub", 5000000000000000.0), ("tox", 1.5e-07), ("tpg", -1.0), ("u0", 250.0)], inst: &[("w", 1e-05), ("l", 2e-06)], v: &[0.0, -2.0, 3.0, 3.0], temp: 27.0, tnom: 27.0, i: &[-0.0001029855274706913, -0.0, 0.000102985527460691, 9.99999999999996e-15], g: &[&[-0.0, 7.69874270696943e-05, -0.000160865859050567, 8.38784319808726e-05], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -7.698742706969433e-05, 0.000160865859437191, -8.387843236749672e-05], &[-0.0, -0.0, -3.866240899683827e-13, 3.86624089968383e-13]], c: &[&[-0.0, -0.0, -0.0, -0.0], &[-0.0, 3.069461155280004e-15, -3.069461155280001e-15, -0.0], &[-0.0, -3.069461155280001e-15, 3.069461155280004e-15, -0.0], &[-0.0, -0.0, -0.0, -0.0]], check: 11 },
    Ref { name: "m_rsh", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.5), ("kp", 0.0002), ("rsh", 30.0)], inst: &[("w", 1e-05), ("l", 1e-06), ("nrd", 2.0), ("nrs", 3.0)], v: &[2.0, 2.0, 0.0, 0.0], temp: 27.0, tnom: 27.0, i: &[0.0017921379877227, -0.0, -0.001792137987702704, -2e-14], g: &[&[-0.0, 0.00215752262194116, -0.002157522621941161, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.002157522621941161, 0.00215752262194116, -0.0], &[-0.0, -0.0, -0.0, -0.0]], c: &[&[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0]], check: 7 },
    Ref { name: "m_cbdcbs", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.5), ("kp", 0.0002), ("cbd", 1e-13), ("cbs", 2e-13), ("pb", 0.7), ("mj", 0.4), ("fc", 0.4)], inst: &[("w", 1e-05), ("l", 1e-06)], v: &[1.0, 1.5, 0.0, 0.0], temp: 27.0, tnom: 27.0, i: &[0.00100000000001, -0.0, -0.001, -1e-14], g: &[&[-0.0, 0.002, -0.002, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.002, 0.00200000000038662, -3.866240899683827e-13], &[-0.0, -0.0, -3.866240899683827e-13, 3.86624089968383e-13]], c: &[&[7.012286431568122e-14, -0.0, -0.0, -7.012286431568122e-14], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, 2.0000000000000044e-13, -1.9999999999999993e-13], &[-7.012286431568122e-14, -0.0, -1.9999999999999993e-13, 2.701228643156807e-13]], check: 7 },
    Ref { name: "m_dtemp", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.5), ("kp", 0.0002)], inst: &[("w", 1e-05), ("l", 1e-06), ("dtemp", 20.0)], v: &[1.0, 1.5, 0.0, 0.0], temp: 27.0, tnom: 27.0, i: &[0.000943776166343981, -0.0, -0.0009437761661637819, -1.801990983777689e-13], g: &[&[3.60031641343516e-05, 0.00181554600405886, -0.001851549168193212, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-3.600316413435165e-05, -0.001815546004058861, 0.00185154917472491, -6.531702053378702e-12], &[-0.0, -0.0, -6.531702053378702e-12, 6.5317020533787e-12]], c: &[&[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0]], check: 7 },
    Ref { name: "m_jsdens", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.5), ("kp", 0.0002), ("js", 0.0001)], inst: &[("w", 1e-05), ("l", 1e-06), ("ad", 1e-10), ("as", 2e-10)], v: &[1.0, 1.5, 0.0, 0.6], temp: 27.0, tnom: 27.0, i: &[0.00100000000001, -0.0, -0.001237439257917415, 0.000237439257907415], g: &[&[-0.0, 0.002, -0.002, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.002, 0.0111799737022821, -0.0091799737022821], &[-0.0, -0.0, -0.0091799737022821, 0.0091799737022821]], c: &[&[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0, -0.0]], check: 7 },
    Ref { name: "j_sat", letter: 'j', kind: "njf", model: &[("vto", -2.0), ("beta", 0.001), ("lambda", 0.02), ("cgs", 5e-12), ("cgd", 2e-12), ("pb", 0.8), ("is", 1e-14), ("rd", 30.0), ("rs", 20.0), ("fc", 0.45)], inst: &[], v: &[6.0, -0.5, 0.0], temp: 27.0, tnom: 27.0, i: &[0.00235898983987495, -1.999857933699098e-14, -0.00235898983985497], g: &[&[3.95607867104547e-05, 0.00304337436417256, -0.003082935150883012], &[-5.349136830653972e-18, 1.18105100744537e-16, -1.127559639138828e-16], &[-3.956078671044991e-05, -0.003043374364172675, 0.00308293515088311]], c: &[&[6.639271977010653e-13, -9.483124015312987e-13, 2.8438520383023273e-13], &[-6.675764805570847e-13, 4.344566128580485e-12, -3.676989648023396e-12], &[3.649282856018978e-15, -3.396253727049182e-12, 3.3926044441931554e-12]], check: 7 },
    Ref { name: "j_lin", letter: 'j', kind: "njf", model: &[("vto", -2.0), ("beta", 0.001), ("lambda", 0.02), ("cgs", 5e-12), ("cgd", 2e-12), ("pb", 0.8), ("is", 1e-14), ("rd", 30.0), ("rs", 20.0), ("fc", 0.45)], inst: &[], v: &[0.4, -0.5, 0.0], temp: 27.0, tnom: 27.0, i: &[0.000929033292959149, -1.999798147265533e-14, -0.0009290332929391518], g: &[&[0.00202892083944992, 0.000630872313800442, -0.002659793153250371], &[-2.868496341695128e-17, 1.50393272514086e-16, -1.217083090971352e-16], &[-0.002028920839449901, -0.0006308723138005918, 0.0026597931532505]], c: &[&[1.2285020907985926e-12, -1.52832313827923e-12, 2.9982104748063674e-13], &[-1.4572090376511257e-12, 5.2550069122286945e-12, -3.797797874577564e-12], &[2.287069468525317e-13, -3.726683773949459e-12, 3.49797682709693e-12]], check: 7 },
    Ref { name: "j_cut", letter: 'j', kind: "njf", model: &[("vto", -2.0), ("beta", 0.001), ("lambda", 0.02), ("cgs", 5e-12), ("cgd", 2e-12), ("pb", 0.8), ("is", 1e-14), ("rd", 30.0), ("rs", 20.0), ("fc", 0.45)], inst: &[], v: &[3.0, -2.5, 0.0], temp: 27.0, tnom: 27.0, i: &[1.0019762797242e-14, -1.999998371540809e-14, 9.99998511346715e-15], g: &[&[6.93889390390723e-18, -6.016521450713245e-18, -0.0], &[-6.016521450713245e-18, 5.38870126893571e-17, -4.787049123864382e-17], &[-0.0, -4.787049123864382e-17, 4.85722573273506e-17]], c: &[&[7.126966450998147e-13, -7.126966450998153e-13, -0.0], &[-7.126966450998153e-13, 3.174526464686536e-12, -2.4618298195867262e-12], &[-0.0, -2.4618298195867262e-12, 2.461829819586728e-12]], check: 7 },
    Ref { name: "j_rev", letter: 'j', kind: "njf", model: &[("vto", -2.0), ("beta", 0.001), ("lambda", 0.02), ("cgs", 5e-12), ("cgd", 2e-12), ("pb", 0.8), ("is", 1e-14), ("rd", 30.0), ("rs", 20.0), ("fc", 0.45)], inst: &[], v: &[-0.4, -0.5, 0.0], temp: 27.0, tnom: 27.0, i: &[-0.001165751657299267, -1.990325559812226e-14, 0.00116575165731917], g: &[&[0.00321544393742717, -0.0005855268678082116, -0.002629917069618952], &[-1.946589898451192e-15, 2.24395427341322e-15, -2.973643749620308e-16], &[-0.003215443937425216, 0.000585526867805967, 0.00262991706961925]], c: &[&[1.5237016244418387e-12, -1.8528162405435594e-12, 3.2911461610172047e-13], &[-1.926090585404641e-12, 5.821845030679544e-12, -3.895754445274903e-12], &[4.0238896096280234e-13, -3.969028790135984e-12, 3.566639829173174e-12]], check: 7 },
    Ref { name: "j_rev_sat", letter: 'j', kind: "njf", model: &[("vto", -2.0), ("beta", 0.001), ("lambda", 0.02), ("cgs", 5e-12), ("cgd", 2e-12), ("pb", 0.8), ("is", 1e-14), ("rd", 30.0), ("rs", 20.0), ("fc", 0.45)], inst: &[], v: &[-4.0, -0.2, 0.0], temp: 27.0, tnom: 27.0, i: &[-0.100888158999042, 0.0966735830243155, 0.00421457597472702], g: &[&[0.0330390989386234, -0.03300702459948217, -3.207433914126079e-05], &[-0.03299221085194027, 0.0365886746879567, -0.003596463836016026], &[-4.688808668316198e-05, -0.003581650088474123, 0.00362853817515728]], c: &[&[3.116368861636559e-16, -3.125686400189871e-15, 2.81404951402622e-15], &[-4.425373944416413e-15, 4.0269846157667375e-12, -4.022559241822316e-12], &[4.113737058252741e-15, -4.023858929366541e-12, 4.019745192308285e-12]], check: 7 },
    Ref { name: "j_gatefwd", letter: 'j', kind: "njf", model: &[("vto", -2.0), ("beta", 0.001), ("lambda", 0.02), ("cgs", 5e-12), ("cgd", 2e-12), ("pb", 0.8), ("is", 1e-14), ("rd", 30.0), ("rs", 20.0), ("fc", 0.45)], inst: &[], v: &[3.0, 0.55, 0.0], temp: 27.0, tnom: 27.0, i: &[0.0062018948381269, 1.41979923097517e-07, -0.006202036818049999], g: &[&[0.000106219745468726, 0.00461349833263492, -0.004719718078103645], &[-1.166013246869234e-08, 4.98224335626877e-06, -4.970583223800076e-06], &[-0.0001062080853362566, -0.004618480575991188, 0.00472468866132746]], c: &[&[1.0169121224680213e-12, -1.7806159355240986e-12, 7.637038130560773e-13], &[-1.034097792969187e-12, 7.740654752345184e-12, -6.706556959376001e-12], &[1.7185670501165707e-14, -5.9600388168210896e-12, 5.94285314631992e-12]], check: 7 },
    Ref { name: "j_b", letter: 'j', kind: "njf", model: &[("vto", -2.0), ("beta", 0.001), ("lambda", 0.02), ("cgs", 5e-12), ("cgd", 2e-12), ("pb", 0.8), ("is", 1e-14), ("rd", 30.0), ("rs", 20.0), ("fc", 0.45), ("b", 0.7)], inst: &[("area", 2.0), ("m", 3.0)], v: &[0.8, -0.3, 0.0], temp: 50.0, tnom: 27.0, i: &[0.0104020096891363, -2.544170056262294e-12, -0.01040200968659215], g: &[&[0.00903616645395139, 0.00871409196563702, -0.01775025841958841], &[-5.061300666161813e-16, 9.62906878942034e-15, -9.122938722804157e-15], &[-0.009036166453950886, -0.008714091965646646, 0.0177502584195975]], c: &[&[7.343187326057159e-12, -9.452199269732138e-12, 2.1090119436749804e-12], &[-8.41682707405016e-12, 3.330794552996992e-11, -2.4891118455919814e-11], &[1.0736397479930029e-12, -2.385574626023783e-11, 2.2782106512244818e-11]], check: 7 },
    Ref { name: "j_b_sat", letter: 'j', kind: "njf", model: &[("vto", -2.0), ("beta", 0.001), ("lambda", 0.02), ("cgs", 5e-12), ("cgd", 2e-12), ("pb", 0.8), ("is", 1e-14), ("rd", 30.0), ("rs", 20.0), ("fc", 0.45), ("b", 0.7)], inst: &[], v: &[5.0, -0.3, 0.0], temp: 50.0, tnom: 27.0, i: &[0.0026117168296545, -4.240570095781439e-13, -0.00261171682923042], g: &[&[4.43950122499676e-05, 0.00325439484439514, -0.003298789856645097], &[-7.605633916063293e-18, 1.25565306503393e-15, -1.248047431117865e-15], &[-4.439501224995018e-05, -0.003254394844396396, 0.00329878985664635]], c: &[&[7.322071267581661e-13, -1.0666215394589491e-12, 3.3441441270078296e-13], &[-7.367076656204723e-13, 4.778680584051492e-12, -4.041972918431025e-12], &[4.500538862305715e-15, -3.712059044592548e-12, 3.707558505730249e-12]], check: 7 },
    Ref { name: "j_pjf", letter: 'j', kind: "pjf", model: &[("vto", -1.8), ("beta", 0.0008), ("lambda", 0.02), ("cgs", 5e-12), ("cgd", 2e-12), ("pb", 0.8), ("is", 1e-14), ("rd", 30.0), ("rs", 20.0), ("fc", 0.45)], inst: &[], v: &[-4.0, 0.4, 0.0], temp: 27.0, tnom: 27.0, i: &[-0.001613840865950344, 1.99971176065285e-14, 0.00161384086593037], g: &[&[2.8540885590643e-05, 0.00225031617363057, -0.002278857059221218], &[-7.449819438711992e-18, 1.45396006122017e-16, -1.37946186683305e-16], &[-2.854088559063949e-05, -0.002250316173630716, 0.00227885705922136]], c: &[&[7.868978990015668e-13, -1.0159799295386508e-12, 2.2908203053708535e-13], &[-7.89766970581977e-13, 4.688696209544195e-12, -3.898929238962217e-12], &[2.869071580410887e-15, -3.672716280005542e-12, 3.66984720842513e-12]], check: 7 },
    Ref { name: "j_temp", letter: 'j', kind: "njf", model: &[("vto", -1.5), ("beta", 0.002), ("tcv", 0.002), ("bex", 1.5), ("xti", 3.0), ("eg", 1.12), ("tnom", 30.0), ("cgs", 3e-12), ("cgd", 1e-12)], inst: &[], v: &[3.0, -0.4, 0.0], temp: 80.0, tnom: 27.0, i: &[0.00362113691353755, -1.367833379643481e-11, -0.003621136899859217], g: &[&[5.81853613077821e-18, 0.00603522817782726, -0.00603522817782727], &[-5.818536130778213e-18, 3.03789407973012e-14, -3.037312226117042e-14], &[-0.0, -0.006035228177857644, 0.00603522817785764]], c: &[&[4.835130705800411e-13, -4.835130705800418e-13, -0.0], &[-4.835130705800418e-13, 3.0853113184773718e-12, -2.6017982478973245e-12], &[-0.0, -2.6017982478973245e-12, 2.6017982478973306e-12]], check: 7 },
    Ref { name: "j_temp2", letter: 'j', kind: "njf", model: &[("vto", -1.5), ("beta", 0.002), ("vtotc", -0.001), ("betatce", -0.4)], inst: &[], v: &[3.0, -0.4, 0.0], temp: 80.0, tnom: 27.0, i: &[0.00215315595513615, -1.253235151212024e-11, -0.002153155942603801], g: &[&[5.33105429082969e-18, 0.00373487588702189, -0.003734875887021899], &[-5.331054290829691e-18, 2.7833767643315e-14, -2.782843658902414e-14], &[-0.0, -0.003734875887049727, 0.00373487588704973]], c: &[&[-0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0]], check: 7 },
    Ref { name: "j_dtemp", letter: 'j', kind: "njf", model: &[("vto", -1.5), ("beta", 0.002)], inst: &[("dtemp", 10.0)], v: &[3.0, -0.4, 0.0], temp: 27.0, tnom: 27.0, i: &[0.0024200000000399, -7.977622911324379e-14, -0.002419999999960121], g: &[&[2.29853022531526e-20, 0.0044, -0.0044], &[-2.298530225315258e-20, 1.200076996451e-16, -1.199847143428472e-16], &[-0.0, -0.00440000000000012, 0.00440000000000012]], c: &[&[-0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0], &[-0.0, -0.0, -0.0]], check: 7 },
];

    struct NoiseRef {
        name: &'static str,
        letter: char,
        kind: &'static str,
        model: &'static [(&'static str, f64)],
        inst: &'static [(&'static str, f64)],
        v: &'static [f64],
        temp: f64,
        out: usize,
        rl: f64,
        f: f64,
        vo: f64,
        onoise: f64,
    }

    #[rustfmt::skip]
const NOISE_REFS: &[NoiseRef] = &[
    NoiseRef { name: "n_q", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("bf", 120.0), ("vaf", 60.0), ("var", 30.0), ("ikf", 0.005), ("ikr", 0.001), ("ise", 2e-14), ("ne", 1.6), ("isc", 1e-13), ("nc", 1.8), ("br", 3.0), ("nf", 1.01), ("nr", 1.02), ("rb", 80.0), ("rbm", 20.0), ("irb", 0.001), ("re", 2.0), ("rc", 15.0), ("cje", 2e-12), ("vje", 0.8), ("mje", 0.4), ("cjc", 1e-12), ("vjc", 0.6), ("mjc", 0.35), ("xcjc", 0.6), ("tf", 3e-10), ("xtf", 2.0), ("vtf", 3.0), ("itf", 0.01), ("tr", 5e-09), ("cjs", 3e-12), ("vjs", 0.5), ("mjs", 0.3), ("iss", 1e-15), ("fc", 0.55), ("kf", 1e-15), ("af", 1.2)], inst: &[], v: &[0.0, 0.72, 0.0, -2.0], temp: 27.0, out: 0, rl: 2000.0, f: 10.0, vo: 3.473412466959572, onoise: 7.029255853145632e-08 },
    NoiseRef { name: "n_q", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("bf", 120.0), ("vaf", 60.0), ("var", 30.0), ("ikf", 0.005), ("ikr", 0.001), ("ise", 2e-14), ("ne", 1.6), ("isc", 1e-13), ("nc", 1.8), ("br", 3.0), ("nf", 1.01), ("nr", 1.02), ("rb", 80.0), ("rbm", 20.0), ("irb", 0.001), ("re", 2.0), ("rc", 15.0), ("cje", 2e-12), ("vje", 0.8), ("mje", 0.4), ("cjc", 1e-12), ("vjc", 0.6), ("mjc", 0.35), ("xcjc", 0.6), ("tf", 3e-10), ("xtf", 2.0), ("vtf", 3.0), ("itf", 0.01), ("tr", 5e-09), ("cjs", 3e-12), ("vjs", 0.5), ("mjs", 0.3), ("iss", 1e-15), ("fc", 0.55), ("kf", 1e-15), ("af", 1.2)], inst: &[], v: &[0.0, 0.72, 0.0, -2.0], temp: 27.0, out: 0, rl: 2000.0, f: 100000.0, vo: 3.473412466959572, onoise: 6.21720430567265e-08 },
    NoiseRef { name: "n_q3", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("bf", 100.0), ("rb", 100.0), ("re", 3.0), ("rc", 20.0), ("vaf", 50.0)], inst: &[], v: &[0.0, 0.7, 0.0], temp: 50.0, out: 0, rl: 1000.0, f: 10.0, vo: 3.22024265132376, onoise: 7.101542382059691e-08 },
    NoiseRef { name: "n_q3", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("bf", 100.0), ("rb", 100.0), ("re", 3.0), ("rc", 20.0), ("vaf", 50.0)], inst: &[], v: &[0.0, 0.7, 0.0], temp: 50.0, out: 0, rl: 1000.0, f: 100000.0, vo: 3.22024265132376, onoise: 7.101542382059691e-08 },
    NoiseRef { name: "n_q_big_rb", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("bf", 100.0), ("rb", 800.0)], inst: &[], v: &[0.0, 0.74, 0.0], temp: 27.0, out: 0, rl: 3000.0, f: 10.0, vo: 0.2080988784787254, onoise: 1.649284810985846e-07 },
    NoiseRef { name: "n_q_big_rb", letter: 'q', kind: "npn", model: &[("is", 1e-15), ("bf", 100.0), ("rb", 800.0)], inst: &[], v: &[0.0, 0.74, 0.0], temp: 27.0, out: 0, rl: 3000.0, f: 100000.0, vo: 0.2080988784787254, onoise: 1.649284810985846e-07 },
    NoiseRef { name: "n_d", letter: 'd', kind: "d", model: &[("is", 1e-14), ("n", 1.1), ("rs", 10.0), ("kf", 1e-14), ("af", 1.1)], inst: &[], v: &[0.0, 0.0], temp: 27.0, out: 0, rl: 1000.0, f: 10.0, vo: 0.7658423329044668, onoise: 1.372649904813073e-08 },
    NoiseRef { name: "n_d", letter: 'd', kind: "d", model: &[("is", 1e-14), ("n", 1.1), ("rs", 10.0), ("kf", 1e-14), ("af", 1.1)], inst: &[], v: &[0.0, 0.0], temp: 27.0, out: 0, rl: 1000.0, f: 100000.0, vo: 0.7658423329044668, onoise: 5.444943928129039e-10 },
    NoiseRef { name: "n_d_rev", letter: 'd', kind: "d", model: &[("is", 1e-12), ("rs", 10.0), ("bv", 5.0), ("ibv", 0.001)], inst: &[], v: &[0.0, 0.0], temp: 27.0, out: 1, rl: 1000.0, f: 10.0, vo: 5.074623074623924, onoise: 4.665322036019191e-10 },
    NoiseRef { name: "n_d_rev", letter: 'd', kind: "d", model: &[("is", 1e-12), ("rs", 10.0), ("bv", 5.0), ("ibv", 0.001)], inst: &[], v: &[0.0, 0.0], temp: 27.0, out: 1, rl: 1000.0, f: 100000.0, vo: 5.074623074623924, onoise: 4.665322036019191e-10 },
    NoiseRef { name: "n_m", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.00012), ("gamma", 0.4), ("phi", 0.65), ("lambda", 0.03), ("rd", 30.0), ("rs", 20.0), ("kf", 1e-24), ("af", 1.1)], inst: &[("w", 2e-05), ("l", 2e-06)], v: &[0.0, 2.0, 0.0, 0.0], temp: 27.0, out: 0, rl: 5000.0, f: 10.0, vo: 0.8030787636772905, onoise: 2.5702000051481083e-06 },
    NoiseRef { name: "n_m", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.00012), ("gamma", 0.4), ("phi", 0.65), ("lambda", 0.03), ("rd", 30.0), ("rs", 20.0), ("kf", 1e-24), ("af", 1.1)], inst: &[("w", 2e-05), ("l", 2e-06)], v: &[0.0, 2.0, 0.0, 0.0], temp: 27.0, out: 0, rl: 5000.0, f: 100000.0, vo: 0.8030787636772905, onoise: 1.682792501074078e-08 },
    NoiseRef { name: "n_m_tox2", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.00012), ("gamma", 0.4), ("phi", 0.65), ("lambda", 0.03), ("kf", 1e-24), ("af", 1.0), ("tox", 2e-08)], inst: &[("w", 2e-05), ("l", 2e-06)], v: &[0.0, 2.0, 0.0, 0.0], temp: 27.0, out: 0, rl: 5000.0, f: 10.0, vo: 0.7486329106005638, onoise: 1.2261267131047507e-06 },
    NoiseRef { name: "n_m_tox2", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.00012), ("gamma", 0.4), ("phi", 0.65), ("lambda", 0.03), ("kf", 1e-24), ("af", 1.0), ("tox", 2e-08)], inst: &[("w", 2e-05), ("l", 2e-06)], v: &[0.0, 2.0, 0.0, 0.0], temp: 27.0, out: 0, rl: 5000.0, f: 100000.0, vo: 0.7486329106005638, onoise: 1.291928585518052e-08 },
    NoiseRef { name: "n_m_tox3", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.00012), ("gamma", 0.4), ("phi", 0.65), ("lambda", 0.03), ("kf", 1e-24), ("af", 1.0), ("tox", 3e-08)], inst: &[("w", 2e-05), ("l", 2e-06)], v: &[0.0, 2.0, 0.0, 0.0], temp: 27.0, out: 0, rl: 5000.0, f: 10.0, vo: 0.7486329106005638, onoise: 1.5016896448392208e-06 },
    NoiseRef { name: "n_m_tox3", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.00012), ("gamma", 0.4), ("phi", 0.65), ("lambda", 0.03), ("kf", 1e-24), ("af", 1.0), ("tox", 3e-08)], inst: &[("w", 2e-05), ("l", 2e-06)], v: &[0.0, 2.0, 0.0, 0.0], temp: 27.0, out: 0, rl: 5000.0, f: 100000.0, vo: 0.7486329106005638, onoise: 1.5558806326527606e-08 },
    NoiseRef { name: "n_m_hot", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.00012), ("gamma", 0.4), ("phi", 0.65), ("lambda", 0.03), ("kf", 1e-24), ("af", 1.0)], inst: &[("w", 2e-05), ("l", 2e-06)], v: &[0.0, 2.0, 0.0, 0.0], temp: 60.0, out: 0, rl: 5000.0, f: 10.0, vo: 0.8561963162782857, onoise: 3.269712516557274e-06 },
    NoiseRef { name: "n_m_hot", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.00012), ("gamma", 0.4), ("phi", 0.65), ("lambda", 0.03), ("kf", 1e-24), ("af", 1.0)], inst: &[("w", 2e-05), ("l", 2e-06)], v: &[0.0, 2.0, 0.0, 0.0], temp: 60.0, out: 0, rl: 5000.0, f: 100000.0, vo: 0.8561963162782857, onoise: 3.310420980547168e-08 },
    NoiseRef { name: "n_m_lin", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.00012), ("gamma", 0.0), ("phi", 0.65), ("lambda", 0.03)], inst: &[("w", 2e-05), ("l", 2e-06)], v: &[0.0, 3.0, 0.0, 0.0], temp: 27.0, out: 0, rl: 5000.0, f: 10.0, vo: 0.06838667756441648, onoise: 7.113937651059991e-10 },
    NoiseRef { name: "n_m_lin", letter: 'm', kind: "nmos", model: &[("level", 1.0), ("vto", 0.7), ("kp", 0.00012), ("gamma", 0.0), ("phi", 0.65), ("lambda", 0.03)], inst: &[("w", 2e-05), ("l", 2e-06)], v: &[0.0, 3.0, 0.0, 0.0], temp: 27.0, out: 0, rl: 5000.0, f: 100000.0, vo: 0.06838667756441648, onoise: 7.113937651059991e-10 },
    NoiseRef { name: "n_j", letter: 'j', kind: "njf", model: &[("vto", -2.0), ("beta", 0.001), ("lambda", 0.02), ("cgs", 5e-12), ("cgd", 2e-12), ("pb", 0.8), ("is", 1e-14), ("rd", 30.0), ("rs", 20.0), ("fc", 0.45), ("kf", 1e-22), ("af", 1.1)], inst: &[], v: &[0.0, -0.5, 0.0], temp: 27.0, out: 0, rl: 2000.0, f: 10.0, vo: 3.481802936859702, onoise: 1.193508344292433e-08 },
    NoiseRef { name: "n_j", letter: 'j', kind: "njf", model: &[("vto", -2.0), ("beta", 0.001), ("lambda", 0.02), ("cgs", 5e-12), ("cgd", 2e-12), ("pb", 0.8), ("is", 1e-14), ("rd", 30.0), ("rs", 20.0), ("fc", 0.45), ("kf", 1e-22), ("af", 1.1)], inst: &[], v: &[0.0, -0.5, 0.0], temp: 27.0, out: 0, rl: 2000.0, f: 100000.0, vo: 3.481802936859702, onoise: 1.193351840570589e-08 },
    NoiseRef { name: "n_j_nlev3", letter: 'j', kind: "njf", model: &[("vto", -2.0), ("beta", 0.001), ("lambda", 0.02), ("cgs", 5e-12), ("cgd", 2e-12), ("pb", 0.8), ("is", 1e-14), ("rd", 30.0), ("rs", 20.0), ("fc", 0.45), ("kf", 1e-22), ("af", 1.1)], inst: &[("area", 2.0), ("m", 2.0)], v: &[0.0, -0.5, 0.0], temp: 27.0, out: 0, rl: 2000.0, f: 10.0, vo: 0.09370333489406922, onoise: 5.69419044926323e-10 },
    NoiseRef { name: "n_j_nlev3", letter: 'j', kind: "njf", model: &[("vto", -2.0), ("beta", 0.001), ("lambda", 0.02), ("cgs", 5e-12), ("cgd", 2e-12), ("pb", 0.8), ("is", 1e-14), ("rd", 30.0), ("rs", 20.0), ("fc", 0.45), ("kf", 1e-22), ("af", 1.1)], inst: &[("area", 2.0), ("m", 2.0)], v: &[0.0, -0.5, 0.0], temp: 27.0, out: 0, rl: 2000.0, f: 100000.0, vo: 0.09370333489406922, onoise: 5.693916020222464e-10 },
];

    // ------------------------------------------------------------------
    // Analytic checks.
    // ------------------------------------------------------------------

    #[test]
    fn diode_matches_shockley_equation_forward_and_reverse() {
        let d = dev("d1", "d", 2, &[("is", 1e-14), ("n", 1.1)], &[]);
        let vte = 1.1 * VT27;
        let v = 0.6;
        let r = ev(&d, &[v, 0.0]);
        assert_close(
            "forward",
            r.currents[0],
            1e-14 * ((v / vte).exp() - 1.0),
            1e-12,
            0.0,
        );
        assert_eq!(r.currents[0] + r.currents[1], 0.0);
        // below -3 vte the exponential is replaced by the 1 + (3 vte / (v e))^3 tail
        let v = -0.5;
        let r = ev(&d, &[v, 0.0]);
        let tail = (3.0 * vte / (v * std::f64::consts::E)).powi(3);
        assert_close("reverse", r.currents[0], -1e-14 * (1.0 + tail), 1e-12, 0.0);
        assert!(r.currents[0] < 0.0);
    }

    #[test]
    fn diode_series_resistance_solves_the_internal_node() {
        let rs = 25.0;
        let d = dev("d1", "d", 2, &[("is", 1e-14), ("rs", rs)], &[]);
        for supply in [0.3, 0.8, 2.0, 40.0] {
            // independent solution: monotone scalar equation for the junction voltage
            let f = |vd: f64| 1e-14 * ((vd / VT27).exp() - 1.0) - (supply - vd) / rs;
            let (mut lo, mut hi) = (0.0, supply);
            for _ in 0..200 {
                let mid = 0.5 * (lo + hi);
                if f(mid) > 0.0 {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            let i_exp = (supply - 0.5 * (lo + hi)) / rs;
            let r = ev(&d, &[supply, 0.0]);
            assert_close("series diode current", r.currents[0], i_exp, 1e-9, 1e-18);
            assert_close("conservation", r.currents[0], -r.currents[1], 1e-13, 0.0);
        }
        // the dc current at the anode comes from the intrinsic junction, not from the rounding of vd*g
        let r = ev(&d, &[-3.0, 0.0]);
        assert_close("reverse leakage", r.currents[0], -1e-14, 1e-5, 0.0);
    }

    #[test]
    fn diode_saturation_current_follows_the_temperature_law() {
        let (is, n, eg, xti) = (1e-14, 1.2, 1.11, 3.0);
        let d = dev(
            "d1",
            "d",
            2,
            &[("is", is), ("n", n), ("eg", eg), ("xti", xti)],
            &[],
        );
        let (t, tn) = (85.0 + CTOK, 27.0 + CTOK);
        let vt = KB * t / Q;
        let is_t = is * (((t / tn) - 1.0) * eg / (n * vt) + xti / n * (t / tn).ln()).exp();
        let v = 0.5;
        let r = evaluate(&d, &[v, 0.0], 85.0, 27.0).unwrap();
        assert_close(
            "hot diode",
            r.currents[0],
            is_t * ((v / (n * vt)).exp() - 1.0),
            1e-12,
            0.0,
        );
        // instance temperature overrides the circuit temperature, dtemp adds to it
        let hot = dev("d1", "d", 2, &[("is", is), ("n", n)], &[("temp", 85.0)]);
        let dt = dev("d1", "d", 2, &[("is", is), ("n", n)], &[("dtemp", 58.0)]);
        let a = evaluate(&hot, &[v, 0.0], 27.0, 27.0).unwrap().currents[0];
        let b = evaluate(&dt, &[v, 0.0], 27.0, 27.0).unwrap().currents[0];
        assert_close("temp vs dtemp", a, b, 1e-12, 0.0);
        let plain = dev("d1", "d", 2, &[("is", is), ("n", n)], &[]);
        let c = evaluate(&plain, &[v, 0.0], 85.0, 27.0).unwrap().currents[0];
        assert_close("temp vs circuit temperature", a, c, 1e-12, 0.0);
    }

    #[test]
    fn diode_capacitance_is_depletion_plus_diffusion() {
        let (cjo, vj, m, tt, fc) = (1e-12, 0.8, 0.4, 2e-9, 0.5);
        let d = dev(
            "d1",
            "d",
            2,
            &[
                ("is", 1e-14),
                ("cjo", cjo),
                ("vj", vj),
                ("m", m),
                ("tt", tt),
                ("fc", fc),
            ],
            &[],
        );
        let vte = VT27;
        let cap = |v: f64| lin(&d, &[v, 0.0]).c[0][0];
        for v in [-5.0, -1.0, 0.0, 0.2, 0.35] {
            let dep = cjo / (1.0 - v / vj).powf(m);
            let gd = 1e-14 * (v / vte).exp() / vte;
            let expected = dep + tt * gd;
            assert_close(&format!("cap at {v}"), cap(v), expected, 1e-7, 0.0);
        }
        // forward-bias linearisation beyond fc * vj: continuous value and slope of the capacitance
        let knee = fc * vj;
        let below = cjo / (1.0 - (knee - 1e-9) / vj).powf(m);
        assert_close(
            "knee continuity",
            cap(knee + 1e-9) - tt * 1e-14 * ((knee) / vte).exp() / vte,
            below,
            1e-6,
            0.0,
        );
        // charge is continuous across the knee
        let q = |v: f64| ev(&d, &[v, 0.0]).charges[0];
        assert_close(
            "charge continuity",
            q(knee + 1e-12),
            q(knee - 1e-12),
            1e-9,
            1e-18,
        );
        // charges of the two terminals cancel
        let r = ev(&d, &[0.3, 0.0]);
        assert_eq!(r.charges[0] + r.charges[1], 0.0);
    }

    #[test]
    fn diode_breakdown_clamps_reverse_voltage() {
        let d = dev(
            "d1",
            "d",
            2,
            &[("is", 1e-14), ("bv", 10.0), ("ibv", 1e-3)],
            &[],
        );
        // at the knee the breakdown current is ibv
        let r = ev(&d, &[-10.0, 0.0]);
        assert_close("ibv at bv", r.currents[0], -1e-3, 2e-2, 0.0);
        let beyond = ev(&d, &[-10.1, 0.0]).currents[0];
        let before = ev(&d, &[-9.0, 0.0]).currents[0];
        assert!(
            beyond < 10.0 * r.currents[0],
            "current must explode beyond bv: {beyond}"
        );
        assert!(before.abs() < 1e-12, "no conduction before bv: {before}");
    }

    #[test]
    fn bjt_forward_active_matches_gummel_poon() {
        let (is, bf, br, vaf) = (1e-15, 100.0, 2.0, 50.0);
        let d = dev(
            "q1",
            "npn",
            3,
            &[("is", is), ("bf", bf), ("br", br), ("vaf", vaf)],
            &[],
        );
        let (vc, vb, ve) = (3.0, 0.65, 0.0);
        let r = ev(&d, &[vc, vb, ve]);
        let (vbe, vbc) = (vb - ve, vb - vc);
        let cbe = is * ((vbe / VT27).exp() - 1.0);
        let tail = (3.0 * VT27 / (vbc * std::f64::consts::E)).powi(3);
        let cbc = -is * (1.0 + tail);
        let qb = 1.0 / (1.0 - vbc / vaf);
        let cc = (cbe - cbc) / qb - cbc / br;
        let cb = cbe / bf + cbc / br;
        assert_close("ic", r.currents[0], cc, 1e-12, 0.0);
        assert_close("ib", r.currents[1], cb, 1e-12, 0.0);
        assert_close("ie", r.currents[2], -(cc + cb), 1e-12, 0.0);
        // the PNP is the exact mirror image
        let p = dev(
            "q1",
            "pnp",
            3,
            &[("is", is), ("bf", bf), ("br", br), ("vaf", vaf)],
            &[],
        );
        let rp = ev(&p, &[-vc, -vb, -ve]);
        for k in 0..3 {
            assert_close("pnp mirror", rp.currents[k], -r.currents[k], 1e-12, 0.0);
        }
    }

    #[test]
    fn bjt_high_injection_rolloff_reduces_gain() {
        let low = dev("q1", "npn", 3, &[("is", 1e-15), ("bf", 100.0)], &[]);
        let knee = dev(
            "q1",
            "npn",
            3,
            &[("is", 1e-15), ("bf", 100.0), ("ikf", 1e-3)],
            &[],
        );
        let v = [3.0, 0.78, 0.0];
        let (a, b) = (ev(&low, &v), ev(&knee, &v));
        // with ikf the collector current follows sqrt(IS-limited) growth and beta falls
        assert!(b.currents[0] < a.currents[0] * 0.5);
        let beta = |r: &Response| r.currents[0] / r.currents[1];
        assert!(beta(&b) < beta(&a));
        // qb = (1 + sqrt(1 + 4 q2)) / 2 with q2 = cbe / ikf (no early effect)
        let cbe = 1e-15 * ((0.78 / VT27).exp() - 1.0);
        let qb = (1.0 + (1.0 + 4.0 * cbe / 1e-3).sqrt()) / 2.0;
        let cbc = -1e-15 * (1.0 + (3.0 * VT27 / ((0.78 - 3.0) * std::f64::consts::E)).powi(3));
        let cc = (cbe - cbc) / qb - cbc / 1.0;
        assert_close("ic with ikf", b.currents[0], cc, 1e-11, 0.0);
    }

    #[test]
    fn bjt_internal_nodes_balance_kirchhoff_current_law() {
        let d = dev(
            "q1",
            "npn",
            4,
            &[
                ("is", 1e-15),
                ("bf", 100.0),
                ("rb", 120.0),
                ("rbm", 20.0),
                ("irb", 1e-3),
                ("re", 3.0),
                ("rc", 25.0),
                ("cje", 1e-12),
                ("cjc", 1e-12),
                ("cjs", 2e-12),
                ("tf", 1e-10),
            ],
            &[],
        );
        let v = [4.0, 0.95, 0.0, -1.0];
        let nodes = solve_nodes(&d, &v, 27.0, 27.0).unwrap();
        assert_eq!(nodes.len(), 7);
        let full = evaluate_full(&d, &nodes, 27.0, 27.0).unwrap();
        let scale = full.currents[..4]
            .iter()
            .fold(0.0f64, |m, c| m.max(c.abs()));
        for k in 4..7 {
            assert!(
                full.currents[k].abs() <= 1e-12 * scale,
                "internal KCL {k}: {:e}",
                full.currents[k]
            );
        }
        let r = ev(&d, &v);
        for k in 0..4 {
            assert_close(
                "reduced vs full terminal current",
                r.currents[k],
                full.currents[k],
                1e-9,
                1e-16 * scale,
            );
        }
        // the internal voltages are ordered c' > e' with a forward junction in between
        assert!(nodes[5] - nodes[6] > 0.5 && nodes[5] - nodes[6] < 1.0);
    }

    #[test]
    fn mos_square_law_regions_body_effect_and_polarity() {
        let (vto, kp, gamma, phi, lambda) = (0.7, 100e-6, 0.4, 0.65, 0.03);
        let (w, l) = (20e-6, 2e-6);
        let model = [
            ("vto", vto),
            ("kp", kp),
            ("gamma", gamma),
            ("phi", phi),
            ("lambda", lambda),
        ];
        let d = dev("m1", "nmos", 4, &model, &[("w", w), ("l", l)]);
        let id = |vd: f64, vg: f64, vs: f64, vb: f64| ev(&d, &[vd, vg, vs, vb]).currents[0];
        let beta = kp * w / l;
        let vt = |vbs: f64| vto + gamma * ((phi - vbs).sqrt() - phi.sqrt());
        // saturation with body bias
        let (vg, vd, vs, vb) = (2.5, 3.0, 0.5, -0.4);
        let vov = vg - vs - vt(vb - vs);
        // (the bulk-drain junction adds its reverse saturation current, 1e-14 A)
        assert_close(
            "saturation",
            id(vd, vg, vs, vb),
            0.5 * beta * vov * vov * (1.0 + lambda * (vd - vs)),
            1e-12,
            3e-14,
        );
        // linear region
        let (vd, vs, vb) = (0.4, 0.0, -1.0);
        let vov = vg - vs - vt(vb - vs);
        let vds = vd - vs;
        assert_close(
            "linear",
            id(vd, vg, vs, vb),
            beta * (1.0 + lambda * vds) * vds * (vov - 0.5 * vds),
            1e-12,
            3e-14,
        );
        // cutoff
        assert!(id(2.0, 0.3, 0.0, 0.0).abs() < 1e-12);
        assert!(id(2.0, 0.3, 0.0, -1.0).abs() < 1e-12);
        // reverse operation: swapping drain and source reverses the channel current
        let fwd = ev(&d, &[1.5, 2.0, 0.0, 0.0]);
        let rev = ev(&d, &[0.0, 2.0, 1.5, 0.0]);
        assert_close(
            "reverse into source terminal",
            rev.currents[2],
            fwd.currents[0],
            1e-9,
            1e-13,
        );
        assert_close(
            "reverse out of drain terminal",
            rev.currents[0],
            fwd.currents[2],
            1e-9,
            1e-13,
        );
        assert_eq!(fwd.currents[1], 0.0, "no dc gate current");
        // PMOS is the mirror image (same positive-form model parameters, negated voltages)
        let pmodel = [
            ("vto", -vto),
            ("kp", kp),
            ("gamma", gamma),
            ("phi", phi),
            ("lambda", lambda),
        ];
        let p = dev("m1", "pmos", 4, &pmodel, &[("w", w), ("l", l)]);
        let a = ev(&d, &[3.0, 2.5, 0.5, -0.4]);
        let b = ev(&p, &[-3.0, -2.5, -0.5, 0.4]);
        for k in 0..4 {
            assert_close("pmos mirror", b.currents[k], -a.currents[k], 1e-12, 1e-20);
        }
        // terminals sum to zero including the bulk junctions
        let r = ev(&d, &[1.0, 2.0, 0.0, 0.75]);
        assert!(
            r.currents[3] > 0.0,
            "forward biased bulk-source junction conducts"
        );
        assert!(
            r.currents.iter().sum::<f64>().abs()
                <= 1e-15 * r.currents.iter().map(|c| c.abs()).fold(0.0, f64::max)
        );
    }

    #[test]
    fn mos_series_resistances_and_geometry() {
        let model = [("vto", 0.5), ("kp", 200e-6), ("rd", 40.0), ("rs", 30.0)];
        let d = dev(
            "m1",
            "nmos",
            4,
            &model,
            &[("w", 10e-6), ("l", 1e-6), ("m", 3.0)],
        );
        let (nodes, v) = (
            solve_nodes(&d, &[2.0, 1.8, 0.0, 0.0], 27.0, 27.0).unwrap(),
            [2.0, 1.8, 0.0, 0.0],
        );
        assert_eq!(nodes.len(), 6);
        let r = ev(&d, &v);
        // the series resistors carry the full drain current: vds' = vds - id (rd + rs) / multiplier is folded into m
        let (vdp, vsp) = (nodes[4], nodes[5]);
        assert_close(
            "drain resistor",
            r.currents[0],
            3.0 * (v[0] - vdp) / 40.0,
            1e-9,
            1e-15,
        );
        assert_close(
            "source resistor",
            r.currents[2],
            3.0 * (v[2] - vsp) / 30.0,
            1e-9,
            1e-15,
        );
        // mosfet multiplier scales every current linearly
        let one = dev("m1", "nmos", 4, &model, &[("w", 10e-6), ("l", 1e-6)]);
        let r1 = ev(&one, &v);
        for k in 0..4 {
            assert_close(
                "m scaling",
                r.currents[k],
                3.0 * r1.currents[k],
                1e-9,
                1e-18,
            );
        }
        // sheet resistance with squares behaves like the equivalent rd
        let sheet = dev(
            "m1",
            "nmos",
            4,
            &[("vto", 0.5), ("kp", 200e-6), ("rsh", 20.0)],
            &[("w", 10e-6), ("l", 1e-6), ("nrd", 2.0), ("nrs", 1.5)],
        );
        let eq = dev(
            "m1",
            "nmos",
            4,
            &[("vto", 0.5), ("kp", 200e-6), ("rd", 40.0), ("rs", 30.0)],
            &[("w", 10e-6), ("l", 1e-6)],
        );
        let (a, b) = (ev(&sheet, &v), ev(&eq, &v));
        for k in 0..4 {
            assert_close(
                "rsh equivalence",
                a.currents[k],
                b.currents[k],
                1e-12,
                1e-20,
            );
        }
    }

    #[test]
    fn jfet_square_law_and_polarity() {
        let (vto, beta, lambda) = (-2.0, 1e-3, 0.02);
        let m = [("vto", vto), ("beta", beta), ("lambda", lambda)];
        let d = dev("j1", "njf", 3, &m, &[]);
        let id = |vd: f64, vg: f64, vs: f64| ev(&d, &[vd, vg, vs]).currents[0];
        // saturation
        let (vgs, vds) = (-0.5, 6.0);
        let sat = beta * (vgs - vto).powi(2) * (1.0 + lambda * vds);
        assert_close("sat", id(vds, vgs, 0.0), sat, 1e-6, 1e-12); // gate leakage is ~1e-14
                                                                  // linear
        let (vgs, vds) = (-0.5, 0.4);
        let lin = beta * (1.0 + lambda * vds) * vds * (2.0 * (vgs - vto) - vds);
        assert_close("lin", id(vds, vgs, 0.0), lin, 1e-6, 1e-12);
        // pinch-off
        assert!(id(3.0, -2.5, 0.0).abs() < 1e-12);
        // a source offset is irrelevant
        assert_close(
            "offset",
            id(6.5, -0.0, 0.5),
            id(6.0, -0.5, 0.0),
            1e-9,
            1e-15,
        );
        // PJF mirrors the NJF with negated voltages (threshold in the n-type frame)
        let p = dev("j1", "pjf", 3, &m, &[]);
        let a = ev(&d, &[5.0, -0.7, 0.0]);
        let b = ev(&p, &[-5.0, 0.7, 0.0]);
        for k in 0..3 {
            assert_close("pjf mirror", b.currents[k], -a.currents[k], 1e-12, 1e-24);
        }
        // forward biased gate conducts through both junctions
        let g = ev(&d, &[1.0, 0.6, 0.0]);
        assert!(g.currents[1] > 1e-7);
    }

    #[test]
    fn junction_fet_doping_tail_parameter_changes_the_characteristic() {
        let base = dev("j1", "njf", 3, &[("vto", -2.0), ("beta", 1e-3)], &[]);
        let tail = dev(
            "j1",
            "njf",
            3,
            &[("vto", -2.0), ("beta", 1e-3), ("b", 0.6), ("pb", 1.0)],
            &[],
        );
        let sat_a = ev(&base, &[6.0, -0.5, 0.0]).currents[0];
        let sat_b = ev(&tail, &[6.0, -0.5, 0.0]).currents[0];
        // saturation current: beta * vgst^2 * (b + (1-b)/(pb-vto) * vgst)
        let vgst = 1.5;
        let expected = 1e-3 * vgst * vgst * (0.6 + 0.4 / 3.0 * vgst);
        assert_close("tail saturation", sat_b, expected, 1e-6, 1e-12);
        assert_close("b = 1 default", sat_a, 1e-3 * vgst * vgst, 1e-6, 1e-12);
    }

    // ------------------------------------------------------------------
    // Reference data from real ngspice-42 batch runs.
    // ------------------------------------------------------------------

    fn ref_device(r: &Ref) -> Device {
        let nt = r.v.len();
        let name = format!("{}1", r.letter);
        dev(&name, r.kind, nt, r.model, r.inst)
    }

    #[test]
    fn operating_point_and_small_signal_match_ngspice() {
        for r in REFS {
            let d = ref_device(r);
            let l =
                linearize(&d, r.v, r.temp, r.tnom).unwrap_or_else(|e| panic!("{}: {e}", r.name));
            let nt = r.v.len();
            let imax = r.i.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            for j in 0..nt {
                // 1e-9 relative plus the 5e-16 A noise floor of the ngspice solves of leakage currents
                assert!(
                    (l.response.currents[j] - r.i[j]).abs() <= 1e-9 * imax + 5e-16,
                    "{} terminal {j} current {:e} vs ngspice {:e}",
                    r.name,
                    l.response.currents[j],
                    r.i[j]
                );
            }
            if r.check & 2 != 0 {
                let gmax =
                    r.g.iter()
                        .flat_map(|row| row.iter())
                        .fold(0.0f64, |m, x| m.max(x.abs()));
                for j in 0..nt {
                    for k in 0..nt {
                        let e = (l.g[j][k] - r.g[j][k]).abs();
                        assert!(
                            e <= 1e-6 * gmax + 5e-15,
                            "{} G[{j}][{k}] {:e} vs ngspice {:e}",
                            r.name,
                            l.g[j][k],
                            r.g[j][k]
                        );
                    }
                }
            }
            // with series resistances the internal charge network propagates the (non
            // conservative) Meyer drain/source rows to the terminals, so the gate-column-only
            // check applies to devices without internal nodes
            let gate_col_ok = node_counts(&d, r.temp, r.tnom)
                .map(|n| n.1 == 0)
                .unwrap_or(false);
            if r.check & 4 != 0 || (r.check & 8 != 0 && gate_col_ok) {
                let cmax =
                    r.c.iter()
                        .flat_map(|row| row.iter())
                        .fold(0.0f64, |m, x| m.max(x.abs()));
                for j in 0..nt {
                    for k in 0..nt {
                        // gate column only (check & 8): the Meyer model is exact there
                        if r.check & 4 == 0 && k != 1 {
                            continue;
                        }
                        let e = (l.c[j][k] - r.c[j][k]).abs();
                        assert!(
                            e <= 1e-6 * cmax + 1e-20,
                            "{} C[{j}][{k}] {:e} vs ngspice {:e}",
                            r.name,
                            l.c[j][k],
                            r.c[j][k]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn output_noise_matches_ngspice() {
        for r in NOISE_REFS {
            let nt = r.v.len();
            let mut d = dev(&format!("{}1", r.letter), r.kind, nt, r.model, r.inst);
            // The MOS values were recorded with the default `gmin`.
            if r.letter == 'm' {
                d.gmin = 1e-12;
            }
            let mut v = r.v.to_vec();
            v[r.out] = r.vo;
            let l = linearize(&d, &v, r.temp, 27.0).unwrap();
            let thermal_load = 4.0 * KB * (r.temp + CTOK) / r.rl;
            let goo = l.g[r.out][r.out] + 1.0 / r.rl;
            // independent source pairs: only pairs touching the (floating) output node reach it
            let mut s = thermal_load;
            for (a, b, p) in l.response.noise_at(r.f) {
                if a == r.out || b == r.out {
                    s += p;
                }
            }
            let pairs = s.sqrt() / goo;
            // full correlation matrix of the terminal noise currents
            let mut s = thermal_load + l.noise_matrix.white[r.out][r.out];
            for (e, m) in &l.noise_matrix.flicker {
                s += m[r.out][r.out] / r.f.powf(*e);
            }
            let exact = s.sqrt() / goo;
            let is_bjt = r.letter == 'q';
            let high_f_caps = r.f > 1e4; // junction capacitances act on the internal noise transfer
            let (tol_pairs, tol_exact) = if is_bjt {
                (3e-3, if r.name == "n_q" { 1e-3 } else { 1e-9 })
            } else if high_f_caps {
                (1e-5, 1e-5)
            } else {
                (1e-9, 1e-9)
            };
            assert!(
                (pairs / r.onoise - 1.0).abs() <= tol_pairs,
                "{} f={} pairs {pairs:e} vs ngspice {:e}",
                r.name,
                r.f,
                r.onoise
            );
            assert!(
                (exact / r.onoise - 1.0).abs() <= tol_exact,
                "{} f={} matrix {exact:e} vs ngspice {:e}",
                r.name,
                r.f,
                r.onoise
            );
        }
    }

    // ------------------------------------------------------------------
    // Noise physics.
    // ------------------------------------------------------------------

    #[test]
    fn noise_sources_follow_shot_thermal_and_flicker_formulas() {
        // diode: shot noise 2 q I across the junction, thermal noise of rs at the anode side
        let d = dev(
            "d1",
            "d",
            2,
            &[("is", 1e-14), ("kf", 1e-12), ("af", 1.3)],
            &[],
        );
        let r = ev(&d, &[0.55, 0.0]);
        assert_eq!(r.noise.len(), 1);
        assert_eq!((r.noise[0].0, r.noise[0].1), (0, 1));
        assert_close(
            "diode shot",
            r.noise[0].2,
            2.0 * Q * r.currents[0],
            1e-12,
            0.0,
        );
        assert_close(
            "diode flicker",
            r.flicker[0].2,
            1e-12 * r.currents[0].powf(1.3),
            1e-12,
            0.0,
        );
        assert_eq!(r.flicker[0].3, 1.0);
        let at = r.noise_at(100.0);
        assert_close(
            "noise_at",
            at.iter().map(|x| x.2).sum::<f64>(),
            r.noise[0].2 + r.flicker[0].2 / 100.0,
            1e-12,
            0.0,
        );

        // heavily forward biased through a series resistor the diode is a resistor: 4kT / rs
        let rs = dev("d1", "d", 2, &[("is", 1e-14), ("rs", 1e3)], &[]);
        let r = ev(&rs, &[20.0, 0.0]);
        let total: f64 = r.noise.iter().map(|x| x.2).sum();
        assert_close(
            "rs thermal",
            total,
            4.0 * KB * (27.0 + CTOK) / 1e3,
            5e-3,
            0.0,
        );

        // bipolar transistor: ic and ib shot noise between collector/emitter and base/emitter
        let q = dev(
            "q1",
            "npn",
            3,
            &[("is", 1e-15), ("bf", 100.0), ("kf", 1e-15), ("af", 1.1)],
            &[],
        );
        let r = ev(&q, &[3.0, 0.68, 0.0]);
        let (ic, ib) = (r.currents[0], r.currents[1]);
        let find = |a: usize, b: usize| {
            r.noise
                .iter()
                .find(|n| n.0 == a && n.1 == b)
                .map(|n| n.2)
                .unwrap()
        };
        assert_close("ic shot", find(0, 2), 2.0 * Q * ic, 1e-12, 0.0);
        assert_close("ib shot", find(1, 2), 2.0 * Q * ib, 1e-12, 0.0);
        assert_close(
            "bjt flicker",
            r.flicker[0].2,
            1e-15 * ib.powf(1.1),
            1e-12,
            0.0,
        );

        // MOSFET: channel thermal noise 4kT * 2/3 gm; flicker level 2
        let (w, l, tox) = (20e-6, 2e-6, 20e-9);
        let m = dev(
            "m1",
            "nmos",
            4,
            &[
                ("vto", 0.7),
                ("kp", 100e-6),
                ("kf", 1e-25),
                ("af", 1.2),
                ("tox", tox),
            ],
            &[("w", w), ("l", l)],
        );
        let v = [3.0, 2.0, 0.0, 0.0];
        let r = ev(&m, &v);
        // The current is quadratic in the gate voltage, so this is exact.
        let gm = (ev(&m, &[3.0, 2.0 + 1e-3, 0.0, 0.0]).currents[0]
            - ev(&m, &[3.0, 2.0 - 1e-3, 0.0, 0.0]).currents[0])
            / 2e-3;
        assert_eq!(r.noise.len(), 1);
        assert_close(
            "mos thermal",
            r.noise[0].2,
            4.0 * KB * (27.0 + CTOK) * 2.0 / 3.0 * gm,
            1e-9,
            0.0,
        );
        let cox = 3.9 * 8.854214871e-12 / tox;
        assert_close(
            "mos flicker",
            r.flicker[0].2,
            1e-25 * gm * gm / (w * l * cox),
            1e-9,
            0.0,
        );

        // JFET: 8kT gm / 3, flicker kf id^af / f
        let j = dev(
            "j1",
            "njf",
            3,
            &[("vto", -2.0), ("beta", 1e-3), ("kf", 1e-22), ("af", 1.1)],
            &[],
        );
        let r = ev(&j, &[5.0, -0.5, 0.0]);
        let gm = 2.0 * 1e-3 * 1.5;
        assert_close(
            "jfet thermal",
            r.noise[0].2,
            4.0 * KB * (27.0 + CTOK) * 2.0 / 3.0 * gm,
            1e-9,
            0.0,
        );
        assert_close(
            "jfet flicker",
            r.flicker[0].2,
            1e-22 * r.currents[0].powf(1.1),
            1e-6,
            0.0,
        );
    }

    #[test]
    fn noise_through_series_resistance_uses_current_division() {
        // diode with large rs at forward bias: junction shot noise reaches the terminals reduced by
        // gs / (gs + gj), thermal noise of rs by gj / (gs + gj)
        let rs = 200.0;
        let d = dev("d1", "d", 2, &[("is", 1e-14), ("rs", rs)], &[]);
        let r = ev(&d, &[1.0, 0.0]);
        let g = lin(&d, &[1.0, 0.0]).g;
        let gt = g[0][0]; // series combination
        let id = r.currents[0];
        let gj = id / VT27; // junction conductance at this bias (forward, exact enough)
        let gs = 1.0 / rs;
        let shot = 2.0 * Q * id * (gs / (gs + gj)).powi(2);
        let therm = 4.0 * KB * (27.0 + CTOK) * gs * (gj / (gs + gj)).powi(2);
        let total: f64 = r.noise.iter().map(|x| x.2).sum();
        assert_close("series noise", total, shot + therm, 2e-3, 0.0);
        assert_close("series conductance", gt, gj * gs / (gs + gj), 2e-3, 0.0);
    }

    // ------------------------------------------------------------------
    // Capacitance models.
    // ------------------------------------------------------------------

    /// Straightforward re-implementation of the classic Meyer capacitance rules
    /// (full capacitances, no overlap): returns `(cgs, cgd, cgb)`.
    fn meyer_reference(
        vgs: f64,
        vgd: f64,
        von: f64,
        vdsat: f64,
        phi: f64,
        cox: f64,
    ) -> (f64, f64, f64) {
        let vgst = vgs - von;
        let vdsat = vdsat.max(0.025);
        let vds = vgs - vgd;
        let mut cgs;
        let cgd;
        let cgb;
        if vgst <= -phi {
            cgb = cox / 2.0;
            cgs = 0.0;
            cgd = 0.0;
        } else if vgst <= -phi / 2.0 {
            cgb = -vgst * cox / (2.0 * phi);
            cgs = 0.0;
            cgd = 0.0;
        } else if vgst <= 0.0 {
            cgb = -vgst * cox / (2.0 * phi);
            cgs = vgst * cox / (1.5 * phi) + cox / 3.0;
            if vds >= vdsat {
                cgd = 0.0;
            } else {
                let vddif = 2.0 * vdsat - vds;
                let vddif1 = vdsat - vds;
                cgd = cgs * (1.0 - vdsat * vdsat / (vddif * vddif));
                cgs *= 1.0 - vddif1 * vddif1 / (vddif * vddif);
            }
        } else if vdsat <= vds {
            cgs = cox / 3.0;
            cgd = 0.0;
            cgb = 0.0;
        } else {
            let vddif = 2.0 * vdsat - vds;
            let vddif1 = vdsat - vds;
            cgd = cox * (1.0 - vdsat * vdsat / (vddif * vddif)) / 3.0;
            cgs = cox * (1.0 - vddif1 * vddif1 / (vddif * vddif)) / 3.0;
            cgb = 0.0;
        }
        (2.0 * cgs, 2.0 * cgd, 2.0 * cgb)
    }

    #[test]
    fn meyer_gate_column_reproduces_the_classic_capacitances() {
        let (w, l, tox, vto, phi) = (20e-6, 2e-6, 20e-9, 0.7, 0.65);
        let d = dev(
            "m1",
            "nmos",
            4,
            &[("vto", vto), ("kp", 100e-6), ("phi", phi), ("tox", tox)],
            &[("w", w), ("l", l)],
        );
        let cox = 3.9 * 8.854214871e-12 / tox * w * l;
        let mut checked = 0;
        for &vg in &[-1.5, 0.0, 0.2, 0.45, 0.6, 0.7, 0.72, 0.9, 1.5, 3.0] {
            for &(vd, vs) in &[
                (0.0, 0.0),
                (0.01, 0.0),
                (0.3, 0.0),
                (1.0, 0.0),
                (4.0, 0.0),
                (0.0, 0.3),
                (0.0, 2.0),
                (0.5, 0.5),
            ] {
                let (vgs, vgd) = (vg - vs, vg - vd);
                let forward = vd >= vs;
                // The classic rules are not the derivatives of any charge function where the
                // overdrive is within (-phi/2, 25 mV) and the channel voltage below 25 mV;
                // inside that window the gate column is only approximately Meyer.
                let u = if forward { vgs - vto } else { vgd - vto };
                if u > -phi / 2.0 - 1e-9 && u < 0.025 + 1e-9 && (vd - vs).abs() < 0.025 + 1e-9 {
                    continue;
                }
                let l = lin(&d, &[vd, vg, vs, 0.0]);
                // zero body effect: the threshold is vto itself
                let (cgs_p, cgd_p, cgb) = if forward {
                    let vdsat = (vgs - vto).max(0.0);
                    meyer_reference(vgs, vgd, vto, vdsat, phi, cox)
                } else {
                    let vdsat = (vgd - vto).max(0.0);
                    let (a, b, c) = meyer_reference(vgd, vgs, vto, vdsat, phi, cox);
                    (b, a, c)
                };
                // gate column: [d, g, s, b] rows
                assert_close("c_dg", l.c[0][1], -cgd_p, 1e-9, 1e-27);
                assert_close("c_sg", l.c[2][1], -cgs_p, 1e-9, 1e-27);
                assert_close("c_bg", l.c[3][1], -cgb, 1e-9, 1e-27);
                assert_close("c_gg", l.c[1][1], cgs_p + cgd_p + cgb, 1e-9, 1e-27);
                checked += 1;
            }
        }
        assert!(checked > 60, "{checked}");
    }

    #[test]
    fn mos_charges_are_conservative_and_continuous() {
        let d = dev(
            "m1",
            "nmos",
            4,
            &[
                ("vto", 0.7),
                ("kp", 100e-6),
                ("gamma", 0.3),
                ("tox", 20e-9),
                ("cgso", 1e-10),
                ("cgdo", 2e-10),
                ("cgbo", 3e-10),
                ("cj", 1e-4),
                ("cjsw", 1e-10),
                ("pb", 0.8),
            ],
            &[
                ("w", 20e-6),
                ("l", 2e-6),
                ("ad", 1e-10),
                ("as", 1e-10),
                ("pd", 3e-5),
                ("ps", 3e-5),
            ],
        );
        let mut rng = Rng(7);
        for _ in 0..300 {
            let v = [
                rng.range(-1.0, 4.0),
                rng.range(-2.0, 4.0),
                rng.range(-1.0, 2.0),
                rng.range(-2.0, 0.5),
            ];
            let r = ev(&d, &v);
            let qmax = r.charges.iter().fold(0.0f64, |m, q| m.max(q.abs()));
            assert!(
                r.charges.iter().sum::<f64>().abs() <= 1e-14 * qmax + 1e-30,
                "charges must sum to zero"
            );
        }
        // continuity of every terminal charge along a sweep of each voltage across all regions
        for sweep in 0..4 {
            let mut v = [2.0, 1.0, 0.3, -0.2];
            let mut prev: Option<Vec<f64>> = None;
            let n = 4000;
            for k in 0..=n {
                v[sweep] = -2.0 + 6.0 * k as f64 / n as f64;
                let q = ev(&d, &v).charges;
                if let Some(p) = &prev {
                    for t in 0..4 {
                        assert!(
                            (q[t] - p[t]).abs() <= 2e-14 + 0.01 * q[t].abs().max(p[t].abs()),
                            "charge jump on sweep {sweep} at {}: {t} {:e} -> {:e}",
                            v[sweep],
                            p[t],
                            q[t]
                        );
                    }
                }
                prev = Some(q);
            }
        }
    }

    #[test]
    fn bjt_capacitances_and_substrate_orientation() {
        let model = [
            ("is", 1e-15),
            ("bf", 100.0),
            ("cje", 2e-12),
            ("vje", 0.8),
            ("mje", 0.4),
            ("cjc", 1e-12),
            ("vjc", 0.6),
            ("mjc", 0.35),
            ("xcjc", 0.5),
            ("cjs", 3e-12),
            ("vjs", 0.5),
            ("mjs", 0.3),
            ("tf", 1e-10),
        ];
        let d = dev("q1", "npn", 4, &model, &[]);
        let v = [3.0, 0.2, 0.0, -2.0]; // reverse biased junctions: pure depletion capacitances
        let l = lin(&d, &v);
        let dep = |cz: f64, vj: f64, m: f64, bias: f64| cz / (1.0 - bias / vj).powf(m);
        let cbe = dep(2e-12, 0.8, 0.4, 0.2) + 1e-10 * 1e-15 * (0.2 / VT27).exp() / VT27;
        let cbc = dep(0.5e-12, 0.6, 0.35, 0.2 - 3.0);
        let cbx = dep(0.5e-12, 0.6, 0.35, 0.2 - 3.0);
        let csub = dep(3e-12, 0.5, 0.3, -2.0 - 3.0);
        // C(e,e) is the base-emitter capacitance, C(s,s) the collector-substrate one
        assert_close("cpi", l.c[2][2], cbe, 2e-3, 0.0);
        assert_close("csub", l.c[3][3], csub, 1e-6, 0.0);
        // c(b,c) combines the intrinsic and the extrinsic base-collector capacitance
        assert_close("cmu+cbx", -l.c[1][0], cbc + cbx, 2e-3, 0.0);
        // vertical devices hang the substrate on the collector, lateral ones on the base
        let mut lat = model.to_vec();
        lat.push(("subs", -1.0));
        let l2 = lin(&dev("q1", "npn", 4, &lat, &[]), &v);
        assert!(l.c[3][0].abs() > 1e-13 && l.c[3][1].abs() < 1e-18);
        assert!(l2.c[3][1].abs() > 1e-13 && l2.c[3][0].abs() < 1e-18);
    }

    #[test]
    fn jfet_depletion_capacitances_follow_the_junction_law() {
        let d = dev(
            "j1",
            "njf",
            3,
            &[
                ("vto", -2.0),
                ("cgs", 5e-12),
                ("cgd", 2e-12),
                ("pb", 0.8),
                ("fc", 0.5),
            ],
            &[("area", 2.0)],
        );
        let l = lin(&d, &[4.0, -1.0, 0.0]);
        // gate column: -cgd at the drain row, -cgs at the source row
        let cgs = 2.0 * 5e-12 / (1.0 + 1.0 / 0.8f64).sqrt();
        let cgd = 2.0 * 2e-12 / (1.0 + 5.0 / 0.8f64).sqrt();
        assert_close("cgs", -l.c[2][1], cgs, 1e-6, 0.0);
        assert_close("cgd", -l.c[0][1], cgd, 1e-6, 0.0);
        assert_close("cgg", l.c[1][1], cgs + cgd, 1e-6, 0.0);
    }

    // ------------------------------------------------------------------
    // Consistency of the exact Jacobians, conservation, continuity.
    // ------------------------------------------------------------------

    fn zoo() -> Vec<(Device, Vec<f64>)> {
        let q = [
            ("is", 1e-15),
            ("bf", 120.0),
            ("vaf", 60.0),
            ("ikf", 5e-3),
            ("ise", 2e-14),
            ("ne", 1.6),
            ("br", 3.0),
            ("rb", 80.0),
            ("rbm", 20.0),
            ("irb", 1e-3),
            ("re", 2.0),
            ("rc", 15.0),
            ("cje", 2e-12),
            ("cjc", 1e-12),
            ("cjs", 3e-12),
            ("tf", 3e-10),
            ("xtf", 2.0),
            ("vtf", 3.0),
            ("itf", 1e-2),
            ("tr", 5e-9),
            ("iss", 1e-15),
        ];
        let m = [
            ("vto", 0.7),
            ("kp", 100e-6),
            ("gamma", 0.4),
            ("lambda", 0.03),
            ("rd", 20.0),
            ("rs", 10.0),
            ("tox", 2e-8),
            ("cgso", 1e-10),
            ("cj", 1e-4),
        ];
        let mi = [("w", 20e-6), ("l", 2e-6), ("ad", 1e-10), ("as", 1e-10)];
        let j = [
            ("vto", -2.0),
            ("beta", 1e-3),
            ("lambda", 0.02),
            ("rd", 30.0),
            ("rs", 20.0),
            ("cgs", 5e-12),
            ("cgd", 2e-12),
        ];
        vec![
            (
                dev(
                    "d1",
                    "d",
                    2,
                    &[("is", 1e-14), ("rs", 10.0), ("cjo", 1e-12), ("tt", 1e-9)],
                    &[],
                ),
                vec![0.7, 0.0],
            ),
            (
                dev(
                    "d1",
                    "d",
                    2,
                    &[("is", 1e-14), ("cjo", 1e-12), ("tt", 1e-9)],
                    &[],
                ),
                vec![0.6, 0.0],
            ),
            (dev("q1", "npn", 4, &q, &[]), vec![3.0, 0.8, 0.0, -2.0]),
            (dev("q1", "pnp", 4, &q, &[]), vec![-3.0, -0.8, 0.0, 2.0]),
            (dev("m1", "nmos", 4, &m, &mi), vec![3.0, 2.0, 0.3, 0.0]),
            (dev("m1", "nmos", 4, &m, &mi), vec![0.3, 2.0, 0.0, -0.5]),
            (dev("m1", "pmos", 4, &m, &mi), vec![0.0, 1.0, 3.0, 3.0]),
            (dev("j1", "njf", 3, &j, &[]), vec![4.0, -0.7, 0.0]),
            (dev("j1", "pjf", 3, &j, &[]), vec![-4.0, 0.7, 0.0]),
        ]
    }

    #[test]
    fn exact_jacobians_agree_with_finite_differences() {
        for (d, v) in zoo() {
            let nt = v.len();
            let l = lin(&d, &v);
            let (_, ni) = node_counts(&d, 27.0, 27.0).unwrap();
            let gmax = l.g.iter().flatten().fold(0.0f64, |m, x| m.max(x.abs()));
            let cmax = l.c.iter().flatten().fold(0.0f64, |m, x| m.max(x.abs()));
            for j in 0..nt {
                let h = 1e-6;
                let (mut vp, mut vm) = (v.clone(), v.clone());
                vp[j] += h;
                vm[j] -= h;
                let (a, b) = (ev(&d, &vp), ev(&d, &vm));
                for i in 0..nt {
                    let fd = (a.currents[i] - b.currents[i]) / (2.0 * h);
                    assert!(
                        (fd - l.g[i][j]).abs() <= 1e-6 * gmax + 1e-14,
                        "{} G[{i}][{j}]: finite difference {fd:e} vs exact {:e}",
                        d.name,
                        l.g[i][j]
                    );
                    if ni == 0 {
                        let fq = (a.charges[i] - b.charges[i]) / (2.0 * h);
                        assert!(
                            (fq - l.c[i][j]).abs() <= 1e-6 * cmax + 1e-24,
                            "{} C[{i}][{j}]: finite difference {fq:e} vs exact {:e}",
                            d.name,
                            l.c[i][j]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn terminals_sum_to_zero_for_random_biases_and_temperatures() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let zoo = zoo();
        let mut ok = 0;
        for trial in 0..400 {
            for (d, v0) in &zoo {
                let scale = [0.5, 3.0, 20.0, 500.0][trial % 4];
                let v: Vec<f64> = v0.iter().map(|x| x + rng.range(-scale, scale)).collect();
                let temp = [27.0, -40.0, 85.0][trial % 3];
                if let Ok(r) = evaluate(d, &v, temp, 27.0) {
                    ok += 1;
                    let imax = r.currents.iter().fold(0.0f64, |m, c| m.max(c.abs()));
                    assert!(r.currents.iter().all(|c| c.is_finite()));
                    assert!(
                        r.currents.iter().sum::<f64>().abs() <= 1e-13 * imax + 1e-300,
                        "{} {:?}: currents {:?}",
                        d.name,
                        v,
                        r.currents
                    );
                    let qmax = r.charges.iter().fold(0.0f64, |m, c| m.max(c.abs()));
                    assert!(r.charges.iter().all(|c| c.is_finite()));
                    assert!(r.charges.iter().sum::<f64>().abs() <= 1e-13 * qmax + 1e-300);
                    for &(a, b, p) in &r.noise {
                        assert!(a < v.len() && b < v.len() && a != b && p.is_finite() && p >= 0.0);
                    }
                }
            }
        }
        assert!(ok > 2000, "most random biases must evaluate ({ok})");
    }

    #[test]
    fn internal_solver_survives_extreme_bias() {
        // 100 V across a diode with 1 ohm series resistance, a 5 V base-emitter drive through rb, ...
        let d = dev("d1", "d", 2, &[("is", 1e-14), ("rs", 1.0)], &[]);
        let r = ev(&d, &[100.0, 0.0]);
        assert!(
            r.currents[0] > 90.0 && r.currents[0] < 100.0,
            "{}",
            r.currents[0]
        );
        let q = dev(
            "q1",
            "npn",
            3,
            &[
                ("is", 1e-16),
                ("rb", 100.0),
                ("re", 1.0),
                ("rc", 5.0),
                ("irb", 1e-3),
                ("rbm", 10.0),
            ],
            &[],
        );
        let r = ev(&q, &[5.0, 5.0, 0.0]);
        assert!(r.currents.iter().all(|c| c.is_finite()));
        assert!(r.currents[1] > 0.01, "base current {}", r.currents[1]);
        let m = dev(
            "m1",
            "nmos",
            4,
            &[("vto", 1.0), ("kp", 1e-3), ("rd", 1e3), ("rs", 1e3)],
            &[("w", 1e-4), ("l", 1e-6)],
        );
        let r = ev(&m, &[1e4, 1e4, 0.0, 0.0]);
        assert!(r.currents[0].is_finite() && r.currents[0] > 0.0);
        // beyond the supported voltage range the call is refused
        assert!(err(&d, &[2e6, 0.0]).contains("exceeds"));
        assert!(err(&d, &[f64::NAN, 0.0]).contains("not finite"));
        assert!(err(&d, &[f64::INFINITY, 0.0]).contains("not finite"));
    }

    #[test]
    fn region_boundaries_are_continuous() {
        // sweep through every breakpoint of the dc equations and watch for jumps
        let check = |d: &Device, base: Vec<f64>, sweep: usize, lo: f64, hi: f64, tol: f64| {
            let n = 6000;
            let mut prev: Option<Vec<f64>> = None;
            let mut scale = 0.0f64;
            let mut all = Vec::new();
            for k in 0..=n {
                let mut v = base.clone();
                v[sweep] = lo + (hi - lo) * k as f64 / n as f64;
                let c = ev(d, &v).currents;
                scale = c.iter().fold(scale, |m, x| m.max(x.abs()));
                all.push(c);
            }
            for w in all.windows(2) {
                for t in 0..w[0].len() {
                    let step = (w[1][t] - w[0][t]).abs();
                    assert!(
                        step <= tol * scale + 1e-12,
                        "{}: jump {step:e} (scale {scale:e}) in sweep of {sweep}",
                        d.name
                    );
                }
                prev = Some(w[1].clone());
            }
            let _ = prev;
        };
        let dio = dev(
            "d1",
            "d",
            2,
            &[
                ("is", 1e-14),
                ("bv", 5.0),
                ("ibv", 1e-3),
                ("isr", 1e-12),
                ("jtun", 1e-12),
            ],
            &[],
        );
        check(&dio, vec![0.0, 0.0], 0, -6.0, 0.9, 0.05);
        let q = dev(
            "q1",
            "npn",
            3,
            &[("is", 1e-15), ("vaf", 50.0), ("ikf", 1e-3), ("ise", 1e-14)],
            &[],
        );
        check(&q, vec![2.0, 0.0, 0.0], 1, -1.0, 0.85, 0.05);
        check(&q, vec![0.0, 0.7, 0.0], 0, -2.0, 4.0, 0.05);
        let m = dev(
            "m1",
            "nmos",
            4,
            &[("vto", 0.7), ("kp", 1e-4), ("lambda", 0.05), ("gamma", 0.4)],
            &[("w", 1e-5), ("l", 1e-6)],
        );
        check(&m, vec![0.0, 2.0, 0.0, 0.0], 0, -3.0, 4.0, 0.05); // through vds = 0 and vdsat
        check(&m, vec![1.0, 0.0, 0.0, 0.0], 1, -1.0, 3.0, 0.05); // through cutoff
        let j = dev(
            "j1",
            "njf",
            3,
            &[("vto", -2.0), ("beta", 1e-3), ("lambda", 0.02), ("b", 0.7)],
            &[],
        );
        check(&j, vec![0.0, -0.5, 0.0], 0, -4.0, 6.0, 0.05); // through vds = 0 and saturation
        check(&j, vec![3.0, 0.0, 0.0], 1, -3.0, 0.5, 0.05);
    }

    #[test]
    fn symmetric_devices_are_symmetric_in_reverse_operation() {
        // a bipolar transistor with equal forward/reverse parameters conducts equally with c and e swapped
        let q = dev(
            "q1",
            "npn",
            3,
            &[
                ("is", 1e-15),
                ("bf", 80.0),
                ("br", 80.0),
                ("nf", 1.0),
                ("nr", 1.0),
                ("vaf", 40.0),
                ("var", 40.0),
                ("ikf", 2e-3),
                ("ikr", 2e-3),
            ],
            &[],
        );
        let a = ev(&q, &[2.0, 0.7, 0.0]);
        let b = ev(&q, &[0.0, 0.7, 2.0]);
        assert_close("ic <-> ie", a.currents[0], b.currents[2], 1e-12, 0.0);
        assert_close("ib", a.currents[1], b.currents[1], 1e-12, 0.0);
        // JFETs are physically symmetric
        let j = dev(
            "j1",
            "njf",
            3,
            &[("vto", -2.0), ("beta", 1e-3), ("lambda", 0.02)],
            &[],
        );
        let a = ev(&j, &[3.0, -0.6, 0.0]);
        let b = ev(&j, &[0.0, -0.6, 3.0]);
        assert_close("jfet d <-> s", a.currents[0], b.currents[2], 1e-9, 1e-15);
        // so are MOSFETs whose drain and source junctions are equal
        let m = dev(
            "m1",
            "nmos",
            4,
            &[
                ("vto", 0.7),
                ("kp", 1e-4),
                ("gamma", 0.4),
                ("lambda", 0.05),
                ("rd", 10.0),
                ("rs", 10.0),
            ],
            &[("w", 1e-5), ("l", 1e-6)],
        );
        let a = ev(&m, &[2.0, 2.5, 0.2, -0.5]);
        let b = ev(&m, &[0.2, 2.5, 2.0, -0.5]);
        assert_close("mos d <-> s", a.currents[0], b.currents[2], 1e-9, 1e-15);
        assert_close("mos bulk", a.currents[3], b.currents[3], 1e-9, 1e-15);
    }

    #[test]
    fn aliases_defaults_and_full_interface_agree() {
        let a = dev(
            "d1",
            "d",
            2,
            &[
                ("is", 1e-14),
                ("cjo", 1e-12),
                ("vj", 0.7),
                ("m", 0.4),
                ("bv", 20.0),
            ],
            &[("perim", 0.0)],
        );
        let b = dev(
            "d1",
            "d",
            2,
            &[
                ("js", 1e-14),
                ("cj0", 1e-12),
                ("pb", 0.7),
                ("mj", 0.4),
                ("vb", 20.0),
            ],
            &[("pj", 0.0)],
        );
        let v = [-3.0, 0.0];
        assert_eq!(ev(&a, &v), ev(&b, &v));
        let q = dev(
            "q1",
            "npn",
            3,
            &[
                ("is", 1e-15),
                ("ik", 1e-3),
                ("va", 50.0),
                ("pe", 0.7),
                ("me", 0.4),
                ("c2", 1e-14),
            ],
            &[],
        );
        let q2 = dev(
            "q1",
            "npn",
            3,
            &[
                ("is", 1e-15),
                ("ikf", 1e-3),
                ("vaf", 50.0),
                ("vje", 0.7),
                ("mje", 0.4),
                ("ise", 1e-14),
            ],
            &[],
        );
        assert_eq!(ev(&q, &[2.0, 0.7, 0.0]), ev(&q2, &[2.0, 0.7, 0.0]));
        // default parameters of the three-terminal and four-terminal transistor agree
        let q3 = dev("q1", "npn", 3, &[("is", 1e-15)], &[]);
        let q4 = dev("q1", "npn", 4, &[("is", 1e-15)], &[]);
        let (r3, r4) = (ev(&q3, &[2.0, 0.7, 0.0]), ev(&q4, &[2.0, 0.7, 0.0, 0.0]));
        assert_eq!(&r4.currents[..3], &r3.currents[..]);
        assert_eq!(r4.currents[3], 0.0);
        // counts and reduced/full solutions
        assert_eq!(node_counts(&q4, 27.0, 27.0).unwrap(), (4, 0));
        let qi = dev(
            "q1",
            "npn",
            4,
            &[("is", 1e-15), ("rb", 10.0), ("re", 1.0)],
            &[],
        );
        assert_eq!(node_counts(&qi, 27.0, 27.0).unwrap(), (4, 2));
        let f = evaluate_full(&q4, &[2.0, 0.7, 0.0, 0.0], 27.0, 27.0).unwrap();
        assert_eq!(&f.currents[..3], &r3.currents[..]);
        assert!(
            evaluate_full(&qi, &[2.0, 0.7, 0.0, 0.0], 27.0, 27.0).is_err(),
            "internal voltages are required"
        );
    }

    #[test]
    fn invalid_devices_and_parameters_are_refused() {
        let v2 = [0.5, 0.0];
        let v3 = [1.0, 0.7, 0.0];
        let v4 = [1.0, 1.0, 0.0, 0.0];
        let cases: Vec<(Device, Vec<f64>, &str)> = vec![
            (
                dev("d1", "d", 2, &[("bogus", 1.0)], &[]),
                v2.to_vec(),
                "unknown parameter `bogus`",
            ),
            (
                dev("d1", "d", 2, &[("is", 1e-14), ("js", 2e-14)], &[]),
                v2.to_vec(),
                "more than once",
            ),
            (
                dev("d1", "d", 2, &[("rsw", 1.0)], &[]),
                v2.to_vec(),
                "not supported",
            ),
            (
                dev("d1", "d", 2, &[("level", 3.0)], &[]),
                v2.to_vec(),
                "level 3",
            ),
            (
                dev("d1", "d", 2, &[("is", f64::NAN)], &[]),
                v2.to_vec(),
                "not finite",
            ),
            (
                dev("d1", "d", 2, &[("m", 1.2)], &[]),
                v2.to_vec(),
                "below 1",
            ),
            (
                dev("d1", "d", 2, &[("n", -1.0)], &[]),
                v2.to_vec(),
                "must be positive",
            ),
            (
                dev("d1", "d", 2, &[("rs", -5.0)], &[]),
                v2.to_vec(),
                "rs must not be negative",
            ),
            (
                dev("d1", "d", 2, &[], &[("area", 0.0)]),
                v2.to_vec(),
                "area must be positive",
            ),
            (
                dev("d1", "d", 2, &[], &[("w", 1e-6)]),
                v2.to_vec(),
                "not supported",
            ),
            (
                dev("d1", "d", 3, &[], &[]),
                vec![0.1, 0.2, 0.3],
                "2 terminals",
            ),
            (dev("d1", "d", 2, &[], &[]), vec![0.1], "expected 2"),
            (
                dev("d1", "d", 2, &[("tlev", 7.0)], &[]),
                v2.to_vec(),
                "tlev",
            ),
            (
                dev("d1", "d", 2, &[("tlev", 0.5)], &[]),
                v2.to_vec(),
                "integer",
            ),
            (
                dev("d1", "d", 2, &[("tnom", -400.0)], &[]),
                v2.to_vec(),
                "nominal temperature",
            ),
            (
                dev("d1", "d", 2, &[], &[("temp", -300.0)]),
                v2.to_vec(),
                "instance temperature",
            ),
            (
                dev("d1", "zener", 2, &[], &[]),
                v2.to_vec(),
                "not supported",
            ),
            (
                dev("q1", "npn", 3, &[("rco", 1.0)], &[]),
                v3.to_vec(),
                "not supported",
            ),
            (
                dev("q1", "npn", 3, &[("ptf", 1e300), ("tf", 1e300)], &[]),
                v3.to_vec(),
                "excess phase",
            ),
            (
                dev("q1", "npn", 3, &[("level", 77.0)], &[]),
                v3.to_vec(),
                "level 77",
            ),
            (
                dev("q1", "npn", 3, &[("cjs", 1e-12)], &[]),
                v3.to_vec(),
                "4th (substrate) terminal",
            ),
            (
                dev("q1", "npn", 3, &[("iss", 1e-15)], &[]),
                v3.to_vec(),
                "4th (substrate) terminal",
            ),
            (
                dev("q1", "npn", 4, &[("subs", 2.0)], &[]),
                v4.to_vec(),
                "subs",
            ),
            (
                dev("q1", "npn", 2, &[], &[]),
                v2.to_vec(),
                "3 or 4 terminals",
            ),
            (
                dev("q1", "npn", 3, &[("bf", 0.0)], &[]),
                v3.to_vec(),
                "bf must be positive",
            ),
            (
                dev("q1", "npn", 3, &[("rb", -1.0)], &[]),
                v3.to_vec(),
                "resistances must not be negative",
            ),
            (
                dev("q1", "npn", 3, &[("tlev", 2.0)], &[]),
                v3.to_vec(),
                "tlev",
            ),
            (
                dev("q1", "npn", 3, &[], &[("m", 0.0)]),
                v3.to_vec(),
                "m must be positive",
            ),
            (
                dev("m1", "nmos", 4, &[("level", 4.0)], &[]),
                v4.to_vec(),
                "level 4",
            ),
            (
                dev("m1", "nmos", 4, &[("uexp", 0.1)], &[]),
                v4.to_vec(),
                "not supported",
            ),
            (dev("m1", "nmos", 3, &[], &[]), v3.to_vec(), "4 terminals"),
            (
                dev("m1", "nmos", 4, &[("nsub", 1e16)], &[]),
                v4.to_vec(),
                "only has an effect together with tox",
            ),
            (
                dev("m1", "nmos", 4, &[("nsub", 1e5), ("tox", 1e-7)], &[]),
                v4.to_vec(),
                "intrinsic density",
            ),
            (
                dev("m1", "nmos", 4, &[("phi", -1.0)], &[]),
                v4.to_vec(),
                "phi is not positive",
            ),
            (
                dev("m1", "nmos", 4, &[("mj", 1.0)], &[]),
                v4.to_vec(),
                "below 1",
            ),
            (
                dev("m1", "nmos", 4, &[], &[("l", 1e-6), ("w", 0.0)]),
                v4.to_vec(),
                "positive",
            ),
            (
                dev("m1", "nmos", 4, &[("ld", 1e-6)], &[("l", 2e-6)]),
                v4.to_vec(),
                "effective channel length",
            ),
            (
                dev("m1", "nmos", 4, &[("nlev", 9.0)], &[]),
                v4.to_vec(),
                "nlev",
            ),
            (
                dev("j1", "njf", 3, &[("level", 3.0)], &[]),
                v3.to_vec(),
                "level 3",
            ),
            (dev("j1", "njf", 4, &[], &[]), v4.to_vec(), "3 terminals"),
            (
                dev("j1", "njf", 3, &[("pb", 1.0), ("vto", 1.0)], &[]),
                v3.to_vec(),
                "pb must differ from vto",
            ),
            (dev("j1", "pmf", 3, &[], &[]), v3.to_vec(), "not supported"),
            (dev("x1", "d", 2, &[], &[]), v2.to_vec(), "device letter"),
            (dev("r1", "npn", 3, &[], &[]), v3.to_vec(), "device letter"),
            (dev("q1", "d", 3, &[], &[]), v3.to_vec(), "not supported"),
        ];
        for (d, v, expect) in cases {
            let e = match evaluate(&d, &v, 27.0, 27.0) {
                Ok(_) => panic!(
                    "{} / {}: expected an error containing `{expect}`",
                    d.name, d.model.kind
                ),
                Err(e) => e,
            };
            assert!(
                e.contains(expect),
                "{} / {}: `{e}` does not contain `{expect}`",
                d.name,
                d.model.kind
            );
        }
        // a nameless device and a non-finite temperature
        let mut anon = dev("", "d", 2, &[], &[]);
        anon.name.clear();
        assert!(evaluate(&anon, &v2, 27.0, 27.0).is_err());
        let d = dev("d1", "d", 2, &[], &[]);
        assert!(evaluate(&d, &v2, f64::NAN, 27.0).is_err());
        assert!(evaluate(&d, &v2, 27.0, f64::INFINITY).is_err());
    }

    #[test]
    fn hot_and_cold_extremes_never_panic() {
        let mut rng = Rng(99);
        for (d, v) in zoo() {
            for temp in [-273.0, -200.0, -100.0, 0.0, 400.0, 2000.0, 9000.0] {
                let _ = evaluate(&d, &v, temp, 27.0);
                let _ = linearize(&d, &v, temp, rng.range(-100.0, 400.0));
            }
        }
    }
}

// Meyer capacitances are path dependent. Keep physical S/D indexing across
// channel reversal. Only an accepted time point may advance this history.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct Meyer {
    previous: Option<[f64; 3]>,
    half: [f64; 3],
    charge: [f64; 3],
}

impl Meyer {
    fn stamp(
        self,
        out: &mut [D],
        voltage: [D; 3],
        term: [usize; 3],
        half: [f64; 3],
        overlap: [f64; 3],
        next: Option<&mut Self>,
    ) -> Vec<f64> {
        let mut charge = [0.; 3];
        for j in 0..3 {
            let c = overlap[j]
                + if self.previous.is_some() {
                    self.half[j] + half[j]
                } else {
                    2. * half[j]
                };
            let delta = voltage[j] - self.previous.map_or(0., |v| v[j]);
            let q = delta * c + self.charge[j];
            out[1] = out[1] + q;
            out[term[j]] = out[term[j]] - q;
            charge[j] = q.v;
        }
        if let Some(next) = next {
            *next = Self {
                previous: Some(voltage.map(|x| x.v)),
                charge,
                half,
            };
        }
        charge.to_vec()
    }
}

pub(super) fn soi_pd(d: &Device) -> bool {
    soi_pins(d).is_some()
}

pub(super) fn soi_pins(d: &Device) -> Option<[usize; 3]> {
    match &d.prepared.as_ref()?.current().core.kind {
        Kind::Soi(m) => m.truncation_pins(),
        _ => None,
    }
}

fn trial_meyer(d: &Device, local: &[D], temp: f64, tnom: f64) -> Result<Meyer, String> {
    timed!("meyer");
    let mut state = Meyer::default();
    let next = Some(&mut state);
    let mut scratch = Scratch::default();
    match &resolved(d, temp, tnom, &mut scratch)?.kind {
        Kind::Vdmos(m) => return Ok(m.state(local)),
        Kind::Fet(m) => m.eval(local, 1., false, next),
        Kind::Hfet(m) => m.eval(local, 1., next),
        Kind::Mos(m) => m.eval(local, 1., false, d.meyer_state.as_deref(), next, None),
        Kind::Mos23(m) => m.eval(local, 1., false, next, None),
        _ => return Err("Meyer state assigned to an incompatible device".into()),
    };
    Ok(state)
}

pub(super) fn accept_meyer(c: &mut crate::Circuit, x: &[f64]) -> Result<(), String> {
    let nominal = c.options.get("tnom").copied().unwrap_or(27.);
    for d in &mut c.devices {
        if (matches!(d.model.kind.as_str(), "vdmosn" | "vdmosp") || fet::gate_history(d))
            && d.meyer_state.is_none()
        {
            d.meyer_state = Some(Box::default());
        }
        if d.meyer_state.is_none() {
            continue;
        }
        let local: Vec<_> = d.local(x).into_iter().map(D::c).collect();
        let state = trial_meyer(d, &local, c.temp, nominal)?;
        if let Some(dest) = d.meyer_state.as_deref_mut() {
            *dest = state;
        }
    }
    Ok(())
}
