//! MOSFET levels 2, 3, 6 and 9 (Grove-Frohman, nth-power and the
//! semi-empirical short-channel model) with Meyer gate capacitances.
//!
//! The equations, parameter names, defaults and temperature scaling follow the
//! behaviour of the classic SPICE3/ngspice `mos2`, `mos3`, `mos6` and `mos9` routines
//! (`*set`, `*temp`, `*load`, `*acld`, `*noi`); the Rust below is an independent,
//! stateless implementation written against the model equations.
//!
//! # Structure
//! * The drain current is written once per level as a function of the
//!   mode-oriented bias `(lvgs, lvds, lvbs)` that is generic over [`Real`], so
//!   it runs on plain `f64` (charge quadrature, root finding) and on the
//!   forward-mode dual numbers [`D`] used by the rest of the module.
//!   Where the historical AC model differs from a direct derivative,
//!   adjust the local partials before mapping them to node voltages.
//! * Gate capacitances are Meyer's.  The charges returned to the host are the
//!   line integrals of the (half) Meyer capacitances along the gate voltage with
//!   the other terminals frozen, so they are functions of the terminal voltages
//!   with the correct values, and their Jacobian is the symmetric Meyer
//!   capacitance matrix that ngspice stamps in an AC analysis
//!   (`2 * C_meyer + overlap`, junction depletion capacitances).
//!
//! # Deliberate limits
//! * `.options badmos3`, the sensitivity parameters and `xd` / `alpha` of level 3
//!   (inputs that ngspice's model parameter routine ignores) are rejected.
//! * `ic`, `icvds`... are accepted and ignored like for level 1 (the host owns
//!   initial conditions).
//! * Body junctions include the default SPICE shunt conductance of 1 pS.
use super::*;

/// Permittivity of silicon [F/m].
const EPSSIL: f64 = 11.7 * 8.854214871e-12;
/// Smallest gate-source overdrive scale of Meyer's model (saturation voltage floor).
const MAGIC_VDS: f64 = 0.025;

// ---------------------------------------------------------------------------
// Scalars and dual numbers behind one interface.
// ---------------------------------------------------------------------------

trait Real:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + Add<f64, Output = Self>
    + Sub<f64, Output = Self>
    + Mul<f64, Output = Self>
    + Div<f64, Output = Self>
{
    /// Constant.
    fn k(v: f64) -> Self;
    fn val(self) -> f64;
    /// Independent gate, drain and body slopes in the oriented channel.
    fn slopes(self) -> [f64; 3] {
        [0.0; 3]
    }
    fn stamp(self, _slopes: [f64; 3]) -> Self {
        self
    }
    fn sqrt(self) -> Self;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    /// Same derivatives, different value.
    fn with_val(self, v: f64) -> Self;
    /// Root `x` of `F(x; p) = 0` with `f = F(x; p)` carrying the parameter
    /// derivatives and `fx = dF/dx`: implicit-function derivative.
    fn root(x: f64, f: Self, fx: f64) -> Self;
}

impl Real for f64 {
    fn k(v: f64) -> f64 {
        v
    }
    fn val(self) -> f64 {
        self
    }
    fn sqrt(self) -> f64 {
        f64::sqrt(self)
    }
    fn exp(self) -> f64 {
        f64::exp(self)
    }
    fn ln(self) -> f64 {
        f64::ln(self)
    }
    fn with_val(self, v: f64) -> f64 {
        v
    }
    fn root(x: f64, _f: f64, _fx: f64) -> f64 {
        x
    }
}

impl Real for D {
    fn slopes(self) -> [f64; 3] {
        [self.g[0], self.g[1], self.g[2]]
    }
    fn stamp(mut self, slopes: [f64; 3]) -> Self {
        self.g[..3].copy_from_slice(&slopes);
        self
    }
    fn k(v: f64) -> D {
        D::c(v)
    }
    fn val(self) -> f64 {
        self.v
    }
    fn sqrt(self) -> D {
        D::sqrt(self)
    }
    fn exp(self) -> D {
        D::exp(self)
    }
    fn ln(self) -> D {
        D::ln(self)
    }
    fn with_val(self, v: f64) -> D {
        D { v, g: self.g }
    }
    fn root(x: f64, f: D, fx: f64) -> D {
        let mut g = f.g;
        for e in g.iter_mut() {
            *e = -*e / fx;
        }
        D { v: x, g }
    }
}

fn tmax<T: Real>(a: T, b: f64) -> T {
    if a.val() > b {
        a
    } else {
        T::k(b)
    }
}

/// `max(a, b)` keeping the derivatives of whichever is larger.
fn tmax2<T: Real>(a: T, b: T) -> T {
    if a.val() > b.val() {
        a
    } else {
        b
    }
}

fn tmin<T: Real>(a: T, b: T) -> T {
    if a.val() < b.val() {
        a
    } else {
        b
    }
}

fn cube<T: Real>(a: T) -> T {
    a * a * a
}

// ---------------------------------------------------------------------------
// Parameters.
// ---------------------------------------------------------------------------

const MOS2_MODEL: Table = &[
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
    ("delta", &[]),
    ("uexp", &[]),
    ("ucrit", &[]),
    ("vmax", &[]),
    ("xj", &[]),
    ("neff", &[]),
    ("nfs", &[]),
    ("tnom", &[]),
    ("kf", &[]),
    ("af", &[]),
    ("nlev", &[]),
    ("gdsnoi", &[]),
];

const MOS6_MODEL: Table = &[
    ("level", &[]),
    ("vto", &["vt0"]),
    ("kc", &[]),
    ("nc", &[]),
    ("kv", &[]),
    ("nv", &[]),
    ("gamma1", &[]),
    ("sigma", &[]),
    ("lambda0", &[]),
    ("lambda1", &[]),
    // These two are parsed but unused in the level 6 current law.
    ("nvth", &[]),
    ("ps", &[]),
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
];

const MOS3_MODEL: Table = &[
    ("level", &[]),
    ("vto", &["vt0"]),
    ("kp", &[]),
    ("gamma", &[]),
    ("phi", &[]),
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
    ("xl", &[]),
    ("wd", &[]),
    ("xw", &[]),
    ("delvto", &["delvt0"]),
    ("u0", &["uo"]),
    ("fc", &[]),
    ("nsub", &[]),
    ("tpg", &[]),
    ("nss", &[]),
    ("vmax", &[]),
    ("xj", &[]),
    ("nfs", &[]),
    ("eta", &[]),
    ("delta", &[]),
    ("theta", &[]),
    ("kappa", &[]),
    ("tnom", &[]),
    ("kf", &[]),
    ("af", &[]),
    ("nlev", &[]),
    ("gdsnoi", &[]),
];

/// Flags carried by the type, and parameters whose model-parameter routine
/// ngspice does not implement (level 3 `xd`, `alpha`, `input_delta`).
const MOS2_UNSUPPORTED: &[&str] = &["type", "nmos", "pmos", "xd", "alpha"];
const MOS3_UNSUPPORTED: &[&str] = &["type", "nmos", "pmos", "xd", "alpha", "input_delta"];

/// Model keys of a level read here, and the ngspice keys it refuses.
pub(super) fn model_keys(level: f64) -> Option<(Table, &'static [&'static str])> {
    match level {
        2. => Some((MOS2_MODEL, MOS2_UNSUPPORTED)),
        3. | 9. => Some((MOS3_MODEL, MOS3_UNSUPPORTED)),
        6. => Some((MOS6_MODEL, MOS2_UNSUPPORTED)),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Level {
    Two,
    Three,
    Six,
    Nine,
}

#[derive(Clone, Copy)]
struct PowerLaw {
    kv: f64,
    nv: f64,
    nc: f64,
    gamma1: f64,
    sigma: f64,
    lambda1: f64,
}

/// Temperature adjusted, geometry scaled device.
pub(super) struct Mos23 {
    history: Option<super::Meyer>,
    power: PowerLaw,
    level: Level,
    pub(super) ty: f64,
    /// Thermal voltage at the instance temperature.
    pub(super) vt: f64,
    temp_k: f64,
    // geometry
    m: f64,
    /// Instance width as given (noise formulas use it directly).
    w: f64,
    /// Effective width and length of the channel.
    we: f64,
    le: f64,
    /// `kp * m * We / Le` at the instance temperature.
    beta: f64,
    /// Gate-oxide capacitance per area and of the whole channel (with `m`).
    cox: f64,
    oxide_cap: f64,
    // threshold and body effect
    pub(super) tphi: f64,
    pub(super) tvbi: f64,
    pub(super) gamma: f64,
    // level 2
    lambda: f64,
    delta: f64,
    uexp: f64,
    ucrit: f64,
    neff: f64,
    xd: f64,
    sbiarg: f64,
    // level 3
    eta: f64,
    theta: f64,
    kappa: f64,
    alpha: f64,
    coeff_dep_lay_width: f64,
    narrow_factor: f64,
    tsurfmob: f64,
    // both
    vmax: f64,
    xj: f64,
    nfs: f64,
    nsub: f64,
    ld: f64,
    u0: f64,
    // junctions
    gd: f64,
    gs: f64,
    pub(super) dsat: f64,
    pub(super) ssat: f64,
    cgso: f64,
    cgdo: f64,
    cgbo: f64,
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
    // noise
    kf: f64,
    af: f64,
    nlev: Option<i64>,
    gdsnoi: f64,
    /// Width and length entering the flicker noise formulas.
    wn: f64,
    ln: f64,
    tkp: f64,
    pub(super) di: usize,
    pub(super) si: usize,
}

pub(super) fn build(
    d: &Device,
    temp_c: f64,
    tnom_c: f64,
    label: &str,
    nmos: bool,
    level: Level,
) -> Result<Core, String> {
    need((d.nodes.len() - d.internal) == 4, || {
        format!(
            "{label}: a MOSFET has 4 terminals (d g s b), got {}",
            (d.nodes.len() - d.internal)
        )
    })?;
    let what = label;
    let l3 = matches!(level, Level::Three | Level::Nine);
    let l6 = level == Level::Six;
    let (table, unsupported) = if l3 {
        (MOS3_MODEL, MOS3_UNSUPPORTED)
    } else if l6 {
        (MOS6_MODEL, MOS2_UNSUPPORTED)
    } else {
        (MOS2_MODEL, MOS2_UNSUPPORTED)
    };
    let mp = Pm::parse(
        &d.model.params,
        table,
        unsupported,
        &format!("{label} model"),
    )?;
    if level == Level::Nine {
        need(!mp.has("nlev") && !mp.has("gdsnoi"), || {
            format!("{what}: nlev and gdsnoi are not supported by level 9")
        })?;
    }
    let power = PowerLaw {
        kv: mp.or("kv", 2.0),
        nv: mp.or("nv", 0.5),
        nc: mp.or("nc", 1.0),
        gamma1: mp.or("gamma1", 0.0),
        sigma: mp.or("sigma", 0.0),
        lambda1: mp.or("lambda1", 0.0),
    };
    need(power.kv > 0.0 && power.nc > 0.0 && power.nv >= 0.0, || {
        format!("{what}: kv and nc must be positive and nv nonnegative")
    })?;
    let ip = Pm::parse(&d.params, MOS_INST, MOS_INST_UNSUPPORTED, label)?;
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
    let (xl, wd, xw, delvt0) = if l3 {
        (
            mp.or("xl", 0.0),
            mp.or("wd", 0.0),
            mp.or("xw", 0.0),
            mp.or("delvto", 0.0),
        )
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };
    let le = l - 2.0 * ld + xl;
    let we = if l3 { w - 2.0 * wd + xw } else { w };
    need(le > 0.0, || {
        format!("{what}: effective channel length {le} is not positive")
    })?;
    need(we > 0.0, || {
        format!("{what}: effective channel width {we} is not positive")
    })?;

    // --- model preprocessing at the nominal temperature
    let vtnom = nom * KOQ;
    let fact1 = nom / REFTEMP;
    let kt1 = KB * nom;
    let egfet1 = 1.16 - (7.02e-4 * nom * nom) / (nom + 1108.0);
    let arg1 = -egfet1 / (kt1 + kt1) + 1.1150877 / (KB * (REFTEMP + REFTEMP));
    let pbfact1 = -2.0 * vtnom * (1.5 * fact1.ln() + Q * arg1);
    let mut phi = mp.or("phi", 0.6);
    need(phi > 0.0, || format!("{what}: phi is not positive"))?;
    let tox = mp.or("tox", if l6 { 0.0 } else { 1e-7 });
    need((tox > 0.0 || (l6 && tox == 0.0)) && tox.is_finite(), || {
        format!("{what}: tox must be positive")
    })?;
    let cox = if tox == 0.0 {
        0.0
    } else {
        3.9 * 8.854214871e-12 / tox
    };
    let u0 = mp.or("u0", 600.0);
    need(u0 >= 0.0, || format!("{what}: u0 must not be negative"))?;
    let gain_key = if l6 { "kc" } else { "kp" };
    let kp = match mp.get(gain_key) {
        Some(k) => k,
        None if l6 && cox == 0.0 => 5e-5,
        None if l6 => 0.5 * u0 * 1e-4 * cox,
        None => u0 * 1e-4 * cox,
    };
    need(kp >= 0.0 && kp.is_finite(), || {
        format!("{what}: {gain_key} must not be negative")
    })?;
    let mut gamma = mp.or("gamma", 0.0);
    let mut vt0 = mp.or("vto", 0.0);
    let nsub = mp.or("nsub", 0.0);
    let mut xd = 0.0;
    let mut alpha = 0.0;
    let mut cdlw = 0.0;
    if let Some(ns) = mp.get("nsub").filter(|_| cox > 0.0) {
        // the intrinsic density follows the temperature at level 3
        let ni = if l3 {
            let nifact = (nom / 300.0) * (nom / 300.0).sqrt();
            let nifact = nifact * (0.5 * egfet1 * (1.0 / 300.0 - 1.0 / nom) / KOQ).exp();
            1.45e16 * nifact
        } else {
            1.45e16
        };
        need(ns * 1e6 > ni, || format!("{what}: Nsub < Ni"))?;
        if !mp.has("phi") {
            phi = (2.0 * vtnom * (ns * 1e6 / ni).ln()).max(0.1);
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
            gamma = (2.0 * EPSSIL * Q * ns * 1e6).sqrt() / cox;
        }
        if !mp.has("vto") {
            let nss = mp.or("nss", 0.0);
            let vfb = wkfngs - nss * 1e4 * Q / cox;
            vt0 = vfb + ty * (gamma * phi.sqrt() + phi);
        }
        if l3 {
            alpha = (EPSSIL + EPSSIL) / (Q * ns * 1e6);
            cdlw = alpha.sqrt();
        } else {
            xd = ((EPSSIL + EPSSIL) / (Q * ns * 1e6)).sqrt();
        }
    } else if cox > 0.0 && (mp.has("tpg") || mp.has("nss")) {
        // like level 1: these only act through nsub
        let k = if mp.has("tpg") { "tpg" } else { "nss" };
        return Err(format!(
            "{what}: parameter `{k}` only has an effect together with nsub"
        ));
    }
    need(gamma >= 0.0, || {
        format!("{what}: gamma must not be negative")
    })?;
    let fc = mp.or("fc", 0.5);
    need((0.0..1.0).contains(&fc), || {
        format!("{what}: fc must be in [0, 1)")
    })?;
    let pbm = mp.or("pb", 0.8);
    let mj = mp.or("mj", 0.5);
    let mjsw = mp.or("mjsw", if l6 { 0.5 } else { 0.33 });
    need(pbm > 0.0, || format!("{what}: pb must be positive"))?;
    need(mj < 1.0 && mjsw < 1.0, || {
        format!("{what}: mj and mjsw must be below 1")
    })?;
    let vmax = mp.or("vmax", 0.0);
    let neff = mp.or("neff", 1.0);
    need(vmax >= 0.0, || format!("{what}: vmax must not be negative"))?;
    need(neff > 0.0, || format!("{what}: neff must be positive"))?;
    let xj = mp.or("xj", 0.0);
    need(xj >= 0.0, || format!("{what}: xj must not be negative"))?;
    let nfs = mp.or("nfs", 0.0);
    need(nfs >= 0.0, || format!("{what}: nfs must not be negative"))?;
    let delta = mp.or("delta", 0.0);
    let kappa = mp.or("kappa", 0.2);
    need(kappa >= 0.0, || {
        format!("{what}: kappa must not be negative")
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
    let tsurfmob = u0 / ratio4;
    let phio = (phi - pbfact1) / fact1;
    let tphi = fact2 * phio + pbfact;
    need(tphi > 0.0, || {
        format!("{what}: temperature adjusted phi is not positive")
    })?;
    let tvbi =
        delvt0 + vt0 - ty * (gamma * phi.sqrt()) + 0.5 * (egfet1 - egfet) + ty * 0.5 * (tphi - phi);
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
    // Level 9 keeps the classic SPICE3 flicker formula.
    let nlev = if level == Level::Nine {
        None
    } else {
        Some(mp.int("nlev", what)?.unwrap_or(2))
    };
    need(nlev.is_none_or(|n| (0..=3).contains(&n)), || {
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
    let mos = Mos23 {
        power,
        history: d.meyer_state.as_deref().copied(),
        level,
        ty,
        vt,
        temp_k: t,
        m,
        w,
        we,
        le,
        beta: tkp * m * we / le,
        cox,
        oxide_cap: cox * le * m * we,
        tphi,
        tvbi,
        gamma,
        lambda: mp.or("lambda0", mp.or("lambda", 0.0)),
        delta,
        uexp: mp.or("uexp", 0.0),
        ucrit: mp.or("ucrit", 1e4),
        neff,
        xd,
        sbiarg: tbulkpot.sqrt(),
        eta: mp.or("eta", 0.0),
        theta: mp.or("theta", 0.0),
        kappa,
        alpha,
        coeff_dep_lay_width: cdlw,
        narrow_factor: if l3 {
            delta * 0.5 * std::f64::consts::PI * EPSSIL / cox
        } else {
            0.0
        },
        tsurfmob,
        vmax,
        xj,
        nfs,
        nsub,
        ld,
        u0,
        gd,
        gs,
        dsat,
        ssat,
        cgso: mp.or("cgso", 0.0) * m * we,
        cgdo: mp.or("cgdo", 0.0) * m * we,
        cgbo: mp.or("cgbo", 0.0) * m * le,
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
        wn: if l3 { w - 2.0 * wd } else { w },
        ln: l - 2.0 * ld,
        tkp,
        di,
        si,
    };
    need(
        mos.beta.is_finite() && mos.oxide_cap.is_finite() && mos.tvbi.is_finite(),
        || format!("{what}: parameters overflow"),
    )?;
    Ok(Core {
        gmin: d.gmin,
        kind: Kind::Mos23(mos),
        nt: 4,
        ni,
        owner,
        label: label.to_string(),
    })
}

// ---------------------------------------------------------------------------
// Meyer capacitances.
// ---------------------------------------------------------------------------

/// Meyer's capacitances as functions of the mode-oriented overdrive.
///
/// `vgst = vgs - von`, `vds >= 0` the channel voltage, `vdsat` the saturation
/// voltage (floored at 25 mV), `cox` the oxide capacitance of the channel.
/// Returns the *half* capacitances `(gate-source, gate-drain, gate-bulk)`; the
/// small-signal value is twice this (`2 * C + overlap`).
pub(super) fn meyer_half(vgst: f64, vds: f64, vdsat: f64, phi: f64, cox: f64) -> (f64, f64, f64) {
    let vdsat = vdsat.max(MAGIC_VDS);
    if vgst <= -phi {
        (0.0, 0.0, cox / 2.0)
    } else if vgst <= -phi / 2.0 {
        (0.0, 0.0, -vgst * cox / (2.0 * phi))
    } else if vgst <= 0.0 {
        let cgb = -vgst * cox / (2.0 * phi);
        let cgs = vgst * cox / (1.5 * phi) + cox / 3.0;
        if vds >= vdsat {
            (cgs, 0.0, cgb)
        } else {
            let vddif = 2.0 * vdsat - vds;
            let vddif1 = vdsat - vds;
            let vddif2 = vddif * vddif;
            (
                cgs * (1.0 - vddif1 * vddif1 / vddif2),
                cgs * (1.0 - vdsat * vdsat / vddif2),
                cgb,
            )
        }
    } else if vdsat <= vds {
        (cox / 3.0, 0.0, 0.0)
    } else {
        let vddif = 2.0 * vdsat - vds;
        let vddif1 = vdsat - vds;
        let vddif2 = vddif * vddif;
        (
            cox * (1.0 - vddif1 * vddif1 / vddif2) / 3.0,
            cox * (1.0 - vdsat * vdsat / vddif2) / 3.0,
            0.0,
        )
    }
}

/// 4-point Gauss-Legendre nodes (on `[-1, 1]`) and weights.
const GL4: [(f64, f64); 4] = [
    (-0.861_136_311_594_052_6, 0.347_854_845_137_453_9),
    (-0.339_981_043_584_856_3, 0.652_145_154_862_546_1),
    (0.339_981_043_584_856_3, 0.652_145_154_862_546_1),
    (0.861_136_311_594_052_6, 0.347_854_845_137_453_9),
];

// ---------------------------------------------------------------------------
// Drain current.
// ---------------------------------------------------------------------------

/// Result of the intrinsic evaluation in the mode-oriented frame.
#[derive(Clone, Copy)]
struct Dc<T> {
    /// Channel current (drain to source in the oriented frame).
    cd: T,
    /// Turn-on voltage (including the fast-surface-state shift).
    von: T,
    /// Saturation voltage.
    vdsat: T,
}

impl Mos23 {
    fn dc<T: Real>(&self, lvgs: T, lvds: T, lvbs: T) -> Dc<T> {
        match self.level {
            Level::Two => self.moseq2(lvgs, lvds, lvbs),
            // Level 9 shares the corrected short-channel equations with level 3.
            Level::Three | Level::Nine => self.moseq3(lvgs, lvds, lvbs),
            Level::Six => self.moseq6(lvgs, lvds, lvbs),
        }
    }

    /// Level 6 uses separate powers for saturation voltage and current.
    /// A quadratic in Vds/Vdsat joins the low-voltage branch with zero
    /// slope at saturation. Dual numbers propagate all three bias slopes.
    fn moseq6<T: Real>(&self, gate: T, drain: T, bulk: T) -> Dc<T> {
        let p = self.power;
        let root = if bulk.val() <= 0.0 {
            (T::k(self.tphi) - bulk).sqrt()
        } else {
            let a = self.tphi.sqrt();
            tmax(T::k(a) - bulk / (2.0 * a), 0.0)
        };
        let von = T::k(self.tvbi * self.ty) + root * self.gamma - bulk * p.gamma1 - drain * p.sigma;
        let over = gate - von;
        if over.val() <= 0.0 {
            return Dc {
                cd: T::k(0.0),
                von,
                vdsat: T::k(0.0),
            };
        }
        let log = over.ln();
        let vdsat = (log * p.nv).exp() * p.kv;
        let modulation = T::k(1.0) + drain * (T::k(self.lambda) - bulk * p.lambda1);
        let mut cd = (log * p.nc).exp() * self.beta * modulation;
        if drain.val() < vdsat.val() {
            let ratio = drain / vdsat;
            cd = cd * ratio * (T::k(2.0) - ratio);
        }
        Dc { cd, von, vdsat }
    }

    /// Level 2: Grove-Frohman model.
    fn moseq2<T: Real>(&self, lvgs: T, lvds: T, lvbs: T) -> Dc<T> {
        let zero = T::k(0.0);
        let tphi = self.tphi;
        let sphi = tphi.sqrt();
        let sphi3 = tphi * sphi;
        let le = self.le;
        let vt = self.vt;
        let phi_min_vbs = -lvbs + tphi;
        // sqrt(phi - vbs), continued by a rational function for forward bias
        let (sarg1, dsrgdb) = if lvbs.val() <= 0.0 {
            let s = phi_min_vbs.sqrt();
            (s, T::k(-0.5) / s)
        } else {
            let s = T::k(sphi) / (lvbs * (0.5 / tphi) + 1.0);
            (s, s * s * (-0.5 / sphi3))
        };
        let x = lvbs - lvds;
        let (barg, dbrgdb) = if x.val() <= 0.0 {
            let b = (phi_min_vbs + lvds).sqrt();
            (b, T::k(-0.5) / b)
        } else {
            let b = T::k(sphi) / (x * (0.5 / tphi) + 1.0);
            (b, b * b * (-0.5 / sphi3))
        };
        // narrow-channel effect
        let unscaled = self.cox * le * self.w;
        let factor = 0.125 * self.delta * 2.0 * std::f64::consts::PI * EPSSIL / unscaled * le;
        let eta = 1.0 + factor;
        let vbin = phi_min_vbs * factor + self.tvbi * self.ty;
        // short-channel effect on the body factor
        let (gamasd, dgddvb) = if self.gamma > 0.0 || self.nsub > 0.0 {
            let (mut argss, mut argsd) = (zero, zero);
            let (mut dbargs, mut dbargd) = (zero, zero);
            if self.xj > 0.0 {
                let xws = sarg1 * self.xd;
                let xwd = barg * self.xd;
                let tmp = 2.0 / self.xj;
                let args = (xws * tmp + 1.0).sqrt();
                let argd = (xwd * tmp + 1.0).sqrt();
                let t2 = 0.5 * self.xj / le;
                argss = (args - 1.0) * t2;
                argsd = (argd - 1.0) * t2;
                let t3 = 0.5 / le;
                dbargs = dsrgdb * self.xd * t3 / args;
                dbargd = dbrgdb * self.xd * t3 / argd;
            }
            (
                (-argss - argsd + 1.0) * self.gamma,
                -(dbargs + dbargd) * self.gamma,
            )
        } else {
            (T::k(self.gamma), zero)
        };
        let mut von = vbin + gamasd * sarg1;
        let mut slope_factor = [0.0; 3];
        let fss = self.nfs != 0.0 && self.oxide_cap != 0.0;
        let mut argg = zero;
        if fss {
            let cfs = Q * self.nfs * 1e4;
            let cdonco = -(gamasd * dsrgdb + dgddvb * sarg1) + factor;
            let xn = cdonco + (1.0 + cfs / self.cox);
            // The level-2 interface-state slope uses the curvature of
            // each depletion edge, with the historical short-channel sign.
            let mut curvature = 0.0;
            if self.xj > 0.0 {
                for (height, gradient) in [(sarg1, dsrgdb), (barg, dbrgdb)] {
                    let width = (1.0 + 2.0 * self.xd * height.val() / self.xj).sqrt();
                    let edge = gradient.val().powi(2) * self.xd / (self.xj * width.powi(2));
                    curvature += (gradient.slopes()[2] + edge) / width;
                }
                curvature *= 0.5 * self.gamma * self.xd / le;
            }
            slope_factor[1] = gamasd.slopes()[1] * dsrgdb.val();
            slope_factor[2] = 2.0 * dgddvb.val() * dsrgdb.val()
                + gamasd.val() * dsrgdb.slopes()[2]
                + curvature * sarg1.val();
            let tmp = xn.stamp(slope_factor) * vt;
            von = von + tmp;
            argg = T::k(1.0) / tmp;
        } else if lvgs.val() <= vbin.val() {
            // cutoff
            return Dc {
                cd: zero,
                von,
                vdsat: zero,
            };
        }
        let vgst = lvgs - von.stamp([0.0, 0.0, von.slopes()[2]]);
        let sarg3 = cube(sarg1);

        // mobility degradation by the vertical field
        let crit = self.ucrit * 100.0 * EPSSIL / self.cox;
        let (ufact, ueff) = if vgst.val() > crit {
            let u = ((T::k(crit) / vgst).ln() * self.uexp).exp();
            (u, u * (self.u0 * 1e-4))
        } else {
            (T::k(1.0), T::k(self.u0 * 1e-4))
        };

        // saturation voltage (Grove-Frohman, optionally with velocity saturation)
        let vgsx = if fss { tmax2(lvgs, von) } else { lvgs };
        let gammad_e = gamasd / eta;
        let mut vdsat = if gammad_e.val() > 0.0 {
            let gammd2 = gammad_e * gammad_e;
            let argv = (vgsx - vbin) / eta + phi_min_vbs;
            if argv.val() <= 0.0 {
                zero
            } else {
                let arg1 = (argv * 4.0 / gammd2 + 1.0).sqrt();
                let raw = (vgsx - vbin) / eta + gammd2 * (-arg1 + 1.0) * 0.5;
                // ngspice keeps the slopes when it cuts the value to zero, so a
                // device just below its threshold has a gate slope.
                raw.with_val(raw.val().max(0.0))
            }
        } else {
            let raw = (vgsx - vbin) / eta;
            raw.with_val(raw.val().max(0.0)).stamp([1.0, 0.0, 0.0])
        };
        if self.vmax > 0.0 {
            let v1 = (vgsx - vbin) / eta + phi_min_vbs;
            let v2 = phi_min_vbs;
            let xv = T::k(self.vmax * le) / ueff;
            let a1 = gammad_e / 0.75;
            let b1 = (v1 + xv) * -2.0;
            let c1 = gammad_e * xv * -2.0;
            let d1 = v1 * (v2 + xv) * 2.0 - v2 * v2 - gammad_e * sarg3 * (4.0 / 3.0);
            if let Some(x) = baum_root(a1.val(), b1.val(), c1.val(), d1.val()) {
                let xt = T::k(x);
                let poly = xt * xt * xt * xt + a1 * (xt * xt * xt) + b1 * (xt * xt) + c1 * xt + d1;
                let fx = 4.0 * x * x * x + 3.0 * a1.val() * x * x + 2.0 * b1.val() * x + c1.val();
                let xr = T::root(x, poly, fx);
                vdsat = xr * xr - phi_min_vbs;
            }
        }

        // channel length modulation
        let mut xlamda = T::k(self.lambda);
        let bsarg;
        let bodys;
        {
            let y = lvbs - vdsat;
            bsarg = if y.val() <= 0.0 {
                (vdsat + phi_min_vbs).sqrt()
            } else {
                T::k(sphi) / (y * (0.5 / tphi) + 1.0)
            };
            bodys = cube(bsarg) - sarg3;
        }
        // Velocity-saturation partials follow the local channel-field
        // balance at fixed mobility, independent of the quartic solver.
        let mut sat_slope = vdsat.slopes();
        sat_slope[1] = 0.0;
        if self.vmax > 0.0 && lvds.val() != 0.0 {
            let u = ueff.val();
            let speed = self.vmax * le;
            let gamma = gamasd.val();
            let root = bsarg.val();
            let grad = if lvbs.val() <= vdsat.val() {
                -0.5 / root
            } else {
                -0.5 * root * root / sphi3
            };
            let q = (vgsx.val() - vbin.val()) / eta - vdsat.val() - gamma * root;
            let denom = speed * (1.0 - gamma * grad) + u * q;
            let body_grad = 2.0 * gamma * (root * root * grad - sarg1.val().powi(2) * dsrgdb.val());
            if denom != 0.0 {
                sat_slope[0] = (speed - u * vdsat.val()) / (eta * denom);
                sat_slope[2] = (speed * (factor / eta - gamma * grad)
                    + u * (body_grad - dgddvb.val() * bodys.val() / 1.5) / eta)
                    / denom;
            }
        }
        vdsat = vdsat.stamp(sat_slope);
        let mut length_slope = 0.0;
        if lvds.val() != 0.0 && self.nsub != 0.0 && (self.lambda.is_nan() || self.lambda <= 0.0) {
            if self.vmax <= 0.0 {
                let argv = (lvds - vdsat) * 0.25;
                let sargv = (argv * argv + 1.0).sqrt();
                let arg1 = (argv + sargv).sqrt();
                xlamda = arg1 * self.xd / (lvds * le);
                length_slope = xlamda.val() * lvds.val() / (8.0 * sargv.val());
            } else {
                let xdv = self.xd / self.neff.sqrt();
                let xlv = T::k(self.vmax * xdv * 0.5) / ueff;
                let argv = tmax(lvds - vdsat, 0.0);
                let xls = (xlv * xlv + argv).sqrt();
                xlamda = (xls - xlv) * xdv / (lvds * le);
                length_slope = xdv / (2.0 * le * xls.val());
            }
        }
        // limit the channel shortening at punch-through
        let mut xwb = self.xd * self.sbiarg;
        let xld = le - xwb;
        let mut clfact = -(xlamda * lvds) + 1.0;
        if length_slope != 0.0 {
            clfact = clfact.stamp([
                sat_slope[0] * length_slope,
                -length_slope,
                sat_slope[2] * length_slope,
            ]);
        }
        let mut xleff = clfact * le;
        let deltal = (-clfact + 1.0) * le;
        if self.nsub == 0.0 {
            xwb = 0.25e-6;
        }
        if xleff.val() < xwb {
            xleff = T::k(xwb) / ((deltal - xld) / xwb + 1.0);
            clfact = xleff / le;
        }
        let beta1 = ufact * self.beta / clfact;
        // The drain edge of the sheet charge tracks the saturation
        // potential; the bulk edge follows the body bias.
        let root = bsarg.val();
        let slope = if lvbs.val() <= vdsat.val() {
            -0.5 / root
        } else {
            -0.5 * root * root / sphi3
        };
        let dbody = 3.0 * (root * root * slope - sarg1.val().powi(2) * dsrgdb.val());
        let bodys = bodys.stamp([0.0, 0.0, dbody]) + vdsat.with_val(0.0) * (1.5 * root);

        // current
        let gammad = gamasd;
        let body = cube(barg) - sarg3;
        // The drain slope is that of the depletion law, even where a forward
        // biased body continues the edge by a rational function.
        let [body_gate, _, body_bulk] = body.slopes();
        let body = body.stamp([body_gate, 1.5 * barg.val(), body_bulk]);
        let linear =
            beta1 * (((lvgs - vbin) - lvds * (eta * 0.5)) * lvds - gammad * body * (1.0 / 1.5));
        let saturation =
            beta1 * (((lvgs - vbin) - vdsat * (eta * 0.5)) * vdsat - gammad * bodys * (1.0 / 1.5));
        let strong = if lvds.val() <= vdsat.val() {
            linear
        } else {
            saturation
        };
        let mut cd;
        if !fss || lvgs.val() > von.val() {
            cd = strong;
        } else if vdsat.val() <= 0.0 {
            cd = zero;
        } else {
            // weak inversion
            let vdson = tmin(vdsat, lvds);
            let bd = if lvds.val() > vdsat.val() {
                bodys
            } else {
                body
            };
            let cdson =
                beta1 * (((von - vbin) - vdson * (eta * 0.5)) * vdson - gammad * bd * (1.0 / 1.5));
            let [_, gd, gb] = cdson.slopes();
            let drive = if lvds.val() > vdsat.val() {
                beta1.val()
                    * (von.val() - vbin.val() - eta * vdsat.val() - gamasd.val() * root)
                    * sat_slope[0]
            } else {
                0.0
            };
            let base = cdson.stamp([drive, gd - beta1.val() * vdson.val() * von.slopes()[1], gb]);
            cd = (base - von.with_val(0.0) * drive) * ((lvgs - von) * argg).exp();
        }
        if lvds.val() <= 1e-10 {
            // At zero drain voltage only the channel conductance remains.
            // Without interface states it vanishes below the threshold.
            let depletion = vbin.val() + gammad.val() * sarg1.val();
            let on = lvgs.val() > von.val();
            let drive = if on { lvgs.val() } else { von.val() } - depletion;
            let decay = match (on, fss) {
                (true, _) => 1.,
                (false, true) => ((lvgs.val() - von.val()) * argg.val()).exp(),
                (false, false) => 0.,
            };
            cd = zero.stamp([0., beta1.val() * drive * decay, 0.]);
        }
        Dc { cd, von, vdsat }
    }

    /// Level 3: semi-empirical short-channel model.
    fn moseq3<T: Real>(&self, lvgs: T, lvds: T, lvbs: T) -> Dc<T> {
        const COEFF0: f64 = 0.0631353;
        const COEFF1: f64 = 0.8013292;
        const COEFF2: f64 = -0.01110777;
        let zero = T::k(0.0);
        let le = self.le;
        let we = self.we;
        let vt = self.vt;
        let tphi = self.tphi;
        let eta = self.eta * 8.15e-22 / (self.cox * le * le * le);
        // sqrt(phi - vbs)
        let (phibs, sqphbs) = if lvbs.val() <= 0.0 {
            let p = -lvbs + tphi;
            (p, p.sqrt())
        } else {
            let sqphis = tphi.sqrt();
            let s = T::k(sqphis) / (lvbs / (tphi + tphi) + 1.0);
            (s * s, s)
        };
        // short-channel factor of the body effect
        let fshort = if self.xj != 0.0 && self.coeff_dep_lay_width != 0.0 {
            let wps = sqphbs * self.coeff_dep_lay_width;
            let oneoverxj = 1.0 / self.xj;
            let xjonxl = self.xj / le;
            let djonxj = self.ld * oneoverxj;
            let wponxj = wps * oneoverxj;
            let wconxj = wponxj * COEFF1 + wponxj * wponxj * COEFF2 + COEFF0;
            let arga = wconxj + djonxj;
            let argc = wponxj / (wponxj + 1.0);
            let argb = (-(argc * argc) + 1.0).sqrt();
            -((arga * argb - djonxj) * xjonxl) + 1.0
        } else {
            T::k(1.0)
        };
        let gammas = fshort * self.gamma;
        let fbodys = gammas * 0.5 / (sqphbs + sqphbs);
        let fbody = fbodys + self.narrow_factor / we;
        let onfbdy = T::k(1.0) / (fbody + 1.0);
        let qbonco = gammas * sqphbs + (-lvbs).with_val(phibs.val()) * (self.narrow_factor / we);
        let vbix = lvds * -eta + self.tvbi * self.ty;
        let vth = vbix + qbonco;
        let mut von = vth;
        let fss = self.nfs != 0.0;
        let mut xn = zero;
        if fss {
            let csonco = Q * self.nfs * 1e4 * le * we * self.m / self.oxide_cap;
            let cdonco = qbonco / (phibs + phibs);
            xn = cdonco + (1.0 + csonco);
            von = vth + xn * vt;
        } else if lvgs.val() <= von.val() {
            return Dc {
                cd: zero,
                von,
                vdsat: zero,
            };
        }
        // Evaluate the strong-inversion slopes at turn-on before
        // applying the weak-inversion exponential below.
        let vgsx = lvgs.with_val(lvgs.val().max(von.val()));
        // mobility modulation by the gate voltage
        let onfg = (vgsx - vth) * self.theta + 1.0;
        let fgate = T::k(1.0) / onfg;
        let us = fgate * (self.tsurfmob * 1e-4);
        // saturation voltage
        let arga = (vgsx - vth) * onfbdy;
        let mut vdsat = arga;
        let mut onvdsc = zero;
        if self.vmax > 0.0 {
            let vdsc = T::k(le * self.vmax) / us;
            onvdsc = T::k(1.0) / vdsc;
            let argb = (arga * arga + vdsc * vdsc).sqrt();
            vdsat = arga + vdsc - argb;
        }
        // The saturation voltage is held fixed in the channel factor.
        // Its slope enters through channel shortening only.
        let vdsx = if lvds.val() > vdsat.val() {
            T::k(vdsat.val())
        } else {
            lvds
        };
        // current factors in the linear region
        let cdo = (vgsx - vth) - (fbody + 1.0) * vdsx * 0.5;
        let cdnorm = cdo * vdsx;
        let mut cd = fgate * self.beta * cdnorm;
        let mut fdrain = T::k(1.0);
        if self.vmax > 0.0 {
            fdrain = T::k(1.0) / (vdsx * onvdsc + 1.0);
            cd = cd * fdrain;
        }
        // channel length modulation
        let sat = lvds.val() > vdsat.val();
        let mut delxl: Option<T> = None;
        let mut drain_slope = 0.0;
        let mut sat_gain = 0.0;
        if vdsx.val() != 0.0 {
            if !sat {
                if self.vmax <= 0.0 && self.alpha != 0.0 && vdsat.val() > 0.0 {
                    let a = lvds / vdsat;
                    let a2 = a * a;
                    let d0 = (vdsat * (self.kappa * self.alpha / 8.0)).sqrt();
                    let dx = d0 * a2 * a2;
                    drain_slope = 4.0 * dx.val() / lvds.val();
                    delxl = Some(dx.stamp([0.0, 0.0, 0.0]));
                }
            } else if self.vmax <= 0.0 {
                if self.alpha != 0.0 {
                    let arg = lvds - vdsat + vdsat / 8.0;
                    let dx = (arg * (self.kappa * self.alpha)).sqrt();
                    drain_slope = 0.5 * dx.val() / arg.val();
                    delxl = Some(dx.stamp([0.0, 0.0, 0.0]));
                }
            } else if self.alpha != 0.0 {
                let cdsat = cd;
                let gdsat = tmax(cdsat * (-fdrain + 1.0) * onvdsc, 1e-12);
                let emax = cdsat * self.kappa / (gdsat * le);
                let arga = emax * (0.5 * self.alpha);
                let argc = self.kappa * self.alpha;
                let argb = (arga * arga + (lvds - vdsat) * argc).sqrt();
                if argb.val() != 0.0 {
                    drain_slope = 0.5 * argc / argb.val();
                    delxl =
                        Some((arga * arga + T::k((lvds.val() - vdsat.val()) * argc)).sqrt() - arga);
                }
            }
        }
        if let Some(mut dx) = delxl {
            // The drain partial of the field term contributes to the
            // saturation gain. Only the explicit length slope contributes
            // directly to output conductance.
            let [dg, dd, db] = dx.slopes();
            let gain = dd - drain_slope;
            dx = dx.stamp([dg, drain_slope, db]) + vdsat.with_val(0.0) * gain;
            let mut attenuation = 1.0;
            if dx.val() > 0.5 * le {
                attenuation = (0.5 * le / dx.val()).powi(2);
                dx = -(T::k(le * le) / (dx * 4.0)) + le;
            }
            let xlfact = T::k(1.0) / (-(dx / le) + 1.0);
            cd = cd * xlfact;
            sat_gain = cd.val() * gain * attenuation / (le - dx.val());
        }
        // weak inversion
        if fss && lvgs.val() < von.val() {
            let [gm, gd, gb] = cd.slopes();
            let extra = if sat {
                sat_gain * vdsat.slopes()[0]
            } else {
                0.0
            };
            cd = (cd.stamp([extra, gd, gb]) + von.with_val(0.0) * gm)
                * ((lvgs - von) / (xn * vt)).exp();
        }
        Dc { cd, von, vdsat }
    }
}

/// Smallest positive root `x` of `x^4 + a1 x^3 + b1 x^2 + c1 x + d1` that the
/// closed-form (Ferrari) solution used by the reference model yields and that
/// satisfies the polynomial to `1e-6`; `None` when there is none (the caller
/// keeps the Grove-Frohman saturation voltage then).
///
/// The cubic resolvent is solved the way the reference model does it, including
/// its choice of branch for the three-real-roots case and its use of the
/// magnitude of a negative cube-root argument; deviations from the exact roots
/// are caught by the residual test.
fn baum_root(a1: f64, b1: f64, c1: f64, d1: f64) -> Option<f64> {
    let a = -b1;
    let b = a1 * c1 - 4.0 * d1;
    let c = -d1 * (a1 * a1 - 4.0 * b1) - c1 * c1;
    let r = -a * a / 3.0 + b;
    let s = 2.0 * a * a * a / 27.0 - a * b / 3.0 + c;
    let r3 = r * r * r;
    let s2 = s * s;
    let p = s2 / 4.0 + r3 / 27.0;
    let p0 = p.abs();
    let p2 = p0.sqrt();
    let y3 = if p < 0.0 {
        let ro = ((s2 / 4.0 + p0).sqrt().ln() / 3.0).exp();
        let fi = (-2.0 * p2 / s).atan();
        2.0 * ro * (fi / 3.0).cos() - a / 3.0
    } else {
        let p3 = ((-s / 2.0 + p2).abs().ln() / 3.0).exp();
        let p4 = ((-s / 2.0 - p2).abs().ln() / 3.0).exp();
        p3 + p4 - a / 3.0
    };
    let a3 = (a1 * a1 / 4.0 - b1 + y3).sqrt();
    let b3 = (y3 * y3 / 4.0 - d1).sqrt();
    let sig1 = [1.0, -1.0, 1.0, -1.0];
    let sig2 = [1.0, 1.0, -1.0, -1.0];
    let mut xs = Vec::with_capacity(8);
    for i in 0..4 {
        let a4 = a1 / 2.0 + sig1[i] * a3;
        let b4 = y3 / 2.0 + sig2[i] * b3;
        let delta4 = a4 * a4 / 4.0 - b4;
        if delta4.is_nan() || delta4 < 0.0 {
            continue;
        }
        let t = delta4.sqrt();
        xs.push(-a4 / 2.0 + t);
        xs.push(-a4 / 2.0 - t);
    }
    let mut best: Option<f64> = None;
    for &x in &xs {
        if x.is_nan() || x <= 0.0 {
            continue;
        }
        let poly = x * x * x * x + a1 * x * x * x + b1 * x * x + c1 * x + d1;
        if poly.is_nan() || poly.abs() > 1e-6 {
            continue;
        }
        best = Some(best.map_or(x, |bx| bx.min(x)));
    }
    best
}

// ---------------------------------------------------------------------------
// Terminal currents, charges and noise.
// ---------------------------------------------------------------------------

impl Mos23 {
    /// Gate-oxide charges in the mode-oriented frame as line integrals of the
    /// Meyer capacitances over the gate voltage (other terminals fixed):
    /// `(Qgs, Qgd, Qgb)` seen from the (effective) source, drain and bulk side.
    /// Returns the three charges and the three *physical* small-signal
    /// capacitances (`2 * half Meyer`) at the present bias, all without overlap.
    fn gate_charges(&self, lvgs: f64, lvds: f64, lvbs: f64) -> ([f64; 3], [f64; 3]) {
        let phi = self.tphi;
        let cox = self.oxide_cap;
        let at = |vg: f64| -> (f64, f64, f64) {
            let r = self.dc(vg, lvds, lvbs);
            meyer_half(vg - r.von, lvds, r.vdsat, phi, cox)
        };
        let here = self.dc(lvgs, lvds, lvbs);
        let von = here.von;
        let c_now = at(lvgs);
        let caps = [2.0 * c_now.0, 2.0 * c_now.1, 2.0 * c_now.2];
        // reference: Q = 0 at vgst = -phi; below it only the gate-bulk
        // capacitance (full oxide capacitance) acts.
        let v0 = von - phi;
        if lvgs <= v0 {
            return ([0.0, 0.0, 0.5 * cox * (lvgs - v0)], caps);
        }
        let mut q = [0.0f64; 3];
        let mut panel = |a: f64, b: f64, n: usize| {
            if b <= a {
                return;
            }
            let h = (b - a) / n as f64;
            for k in 0..n {
                let lo = a + h * k as f64;
                let mid = lo + 0.5 * h;
                for (x, wgt) in GL4 {
                    let c = at(mid + 0.5 * h * x);
                    let w2 = 0.5 * h * wgt;
                    q[0] += w2 * c.0;
                    q[1] += w2 * c.1;
                    q[2] += w2 * c.2;
                }
            }
        };
        let seg = |lo: f64, hi: f64| (lo.max(v0), hi.min(lvgs));
        // vgst in [-phi, -phi/2] and [-phi/2, 0]
        let (a, b) = seg(v0, von - phi / 2.0);
        panel(a, b, 1);
        let (a, b) = seg(von - phi / 2.0, von);
        panel(a, b, 2);
        if lvgs > von {
            // the saturation voltage grows with vgs; split where it crosses vds
            let mut split = None;
            if self.dc(lvgs, lvds, lvbs).vdsat > lvds && self.dc(von, lvds, lvbs).vdsat < lvds {
                let (mut lo, mut hi) = (von, lvgs);
                for _ in 0..60 {
                    let mid = 0.5 * (lo + hi);
                    if self.dc(mid, lvds, lvbs).vdsat > lvds {
                        hi = mid;
                    } else {
                        lo = mid;
                    }
                }
                split = Some(0.5 * (lo + hi));
            }
            match split {
                Some(s) => {
                    panel(von, s, 6);
                    panel(s, lvgs, 6);
                }
                None => panel(von, lvgs, 10),
            }
        }
        (q, caps)
    }

    pub(super) fn eval(
        &self,
        v: &[D],
        lam: f64,
        noise: bool,
        next: Option<&mut super::Meyer>,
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
        let l3 = matches!(self.level, Level::Three | Level::Nine);

        let junction = |vj: D, sat: f64| -> D {
            if vj.v <= -3.0 * vt {
                if l3 {
                    // reverse branch with the cubic roll-off of the level 3 routine
                    let arg = (D::c(3.0 * vt) / (vj * E)).powf(3.0);
                    -(arg + 1.0) * sat
                } else {
                    D::c(-sat)
                }
            } else {
                sat * ((vj / vt).lexp() - 1.0)
            }
        };
        let cbs = junction(vbs, self.ssat);
        let cbd = junction(vbd, self.dsat);

        let forward = vds.v >= 0.0;
        let mode = if forward { 1.0 } else { -1.0 };
        let (lvbs, lvgs) = if forward { (vbs, vgs) } else { (vbd, vgd) };
        let lvds = vds * mode;
        let dc = self.dc(D::var(lvgs.v, 0), D::var(lvds.v, 1), D::var(lvbs.v, 2));
        let [gm, gds, gmb] = dc.cd.slopes();
        let cdrain = (lvgs * gm + lvds * gds + lvbs * gmb).with_val(dc.cd.v);
        let id_n = cdrain * mode - cbd;
        if let Some(point) = saved {
            let drain = if forward { self.di } else { self.si };
            point.channel(cdrain, ty, 1, drain, Some(3));
            point.put("id", id_n.v - point.gmin * vbd.v, "A");
            point.put("von", ty * dc.von.v, "V");
            point.put("vdsat", ty * dc.vdsat.v, "V");
        }
        let is_n = -cdrain * mode - cbs;
        let ib_n = cbs + cbd;

        // ---- charges (n-frame): Meyer gate charges, overlaps, junctions
        let (src_i, drn_i) = if forward {
            (self.si, self.di)
        } else {
            (self.di, self.si)
        };
        let mut qn = vec![zero; n];
        let mut track = Vec::new();
        if let Some(history) = self.history {
            let caps = meyer_half(
                lvgs.v - dc.von.v,
                lvds.v,
                dc.vdsat.v,
                self.tphi,
                self.oxide_cap,
            );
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
        } else if self.oxide_cap != 0.0 {
            let (q, caps) = self.gate_charges(lvgs.v, lvds.v, lvbs.v);
            // Q = line integral (value) with the symmetric Meyer capacitances as
            // exact partial derivatives
            let xs = (vg - v[src_i]) * ty;
            let xd = (vg - v[drn_i]) * ty;
            let xb = vgb;
            let qs = (xs * caps[0]).with_val(2.0 * q[0]);
            let qd = (xd * caps[1]).with_val(2.0 * q[1]);
            let qb = (xb * caps[2]).with_val(2.0 * q[2]);
            qn[1] = qn[1] + qs + qd + qb;
            qn[src_i] = qn[src_i] - qs;
            qn[drn_i] = qn[drn_i] - qd;
            qn[3] = qn[3] - qb;
        }
        if self.history.is_none() {
            let ov_gs = vgs * self.cgso;
            let ov_gd = vgd * self.cgdo;
            let ov_gb = vgb * self.cgbo;
            qn[1] = qn[1] + ov_gs + ov_gd + ov_gb;
            qn[self.si] = qn[self.si] - ov_gs;
            qn[self.di] = qn[self.di] - ov_gd;
            qn[3] = qn[3] - ov_gb;
            track.extend([self.si, self.di, 3].map(|pin| -qn[pin].v));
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
            let sid = if self.nlev.is_none_or(|n| n < 3) {
                2.0 / 3.0 * gm
            } else {
                let vgst = lvgs.v - dc.von.v;
                if vgst > 0.0 {
                    let alpha = if vgst <= lvds.v {
                        0.0
                    } else {
                        1.0 - lvds.v / dc.vdsat.v
                    };
                    let beta = self.tkp * self.m * self.w / self.ln;
                    2.0 / 3.0 * beta * vgst * (1.0 + alpha + alpha * alpha) / (1.0 + alpha)
                        * self.gdsnoi
                } else {
                    0.0
                }
            };
            push(self.di, self.si, kt4 * sid, None);
            if self.kf != 0.0 {
                let cdn = id_n.v.abs();
                let cox = self.cox;
                let ar = (cdn / self.m).max(1e-38).powf(self.af);
                let (wn, ln) = (self.wn, self.ln);
                let classic = self.m * self.kf * ar / (wn * ln * cox * cox);
                let (coef, ex) = match self.nlev {
                    None => (classic, 1.0),
                    Some(0) => (self.m * self.kf * ar / (ln * ln * cox), 1.0),
                    Some(1) => (self.m * self.kf * ar / (wn * ln * cox), 1.0),
                    Some(_) => (self.kf * gm * gm / self.m / (wn * ln * cox), self.af),
                };
                push(self.di, self.si, 0.0, Some((coef, ex)));
            }
        }
        Out { i, q, track, src }
    }
}

#[cfg(test)]
mod tests;
