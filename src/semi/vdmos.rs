//! VDMOS power MOSFET: square-law channel with weak-inversion blending, quasi
//! saturation, non-linear gate-drain charge, ohmic terminal resistances, body
//! diode (with optional soft reverse recovery), temperature scaling and noise.
//!
//! The model follows the behaviour of the ngspice `vdmos` device (`VDMOSload`,
//! `VDMOStemp`, `VDMOSnoise`). The dual numbers provide the device Jacobian.
//! Transient integration uses the accepted gate-charge history, holding
//! the endpoint-averaged capacitance fixed during each Newton update.
//!
//! # Network (local node order)
//! Terminals `d g s` (0, 1, 2), then junction, case, ambient and ambient
//! source branch (3 through 6) on heated instances. Omitted temperature
//! terminals are private. These precede the private nodes that exist when
//! the matching resistance is non-zero, in this order: internal drain `d'`
//! (`rd`), internal gate `g'` (`rg`), internal source `s'` (`rs`), body diode
//! anode `a` (`rb`) and the soft-recovery charge node `qp` (`vp`, `tt`).
//!
//! * channel `d' -> s'`: Shichman-Hodges square law driven by the overdrive
//!   `vgst = ksub * ln(1 + exp((vgs - vth - subshift) / ksub))`, `mtriode`
//!   scaling of `vds` in the triode branch, `lambda` and `theta` factors, and the
//!   source/drain exchange of the inverse mode (`vds < 0`);
//! * `rd` between `d` and `d'`, optionally with the quasi-saturation law
//!   `rd0 + rq * vdsn / (vdsn + |vq|)` (`vdsn` the external drain-source voltage
//!   of the previous operating point in ngspice, here the exact present value);
//! * `rg`, `rs`, the body diode resistance `rb` (source to diode anode), the
//!   drain-source shunt `rds` (default 1e15);
//! * body diode from the source side `a` to the drain, with `gmin` included;
//! * charges: `cgs` constant, `Qgd(vgd) = integral of cgd(v) dv` with
//!   `cgd = (s tanh(a v) + y)` for `v > 0` and `(s atan(a v) + y)` otherwise,
//!   diode depletion charge and diffusion charge `tt * i`.
//!
//! * Transient gate-drain charge uses the mean of the two endpoint
//!   capacitances. AC uses the derivative of the analytic integral.
//!
//! # Notes on ngspice
//! * ngspice's `gds` of the inverse mode with `lambda != 0` uses the derivative
//!   of the forward branch; here the Jacobian is the exact derivative of the
//!   current, so inverse mode AC conductances differ in that corner case.
//! * Threshold drift and mobility follow ngspice 47. Self-heated instances
//!   report absolute junction and case temperatures in degrees Celsius.
//! * `off` and `ic` are for unheated devices only. They choose where the search for
//!   an operating point starts, and `ic` the start of a transient with `uic`.
//! * The noise sources are those of ngspice (`rd`, `rs`, channel thermal noise
//!   at the circuit temperature, flicker noise of the drain current); the gate and
//!   body diode resistances are noiseless, as there.

use super::{
    depletion_charge, need, nominal_kelvin, Core, Kind, Out, Pm, Src, Table, CTOK, D, E, KB, KOQ,
    Q, REFTEMP,
};
use crate::Device;

/// Smallest value whose logarithm is taken (ngspice `N_MINLOG`).
const N_MINLOG: f64 = 1e-38;
/// Lower bound of the diode saturation current (ngspice `epsmin`).
const EPSMIN: f64 = 1e-28;

pub(super) const VDMOS_MODEL: Table = &[
    ("vto", &["vth0"]),
    ("kp", &[]),
    ("phi", &[]),
    ("lambda", &[]),
    ("theta", &[]),
    ("rd", &[]),
    ("rs", &[]),
    ("rg", &[]),
    ("tnom", &[]),
    ("kf", &[]),
    ("af", &[]),
    ("rq", &[]),
    ("vq", &[]),
    ("mtriode", &[]),
    ("tcvth", &["vtotc"]),
    ("mu", &["bex"]),
    ("texp0", &[]),
    ("texp1", &[]),
    ("trd1", &[]),
    ("trd2", &[]),
    ("trg1", &[]),
    ("trg2", &[]),
    ("trs1", &[]),
    ("trs2", &[]),
    ("trb1", &[]),
    ("trb2", &[]),
    ("subshift", &[]),
    ("ksubthres", &[]),
    ("tksubthres1", &[]),
    ("tksubthres2", &[]),
    ("bv", &[]),
    ("ibv", &[]),
    ("nbv", &[]),
    ("rds", &[]),
    ("rb", &[]),
    ("n", &[]),
    ("tt", &[]),
    ("eg", &[]),
    ("xti", &[]),
    ("is", &[]),
    ("vj", &[]),
    ("vp", &[]),
    ("cjo", &[]),
    ("m", &[]),
    ("fc", &[]),
    ("cgdmin", &[]),
    ("cgdmax", &[]),
    ("a", &[]),
    ("cgs", &[]),
    // Only meaningful with the `thermal` flag / safe-operating-area checks.
    ("rthjc", &[]),
    ("rthca", &[]),
    ("cthj", &[]),
    ("vgs_max", &[]),
    ("vgd_max", &[]),
    ("vds_max", &[]),
    ("vgsr_max", &[]),
    ("vgdr_max", &[]),
    ("pd_max", &[]),
    ("id_max", &[]),
    ("idr_max", &[]),
    ("te_max", &[]),
    ("rth_ext", &[]),
    ("derating", &[]),
];
pub(super) const VDMOS_UNSUPPORTED: &[&str] =
    &["type", "level", "vdmos", "vdmosn", "vdmosp", "dmos"];
pub(super) const VDMOS_INST: Table = &[
    ("m", &[]),
    ("temp", &[]),
    ("dtemp", &[]),
    ("thermal", &[]),
    ("off", &[]),
    ("icvds", &[]),
    ("icvgs", &[]),
];
pub(super) const VDMOS_INST_UNSUPPORTED: &[&str] = &["ic"];

/// Quasi-saturation drain resistance parameters.
struct Quasi {
    /// Temperature adjusted `rq / m`.
    rd1: f64,
    vq: f64,
}

/// Body diode, temperature adjusted and scaled by `m`.
struct Body {
    csat: f64,
    vte: f64,
    vtebrk: f64,
    /// Breakdown voltage (positive) when `bv` is given.
    bv: Option<f64>,
    grad: f64,
    jcap: f64,
    jpot: f64,
    depcap: f64,
    f1: f64,
    f2: f64,
    f3: f64,
    tt: f64,
    /// Soft reverse recovery parameter `vp` when active (needs `tt != 0`).
    vp: Option<f64>,
    /// Series conductance (0: none).
    gbpr: f64,
    vcrit: f64,
}

/// Local index of the current of the source that holds the ambient temperature.
pub(crate) const SUPPLY: usize = 6;

pub(crate) fn heated(d: &Device) -> bool {
    matches!(d.model.kind.as_str(), "vdmosn" | "vdmosp")
        && d.params.get("thermal") == Some(&1.)
        && d.model.params.contains_key("rthjc")
}

struct Thermal {
    junction: usize,
    case: usize,
    ambient: usize,
    supply: usize,
    gjc: f64,
    gca: f64,
    capacitance: f64,
    ambient_c: f64,
    mu: f64,
    tcvth: f64,
    slope: Slope,
    // Retain the input card only on the outer, temperature-independent model.
    input: Option<Box<Card>>,
}

/// Changes with the temperature, as ngspice iterates with them.
struct Slope {
    rd0: f64,
    rd1: f64,
    gs: f64,
    gbpr: f64,
    csat: f64,
}

/// Voltages that an iteration holds in place of those of the nodes, in the
/// frame of the device polarity.
pub(super) struct Bias {
    /// Gate-source and drain-source voltage of the channel.
    pub(super) channel: [f64; 2],
    /// Voltage of the body junction, which is limited on its own.
    pub(super) body: f64,
    /// Gate-source and gate-drain charge, when they are not those of the
    /// channel voltages, and whether they carry a current.
    pub(super) gate: Option<([f64; 2], bool)>,
    /// Junction temperature in degrees Celsius.
    pub(super) temperature: f64,
    /// Whether the junction capacitance carries a current.
    pub(super) flows: bool,
    /// Factor of the charge of the body junction in its current, and the part of
    /// that current that earlier points fix.
    pub(super) rate: f64,
    pub(super) history: f64,
}

/// The body junction in an iteration of a heated device.
#[derive(Default)]
pub(super) struct Junction {
    pub(super) charge: f64,
    pub(super) current: f64,
    /// Change of the current with the temperature.
    pub(super) slope: f64,
}

pub(super) struct Vdmos {
    heat: Option<Thermal>,
    history: Option<super::Meyer>,
    gmin: f64,
    /// Whether the body diode starts without a voltage, as with `uic`.
    cold: bool,
    ty: f64,
    beta: f64,
    vth: f64,
    /// Threshold of the card, without the temperature.
    vto: f64,
    ksub: f64,
    lambda: f64,
    theta: f64,
    shift: f64,
    mtr: f64,
    /// Drain resistance at temperature (`rd / m`), 0 for none.
    rd0: f64,
    quasi: Option<Quasi>,
    gg: f64,
    gs: f64,
    gds: f64,
    cgs: f64,
    cgd_s: f64,
    cgd_y: f64,
    cgd_a: f64,
    body: Body,
    kf: f64,
    af: f64,
    /// Circuit temperature in kelvin (noise sources use it, as ngspice does).
    temp_circuit: f64,
    // local node indices
    dp: usize,
    gp: usize,
    sp: usize,
    ap: usize,
    qp: Option<usize>,
}

fn softplus(x: D) -> D {
    if x.v > 35.0 {
        let e = (-x.v).exp();
        x.chain(x.v + e, 1.0 / (1.0 + e))
    } else {
        let e = x.v.exp();
        x.chain(e.ln_1p(), e / (1.0 + e))
    }
}

fn atan_d(x: D) -> D {
    x.chain(x.v.atan(), 1.0 / (1.0 + x.v * x.v))
}

/// `ln(cosh(x))` without overflow.
fn ln_cosh(x: D) -> D {
    let a = x.v.abs();
    x.chain(
        a + (-2.0 * a).exp().ln_1p() - std::f64::consts::LN_2,
        x.v.tanh(),
    )
}

pub(super) fn build(
    d: &Device,
    temp_c: f64,
    tnom_c: f64,
    label: &str,
    nmos: bool,
) -> Result<Core, String> {
    let card = Card::parse(d, temp_c, tnom_c, label, nmos)?;
    let mut core = build_at(&card, None)?;
    if let Kind::Vdmos(m) = &mut core.kind {
        if let Some(h) = &mut m.heat {
            h.input = Some(Box::new(card));
        }
    }
    Ok(core)
}

// Keep the alias-resolved physical parameters for junction-temperature
// perturbations without reparsing the card or cloning the circuit device.
struct Card {
    mp: Pm,
    ip: Pm,
    nt: usize,
    temp_c: f64,
    tnom_c: f64,
    label: String,
    nmos: bool,
    history: Option<super::Meyer>,
    gmin: f64,
    cold: bool,
}
impl Card {
    fn parse(
        d: &Device,
        temp_c: f64,
        tnom_c: f64,
        label: &str,
        nmos: bool,
    ) -> Result<Self, String> {
        let nt = d.nodes.len() - d.internal;
        let mp = Pm::parse(
            &d.model.params,
            VDMOS_MODEL,
            VDMOS_UNSUPPORTED,
            &format!("{label} model"),
        )?;
        let ip = Pm::parse(&d.params, VDMOS_INST, VDMOS_INST_UNSUPPORTED, label)?;
        Ok(Self {
            mp,
            ip,
            nt,
            temp_c,
            tnom_c,
            label: label.to_string(),
            nmos,
            history: d.meyer_state.as_deref().copied(),
            gmin: d.gmin,
            cold: d.initial.is_some(),
        })
    }
}

fn build_at(card: &Card, junction: Option<f64>) -> Result<Core, String> {
    let Card {
        nt,
        temp_c,
        tnom_c,
        nmos,
        ref mp,
        ref ip,
        ref label,
        ..
    } = *card;
    let what = label.as_str();
    let ty = if nmos { 1.0 } else { -1.0 };
    // `dtemp` wins over `temp` for this device (ngspice warns and uses dtemp).
    // The source of the thermal network then holds the circuit temperature.
    let (ambient, outside) = match (ip.get("dtemp"), ip.get("temp")) {
        (Some(dt), _) => (temp_c + dt, temp_c),
        (None, Some(t)) => (t, t),
        (None, None) => (temp_c, temp_c),
    };
    let enabled = ip.or("thermal", 0.);
    need(matches!(enabled, 0. | 1.), || {
        format!("{label}: thermal must be 0 or 1")
    })?;
    let heated = enabled == 1. && mp.has("rthjc");
    need(nt == 3 || (heated && (4..=5).contains(&nt)), || {
        format!("{label}: VDMOS thermal pins require thermal and rthjc")
    })?;
    let tk = junction.unwrap_or(ambient) + CTOK;
    need(tk.is_finite() && tk > 1.0 && tk < 1e4, || {
        format!("{what}: instance temperature {tk} K is outside (1, 10000) K")
    })?;
    let nom = nominal_kelvin(mp, tnom_c, what)?;
    let m = ip.or("m", 1.0);
    need(m > 0.0 && m.is_finite(), || {
        format!("{what}: multiplier m must be positive")
    })?;

    // --- model defaults (VDMOSsetup)
    let phi = mp.or("phi", 0.6);
    need(phi > 0.0, || format!("{what}: phi is not positive"))?;
    let kp = mp.or("kp", 15.0 + 5.0 * ty);
    let vth0 = mp.or("vto", 3.0 * ty);
    let lambda = mp.or("lambda", 0.0);
    let theta = mp.or("theta", 0.0);
    let rd = mp.or("rd", 0.0);
    let rs = mp.or("rs", 0.0);
    let rg = mp.or("rg", 0.0);
    let rb = mp.or("rb", 0.0);
    for (name, r) in [("rd", rd), ("rs", rs), ("rg", rg), ("rb", rb)] {
        need(r >= 0.0, || format!("{what}: {name} must not be negative"))?;
    }
    let rds_given = mp.has("rds");
    let rds = mp.or("rds", 1e15);
    let mtr = mp.or("mtriode", 1.0);
    let kf = mp.or("kf", 0.0);
    let af = mp.or("af", 1.0);
    need(kf >= 0.0, || format!("{what}: kf must not be negative"))?;
    let tcvth = mp.or("tcvth", 0.0);
    let mu = mp.or("mu", -1.5);
    let texp1 = mp.or("texp1", 0.3);
    let isat = mp.or("is", 1e-14).max(EPSMIN);
    let vj = mp.or("vj", 0.8);
    need(vj > 0.0, || format!("{what}: vj must be positive"))?;
    let cjo = mp.or("cjo", 5e-10);
    let mj = mp.or("m", 0.5);
    need(mj < 1.0, || {
        format!("{what}: body diode grading coefficient m must be below 1")
    })?;
    let fc = mp.or("fc", 0.5).min(0.95);
    let n = mp.or("n", 1.0);
    let nbv = mp.or("nbv", 1.0);
    need(n > 0.0 && nbv > 0.0, || {
        format!("{what}: n and nbv must be positive")
    })?;
    let eg = mp.or("eg", 1.11).max(0.1);
    let xti = mp.or("xti", 3.0);
    let tt = mp.or("tt", 0.0);
    need(tt >= 0.0, || format!("{what}: tt must not be negative"))?;
    let vp = mp.get("vp").filter(|&v| v != 0.0 && tt != 0.0);
    if let Some(vp) = vp {
        need(vp > 0.0, || {
            format!("{what}: soft reverse recovery parameter vp must be positive")
        })?;
    }
    let ibv = mp.or("ibv", 1e-10);
    let cgs = mp.or("cgs", 1.4e-9);
    let cgdmin = mp.or("cgdmin", 2e-11);
    let cgdmax = mp.or("cgdmax", 2e-9);
    let a = mp.or("a", 1.0);
    need(
        [cgs, cgdmin, cgdmax, a].iter().all(|x| x.is_finite()),
        || format!("{what}: capacitance parameters must be finite"),
    )?;

    // --- instance temperature (VDMOStempUpdate)
    let dt = tk - nom;
    let ratio = tk / nom;
    let vt = tk * KOQ;
    let fact1 = nom / REFTEMP;
    let fact2 = tk / REFTEMP;
    let vtnom = nom * KOQ;
    let kt1 = KB * nom;
    let egfet1 = 1.16 - (7.02e-4 * nom * nom) / (nom + 1108.0);
    let arg1 = -egfet1 / (kt1 + kt1) + 1.1150877 / (KB * (REFTEMP + REFTEMP));
    let pbfact1 = -2.0 * vtnom * (1.5 * fact1.ln() + Q * arg1);
    let kt = tk * KB;
    let egfet = 1.16 - (7.02e-4 * tk * tk) / (tk + 1108.0);
    let arg = -egfet / (kt + kt) + 1.1150877 / (KB * (REFTEMP + REFTEMP));
    let pbfact = -2.0 * vt * (1.5 * fact2.ln() + Q * arg);

    let beta = kp * m * ratio.powf(mu);
    let vth = vth0 + tcvth * dt;
    let ksub = mp.or("ksubthres", 0.1)
        * (1.0 + mp.or("tksubthres1", 0.0) * dt + mp.or("tksubthres2", 0.0) * dt * dt);
    need(ksub > 0.0 && ksub.is_finite(), || {
        format!("{what}: temperature adjusted ksubthres is not positive")
    })?;
    let rd0 = if rd > 0.0 {
        let v = if mp.has("texp0") {
            rd / m * ratio.powf(mp.or("texp0", 1.5))
        } else {
            rd / m * (1.0 + mp.or("trd1", 0.0) * dt + mp.or("trd2", 0.0) * dt * dt)
        };
        need(v > 0.0 && v.is_finite(), || {
            format!("{what}: temperature adjusted rd is not positive")
        })?;
        v
    } else {
        0.0
    };
    let tcond = |r: f64, c1: &str, c2: &str, nm: &str| -> Result<f64, String> {
        if r > 0.0 {
            let f = 1.0 + mp.or(c1, 0.0) * dt + mp.or(c2, 0.0) * dt * dt;
            need(f > 0.0, || {
                format!("{what}: temperature adjusted {nm} is not positive")
            })?;
            Ok(m / r / f)
        } else {
            Ok(0.0)
        }
    };
    let gg = tcond(rg, "trg1", "trg2", "rg")?;
    let gs = tcond(rs, "trs1", "trs2", "rs")?;
    let gbpr = tcond(rb, "trb1", "trb2", "rb")?;
    let quasi = if mp.has("rq") && mp.has("vq") && rd > 0.0 {
        Some(Quasi {
            rd1: mp.or("rq", 0.0) / m * ratio.powf(texp1),
            vq: mp.or("vq", 0.0).abs(),
        })
    } else {
        None
    };
    let gds = if rds_given {
        if rds > 0.0 {
            m / rds
        } else {
            1e-15
        }
    } else {
        1e-15
    };

    // body diode
    let pbo = (vj - pbfact1) / fact1;
    let gmaold = (vj - pbo) / pbo;
    let jcap0 = m * cjo / (1.0 + mj * (400e-6 * (nom - REFTEMP) - gmaold));
    let mut jpot = pbfact + fact2 * pbo;
    need(jpot > 0.0, || {
        format!("{what}: temperature adjusted vj is not positive")
    })?;
    let gmanew = (jpot - pbo) / pbo;
    let jcap = jcap0 * (1.0 + mj * (400e-6 * (tk - REFTEMP) - gmanew));
    let vte = n * vt;
    let a1 = ((tk / nom) - 1.0) * eg / vte;
    let a2 = xti / n * (tk / nom).ln();
    let csat = m * isat * (a1 + a2).exp();
    let xfc = (1.0 - fc).ln();
    let f1 = jpot * (1.0 - ((1.0 - mj) * xfc).exp()) / (1.0 - mj);
    let mut depcap = fc * jpot;
    if depcap > 2.5 {
        jpot = 2.5 / n;
        depcap = n * jpot;
    }
    let bv = match mp.get("bv") {
        None => None,
        Some(bv0) => {
            let tbv = bv0.abs();
            let cbv = ibv;
            need(cbv > 0.0, || {
                format!("{what}: breakdown current ibv must be positive")
            })?;
            if cbv < csat * tbv / vt {
                Some(tbv)
            } else {
                let tol = 1e-9 * cbv;
                let mut xbv = tbv - nbv * vt * (1.0 + cbv / csat).ln();
                for _ in 0..25 {
                    let arg_ = cbv / csat + 1.0 - xbv / vt;
                    if arg_ <= 0.0 {
                        break;
                    }
                    xbv = tbv - nbv * vt * arg_.ln();
                    let xcbv = csat * (((tbv - xbv) / (nbv * vt)).exp() - 1.0 + xbv / vt);
                    if (xcbv - cbv).abs() <= tol {
                        break;
                    }
                }
                Some(xbv)
            }
        }
    };
    let body = Body {
        csat,
        vte,
        vtebrk: nbv * vt,
        bv,
        grad: mj,
        jcap,
        jpot,
        depcap,
        f1,
        f2: ((1.0 + mj) * xfc).exp(),
        f3: 1.0 - fc * (1.0 + mj),
        tt,
        vp,
        gbpr,
        vcrit: (vte * (vte / (std::f64::consts::SQRT_2 * csat)).ln()),
    };

    // --- local nodes
    let mut owner: Vec<_> = (0..nt).collect();
    let heat = if heated {
        let rjc = mp.or("rthjc", 1.);
        let rca = mp.or("rthca", 23.);
        let cth = mp.or("cthj", 10e-6);
        need(rjc > 0. && rca > 0. && cth >= 0., || {
            format!("{label}: require positive thermal resistances and nonnegative cthj")
        })?;
        owner.resize(7, 0);
        Some(Thermal {
            junction: 3,
            case: 4,
            ambient: 5,
            supply: SUPPLY,
            mu,
            tcvth,
            gjc: m / rjc,
            gca: m / rca,
            capacitance: m * cth,
            ambient_c: outside,
            slope: Slope {
                rd0: if mp.has("texp0") {
                    rd0 * mp.or("texp0", 1.5) / tk
                } else {
                    rd / m * (mp.or("trd1", 0.) + 2. * mp.or("trd2", 0.) * dt)
                },
                rd1: quasi.as_ref().map_or(0., |q| q.rd1 * texp1 / tk),
                gs: -gs * gs * rs / m * (mp.or("trs1", 0.) + 2. * mp.or("trs2", 0.) * dt),
                // Without the factor of two of the quadratic term, as in ngspice.
                gbpr: -gbpr * gbpr * rb / m * (mp.or("trb1", 0.) + mp.or("trb2", 0.) * dt),
                csat: csat * (eg / (vte * nom) - a1 / tk + xti / n / tk),
            },
            input: None,
        })
    } else {
        None
    };
    let (mut dp, mut gp, mut sp, mut ap) = (0, 1, 2, 2);
    let mut qp = None;
    if rd > 0.0 {
        dp = owner.len();
        owner.push(0);
    }
    if rg > 0.0 {
        gp = owner.len();
        owner.push(1);
    }
    if rs > 0.0 {
        sp = owner.len();
        owner.push(2);
    }
    if rb > 0.0 {
        ap = owner.len();
        owner.push(2);
    }
    if vp.is_some() {
        qp = Some(owner.len());
        owner.push(0);
    }
    let ni = owner.len() - nt;
    let s = (cgdmax * m - cgdmin * m) / (1.0 + std::f64::consts::FRAC_PI_2);
    let v = Vdmos {
        heat,
        history: card.history,
        gmin: card.gmin,
        cold: card.cold,
        ty,
        beta,
        vth,
        vto: vth0,
        ksub,
        lambda,
        theta,
        shift: mp.or("subshift", 0.0),
        mtr,
        rd0,
        quasi,
        gg,
        gs,
        gds,
        cgs: cgs * m,
        cgd_s: s,
        cgd_y: cgdmax * m - s,
        cgd_a: a,
        body,
        kf,
        af,
        temp_circuit: temp_c + CTOK,
        dp,
        gp,
        sp,
        ap,
        qp,
    };
    need(
        v.beta.is_finite() && v.body.csat.is_finite() && v.body.jcap.is_finite(),
        || format!("{what}: parameters overflow"),
    )?;
    Ok(Core {
        gmin: card.gmin,
        kind: Kind::Vdmos(v),
        nt,
        ni,
        owner,
        label: label.to_string(),
    })
}

impl Vdmos {
    pub(super) fn labels(&self, name: &str, nt: usize, labels: &mut [String]) {
        let mut put = |j: usize, k: &str| {
            if j >= nt {
                labels[j - nt] = format!("{name}#{k}");
            }
        };
        put(self.dp, "drain");
        put(self.sp, "source");
        put(self.ap, "body_diode");
        put(self.gp, "gate");
        if let Some(h) = &self.heat {
            put(h.junction, "tj");
            put(h.case, "tc");
            put(h.ambient, "ckttemp");
            put(h.supply, "vdevtemp");
        }
    }
    /// Gate-drain charge: the integral of the non-linear capacitance.
    fn qgd(&self, v: D) -> D {
        let a = self.cgd_a;
        if a == 0.0 {
            return v * self.cgd_y;
        }
        let u = v * a;
        let nl = if v.v > 0.0 {
            ln_cosh(u) * (self.cgd_s / a)
        } else {
            (v * atan_d(u) - (u * u + 1.0).ln() / (2.0 * a)) * self.cgd_s
        };
        nl + v * self.cgd_y
    }

    fn gates(&self, gs: D, gd: D) -> (D, D, super::Meyer) {
        let h = self.history.unwrap_or_default();
        let x = self.cgd_a * gd.v;
        let half = 0.5 * (self.cgd_y + self.cgd_s * if x > 0. { x.tanh() } else { x.atan() });
        let cap = if h.previous.is_some() {
            half + h.half[1]
        } else {
            2. * half
        };
        let qgd = (gd - h.previous.map_or(0., |v| v[1])) * cap + h.charge[1];
        let qgs = gs * self.cgs;
        (
            qgs,
            qgd,
            super::Meyer {
                previous: Some([gs.v, gd.v, 0.]),
                half: [0., half, 0.],
                charge: [qgs.v, qgd.v, 0.],
            },
        )
    }
    pub(super) fn state(&self, v: &[D]) -> super::Meyer {
        let gs = (v[self.gp] - v[self.sp]) * self.ty;
        let ds = (v[self.dp] - v[self.sp]) * self.ty;
        self.gates(gs, gs - ds).2
    }

    /// Body diode current without `gmin` for junction voltage `vd`.
    fn diode(&self, vd: D) -> D {
        let b = &self.body;
        if vd.v >= -3.0 * b.vte {
            b.csat * ((vd / b.vte).lexp() - 1.0)
        } else if b.bv.is_none_or(|bv| vd.v >= -bv) {
            let a = 3.0 * b.vte / (vd.v * E);
            // The conductance of ngspice, also in an AC analysis, has `a` and
            // not its cube.
            vd.chain(-b.csat * (a * a * a + 1.0), b.csat * 3.0 * a / vd.v)
        } else {
            let bv = b.bv.unwrap_or(0.0);
            -b.csat * (-(vd + bv) / b.vtebrk).lexp()
        }
    }

    /// Channel current of the n-frame voltages (positive from `d'` to `s'`,
    /// already signed with the mode), and the mode (+1 normal, -1 inverse).
    fn channel(&self, vgs: D, vds: D, vgd: D) -> (D, f64) {
        let forward = vds.v >= 0.0;
        let mode = if forward { 1.0 } else { -1.0 };
        let vgx = if forward { vgs } else { vgd };
        let vdss = vds * (self.mtr * mode);
        let vgst0 = vgx - self.ty * self.vth;
        // The legacy reverse-mode slope uses oriented biases even
        // though the mobility and modulation values use physical biases.
        let t0 = D {
            v: vds.v,
            ..(vds * mode)
        } * self.lambda
            + 1.0;
        let mobility_bias = D {
            v: vgst0.v.max(0.),
            ..vgst0
        };
        let t1 = mobility_bias * self.theta + 1.;
        let betap = t0 * self.beta / t1;
        let vgst = softplus((vgst0 - self.shift) / self.ksub) * self.ksub;
        let cdrain = if vgst.v <= vdss.v {
            betap * vgst * vgst * 0.5
        } else {
            betap * vdss * (vgst - vdss * 0.5)
        };
        (cdrain * mode, mode)
    }

    pub(super) fn eval(
        &self,
        v: &[D],
        lam: f64,
        noise: bool,
        saved: Option<&mut super::MosPoint>,
    ) -> Out {
        self.eval_mode(v, lam, noise, saved, false)
    }
    pub(super) fn eval_mode(
        &self,
        v: &[D],
        lam: f64,
        noise: bool,
        saved: Option<&mut super::MosPoint>,
        ac: bool,
    ) -> Out {
        if let Some(h) = &self.heat {
            if let Some(card) = &h.input {
                // Re-evaluate the complete temperature model (including body
                // depletion charge and the series resistors). Only the thermal
                // Jacobian column needs differencing. Electrical columns use AD.
                let at = |t, noise, saved| {
                    let Ok(Core {
                        kind: Kind::Vdmos(m),
                        ..
                    }) = build_at(card, Some(t))
                    else {
                        // Make an out-of-domain Newton trial fail the same
                        // finite-response check as any other device.
                        return Out {
                            i: vec![D::c(f64::NAN); v.len()],
                            q: vec![D::c(0.); v.len()],
                            track: vec![],
                            src: vec![],
                        };
                    };
                    m.stamp(v, lam, noise, saved, ac, None)
                };
                let t = v[h.junction].v;
                let mut out = at(t, noise, saved);
                if ac {
                    return out;
                }
                let dt = 1e-3;
                let lo = at(t - dt, false, None);
                let hi = at(t + dt, false, None);
                for ((x, a), b) in out
                    .i
                    .iter_mut()
                    .chain(&mut out.q)
                    .zip(lo.i.iter().chain(&lo.q))
                    .zip(hi.i.iter().chain(&hi.q))
                {
                    x.g[h.junction] += (b.v - a.v) / (2. * dt);
                }
                return out;
            }
        }
        self.stamp(v, lam, noise, saved, ac, None)
    }
    /// The tangent at the voltages `bias`, extrapolated to the node voltages `v`.
    fn held(&self, v: &[D], bias: &Bias) -> Out {
        self.stamp(v, 1., false, None, false, Some(bias))
    }
    /// Node of the junction temperature.
    pub(super) fn hot(&self) -> Option<usize> {
        self.heat.as_ref().map(|h| h.junction)
    }
    /// The device at the junction temperature `t`.
    pub(super) fn at(&self, t: f64) -> Option<Result<Core, String>> {
        let card = self.heat.as_ref()?.input.as_ref()?;
        Some(build_at(card, Some(t)))
    }
    /// [`Self::held`], on a heated device with the heat of ngspice, whose slopes
    /// are not exact. The device is the one at the temperature of `bias`.
    pub(super) fn heated(&self, v: &[D], bias: &Bias) -> (Out, Junction, f64) {
        let mut out = self.held(v, bias);
        let Some(h) = &self.heat else {
            return (out, Junction::default(), 0.);
        };
        let (ty, kelvin) = (self.ty, bias.temperature + CTOK);
        let [vgs, vds] = bias.channel;
        let warmer = v[h.junction] - bias.temperature;
        let at = |node: usize| v[node].v;

        // Channel current, whose threshold moves the wrong way in ngspice.
        let forward = vds >= 0.;
        let mode = if forward { 1. } else { -1. };
        let shifted = if forward { vgs } else { vgs - vds } - ty * self.vth;
        let vgst = softplus(D::c((shifted - self.shift) / self.ksub)).v * self.ksub;
        let vdss = vds * self.mtr * mode;
        let (t0, t1) = (1. + self.lambda * vds, 1. + self.theta * shifted.max(0.));
        let drift = ty * h.tcvth;
        let gain = t0 * self.beta / t1;
        let bent = if vgst > 0. { self.theta * drift } else { 0. };
        let gain_slope = t0 * (t1 * self.beta * h.mu / kelvin - self.beta * bent) / (t1 * t1);
        let by_heat = mode
            * if vgst <= vdss {
                0.5 * gain_slope * vgst * vgst + gain * vgst * drift
            } else {
                vdss * (gain_slope * vgst + gain * drift) - gain_slope * vdss * 0.5 * vdss
            };

        // Series resistances.
        let across = |a: usize, b: usize| v[a] - v[b];
        let (vrd, vrs, vrb) = (across(0, self.dp), across(2, self.sp), across(2, self.ap));
        let (mut gd, mut gd_slope) = (0., 0.);
        if self.rd0 > 0. {
            (gd, gd_slope) = (1. / self.rd0, -h.slope.rd0 / (self.rd0 * self.rd0));
            if let Some(quasi) = self.quasi.as_ref().filter(|_| forward) {
                let vdsn = (at(0) - at(2)) * ty;
                let part = vdsn / (vdsn + quasi.vq);
                let rd = self.rd0 + quasi.rd1 * part;
                if rd > 0. {
                    gd = 1. / rd + self.gmin;
                    gd_slope = -(h.slope.rd0 + h.slope.rd1 * part) / (rd * rd);
                }
            }
        }
        let b = &self.body;

        // Body junction.
        let vd = D::var(bias.body, self.ap);
        let still = self.diode(vd) + vd * self.gmin;
        let depletion = depletion_charge(vd, b.jcap, b.jpot, b.grad, b.depcap, b.f1, b.f2, b.f3);
        let charge = if self.qp.is_some() {
            depletion
        } else {
            depletion + self.diode(vd) * b.tt
        };
        let current = still + charge * bias.rate;
        let (junction, conductance) = (current.v + bias.history, current.g[self.ap]);
        let u = bias.body;
        let diode_slope = if u >= -3. * b.vte {
            let e = (u / b.vte).exp();
            h.slope.csat * (e - 1.) - b.csat * u * e / (b.vte * kelvin)
        } else if b.bv.is_none_or(|bv| u >= -bv) {
            let cube = (3. * b.vte / (u * E)).powi(3);
            -h.slope.csat * (cube + 1.) - b.csat * 3. * cube / kelvin
        } else {
            let past = -b.bv.unwrap_or(0.) - u;
            let e = (past / b.vtebrk).exp();
            b.csat * past * e / b.vtebrk / kelvin - h.slope.csat * e
        };

        let mut drift = |from: usize, to: usize, slope: f64| {
            let moved = warmer * slope;
            out.i[from] = out.i[from] + moved;
            out.i[to] = out.i[to] - moved;
        };
        drift(self.dp, self.sp, ty * by_heat);
        drift(0, self.dp, vrd.v * gd_slope);
        drift(2, self.sp, vrs.v * h.slope.gs);
        drift(2, self.ap, vrb.v * h.slope.gbpr);
        drift(self.ap, 0, diode_slope);

        // Heat of the channel, the resistances and the junction. That of the
        // junction includes the current of its charge.
        let (cd, by) = self.drain_current(bias.channel);
        let frame = |a: usize, b: usize, held: f64| (v[a] - v[b]) - held * ty;
        let channel = frame(self.gp, self.sp, vgs) * (ty * by[0] * vds)
            + frame(self.dp, self.sp, vds) * (ty * (by[1] * vds + cd))
            + warmer * (by_heat * vds)
            + cd * vds;
        let resistance =
            |over: D, g: f64, slope: f64| over * over * g + warmer * (over.v * over.v * slope);
        let behind = D {
            v: vrb.v,
            ..vrb * 0.5
        };
        let body = frame(self.ap, 0, u) * (junction + u * conductance)
            + warmer * (u * diode_slope)
            + u * junction;
        let power = channel
            + resistance(vrd, gd, gd_slope)
            + resistance(vrs, self.gs, h.slope.gs)
            + resistance(behind, b.gbpr, h.slope.gbpr)
            + body;
        out.i[h.junction] = (v[h.junction] - v[h.case]) * h.gjc - power;
        if !bias.flows {
            out.q[h.junction] = D::c(bias.temperature * h.capacitance);
        }
        let junction = Junction {
            charge: charge.v,
            current: junction,
            slope: diode_slope,
        };
        (out, junction, by_heat)
    }
    /// Internal gate, drain and source nodes.
    pub(super) fn inner(&self) -> [usize; 3] {
        [self.gp, self.dp, self.sp]
    }
    /// Node of the soft recovery charge.
    pub(super) fn recovery(&self) -> Option<usize> {
        self.qp
    }
    /// The voltages of [`Bias`] at the local voltages `x`.
    pub(super) fn controls(&self, x: &[f64]) -> [f64; 3] {
        [
            x[self.gp] - x[self.sp],
            x[self.dp] - x[self.sp],
            x[self.ap] - x[0],
        ]
        .map(|v| v * self.ty)
    }
    /// The voltages that an operating point starts from.
    pub(super) fn starting(&self) -> [f64; 3] {
        [self.ty * self.vto + 0.1, 0., self.body.vcrit]
    }
    /// Polarity and threshold in its frame.
    pub(super) fn threshold(&self) -> (f64, f64) {
        (self.ty, self.ty * self.vth)
    }
    /// Emission voltage, breakdown emission voltage, breakdown voltage and
    /// critical voltage of the body junction.
    pub(super) fn junction(&self) -> (f64, f64, Option<f64>, f64) {
        let b = &self.body;
        (b.vte, b.vtebrk, b.bv, b.vcrit)
    }
    /// Channel current at a gate-source and drain-source voltage, with its
    /// slopes.
    pub(super) fn drain_current(&self, [vgs, vds]: [f64; 2]) -> (f64, [f64; 2]) {
        let (gs, ds) = (D::var(vgs, 0), D::var(vds, 1));
        let (cd, _) = self.channel(gs, ds, gs - ds);
        (cd.v, [cd.g[0], cd.g[1]])
    }
    fn stamp(
        &self,
        v: &[D],
        lam: f64,
        noise: bool,
        saved: Option<&mut super::MosPoint>,
        ac: bool,
        bias: Option<&Bias>,
    ) -> Out {
        let n = v.len();
        let ty = self.ty;
        let zero = D::c(0.0);
        let (vdp, vgp, vsp, vap) = (v[self.dp], v[self.gp], v[self.sp], v[self.ap]);
        let mut vgs = (vgp - vsp) * ty;
        let mut vds = (vdp - vsp) * ty;
        // Distance of the nodes from the voltages of the channel.
        let mut far = [0.; 2];
        if let Some(bias) = bias {
            far = [vgs.v - bias.channel[0], vds.v - bias.channel[1]];
            [vgs.v, vds.v] = bias.channel;
        }
        let along = |mut y: D| {
            y.v += ty * (y.g[self.gp] * far[0] + y.g[self.dp] * far[1]);
            y
        };
        let vgd = vgs - vds;
        let (cd, mode) = self.channel(vgs, vds, vgd);
        let cd = along(cd);

        let mut i = vec![zero; n];
        let mut q = vec![zero; n];
        // channel
        i[self.dp] = i[self.dp] + cd * ty;
        i[self.sp] = i[self.sp] - cd * ty;
        // drain resistance (quasi saturation in the normal mode only)
        let gdrain = if self.rd0 > 0.0 {
            let g = match &self.quasi {
                Some(qs) if mode > 0.0 => {
                    let mut vdsn = (v[0] - v[2]) * ty;
                    if bias.is_some() {
                        // ngspice iterates without the slope of this resistance.
                        vdsn = D::c(vdsn.v);
                    }
                    let rd = self.rd0 + vdsn / (vdsn + qs.vq) * qs.rd1;
                    if rd.v > 0.0 {
                        1.0 / rd + self.gmin
                    } else {
                        D::c(1.0 / self.rd0)
                    }
                }
                _ => D::c(1.0 / self.rd0),
            };
            let ir = (v[0] - vdp) * g / lam;
            i[0] = i[0] + ir;
            i[self.dp] = i[self.dp] - ir;
            g / lam
        } else {
            zero
        };
        if self.gg > 0.0 {
            let ir = (v[1] - vgp) * (self.gg / lam);
            i[1] = i[1] + ir;
            i[self.gp] = i[self.gp] - ir;
        }
        if self.gs > 0.0 {
            let ir = (v[2] - vsp) * (self.gs / lam);
            i[2] = i[2] + ir;
            i[self.sp] = i[self.sp] - ir;
        }
        {
            let ir = (v[0] - v[2]) * self.gds;
            i[0] = i[0] + ir;
            i[2] = i[2] - ir;
        }
        // gate charges
        let (mut qgs, mut qgd) = if self.history.is_some() {
            let (gs, gd, _) = self.gates(vgs, vgd);
            (gs, gd)
        } else {
            (vgs * self.cgs, self.qgd(vgd))
        };
        let mut track = vec![qgs.v, qgd.v];
        if let Some((charges, current)) = bias.and_then(|b| b.gate) {
            track = charges.to_vec();
            for (q, charge) in [&mut qgs, &mut qgd].into_iter().zip(charges) {
                *q = if current {
                    D { v: charge, ..*q }
                } else {
                    D::c(charge)
                };
            }
        }
        let (qgs, qgd) = (along(qgs), along(qgd));
        if let Some(point) = saved {
            let drain = if mode > 0.0 { self.dp } else { self.sp };
            point.channel(cd, ty * mode, self.gp, drain, None);
            point.put("id", cd.v, "A");
            point.put("cgs", self.cgs, "F");
            point.put("cgd", qgd.g[self.gp] * ty, "F");
        }
        q[self.gp] = q[self.gp] + (qgs + qgd) * ty;
        q[self.sp] = q[self.sp] - qgs * ty;
        q[self.dp] = q[self.dp] - qgd * ty;

        // body diode: anode `a`, cathode drain
        let b = &self.body;
        let mut vd = (vap - v[0]) * ty;
        let mut far = 0.;
        if let Some(bias) = bias {
            far = vd.v - bias.body;
            vd.v = bias.body;
        } else if self.cold {
            vd.v = 0.;
        }
        let along = |mut y: D| {
            y.v += ty * y.g[self.ap] * far;
            y
        };
        let cdb = self.diode(vd);
        let cdio = along(cdb + vd * self.gmin);
        i[self.ap] = i[self.ap] + cdio * ty;
        i[0] = i[0] - cdio * ty;
        if b.gbpr > 0.0 {
            let ir = (v[2] - vap) * (b.gbpr / lam);
            i[2] = i[2] + ir;
            i[self.ap] = i[self.ap] - ir;
        }
        let depl = if self.history.is_some() && vd.v < b.depcap && b.jcap != 0. {
            // Cancellation in 1 - (1 - v/pb)^(1-m) near zero bias can
            // stall Newton when the body diode recovers behind a small rb.
            let ln = (-vd.v / b.jpot).ln_1p();
            let power = 1. - b.grad;
            vd.chain(
                -(ln * power).exp_m1() * b.jpot * b.jcap / power,
                b.jcap * (-ln * b.grad).exp(),
            )
        } else {
            depletion_charge(vd, b.jcap, b.jpot, b.grad, b.depcap, b.f1, b.f2, b.f3)
        };
        match (b.vp, self.qp) {
            (Some(vp), Some(qi)) => {
                // Soft recovery: the diffusion charge is carried by the node `qp`.
                // vqp + vp tt d(vqp)/dt = tt i(vd), the diode additionally conducts
                // (1 - vp) d(vqp)/dt.
                let vqp = v[qi] * ty;
                track.extend([depl.v, vqp.v * b.tt]);
                let qd = along(depl) + vqp * (1.0 - vp);
                q[self.ap] = q[self.ap] + qd * ty;
                q[0] = q[0] - qd * ty;
                i[qi] = i[qi] + (vqp / vp - cdio * (b.tt / vp)) * ty;
                q[qi] = q[qi] + vqp * (b.tt * ty);
            }
            _ => {
                let qd = depl + cdb * b.tt;
                track.push(qd.v);
                let qd = along(qd);
                q[self.ap] = q[self.ap] + qd * ty;
                q[0] = q[0] - qd * ty;
            }
        }

        if let Some(h) = &self.heat {
            // Only the channel, body junction and drain, source and
            // body series losses heat the junction.
            let power = cd * vds
                + cdio * vd
                + (v[0] - vdp) * (v[0] - vdp) * gdrain
                + (v[2] - vsp) * (v[2] - vsp) * (self.gs / lam)
                + (v[2] - vap) * (v[2] - vap) * (b.gbpr / lam);
            let jc = (v[h.junction] - v[h.case]) * h.gjc;
            let ca = (v[h.case] - v[h.ambient]) * h.gca;
            i[h.junction] = jc - power;
            i[h.case] = ca - jc;
            i[h.ambient] = v[h.supply] - ca;
            i[h.supply] = v[h.ambient] - h.ambient_c;
            q[h.junction] = v[h.junction] * h.capacitance;
            if ac {
                // ngspice 47 uses a separate small-signal thermal stamp.
                // Channel heating enters with positive sign, omitting the
                // series and body losses in this linearization.
                let raw = if mode > 0. { vgs.v } else { vgd.v } - ty * self.vth;
                let overdrive = softplus(D::c((raw - self.shift) / self.ksub)).v * self.ksub;
                let mobility = 1. + self.theta * raw.max(0.);
                let beta = self.beta * (1. + self.lambda * vds.v) / mobility;
                let slope = ty * h.tcvth;
                let current_slope = cd.v.abs()
                    * (h.mu / (v[h.junction].v + CTOK) - self.theta * slope / mobility)
                    + beta * overdrive.min(self.mtr * vds.v.abs()) * slope;
                i[self.dp].g[h.junction] += ty * mode * current_slope;
                i[self.sp].g[h.junction] -= ty * mode * current_slope;
                i[h.junction] = jc + mode * cd * vds;
                i[h.junction].g[h.junction] += current_slope * vds.v;
                q[h.junction] = q[h.junction] * mode;
            }
        }
        let mut src = Vec::new();
        if noise {
            let kt4 = 4.0 * KB * self.temp_circuit;
            let mut push = |p: usize, q: usize, white: f64, flick: Option<(f64, f64)>| {
                if p != q {
                    src.push(Src { p, q, white, flick });
                }
            };
            push(self.dp, 0, kt4 * gdrain.v, None);
            push(self.sp, 2, kt4 * self.gs, None);
            let gm = (cd.g[self.gp] * ty).abs();
            push(self.dp, self.sp, kt4 * (2.0 / 3.0) * gm, None);
            if self.kf != 0.0 {
                let cox = 3.9 * 8.854214871e-12 / 1e-7;
                let coef = self.kf * cd.v.abs().max(N_MINLOG).powf(self.af) / (cox * cox);
                push(self.dp, self.sp, 0.0, Some((coef, 1.0)));
            }
        }
        Out { i, q, track, src }
    }

    pub(super) fn guess(&self, vext: &[f64], x: &mut [f64]) {
        if self.body.gbpr > 0.0 {
            let vd = (self.ty * (vext[2] - vext[0])).min(self.body.vcrit.clamp(0.2, 2.0));
            x[self.ap] = vext[0] + self.ty * vd;
        }
    }
}

/// Safe-operating-area limits are checked only on converged points.
/// The warning count for each quantity spans the whole nested sweep.
#[derive(Default)]
pub(crate) struct Soa([usize; 7]);
impl Soa {
    pub(crate) fn check(
        &mut self,
        c: &crate::Circuit,
        state: &[f64],
        report: &mut String,
    ) -> Result<(), String> {
        if c.options.get("warn") != Some(&1.) {
            return Ok(());
        }
        let max = c.options.get("maxwarns").copied().unwrap_or(5.) as usize;
        for d in c
            .devices
            .iter()
            .filter(|d| matches!(d.model.kind.as_str(), "vdmosn" | "vdmosp"))
        {
            let p = &d.model.params;
            let v = |i: usize| state[d.nodes[i]];
            let mut check = |i: usize, name: &str, value: f64, key: &str, limit: f64| {
                if self.0[i] < max && value.abs() > limit {
                    self.0[i] += 1;
                    report.push_str(&format!(
                        "Instance: {} Model: {} {name}={value} has exceeded {key}={limit}\n",
                        d.name, d.model_name
                    ));
                }
            };
            let ty = if d.model.kind == "vdmosn" { 1. } else { -1. };
            for (i, name, voltage, forward, reverse) in [
                (0, "Vgs", v(1) - v(2), "vgs_max", "vgsr_max"),
                (1, "Vgd", v(1) - v(0), "vgd_max", "vgdr_max"),
                (2, "Vds", v(0) - v(2), "vds_max", ""),
            ] {
                let key = if ty * voltage < 0. && p.contains_key(reverse) {
                    reverse
                } else {
                    forward
                };
                if let Some(&limit) = p.get(key) {
                    check(i, name, voltage, key, limit);
                }
            }
            let case = if heated(d) {
                v(4)
            } else {
                d.params.get("temp").copied().unwrap_or(c.temp)
                    + d.params.get("dtemp").copied().unwrap_or(0.)
            };
            if heated(d) && case >= 0. {
                if let Some(&limit) = p.get("te_max") {
                    check(3, "Te", case, "te_max", limit);
                }
            }
            if !["id_max", "idr_max", "pd_max"]
                .iter()
                .any(|key| p.contains_key(*key))
            {
                continue;
            }
            let tnom = c.options.get("tnom").copied().unwrap_or(27.);
            let Kind::Vdmos(m) = build_at(
                &Card::parse(d, c.temp, tnom, &d.name, ty > 0.)?,
                heated(d).then(|| v(3)),
            )?
            .kind
            else {
                unreachable!()
            };
            let gs = D::c(ty * (v(m.gp) - v(m.sp)));
            let ds = D::c(ty * (v(m.dp) - v(m.sp)));
            let id = m.channel(gs, ds, gs - ds).0.v;
            let junction = D::c(ty * (v(m.ap) - v(0)));
            let reverse = (id - m.diode(junction).v - junction.v * m.gmin).abs();
            if let Some(&limit) = p.get("id_max") {
                check(4, "Id", id.abs(), "id_max", limit.abs());
            }
            if let Some(&limit) = p.get("idr_max") {
                check(5, "Idr", reverse, "idr_max", limit.abs());
            }
            if let Some(&limit) = p.get("pd_max") {
                let derating = match (p.get("derating"), p.get("tnom")) {
                    (Some(rate), Some(t)) if !heated(d) || p.contains_key("te_max") => {
                        rate * (case - t).max(0.)
                    }
                    _ => 0.,
                };
                check(
                    6,
                    "Pd",
                    (id.abs() + reverse) * (v(0) - v(2)).abs(),
                    "pd_max",
                    (limit - derating).max(0.),
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::{run, Plot};
    use std::sync::atomic::AtomicBool;

    fn simulate(extra: &str, gate: &str) -> (Plot, String) {
        let deck = format!(
            "Thermal power MOSFET
M1 d g 0 tj tc mm thermal
.model mm vdmos(vto=3 kp=1 rthjc=2 cthj=1m rthca=3 mu=0 theta=0 cgdmax=0 cgdmin=0 cgs=0 cjo=0)
vg g 0 {gate}
vd d 0 10
{extra}
.end"
        );
        let (mut plots, log) = run(&deck, &AtomicBool::new(false)).unwrap();
        (plots.remove(0), log)
    }

    fn value(p: &Plot, name: &str) -> f64 {
        *p.traces
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .values
            .last()
            .unwrap()
    }

    #[test]
    fn vdmos_thermal_operating_point_and_external_cooling() {
        // 20 W into 5 K/W at 27 C.
        let (p, _) = simulate(".op", "5");
        assert!((value(&p, "v(tj)") - 127.).abs() < 1e-4);
        assert!((value(&p, "v(tc)") - 87.).abs() < 1e-4);
        assert!((value(&p, "v(m1#vdevtemp)") - 20.).abs() < 1e-4);
        let (p, _) = simulate("r1 tc ambient 3\nva ambient 0 27\n.op", "5");
        assert!((value(&p, "v(tj)") - 97.).abs() < 1e-4);
    }

    #[test]
    fn vdmos_thermal_capacitance_and_linearization() {
        let (p, _) = simulate(".tran 50u 31m", "pulse(3 5 1m 10u 10u 100m 200m)");
        // ngspice 47 thermal step ending six time constants after the ramp.
        assert!((value(&p, "v(tj)") - 126.7521124045033).abs() < 1e-3);
        let (p, _) = simulate(".ac lin 1 10 10", "5 ac 1");
        let phase = value(&p, "phase(v(tj))").to_radians();
        let mag = value(&p, "v(tj)");
        assert!((mag * phase.cos() + 91.0169835864).abs() < 1e-5);
        assert!((mag * phase.sin() - 28.5938286987).abs() < 1e-5);
    }

    #[test]
    fn vdmos_safe_operating_area_per_quantity_and_analysis() {
        let deck = "VDMOS limits
m1 d g 0 mm
.model mm vdmos(vgs_max=4 vgd_max=2 vds_max=6 id_max=1 pd_max=5)
vg g 0 5
vd d 0 10
.options warn=1 maxwarns=2
.dc vd 8 10 1
.end";
        for _ in 0..2 {
            let (_, log) = run(deck, &AtomicBool::new(false)).unwrap();
            for limit in ["vgs_max", "vgd_max", "vds_max", "id_max", "pd_max"] {
                assert_eq!(
                    log.matches(&format!("exceeded {limit}=")).count(),
                    2,
                    "{log}"
                );
            }
        }
    }
}
