// BSIM4 4.8.3 portions Copyright (c) 2025 University of California.
// Licensed under ECL-2.0. See THIRD_PARTY.txt for attribution and terms.
// Modified by Tokito for Rust, automatic differentiation and solver integration.
//! Quasi-static BSIM3 3.3 (levels 8 and 49) and BSIM4 4.8 (14 and 54).
//!
//! Model equations and parameter conventions credit the UC Berkeley BSIM
//! Research Group. The shared evaluator differentiates terminal currents
//! and charges with the parent module's forward-mode dual numbers.
//!
//! BSIM3 uses its own depletion potential, short-channel correction,
//! mobility defaults, output conductance, charge centroid and noise model.
//! The implemented subset covers capMod 0 through 3 and noiMod 1 through 4.
//! BSIM4 tnoiMod 2 uses the frequency-domain noise adjoint. Material
//! model mtrlMod 1 remains unsupported.
#![allow(clippy::too_many_arguments, clippy::excessive_precision)]

use super::{need, Core, Kind, Out, Pm, Src, Table, CTOK, D};
use crate::Device;

#[path = "bsim4_tab.rs"]
mod tab;
use tab::{model_def, Def, MODEL_TABLE};

// Constants of the model code (they differ slightly from the ones used for the
// other devices of this crate; the values follow the BSIM4 release).
const KBOQ: f64 = 8.617087e-5;
const EPS0: f64 = 8.85418e-12;
const EPSSI: f64 = 1.03594e-10;
#[allow(clippy::approx_constant)] // Match the reference model’s rounded geometry constant.
const PI: f64 = 3.141592654;
const MAX_EXP: f64 = 5.834617425e14;
const MIN_EXP: f64 = 1.713908431e-15;
const EXP_THR: f64 = 34.0;
const MAX_EXPL: f64 = 2.688117142e+43;
const MIN_EXPL: f64 = 3.720075976e-44;
const EXPL_THR: f64 = 100.0;
const Q_CH: f64 = 1.60219e-19;
const CHARGE: f64 = 1.6021766208e-19;
const KBOLTZ: f64 = 1.38064852e-23;
const DELTA_1: f64 = 0.02;
const DELTA_3: f64 = 0.02;
const DELTA_4: f64 = 0.02;
const N_MINLOG: f64 = 1e-38;

const INST_TABLE: Table = &[
    ("l", &[]),
    ("w", &[]),
    ("m", &[]),
    ("nf", &[]),
    ("sa", &[]),
    ("sb", &[]),
    ("sd", &[]),
    ("sca", &[]),
    ("scb", &[]),
    ("scc", &[]),
    ("sc", &[]),
    ("min", &[]),
    ("ad", &[]),
    ("as", &[]),
    ("pd", &[]),
    ("ps", &[]),
    ("nrd", &[]),
    ("nrs", &[]),
    ("off", &[]),
    ("rbdb", &[]),
    ("rbsb", &[]),
    ("rbpb", &[]),
    ("rbps", &[]),
    ("rbpd", &[]),
    ("delvto", &["delvt0"]),
    ("mulu0", &[]),
    ("xgw", &[]),
    ("ngcon", &[]),
    ("wnflag", &[]),
    ("dtemp", &[]),
    ("trnqsmod", &[]),
    ("acnqsmod", &[]),
    ("rbodymod", &[]),
    ("rgatemod", &[]),
    ("geomod", &[]),
    ("rgeomod", &[]),
    ("mult_i", &[]),
    ("mult_q", &[]),
    ("mult_fn", &[]),
    ("ic", &[]),
    ("icvgs", &[]),
    ("icvds", &[]),
    ("icvbs", &[]),
    // Not a user parameter: set by the host when a `.noise` analysis exists
    // (tnoiMod = 1 then needs the S/D internal nodes, like ngspice).
    ("$noise", &[]),
];

/// Both generations use the same terminal and charge solver.
pub(super) fn is_bsim4(d: &Device) -> bool {
    matches!(d.model.params.get("level"), Some(&l) if matches!(l, 8.0 | 49.0 | 14.0 | 54.0))
}

// ---------------------------------------------------------------------------
// Parameter resolution.
// ---------------------------------------------------------------------------

struct Raw<'a> {
    m: &'a Pm,
    ty: f64,
    mobmod: i64,
    tnom_c: f64,
    /// Values derived during model processing that replace the plain default.
    ov: std::collections::BTreeMap<&'static str, f64>,
}

impl Raw<'_> {
    fn given(&self, n: &str) -> bool {
        self.m.has(n)
    }
    /// Model parameter: given value, else the documented default.
    fn get(&self, n: &str) -> f64 {
        if let Some(&v) = self.ov.get(n) {
            return v;
        }
        if let Some(v) = self.m.get(n) {
            return v;
        }
        match model_def(n) {
            Def::V(v) => v,
            Def::Ty(a, b) => {
                if self.ty > 0.0 {
                    a
                } else {
                    b
                }
            }
            Def::Same(r) => self.get(r),
            Def::Computed => self.computed(n),
        }
    }
    fn computed(&self, n: &str) -> f64 {
        let m = self.mobmod;
        match n {
            "ua" => {
                if m == 2 || m == 6 {
                    1.0e-15
                } else {
                    1.0e-9
                }
            }
            "uc" => {
                if m == 1 || m == 5 {
                    -0.0465
                } else {
                    -0.0465e-9
                }
            }
            "uc1" => {
                if m == 1 || m == 5 {
                    -0.056
                } else {
                    -0.056e-9
                }
            }
            "tnom" => self.tnom_c,
            "aigsd" => self.nm(1.36e-2, 9.80e-3),
            "bigsd" => self.nm(1.71e-3, 7.59e-4),
            "cigsd" => self.nm(0.075, 0.03),
            "noia" => self.nm(6.25e41, 6.188e40),
            "noib" => self.nm(3.125e26, 1.5e25),
            "njtsd" => self.get("njts"),
            "njtsswd" => self.get("njtssw"),
            "njtsswgd" => self.get("njtsswg"),
            "tnjtsd" => self.get("tnjts"),
            "tnjtsswd" => self.get("tnjtssw"),
            "tnjtsswgd" => self.get("tnjtsswg"),
            "dlcigd" => self.get("dlcig"),
            _ => 0.0,
        }
    }
    fn nm(&self, a: f64, b: f64) -> f64 {
        if self.ty > 0.0 {
            a
        } else {
            b
        }
    }
    /// Value of a binned parameter: `x + lx/L + wx/W + px/(L W)`.
    fn bin(&self, n: &str, il: f64, iw: f64, ilw: f64) -> f64 {
        self.get(n)
            + self.get(&format!("l{n}")) * il
            + self.get(&format!("w{n}")) * iw
            + self.get(&format!("p{n}")) * ilw
    }
    /// Binned gate-leakage parameter that may come from the combined `*sd` form.
    fn bin_sd(&self, stem: &str, side: char, il: f64, iw: f64, ilw: f64) -> f64 {
        let sd = format!("{stem}sd");
        let sn = format!("{stem}{side}");
        let other = format!("{stem}{}", if side == 's' { 'd' } else { 's' });
        let (base, key) = if self.given(&sd) {
            (self.get(&sd), sd.clone())
        } else {
            (self.get(&sn), sn.clone())
        };
        let use_side = !self.given(&sd) && (self.given(&sn) || self.given(&other));
        let k = if use_side { sn } else { sd };
        let _ = key;
        base + self.get(&format!("l{k}")) * il
            + self.get(&format!("w{k}")) * iw
            + self.get(&format!("p{k}")) * ilw
    }
}

macro_rules! sz_struct {
    ($($f:ident : $n:literal),* $(,)? ; $($d:ident),* $(,)?) => {
        /// Size dependent (binned) parameters and quantities derived from them.
        #[derive(Default, Clone, Debug)]
        struct Sz { $($f: f64,)* $($d: f64,)* }
        fn bin_all(r: &Raw, il: f64, iw: f64, ilw: f64, s: &mut Sz) {
            $( s.$f = r.bin($n, il, iw, ilw); )*
        }
    };
}

sz_struct! {
    cdsc: "cdsc", cdscb: "cdscb", cdscd: "cdscd", cit: "cit", nfactor: "nfactor",
    tnfactor: "tnfactor", xj: "xj", vsat: "vsat", at: "at", a0: "a0", ags: "ags",
    a1: "a1", a2: "a2", keta: "keta", ketac: "ketac",
    nsub: "nsub", ndep: "ndep", nsd: "nsd", phin: "phin", ngate: "ngate",
    gamma1: "gamma1", gamma2: "gamma2", vbx: "vbx", vbm: "vbm", xt: "xt", vfb: "vfb",
    k1: "k1", kt1: "kt1", kt1l: "kt1l", k2: "k2", kt2: "kt2", k3: "k3", k3b: "k3b",
    w0: "w0", lpe0: "lpe0", lpeb: "lpeb", dvtp0: "dvtp0", dvtp1: "dvtp1", dvtp2: "dvtp2",
    dvtp3: "dvtp3", dvtp4: "dvtp4", dvtp5: "dvtp5", dvt0: "dvt0", dvt1: "dvt1",
    dvt2: "dvt2", dvt0w: "dvt0w", dvt1w: "dvt1w", dvt2w: "dvt2w", drout: "drout",
    dsub: "dsub", vth0: "vth0", ua: "ua", ua1: "ua1", ub: "ub", ub1: "ub1", uc: "uc",
    uc1: "uc1", ud: "ud", ud1: "ud1", up: "up", lp: "lp", eu: "eu", u0: "u0",
    ute: "ute", ucs: "ucs", ucste: "ucste", voff: "voff", tvoff: "tvoff", minv: "minv",
    minvcv: "minvcv", fprout: "fprout", pdits: "pdits", pditsd: "pditsd",
    delta: "delta", rdsw: "rdsw", rdw: "rdw", rsw: "rsw", prwg: "prwg", prwb: "prwb",
    prt: "prt", eta0: "eta0", teta0: "teta0", tvoffcv: "tvoffcv", etab: "etab",
    pclm: "pclm", pdibl1: "pdiblc1", pdibl2: "pdiblc2", pdiblb: "pdiblcb",
    pscbe1: "pscbe1", pscbe2: "pscbe2", pvag: "pvag", wr: "wr", dwg: "dwg", dwb: "dwb",
    b0: "b0", b1: "b1", alpha0: "alpha0", alpha1: "alpha1", beta0: "beta0",
    agidl: "agidl", bgidl: "bgidl", cgidl: "cgidl", egidl: "egidl", rgidl: "rgidl",
    kgidl: "kgidl", fgidl: "fgidl", agisl: "agisl", bgisl: "bgisl", cgisl: "cgisl",
    egisl: "egisl", rgisl: "rgisl", kgisl: "kgisl", fgisl: "fgisl",
    aigc: "aigc", bigc: "bigc", cigc: "cigc",
    aigbacc: "aigbacc", bigbacc: "bigbacc", cigbacc: "cigbacc",
    aigbinv: "aigbinv", bigbinv: "bigbinv", cigbinv: "cigbinv", nigc: "nigc",
    nigbacc: "nigbacc", nigbinv: "nigbinv", ntox: "ntox", eigbinv: "eigbinv",
    pigcd: "pigcd", poxedge: "poxedge", xrcrg1: "xrcrg1", xrcrg2: "xrcrg2",
    lambda: "lambda", vtl: "vtl", xn: "xn", vfbsdoff: "vfbsdoff", tvfbsdoff: "tvfbsdoff",
    cgsl: "cgsl", cgdl: "cgdl", ckappas: "ckappas", ckappad: "ckappad", cf: "cf",
    clc: "clc", cle: "cle", vfbcv: "vfbcv", acde: "acde", moin: "moin", noff: "noff",
    voffcv: "voffcv", kvth0we: "kvth0we", k2we: "k2we", ku0we: "ku0we",
    ;
    // derived
    dl, dlc, dw, dwc, dwj, leff, weff, leffcv, weffcv, weffcj, abulkcvfactor,
    rds0, rdswmin, rd0, rdwmin, rs0, rswmin, u0temp, vsattemp, tfactor, lc, phi,
    sqrtphi, xdep0, sqrtxdep0, litl, vbi, vfbsd, cdep0, toxratio, toxratioedge,
    aechvb, bechvb, aechvbedges, aechvbedged, bechvbedge, mstar, mstarcv, voffcbn,
    voffcbncv, ldeb, k1ox, theta0vb0, thetarout, vfbzbfactor, ku0, kvth0, ku0temp,
    inv_od_ref, rho_ref, dvtp2factor, vgsteffvth, cgdo, cgso, cgbo,
    aigs, bigs, cigs, aigd, bigd, cigd
}

/// Fully parameterised BSIM4 instance.
pub(super) struct Bsim4 {
    gmin: f64,
    pub(super) bsim3_noise: Option<u8>,
    /// BSIM3 release as in ngspice: 330, 324, 323, 322 or 320.
    revision: u16,
    pub(super) ty: f64,
    // model selectors
    capmod: i64,
    legacy_cv1: bool,
    relaxation: Option<(usize, usize, f64)>,
    deficit: Option<(usize, f64)>,
    cvchargemod: i64,
    diomod: i64,
    rdsmod: i64,
    rbodymod: i64,
    rgatemod: i64,
    mobmod: i64,
    igcmod: i64,
    igbmod: i64,
    gidlmod: i64,
    tempmod: i64,
    tnoimod: i64,
    fnoimod: i64,
    // model level values
    toxe: f64,
    toxp: f64,
    coxe: f64,
    coxp: f64,
    epssub: f64,
    factor1: f64,
    vtm: f64,
    vtm0: f64,
    temp: f64,
    tnom: f64,
    xpart: f64,
    idovvdsc: f64,
    gidlclamp: f64,
    lintnoi: f64,
    ntnoi: f64,
    rnoia: f64,
    rnoib: f64,
    tnoia: f64,
    tnoib: f64,
    rnoic: f64,
    tnoic: f64,
    em: f64,
    ef: f64,
    af: f64,
    kf: f64,
    noia: f64,
    noib: f64,
    noic: f64,
    vtl_given: bool,
    lambda_given: bool,
    pigcd_given: bool,
    bdos: f64,
    ados: f64,
    pditsl: f64,
    // junction model values
    nvtms: f64,
    nvtmd: f64,
    sjct_phi: [f64; 3],
    djct_phi: [f64; 3],
    sjct_mj: [f64; 3],
    djct_mj: [f64; 3],
    cap_s: [f64; 3],
    cap_d: [f64; 3],
    bvs: f64,
    bvd: f64,
    xjbvs: f64,
    xjbvd: f64,
    vtss: f64,
    vtsd: f64,
    vtssws: f64,
    vtsswd: f64,
    vtsswgs: f64,
    vtsswgd: f64,
    njts_t: [f64; 6],
    // instance level values
    nf: f64,
    pub(super) m: f64,
    pub(super) mult_i: f64,
    mult_q: f64,
    mult_fn: f64,
    p: Sz,
    pub(super) vth0: f64,
    vfb: f64,
    eta0: f64,
    k2ox: f64,
    u0temp: f64,
    vsattemp: f64,
    vtfbphi1: f64,
    vtfbphi2: f64,
    vbsc: f64,
    vfbzb: f64,
    source_sat: f64,
    drain_sat: f64,
    // diode helpers (dioMod 1 and 2)
    vjsm_fwd: f64,
    ivjsm_fwd: f64,
    sslp_fwd: f64,
    vjsm_rev: f64,
    ivjsm_rev: f64,
    sslp_rev: f64,
    xexpbvs: f64,
    vjdm_fwd: f64,
    ivjdm_fwd: f64,
    dslp_fwd: f64,
    vjdm_rev: f64,
    ivjdm_rev: f64,
    dslp_rev: f64,
    xexpbvd: f64,
    s_rev: [f64; 3],
    d_rev: [f64; 3],
    // resistances
    grgeltd: f64,
    gdpr: f64,
    gspr: f64,
    grbdb: f64,
    grbpb: f64,
    grbps: f64,
    grbsb: f64,
    grbpd: f64,
    bodymode: i64,
    // node map (local indices)
    n_d: usize,
    n_g: usize,
    n_s: usize,
    n_b: usize,
    n_dp: usize,
    n_sp: usize,
    n_gp: usize,
    n_gm: usize,
    n_db: usize,
    n_bp: usize,
    n_sb: usize,
}

/// A value for each node of the resistance networks around a channel.
#[derive(Clone, Copy, Default)]
pub(super) struct Network<T> {
    /// Outer and middle gate.
    pub(super) gates: [T; 2],
    /// Bodies at the drain and at the source junction.
    pub(super) bodies: [T; 2],
    /// Drain and source contact.
    pub(super) contacts: [T; 2],
}

/// Model selectors that are integers in the card: checked for range here.
fn sel(r: &Raw, n: &str, lo: i64, hi: i64, what: &str) -> Result<i64, String> {
    let v = r.get(n);
    need(v.fract() == 0.0 && v >= lo as f64 && v <= hi as f64, || {
        format!("{what}: {n} = {v} is outside the supported range {lo}..={hi}")
    })?;
    Ok(v as i64)
}

fn dexp_f(a: f64) -> f64 {
    if a > EXP_THR {
        MAX_EXP * (1.0 + a - EXP_THR)
    } else if a < -EXP_THR {
        MIN_EXP
    } else {
        a.exp()
    }
}

/// Fingers of the source/drain diffusion: `(nuEndD, nuIntD, nuEndS, nuIntS)`.
fn finger_diff(nf: f64, min_sd: i64) -> (f64, f64, f64, f64) {
    let n = nf as i64;
    if n % 2 != 0 {
        let i = 2.0 * ((nf - 1.0) / 2.0).max(0.0);
        (1.0, i, 1.0, i)
    } else if min_sd == 1 {
        (2.0, 2.0 * (nf / 2.0 - 1.0).max(0.0), 0.0, nf)
    } else {
        (0.0, nf, 2.0, 2.0 * (nf / 2.0 - 1.0).max(0.0))
    }
}

/// `(Ps, Pd, As, Ad)` of the drawn geometry.
fn pa_geo(
    nf: f64,
    geo: i64,
    min_sd: i64,
    wcj: f64,
    dmcg: f64,
    dmci: f64,
    dmdg: f64,
) -> (f64, f64, f64, f64) {
    let (mut ned, mut nid, mut nes, mut nis) = (0.0, 0.0, 0.0, 0.0);
    if geo < 9 {
        let t = finger_diff(nf, min_sd);
        ned = t.0;
        nid = t.1;
        nes = t.2;
        nis = t.3;
    }
    let t0 = dmcg + dmci;
    let t1 = dmcg + dmcg;
    let t2 = dmdg + dmdg;
    let (piso, psha, pmer) = (t0 + t0 + wcj, t1, t2);
    let (aiso, asha, amer) = (t0 * wcj, dmcg * wcj, dmdg * wcj);
    match geo {
        0 => (
            nes * piso + nis * psha,
            ned * piso + nid * psha,
            nes * aiso + nis * asha,
            ned * aiso + nid * asha,
        ),
        1 => (
            nes * piso + nis * psha,
            (ned + nid) * psha,
            nes * aiso + nis * asha,
            (ned + nid) * asha,
        ),
        2 => (
            (nes + nis) * psha,
            ned * piso + nid * psha,
            (nes + nis) * asha,
            ned * aiso + nid * asha,
        ),
        3 => (
            (nes + nis) * psha,
            (ned + nid) * psha,
            (nes + nis) * asha,
            (ned + nid) * asha,
        ),
        4 => (
            nes * piso + nis * psha,
            ned * pmer + nid * psha,
            nes * aiso + nis * asha,
            ned * amer + nid * asha,
        ),
        5 => (
            (nes + nis) * psha,
            ned * pmer + nid * psha,
            (nes + nis) * asha,
            ned * amer + nid * asha,
        ),
        6 => (
            nes * pmer + nis * psha,
            ned * piso + nid * psha,
            nes * amer + nis * asha,
            ned * aiso + nid * asha,
        ),
        7 => (
            nes * pmer + nis * psha,
            (ned + nid) * psha,
            nes * amer + nis * asha,
            (ned + nid) * asha,
        ),
        8 => (
            nes * pmer + nis * psha,
            ned * pmer + nid * psha,
            nes * amer + nis * asha,
            ned * amer + nid * asha,
        ),
        9 => (
            piso + (nf - 1.0) * psha,
            nf * psha,
            aiso + (nf - 1.0) * asha,
            nf * asha,
        ),
        _ => (
            nf * psha,
            piso + (nf - 1.0) * psha,
            nf * asha,
            aiso + (nf - 1.0) * asha,
        ),
    }
}

/// End resistance of a diffusion with an isolated (`iso`) or shared geometry.
fn rds_end(
    iso: bool,
    wcj: f64,
    rsh: f64,
    dmcg: f64,
    dmci: f64,
    nu_end: f64,
    rgeo: i64,
    source: bool,
) -> f64 {
    let wide = |den: f64| {
        if nu_end == 0.0 || den == 0.0 {
            0.0
        } else {
            rsh * wcj / (den * nu_end)
        }
    };
    let narrow = || {
        if nu_end == 0.0 {
            0.0
        } else {
            rsh * dmcg / (wcj * nu_end)
        }
    };
    let sel_narrow = if source {
        matches!(rgeo, 1 | 2 | 5)
    } else {
        matches!(rgeo, 1 | 3 | 7)
    };
    let sel_wide = if source {
        matches!(rgeo, 3 | 4 | 6)
    } else {
        matches!(rgeo, 2 | 4 | 8)
    };
    if sel_narrow {
        narrow()
    } else if sel_wide {
        if iso {
            wide(3.0 * (dmcg + dmci))
        } else {
            wide(6.0 * dmcg)
        }
    } else {
        0.0
    }
}

/// Total series resistance of a source (`source`) or drain from the geometry.
fn rdseff_geo(
    nf: f64,
    geo: i64,
    rgeo: i64,
    min_sd: i64,
    wcj: f64,
    rsh: f64,
    dmcg: f64,
    dmci: f64,
    dmdg: f64,
    source: bool,
) -> f64 {
    let mut rint = 0.0;
    let rend;
    if geo < 9 {
        let (_ned, nid, _nes, nis) = finger_diff(nf, min_sd);
        let n = if source { nis } else { nid };
        rint = if n == 0.0 {
            0.0
        } else {
            rsh * dmcg / (wcj * n)
        };
    }
    let (ned, _nid, nes, _nis) = if geo < 9 {
        finger_diff(nf, min_sd)
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };
    let nu = if source { nes } else { ned };
    let iso = |s: bool| rds_end(true, wcj, rsh, dmcg, dmci, nu, rgeo, s);
    let sha = |s: bool| rds_end(false, wcj, rsh, dmcg, dmci, nu, rgeo, s);
    match geo {
        0 => rend = iso(source),
        1 => rend = if source { iso(true) } else { sha(false) },
        2 => rend = if source { sha(true) } else { iso(false) },
        3 => rend = sha(source),
        4 => rend = if source { iso(true) } else { rsh * dmdg / wcj },
        5 => {
            rend = if source {
                sha(true)
            } else {
                rsh * dmdg / (wcj * nu)
            }
        }
        6 => rend = if source { rsh * dmdg / wcj } else { iso(false) },
        7 => {
            rend = if source {
                rsh * dmdg / (wcj * nu)
            } else {
                sha(false)
            }
        }
        8 => rend = rsh * dmdg / wcj,
        9 => {
            if source {
                rend = 0.5 * rsh * dmcg / wcj;
                rint = if nf == 2.0 {
                    0.0
                } else {
                    rsh * dmcg / (wcj * (nf - 2.0))
                };
            } else {
                rend = 0.0;
                rint = rsh * dmcg / (wcj * nf);
            }
        }
        _ => {
            if source {
                rend = 0.0;
                rint = rsh * dmcg / (wcj * nf);
            } else {
                rend = 0.5 * rsh * dmcg / wcj;
                rint = if nf == 2.0 {
                    0.0
                } else {
                    rsh * dmcg / (wcj * (nf - 2.0))
                };
            }
        }
    }
    if rint <= 0.0 {
        rend
    } else if rend <= 0.0 {
        rint
    } else {
        rint * rend / (rint + rend)
    }
}

/// `vjm` of the dioMod 1/2 forward linearisation.
fn dio_vjm(nvtm: f64, ijth: f64, isb: f64, xexpbv: f64) -> f64 {
    let tb = 1.0 + ijth / isb - xexpbv;
    let ev = 0.5 * (tb + (tb * tb + 4.0 * xexpbv).sqrt());
    nvtm * ev.ln()
}

include!("bsim4_build.inc");
include!("bsim4_eval.inc");

impl Bsim4 {
    /// The nodes around the channel whose voltages change its resistances,
    /// junctions or charges.
    pub(super) fn network(&self) -> Network<Option<usize>> {
        let node = |used: bool, node: usize| used.then_some(node);
        Network {
            gates: [
                node(self.rgatemod == 2, self.n_g),
                node(self.rgatemod == 3, self.n_gm),
            ],
            bodies: [self.n_db, self.n_sb].map(|k| node(self.rbodymod != 0, k)),
            contacts: [self.n_d, self.n_s].map(|k| node(self.rdsmod != 0, k)),
        }
    }

    /// The channel nodes: gate, drain, source and body.
    pub(super) fn inner(&self) -> [usize; 4] {
        [self.n_gp, self.n_dp, self.n_sp, self.n_bp]
    }

    /// The node of the channel charge deficit.
    pub(super) fn deficit(&self) -> Option<usize> {
        self.deficit.map(|(node, _)| node)
    }

    pub(super) fn label_nodes(&self, name: &str, labels: &mut [String]) {
        // Source/drain prime nodes and AC relaxation equations are private.
        for (pin, suffix) in [
            (self.n_gp, "gate"),
            (self.n_gm, "midgate"),
            (self.n_db, "dbody"),
            (self.n_bp, "body"),
            (self.n_sb, "sbody"),
            (self.deficit.map_or(0, |(node, _)| node), "charge"),
        ] {
            if pin >= 4 {
                labels[pin - 4] = format!("{name}#{suffix}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    #[test]
    fn induced_gate_noise_phase_and_reversal() {
        // ngspice 47. The noiseless gate resistor rotates the gate
        // transfer function and makes the quadrature term measurable.
        for (vd, vs, options, mid, high) in [
            (1.2, 0., "", 6.733168379e-12, 7.605150431e-12),
            (0., 1.2, "", 6.799070893e-12, 7.923281966e-12),
            (1.2, 0., "rnoic=0", 7.444105455e-12, 7.622565802e-12),
            (
                1.2,
                0.,
                "rgatemod=1 rshg=1.5 rdsmod=1",
                6.723349804e-12,
                2.859743375e-11,
            ),
        ] {
            let deck = format!(
                "BSIM4 correlated thermal noise
vd d 0 {vd}
vs s 0 {vs}
vg in 0 1 ac 1
rg in g 2k noisy=0
m1 d g s 0 mm w=10u l=0.5u
.model mm nmos(level=54 version=4.8.2 toxe=2.5n vth0=0.4 k1=0.5 k2=0.02
+ vsat=80000 rdsw=150 capmod=2 mobmod=0 diomod=1 tnoimod=2 fnoimod=0 kf=0 {options})
hn 0 out vd 1
.noise v(out) vg dec 1 1meg 1t
.end"
            );
            let (plots, _) = crate::run(&deck, &AtomicBool::new(false)).unwrap();
            let trace = plots[0]
                .traces
                .iter()
                .find(|t| t.name == "onoise_spectrum")
                .unwrap();
            for (index, expected) in [(4, mid), (6, high)] {
                let value = trace.values[index];
                assert!(
                    (value / expected - 1.).abs() < 1e-7,
                    "{vd} {options} {index} {value}"
                );
            }
        }
    }

    #[test]
    fn thermal_partition_without_explicit_series_resistance() {
        let deck = "BSIM4 noise
vd d 0 1.5
vg g 0 1.05 ac 1
m1 d g 0 0 mm w=10u l=0.5u
.model mm nmos(level=54 version=4.8.0 toxe=2.5n vth0=0.4 k1=0.5 k2=0.02
+ vsat=80000 rdsw=150 capmod=2 mobmod=0 diomod=1 tnoimod=1 fnoimod=0 kf=0)
hn 0 out vd 1
.noise v(out) vg dec 1 1k 100meg
.end";
        let (plots, _) = crate::run(deck, &AtomicBool::new(false)).unwrap();
        let trace = plots[0]
            .traces
            .iter()
            .find(|t| t.name == "onoise_spectrum")
            .unwrap();
        // ngspice 47, including source resistance noise.
        let actual = trace.values[0];
        assert!((actual / 6.4314628295e-12 - 1.).abs() < 1e-7, "{actual}");
    }

    #[test]
    fn bsim_zero_drain_bias_conductance_and_junction_charge() {
        // Magnitudes at 100 MHz from independent ngspice AC runs.
        for (card, geometry, gate, drain, body) in [
            ("level=8 version=3.3.0 tox=9n vth0=0.5 k1=0.55 k2=0.03 u0=450 vsat=120000 rdsw=100 cgso=2e-10 cgdo=2e-10 cj=5e-4 cjsw=3e-10 pb=0.9 capmod=3 mobmod=1",
             "l=0.5u ad=30p as=30p pd=26u ps=26u", 2.31, 0.003152615481, 1.816004296e-5),
            ("level=54 version=4.8.0 toxe=2.5n vth0=0.4 k1=0.5 k2=0.02 vsat=80000 rdsw=150 capmod=2 mobmod=0 diomod=1",
             "l=0.25u ad=20p as=20p pd=24u ps=24u", 1.26, 0.01215118448, 2.181510783e-5),
        ] {
            let deck = format!("* BSIM small signal\nvd d 0 0 ac 1\nvg g 0 {gate}\nvs s 0 0\nvb b 0 0\nm1 d g s b mm w=10u {geometry}\n.model mm nmos({card})\n.ac dec 1 1meg 100meg\n.end");
            let (plots, _) = crate::run(&deck, &AtomicBool::new(false)).unwrap();
            for (name, reference) in [("i(vd)",drain), ("i(vb)",body)] {
                let trace=plots[0].traces.iter().find(|t|t.name==name).unwrap();
                let actual=*trace.values.last().unwrap();
                assert!((actual-reference).abs()<reference*1e-7, "{name}: {actual} vs {reference}");
            }
        }
    }

    #[test]
    fn bsim3_cv1_gate_and_body_current_across_channel_regions() {
        // Independent ngspice 42 and 47 measurements at 100 MHz.
        let base = include_str!("../../tests/reference/bsim3_cv1.cir");
        for (vd, vg, gate, body) in [
            (0.1, -0.4, 9.337281879806698e-6, 5.139736682109903e-6),
            (0.1, 1.6, 1.685771808639701e-5, 1.3508546758593378e-8),
            (2., 0.4, 7.408229994107429e-6, 3.0015448457802e-6),
            (2., 1.6, 1.4169554663032849e-5, 1.6097200123626995e-6),
        ] {
            let deck = base
                .replace("vd d 0 2", &format!("vd d 0 {vd}"))
                .replace("vg g 0 1.6", &format!("vg g 0 {vg}"));
            let (plots, _) = crate::run(&deck, &AtomicBool::new(false)).unwrap();
            for (name, expected) in [("i(vg)", gate), ("i(vb)", body)] {
                let trace = plots[0].traces.iter().find(|t| t.name == name).unwrap();
                assert!((trace.values[0] - expected).abs() < expected * 1e-7);
            }
        }
        assert!(crate::run(&base.replace("ijth=.1", "ijth=-1"), &AtomicBool::new(false)).is_err());
    }

    #[test]
    fn bsim3_channel_relaxation_at_rf() {
        let deck = include_str!("../../tests/reference/bsim3_cv1.cir")
            .replace("capmod=1 ", "capmod=3 acnqsmod=1 ")
            .replace(".ac lin 1 100meg 100meg", ".ac dec 1 1g 100g");
        let (plots, _) = crate::run(&deck, &AtomicBool::new(false)).unwrap();
        let drain = &plots[0]
            .traces
            .iter()
            .find(|t| t.name == "i(vd)")
            .unwrap()
            .values;
        assert_eq!(drain.len(), 3);
        // ngspice 42 and 47, 1 GHz to 100 GHz.
        for (actual, expected) in drain.iter().zip([
            0.0013576762922014455,
            0.0012412439853849708,
            0.0023593399348450133,
        ]) {
            assert!((actual - expected).abs() < expected * 1e-7);
        }
    }
    #[test]
    fn bsim3_default_junction_geometry_with_sheet_resistance() {
        let deck = include_str!("../../tests/reference/bsim3_cv1.cir")
            .replace("ad=30p as=30p pd=26u ps=26u", "")
            .replace("rdsw=100", "rsh=10 rdsw=100");
        let explicit = deck.replace("l=0.5u", "l=0.5u nrs=1 nrd=1 ad=0 as=0 pd=0 ps=0");
        let run = |s| crate::run(s, &AtomicBool::new(false)).unwrap().0;
        assert_eq!(run(&deck), run(&explicit));
    }

    #[test]
    fn nqs_gate_charge_during_and_after_a_fast_ramp() {
        // ngspice 47 terminal currents before and after the 15 ps corner.
        for (model, currents) in [
            ("level=54 version=4.8.2 toxe=2.5n vth0=0.4 k1=0.5 k2=0.02 vsat=80000 rdsw=150 capmod=2 mobmod=0 diomod=1 trnqsmod=1",
             [-0.0037311742738570263, -0.003878580707562686, -2.701170523400665e-6]),
            ("level=8 version=3.3.0 tox=9e-9 vth0=0.5 k1=0.55 k2=0.03 u0=450 capmod=3 nqsmod=1",
             [-0.0008753207901911887, -0.0010895273719629753, -0.0002459238459495207])
        ] {
            let deck = format!("NQS
vd d 0 1
vg g 0 dc 0.6 pulse(0.6 1.4 5p 10p 10p 30p 80p) ac 1
m1 d g 0 0 mm w=10u l=0.25u
.model mm nmos({model})
.options reltol=1e-7 abstol=1e-15
.tran 0.1p 30p 0 0.1p
.end");
            let (plots, _) = crate::run(&deck, &AtomicBool::new(false)).unwrap();
            let t = &plots[0].x;
            let y = &plots[0].traces.iter().find(|trace| trace.name=="i(vg)").unwrap().values;
            for (time, expected) in [7e-12,12e-12,17e-12].into_iter().zip(currents) {
                let j = t.partition_point(|v| *v < time);
                let actual = y[j-1]+(y[j]-y[j-1])*(time-t[j-1])/(t[j]-t[j-1]);
                assert!((actual-expected).abs() < expected.abs()*1e-4 + 2e-8, "{time}: {actual} vs {expected}");
            }
        }
    }
}
