//! SOI MOSFETs following UC Berkeley's BSIM3SOI FD, DD and PD and
//! BSIM4SOI model equations. The back gate couples
//! through the buried oxide. In partially depleted devices, an omitted
//! body contact leaves the film floating.
//! Dual numbers differentiate the film solution and channel law together.
use super::{need, Core, Device, Dual as D, Kind, Out, Src, CTOK, KB};
use crate::Params;
const OX: f64 = 3.453133e-11;
const SI: f64 = 1.03594e-10;
const Q: f64 = 1.60219e-19;
const KQ: f64 = 8.617087e-5;

// Legacy DD/FD expose unit-gain diagnostic voltage sources. Keep these
// out of the MNA system, since their rows never drive electrical nodes.
pub(super) const DEBUG: &[&str] = &[
    "vbs", "ids", "ic", "ibs", "ibd", "iii", "igidl", "itun", "ibp", "abeff", "vbs0eff", "vbseff",
    "xc", "cbb", "cbd", "cbg", "qbody", "qbf", "qjs", "qjd", "gm", "gmbs", "gds", "gme",
    "vbs0teff", "vth", "vgsteff", "xcsat", "qac0", "qsub0", "qsubs1", "qsubs2", "qsub", "qdrn",
    "qgate", "vdscv", "vcscv", "cbe", "dum1", "dum2", "dum3", "dum4", "dum5",
];
type Diagnostics<'a> = Option<&'a mut std::collections::BTreeMap<&'static str, f64>>;

#[derive(Clone, Copy, PartialEq)]
enum Film {
    Full,
    Dynamic,
    Partial,
    Fourth,
}
impl Film {
    fn thin(self) -> bool {
        matches!(self, Self::Full | Self::Dynamic)
    }
}

// BSIM3SOI updates the surface potential from the last accepted
// temperature, holding it fixed while Newton solves the next bias.
pub(crate) fn accept_soi(c: &mut crate::Circuit, x: &[f64]) {
    for d in &mut c.devices {
        if !d.name.starts_with('m')
            || !matches!(d.model.params.get("level"), Some(55. | 56. | 57.))
            || d.model.params.get("shmod") != Some(&1.)
            || d.params
                .get("rth0")
                .or_else(|| d.model.params.get("rth0"))
                .copied()
                .unwrap_or(0.)
                <= 0.
        {
            continue;
        }
        let pins = d.nodes.len() - d.internal - 1;
        let terminal = if pins >= 6 && d.model.params.get("level") == Some(&57.) {
            5
        } else {
            d.nodes.len() - 1
        };
        d.soi_temperature = Some(c.temp + CTOK + x[d.nodes[terminal]]);
    }
}
fn intrinsic<const N: usize>(temp: D<N>) -> D<N> {
    let gap = 1.16 - 7.02e-4 * temp.sq() / (temp + 1108.);
    1.45e10 * 1.9230584e-4 * temp * temp.sqrt() * (21.5565981 - gap / (2. * KQ * temp)).exp()
}
struct Heating {
    accepted: Option<f64>,
    node: usize,
    ambient: usize,
    resistance: f64,
    capacitance: f64,
}

struct Contact {
    node: usize,
    sheet: f64,
    intrinsic: f64,
}

// Integrated bottom-junction capacitance. In either substrate polarity
// two parabolic sections connect the accumulation and depletion limits.
struct Bottom {
    low: f64,
    high: f64,
    left: f64,
    right: f64,
    split: f64,
    area: [f64; 2],
    fringe: [f64; 2],
}
impl Bottom {
    fn charge<const N: usize>(&self, side: usize, v: D<N>) -> D<N> {
        let x = v - self.low;
        let y = v - self.high;
        let span = self.high - self.low;
        let delta = (self.left - self.right) / 3.;
        let density = if x.v <= 0. {
            self.left * x
        } else if x.v < self.split * span {
            self.left * x - delta * x * (x / span).sq() / self.split
        } else {
            let tail = if y.v < 0. {
                delta * y * (y / span).sq() / (1. - self.split)
            } else {
                D::c(0.)
            };
            self.right * x + delta * span * (1. + self.split) + tail
        };
        self.area[side] * density + self.fringe[side] * v
    }
}

/// A nonzero number for a parameter name of at most 12 lowercase letters and
/// digits, different for different names. Inlining lets literal names be packed at
/// compile time.
#[inline(always)]
fn packed(key: &str) -> Option<u64> {
    let key = key.as_bytes();
    if key.is_empty() || key.len() > 12 {
        return None;
    }
    let (mut all, mut i) = (0, 0);
    while i < key.len() {
        let digit = match key[i] {
            byte @ b'0'..=b'9' => byte - b'0' + 1,
            byte @ b'a'..=b'z' => byte - b'a' + 11,
            _ => return None,
        };
        all = 37 * all + digit as u64;
        i += 1;
    }
    Some(all)
}

// Model lookup is on the inner path of every channel evaluation. Compact
// slots hold the name itself instead of a pointer to it. At least half of
// them stay empty, where the name is zero.
struct Coefficients {
    slots: Box<[(u64, f64)]>,
    other: Params,
}
impl Coefficients {
    #[inline(always)]
    fn slot(key: u64, mask: usize) -> usize {
        (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40) as usize & mask
    }
    fn new(params: Params) -> Self {
        let size = (2 * params.len() + 1).next_power_of_two();
        let mut slots = vec![(0, 0.); size];
        let mut other = Params::new();
        for (key, value) in params {
            let Some(name) = packed(&key) else {
                other.insert(key, value);
                continue;
            };
            let mut i = Self::slot(name, size - 1);
            while slots[i].0 != 0 {
                i = (i + 1) & (size - 1);
            }
            slots[i] = (name, value);
        }
        Self {
            slots: slots.into_boxed_slice(),
            other,
        }
    }
    #[inline(always)]
    fn read(&self, key: &str, default: f64) -> f64 {
        let Some(key) = packed(key) else {
            return self.other.get(key).copied().unwrap_or(default);
        };
        let mask = self.slots.len() - 1;
        let mut i = Self::slot(key, mask);
        loop {
            let (name, value) = self.slots[i];
            if name == key {
                return value;
            }
            if name == 0 {
                return default;
            }
            i = (i + 1) & mask;
        }
    }
}
pub(super) struct Soi {
    bottom: Option<Bottom>,
    segments: f64,
    extra_edge: [f64; 2],
    gate_contact: f64,
    dc_contact: f64,
    back_contact: f64,
    heating: Option<Heating>,
    contact: Option<Contact>,
    mode: Film,
    p: Coefficients,
    soimod: u8,
    pub(super) body: Option<usize>,
    film_return: Option<usize>,
    drain: usize,
    source: usize,
    rd: f64,
    rs: f64,
    sign: f64,
    m: f64,
    off_bjt: bool,
    debug_static: bool,
    l: f64,
    w: f64,
    lcv: f64,
    wcv: f64,
    tox: f64,
    tsi: f64,
    cox: f64,
    cbox: f64,
    temp: f64,
    vt: f64,
    dt: f64,
    phi: f64,
    vbi: f64,
    vfbb: f64,
    n: f64,
    xd: f64,
    k1: f64,
    k2: f64,
    vt0: f64,
    mobility: f64,
    vsat: f64,
    rds: f64,
}

#[derive(Clone, Copy)]
pub(super) struct Iteration {
    pub(super) sign: f64,
    /// Physical gate-source voltage of the first load. ngspice adds
    /// `type * 0.1` to the signed threshold and `type` maps the sum back to
    /// node voltages, so a PMOS with a negative threshold also starts positive.
    pub(super) gate: f64,
    /// Pin whose voltage against the source is limited as `vbs`. It is the
    /// unconnected body of a fully depleted device, which carries no current
    /// but still delays convergence.
    pub(super) film: Option<usize>,
    /// Whether the instance flag `off` has an effect. `B3SOIFDsetup` clears it.
    pub(super) sleeps: bool,
}

const BIN: &str = "nch nsub k1 k2 k1w1 k1w2 k3 k3b w0 nlx lpe0 lpeb vth0 dvt0 dvt1 dvt2 dvt0w dvt1w
    dvt2w u0 ua ub uc vsat a0 ags b0 b1 keta ketas a1 a2 rdsw prwg prwb wr dwg dwb
    nfactor voff eta0 etab dsub cit cdsc cdscb cdscd pclm pdiblc1 pdiblc2 pdiblcb drout
    pvag delta kb1 kb3 dvbd0 dvbd1 vbsa delp adice0 abp mxc ndiode ntun nrecf0 nrecr0
    isbjt isdif isrec istun lbjt0 nbjt vabjt aely vrec0 vtun0 delvt minv noff";
const BASIC: &str =
    "level version tnom binunit paramchk mobmod capmod tox toxm tsi tbox xj lint wint dlc
    dwc xt gamma1 gamma2 vbx vbm vfb kt1 kt1l kt2 ua1 ub1 uc1 at ute prt rsh ln xbjt
    xrec xdif xtun edl kbjt1 cgso cgdo cgeo cf cgsl cgdl ckappa xpart clc cle cjswg
    pbswg mjswg cjswgd pbswgd mjswgd kf af ef";
const BODY_TUNNEL: &str =
    "toxqm toxref ntox ebg vevb alphagb1 betagb1 vgb1 vecb alphagb2 betagb2 vgb2 voxh deltavox";
const CHANNEL_TUNNEL: &str = "nigc aigc bigc cigc aigsd bigsd cigsd pigcd poxedge dlcig";
const FOURTH: &str = "dtoxcv cfrcoeff ngate alpha0 beta0 beta1 beta2 fbjtii vdsatii0 tii lii
 esatii sii0 sii1 sii2 siid acde moin tpbswg tcjswg
 ntrecf ntrecr w0flk";
const DISABLED: &str =
    "soimod shmod igbmod igcmod rbodymod rgatemod rdsmod rbody rbsh alpha0 agidl ngate";

pub(super) fn build(
    d: &Device,
    temp: f64,
    nom: f64,
    label: &str,
    nmos: bool,
) -> Result<Core, String> {
    let mode = match d
        .model
        .params
        .get("level")
        .copied()
        .ok_or_else(|| format!("{label}: missing SOI level"))?
    {
        55. => Film::Full,
        56. => Film::Dynamic,
        57. => Film::Partial,
        _ => Film::Fourth,
    };
    let nt = d.nodes.len() - d.internal;
    let heat_model = d.model.params.get("shmod") == Some(&1.);
    let pins = nt.saturating_sub(usize::from(heat_model));
    need(
        (4..=7).contains(&pins) && (!heat_model || d.nodes[nt - 1] == 0),
        || format!("{label}: SOI requires D G S E and optional contact, body and temperature"),
    )?;
    let mut p = Params::new();
    for (name, &x) in &d.model.params {
        let name = match name.as_str() {
            "vtho" => "vth0",
            "igmod" if !mode.thin() => "igbmod",
            s => s,
        };
        let allowed = |names: &str| names.split_whitespace().any(|s| s == name);
        let binned = matches!(name.as_bytes().first(), Some(b'l' | b'w' | b'p'))
            && BIN.split_whitespace().any(|k| k == &name[1..]);
        need(
            x.is_finite()
                && (allowed(BASIC)
                    || matches!(name, "csdmin" | "asd" | "csdesw" | "vsdfb" | "vsdth")
                    || !mode.thin() && matches!(name, "dwbc" | "dlcb" | "dlbg" | "fbody")
                    || mode == Film::Fourth
                        && (allowed(FOURTH)
                            || matches!(name, "bgidl" | "ahli") && x == 0.
                            || matches!(
                                name,
                                "noia"
                                    | "noib"
                                    | "noic"
                                    | "em"
                                    | "bf"
                                    | "ntnoi"
                                    | "rnoia"
                                    | "rnoib"
                                    | "tnoia"
                                    | "tnoib"
                            )
                            || name == "fnoimod" && matches!(x, 0. | 1.)
                            || name == "tnoimod" && matches!(x, 0. | 1. | 2.))
                    || mode == Film::Fourth
                        && (matches!(
                            name,
                            "vbs0fd"
                                | "vbs0pd"
                                | "k1b"
                                | "k2b"
                                | "dk2b"
                                | "nofffd"
                                | "vofffd"
                                | "moinfd"
                                | "cdsbs"
                                | "vsce"
                        ) || name == "fdmod" && matches!(x, 0. | 1.)
                            || name == "soimod" && matches!(x, 0. | 1. | 2. | 3.))
                    || !mode.thin()
                        && (allowed(BODY_TUNNEL) || name == "igbmod" && matches!(x, 0. | 1.))
                    || mode == Film::Fourth
                        && (allowed(CHANNEL_TUNNEL) || name == "igcmod" && matches!(x, 0. | 1.))
                    || matches!(name, "noif" | "tt" | "ldif0" | "ndif") && !mode.thin()
                    || name == "shmod" && matches!(x, 0. | 1.)
                    || matches!(name, "rth0" | "cth0") && x >= 0.
                    || (!mode.thin() && matches!(name, "wth0" | "rhalo" | "frbody") && x >= 0.)
                    || (mode != Film::Full && matches!(name, "rbody" | "rbsh") && x >= 0.)
                    || allowed(BIN)
                    || binned
                    || allowed(DISABLED) && x == 0.
                    || name == "ngate"
                    || mode.thin()
                        && matches!(
                            name,
                            "aii" | "bii" | "cii" | "dii" | "alpha0" | "alpha1" | "beta0" | "tt"
                        )
                    || mode == Film::Partial
                        && matches!(
                            name,
                            "agidl"
                                | "bgidl"
                                | "ngidl"
                                | "ahli"
                                | "alpha0"
                                | "beta0"
                                | "beta1"
                                | "beta2"
                                | "ntrecf"
                                | "ntrecr"
                                | "tcjswg"
                                | "tpbswg"
                                | "vdsatii0"
                                | "esatii"
                                | "fbjtii"
                                | "sii0"
                                | "sii1"
                                | "sii2"
                                | "siid"
                                | "lii"
                                | "tii"
                        )),
            || format!("{label}: unsupported SOI model option {name}={x}"),
        )?;
        p.insert(name.to_string(), x);
    }
    for (k, &x) in &d.params {
        need(
            x.is_finite()
                && (mode == Film::Fourth && k == "soimod" && matches!(x, 0. | 1. | 2. | 3.)
                    || k == "debug" && mode != Film::Fourth && matches!(x, 0. | -1. | 1.)
                    || matches!(k.as_str(), "as" | "ad" | "ps" | "pd") && x >= 0.
                    || !mode.thin()
                        && (k == "nbc" && matches!(x, 0. | 1. | 2.)
                            || k == "nseg" && x >= 1.
                            || matches!(k.as_str(), "pdbcp" | "psbcp" | "agbcp" | "aebcp")
                                && x >= 0.)
                    || mode == Film::Fourth && k == "agbcpd" && x >= 0.
                    || matches!(k.as_str(), "rth0" | "cth0" | "nrb") && x >= 0.
                    || !mode.thin()
                        && (k == "tnodeout" && matches!(x, 0. | 1.) || k == "frbody" && x >= 0.)
                    || matches!(
                        k.as_str(),
                        "l" | "w" | "m" | "off" | "nrd" | "nrs" | "bjtoff" | "$noise" | "delvto"
                    )
                    || matches!(k.as_str(), "icvds" | "icvgs" | "icvbs")),
            || format!("{label}: unsupported SOI instance parameter {k}"),
        )?;
    }
    let ip = |k: &str, x| d.params.get(k).copied().unwrap_or(x);
    let raw = |k: &str, x| p.get(k).copied().unwrap_or(x);
    need(
        (matches!(raw("mobmod", 1.), 1. | 2. | 3.)
            || mode != Film::Fourth && raw("mobmod", 1.) == 0.)
            && (raw("capmod", 2.) == 2. || mode != Film::Partial && raw("capmod", 2.) == 3.),
        || format!("{label}: unsupported SOI mobmod or capmod"),
    )?;
    let l = ip("l", 5e-6) - 2. * raw("lint", 0.);
    let drawn = ip("w", 5e-6);
    let edges = ip("nbc", 0.);
    let segments = ip("nseg", 1.);
    let effective_width =
        |correction: f64| drawn - edges * raw("dwbc", 0.) - (2. - edges) * correction;
    let w = effective_width(raw("wint", 0.));
    let lcv = ip("l", 5e-6) - 2. * raw("dlc", raw("lint", 0.));
    let wcv = effective_width(raw("dwc", raw("wint", 0.)));
    let body_length = lcv - raw("dlcb", 0.);
    need(
        body_length > 0.
            && body_length + 2. * raw("dlbg", 0.) > 0.
            && raw("tox", 1e-8) > raw("dtoxcv", 0.)
            && raw("moin", 15.) > 0.,
        || format!("{label}: invalid SOI charge parameters"),
    )?;
    let unit = if raw("binunit", 1.) == 1. { 1e-6 } else { 1. };
    need(l > 0. && w > 0. && lcv > 0. && wcv > 0., || {
        format!("{label}: nonpositive SOI effective dimensions")
    })?;
    let mut corrections = Params::new();
    for key in BIN.split_whitespace() {
        let fallback = if mode.thin() && matches!(key, "kb3" | "dvbd0" | "dvbd1") {
            1.
        } else {
            0.
        };
        let adjust = raw(&format!("l{key}"), fallback) * unit / l
            + raw(&format!("w{key}"), fallback) * unit / w
            + raw(&format!("p{key}"), fallback) * unit * unit / (l * w);
        if adjust != 0. {
            let default = match key {
                "nch" => 1.7e17,
                "nsub" => 6e16,
                "u0" => {
                    if nmos {
                        0.067
                    } else {
                        0.025
                    }
                }
                "vsat" => 8e4,
                "a0" | "a2" | "kb1" | "kb3" | "wr" | "nfactor" | "adice0" | "abp" | "ndiode"
                | "nbjt" | "noff" => 1.,
                "rdsw" => 100.,
                "eta0" => 0.08,
                "etab" => -0.07,
                "pclm" => 1.3,
                "dvt0" => 2.2,
                "dvt1" => 0.53,
                "dvt2" | "dvt2w" => -0.032,
                "dvt1w" => 5.3e6,
                "nlx" | "lpe0" => 1.74e-7,
                "delta" => 0.01,
                "w0" => 2.5e-6,
                "voff" => -0.08,
                "ua" => 2.25e-9,
                "ub" => 5.87e-19,
                "uc" => -0.0465e-9,
                "keta" => -0.6,
                "dsub" | "drout" => 0.56,
                "cdsc" => 2.4e-4,
                "pdiblc1" => 0.39,
                "pdiblc2" => 0.0086,
                "delp" => 0.02,
                "mxc" => -0.9,
                "ntun" | "nrecr0" | "vabjt" => 10.,
                "nrecf0" => 2.,
                "isbjt" => 1e-6,
                "isrec" => 1e-5,
                "lbjt0" => 2e-7,
                _ => 0.,
            };
            corrections.insert(key.to_string(), raw(key, default) + adjust);
        }
    }
    p.extend(corrections);
    let get = |k: &str, x| p.get(k).copied().unwrap_or(x);
    let sign = if nmos { 1. } else { -1. };
    let temp = temp + CTOK;
    let dt = temp / (get("tnom", nom) + CTOK) - 1.;
    let vt = temp * KQ;
    let eg = 1.16 - 7.02e-4 * temp * temp / (temp + 1108.);
    let ni = 1.45e10 * (temp / 300.15).powf(1.5) * (21.5565981 - eg / (2. * vt)).exp();
    let tox = get("tox", 1e-8);
    let tsi = get("tsi", 1e-7);
    let tbox = get("tbox", 3e-7);
    let cox = OX / tox;
    let cbox = OX / tbox;
    let n = get("nch", get("gamma1", 0.).powi(2) * cox * cox * 3.021e22);
    let n = if p.contains_key("nch") || p.contains_key("gamma1") {
        n
    } else {
        1.7e17
    };
    let n = if n > 1e20 { n * 1e-6 } else { n };
    // SOIMOD=2 limits band bending across the film to Eg - 0.1 V.
    let n = if get("soimod", 0.) == 2. {
        n.min(2.04e-6 * SI / (Q * tsi * tsi))
    } else {
        n
    };
    let mut soimod = ip("soimod", get("soimod", 0.)) as u8;
    if soimod == 3 {
        let sheet = Q * n * 1e6 * tsi * (1. + get("lpe0", 1.74e-7) / ip("l", 5e-6));
        let reference = 0.8 - 0.5 * sheet * tsi / SI + get("vbsa", 0.);
        soimod = if reference > get("vbs0fd", 0.5) {
            2
        } else if reference < get("vbs0pd", 0.) {
            0
        } else {
            1
        };
    }
    let sub = get("nsub", 6e16);
    need(
        tox > 0. && tsi > 0. && tbox > 0. && n > ni && sub != 0. && get("xj", tsi) > 0.,
        || format!("{label}: invalid SOI doping or layer thickness"),
    )?;
    let area = [ip("as", 0.), ip("ad", 0.)];
    let perimeter = [ip("ps", 0.), ip("pd", 0.)];
    let bottom = if area == [0.; 2] && perimeter == [0.; 2] {
        None
    } else {
        let split = get("asd", 0.3);
        let factor = get("cfrcoeff", 1.);
        need(
            sub.abs() > ni && split > 0. && split < 1. && factor > 0.,
            || format!("{label}: invalid SOI substrate capacitance parameters"),
        )?;
        let surface = 2. * vt * (sub.abs() / ni).ln();
        let depth = (2. * SI * surface / (Q * sub.abs() * 1e6)).sqrt();
        let minimum = get("csdmin", 1. / (1. / cbox + depth / SI));
        let flat = get(
            "vsdfb",
            -sign
                * if sub > 0. {
                    vt * (1e20 * sub / (ni * ni)).ln() - 0.3
                } else {
                    vt * (-1e20 / sub).ln() + 0.3
                },
        );
        let step = surface + 5.753e-12 * (sub.abs() * surface).sqrt() / cbox;
        let same = sign * sub > 0.;
        let threshold = get("vsdth", if same { flat + step } else { flat - step });
        let (low, high, left, right) = if minimum == 0. && !mode.thin() {
            (0., 1., cbox, cbox)
        } else if same {
            (flat, threshold, cbox, minimum)
        } else {
            (threshold, flat, minimum, cbox)
        };
        need(high > low && minimum >= 0., || {
            format!("{label}: invalid SOI bottom junction transition")
        })?;
        let sidewall = get("csdesw", 0.) * (factor * (1. + tsi / tbox)).ln();
        let excluded = if mode.thin() { w } else { drawn };
        let fringe = perimeter.map(|p| sidewall * (p - excluded).max(0.));
        Some(Bottom {
            low,
            high,
            left,
            right,
            split,
            area,
            fringe,
        })
    };
    let phi = 2. * vt * (n / ni).ln();
    let vbi = vt * (1e20 * n / (ni * ni)).ln();
    let vfbb = -sign
        * vt
        * if sub > 0. {
            (n / sub).ln()
        } else {
            (-n * sub / (ni * ni)).ln()
        };
    let xd = (2. * SI * phi / (Q * n * 1e6)).sqrt();
    let (k1, k2) = if p.contains_key("k1") || p.contains_key("k2") {
        (get("k1", 0.53), get("k2", -0.0186))
    } else {
        let vb = -get("vbx", phi - 7.7348e-4 * n * get("xt", 1.55e-7).powi(2)).abs();
        let vm = -get("vbm", -3.).abs();
        let g1 = get("gamma1", 5.753e-12 * n.sqrt() / cox);
        let g2 = get("gamma2", 5.753e-12 * sub.abs().sqrt() / cox);
        let k = (g1 - g2) * ((phi - vb).sqrt() - phi.sqrt())
            / (2. * ((phi * (phi - vm)).sqrt() - phi) + vm);
        (g2 - 2. * k * (phi - vm).sqrt(), k)
    };
    let k1 = k1 * (1. + get("k1w1", 0.) / (w + get("k1w2", 0.)).max(1e-8));
    let vt0 =
        sign * (get("vth0", sign * (get("vfb", -1.) + phi + k1 * phi.sqrt())) + ip("delvto", 0.));
    let u0 = get("u0", if nmos { 0.067 } else { 0.025 });
    let mobility = (if u0 > 1. { u0 * 1e-4 } else { u0 }) * (1. + dt).powf(get("ute", -1.5));
    let vsat = get("vsat", 8e4) - get("at", 3.3e4) * dt;
    let checked = mode == Film::Fourth || get("paramchk", 0.) == 1.;
    let rdsw = get("rdsw", 100.);
    let sheet = if checked { rdsw.max(0.) } else { rdsw };
    let rds = (sheet + get("prt", 0.) * dt) / (w * 1e6).powf(get("wr", 1.));
    let rd = get("rsh", 0.) * ip("nrd", 1.);
    let rs = get("rsh", 0.) * ip("nrs", 1.);
    let mut owner: Vec<_> = (0..nt).collect();
    let mut internal = |parent| {
        owner.push(parent);
        owner.len() - 1
    };
    let drain = if rd > 0. { internal(0) } else { 0 };
    let source = if rs > 0. { internal(2) } else { 2 };
    need(
        soimod == 0
            || (k1 > 0.
                && get("moinfd", 1000.) > 0.
                && get("nofffd", 1.) > 0.
                && get("cdsbs", 0.) >= 0.),
        || format!("{label}: invalid depleted-film parameters"),
    )?;
    need(
        [
            "toxqm", "toxref", "vevb", "vecb", "voxh", "deltavox", "nigc", "poxedge", "toxm",
            "lbjt0", "ln", "ndiode",
        ]
        .iter()
        .all(|key| get(key, 1.) > 0.),
        || format!("{label}: invalid SOI tunneling or junction parameters"),
    )?;
    // BSIM3SOI-PD numbers B, T, P in that order. BSIM4SOI
    // numbers P, B, T and TNODEOUT can move T to the final supplied
    // pin on a floating or single-contact device.
    let t_out = d.params.contains_key("tnodeout");
    let (contact_pin, film_pin, temp_pin) = match mode {
        Film::Fourth if soimod == 2 => (None, None, (pins == 7).then_some(6)),
        Film::Fourth => match (pins, t_out) {
            (5, true) => (None, None, Some(4)),
            (5, false) => (Some(4), None, None),
            (6, true) => (Some(4), None, Some(5)),
            (6, false) => (Some(4), Some(5), None),
            (7, _) => (Some(4), Some(5), Some(6)),
            _ => (None, None, None),
        },
        Film::Partial => (
            (pins == 7).then_some(6),
            (pins == 7).then_some(4),
            (pins >= 6).then_some(5),
        ),
        Film::Dynamic => ((pins >= 5).then_some(4), None, None),
        Film::Full => (None, None, None),
    };
    let rbsh = get("rbsh", 0.);
    let rb = get("rbody", 0.);
    let tied = rb == 0. && rbsh == 0.;
    let body = if mode == Film::Full || soimod == 2 {
        None
    } else if film_pin.is_some() {
        film_pin
    } else if tied && contact_pin.is_some() {
        contact_pin
    } else {
        Some(internal(2))
    };
    let contact = if let Some(node) = contact_pin.filter(|&pin| Some(pin) != body) {
        let rb = if tied { 1. } else { rb };
        let intrinsic = if mode == Film::Dynamic {
            rb * w / l
        } else if rb == 0. {
            0.
        } else {
            let halo = get("rhalo", 1e15);
            ip("frbody", get("frbody", 1.)) * rb * halo * w / segments / (2. * rb + halo * l)
        };
        Some(Contact {
            node,
            sheet: ip("nrb", 1.) * rbsh,
            intrinsic,
        })
    } else {
        None
    };
    let rth = ip("rth0", get("rth0", 0.));
    let cth = ip("cth0", get("cth0", 0.));
    let heating = if heat_model && rth > 0. {
        let width = (w + get("wth0", 0.)) / segments;
        let (resistance, capacitance) = if mode.thin() {
            (rth * (tbox / tsi).sqrt() / w, cth * tsi)
        } else {
            (rth / width, cth * width)
        };
        let ambient = nt - 1;
        Some(Heating {
            accepted: d.soi_temperature,
            node: temp_pin.unwrap_or_else(|| internal(ambient)),
            ambient,
            resistance,
            capacitance,
        })
    } else {
        None
    };
    // BSIM4SOI checks the temperature-adjusted intrinsic resistance
    // even with PARAMCHK off. BSIM3SOI checks only small positive
    // values with PARAMCHK on. Self-heating computes the instantaneous
    // resistance from the sheet term and local temperature in Bias::new.
    let rds = if heating.is_none()
        && checked
        && (rdsw < 0. || (rds < 1e-3 && (mode == Film::Fourth || rds > 0.)))
    {
        0.
    } else {
        rds
    };
    need(owner.len() <= super::ND, || {
        format!("{label}: SOI terminal count exceeds the local matrix")
    })?;
    let m = ip("m", 1.);
    let dev = Soi {
        bottom,
        segments,
        extra_edge: [ip("psbcp", 0.), ip("pdbcp", 0.)],
        gate_contact: ip("agbcp", 0.),
        dc_contact: if mode == Film::Fourth {
            ip("agbcpd", ip("agbcp", 0.))
        } else {
            0.
        },
        back_contact: ip("aebcp", 0.),
        heating,
        contact,
        p: Coefficients::new(p),
        soimod,
        mode,
        body,
        film_return: (mode == Film::Full && pins >= 5).then_some(4),
        drain,
        source,
        rd,
        rs,
        m,
        sign,
        debug_static: ip("debug", 0.) == -1.,
        off_bjt: ip("bjtoff", 0.) != 0.,
        l,
        w,
        lcv,
        wcv,
        tox,
        tsi,
        cox,
        cbox,
        temp,
        vt,
        dt,
        phi,
        vbi,
        vfbb,
        n,
        xd,
        k1,
        k2,
        vt0,
        mobility,
        vsat,
        rds,
    };
    if dev.iteration().is_none() {
        if let Some(key) = ["icvds", "icvgs", "icvbs"]
            .into_iter()
            .find(|k| d.params.contains_key(*k))
        {
            return Err(format!("{label}: unsupported SOI instance parameter {key}"));
        }
    }
    Ok(Core {
        nt,
        ni: owner.len() - nt,
        owner,
        label: label.into(),
        gmin: d.gmin,
        kind: Kind::Soi(Box::new(dev)),
    })
}

fn soi_exp<const N: usize>(x: D<N>) -> D<N> {
    if x.v > 100. {
        100f64.exp() * (x - 99.)
    } else {
        x.maxf(-100.).exp()
    }
}
fn knee<const N: usize>(x: D<N>, width: f64) -> D<N> {
    0.5 * (x + (x.sq() + width).sqrt())
}
fn upper<const N: usize>(x: D<N>, limit: D<N>, delta: f64) -> D<N> {
    let u = limit - x - delta;
    limit - 0.5 * (u + (u.sq() + 4. * limit * delta).sqrt())
}
fn scale<const N: usize>(x: D<N>) -> D<N> {
    if x.v >= -0.5 {
        1. + x
    } else {
        (1. + 3. * x) / (3. + 8. * x)
    }
}
fn series<const N: usize>(x: D<N>) -> D<N> {
    if x.v >= -0.9 {
        1. + x
    } else {
        (0.8 + x) / (17. + 20. * x)
    }
}
fn theta<const N: usize>(x: D<N>) -> D<N> {
    let y = x.lexp();
    y * (1. + 2. * y)
}
fn limited<const N: usize>(x: D<N>) -> D<N> {
    if x.v < 0.01 {
        (0.02 - x) / (3. - 200. * x)
    } else {
        x
    }
}
fn drain_limit<const N: usize>(v: D<N>, sat: D<N>, delta: f64) -> D<N> {
    let z = sat - v - delta;
    let root = (z.sq() + 4. * delta * sat).sqrt();
    if z.v >= 0. {
        sat - 0.5 * (z + root)
    } else {
        sat * (1. - 2. * delta / (root - z))
    }
}
struct Surface<const N: usize> {
    threshold: D<N>,
    slope: D<N>,
    depth: D<N>,
    root: D<N>,
}
struct Channel<const N: usize> {
    leak: [D<N>; 3],
    reference: D<N>,
    vcs: D<N>,
    current: D<N>,
    impact: D<N>,
    gidl: [D<N>; 2],
    gate: D<N>,
    bulk: D<N>,
    back: D<N>,
    src: D<N>,
    thermal: f64,
    effective_vds: f64,
    id_over_vds: f64,
    field_ratio: f64,
    flicker: f64,
}

impl Soi {
    pub(super) fn point(&self, v: &[super::D], point: &mut super::MosPoint) {
        let b = self.body.or(self.film_return).map_or(0., |j| v[j].v);
        point.put("vbs", self.sign * (b - v[self.source].v), "V");
        if self.debug_static && self.mode.thin() {
            let rise = self.heating.as_ref().map(|h| v[h.node] - v[h.ambient]);
            // The legacy debug interface leaves dum5 unused. There
            // is no body-contact current for an isolated film.
            point.diagnostics.insert("dum5", 0.);
            point.diagnostics.insert("ibp", 0.);
            if self.mode == Film::Full {
                // No neutral film, junction injection or bipolar transistor.
                for field in [
                    "ic", "ibs", "ibd", "itun", "qjs", "qjd", "gmbs", "dum1", "dum2", "dum3",
                    "dum4",
                ] {
                    point.diagnostics.insert(field, 0.);
                }
            }
            if self.mode == Film::Full || self.z("xpart") < 0. {
                for field in [
                    "xc", "cbb", "cbd", "cbg", "cbe", "qbf", "qsubs1", "qsubs2", "vcscv",
                ] {
                    point.diagnostics.insert(field, 0.);
                }
            }
            Bias::new(self, rise).eval(
                v,
                1.,
                false,
                point.gmin,
                false,
                Some(&mut point.diagnostics),
            );
        }
    }
    pub(super) fn iteration(&self) -> Option<Iteration> {
        (matches!(self.mode, Film::Full | Film::Partial)
            && self.heating.is_none()
            && self.contact.is_none()
            && self.drain == 0
            && self.source == 2)
            .then_some(Iteration {
                sign: self.sign,
                gate: 0.1 + self.vt0,
                film: self.body.or(self.film_return),
                sleeps: self.mode == Film::Partial,
            })
    }

    // B3SOIPDtrunc estimates the local error from the independent body,
    // gate and drain charges. Source charge follows from charge conservation.
    pub(super) fn truncation_pins(&self) -> Option<[usize; 3]> {
        if self.mode == Film::Partial && self.heating.is_none() {
            Some([self.body?, 1, self.drain])
        } else {
            None
        }
    }
    fn edge_width(&self, pin: usize, width: f64) -> f64 {
        width / self.segments + self.extra_edge[usize::from(pin == self.drain)]
    }
    #[inline(always)]
    fn get(&self, k: &str, x: f64) -> f64 {
        self.p.read(k, x)
    }
    #[inline(always)]
    fn z(&self, k: &str) -> f64 {
        self.get(k, 0.)
    }

    pub(super) fn eval<const N: usize>(
        &self,
        v: &[D<N>],
        lam: f64,
        noise: bool,
        gmin: f64,
        ac: bool,
    ) -> Out<N> {
        // FD devices include a film return pin even when the input card
        // lists four terminals. Preserve wider seeds from other callers.
        if N > 5
            && v.len() == 5
            && self.mode == Film::Full
            && self.heating.is_none()
            && v.iter().all(|d| d.g[5..].iter().all(|&g| g == 0.))
        {
            let pins: [D<5>; 5] = std::array::from_fn(|j| D {
                v: v[j].v,
                g: std::array::from_fn(|k| v[j].g[k]),
            });
            let Out { i, q, track, src } =
                Bias::new(self, None).eval(&pins, lam, noise, gmin, ac, None);
            let widen = |d: D<5>| {
                let mut g = [0.; N];
                g[..5].copy_from_slice(&d.g);
                D { v: d.v, g }
            };
            return Out {
                i: i.into_iter().map(widen).collect(),
                q: q.into_iter().map(widen).collect(),
                track,
                src,
            };
        }
        let rise = self.heating.as_ref().map(|h| v[h.node] - v[h.ambient]);
        Bias::new(self, rise).eval(v, lam, noise, gmin, ac, None)
    }
}

// The electrical and thermal equations share a single Jacobian. Track
// temperature-dependent quantities as dual numbers for the thermal column.
struct Bias<'a, const N: usize> {
    device: &'a Soi,
    temp: D<N>,
    vt: D<N>,
    dt: D<N>,
    phi: D<N>,
    vbi: D<N>,
    vfbb: D<N>,
    xd: D<N>,
    mobility: D<N>,
    vsat: D<N>,
    rds: D<N>,
}
impl<const N: usize> std::ops::Deref for Bias<'_, N> {
    type Target = Soi;
    fn deref(&self) -> &Soi {
        self.device
    }
}
impl<'a, const N: usize> Bias<'a, N> {
    fn new(device: &'a Soi, rise: Option<D<N>>) -> Self {
        let Some(rise) = rise else {
            return Self {
                device,
                temp: D::c(device.temp),
                vt: D::c(device.vt),
                dt: D::c(device.dt),
                phi: D::c(device.phi),
                vbi: D::c(device.vbi),
                vfbb: D::c(device.vfbb),
                xd: D::c(device.xd),
                mobility: D::c(device.mobility),
                vsat: D::c(device.vsat),
                rds: D::c(device.rds),
            };
        };
        let temp = (device.temp + rise).maxf(1.);
        let ratio = temp / device.temp;
        let dt = (1. + device.dt) * ratio - 1.;
        let vt = KQ * temp;
        let ni = intrinsic(temp);
        let vbi = vt * (1e20 * device.n / ni.sq()).ln();
        let sub = device.get("nsub", 6e16);
        let vfbb = if sub > 0. {
            device.vfbb * ratio
        } else {
            -device.sign * vt * (-device.n * sub / ni.sq()).ln()
        };
        let phi = if device.mode == Film::Fourth {
            (2. * vt * (device.n / ni).ln()).maxf(1e-6)
        } else if let Some(t) = device.heating.as_ref().and_then(|h| h.accepted) {
            let t = D::<N>::c(t.max(1.));
            (2. * KQ * t * (device.n / intrinsic(t)).ln()).maxf(1e-6)
        } else {
            D::c(device.phi)
        };
        let xd = device.xd * (phi / device.phi).sqrt();
        let mobility = device.mobility * ratio.powf(device.get("ute", -1.5));
        let vsat = device.vsat - device.get("at", 3.3e4) * (dt - device.dt);
        let rds = device.rds
            + device.z("prt") * (dt - device.dt) / (device.w * 1e6).powf(device.get("wr", 1.));
        Self {
            device,
            temp,
            vt,
            dt,
            phi,
            vbi,
            vfbb,
            xd,
            mobility,
            vsat,
            rds,
        }
    }
    fn short(&self, x: f64) -> D<N> {
        let depletion = if self.mode == Film::Fourth {
            self.xd
        } else {
            D::c(self.device.xd)
        };
        let decay = (-0.5 * self.l * x / (SI / OX * self.tox * depletion).sqrt()).exp();
        decay * (1. + 2. * decay)
    }
    fn surface(&self, v: D<N>, high: D<N>, drain: D<N>) -> Surface<N> {
        let root = (self.phi - v).sqrt();
        let sqrt0 = self.phi.sqrt();
        let depth = self.xd * root / sqrt0;
        let length = -0.5 * self.l / (SI / OX * self.tox * depth).sqrt();
        let theta_l = theta(length * self.get("dvt1", 0.53) / scale(v * self.get("dvt2", -0.032)));
        let theta_w = theta(
            length * self.w * self.get("dvt1w", 5.3e6) / scale(v * self.get("dvt2w", -0.032)),
        );
        let short =
            (self.vbi - self.phi) * (self.get("dvt0", 2.2) * theta_l + self.z("dvt0w") * theta_w);
        let width = (self.z("k3") + self.z("k3b") * v) * self.tox * self.phi
            / (self.w + self.get("w0", 2.5e-6));
        let eta = self.get("eta0", 0.08) + self.get("etab", -0.07) * v;
        let eta = if eta.v < 1e-4 {
            (2e-4 - eta) / (3. - 2e4 * eta)
        } else {
            eta
        };
        let dibl = eta * drain * self.short(self.get("dsub", self.get("drout", 0.56)));
        let ratio = self.tox / self.get("toxm", self.tox);
        let lateral = (1. + self.get("lpe0", self.get("nlx", 1.74e-7)) / self.l).sqrt();
        let shift = (self.get("kt1", -0.11) + self.z("kt1l") / self.l + self.get("kt2", 0.022) * v)
            * self.dt;
        let ext = root - 2.2361 / sqrt0 * (high - v);
        let body = self.k1 * (ratio * ext - sqrt0) * (1. + self.z("lpeb") / self.l).sqrt()
            - self.k2 * v * ratio;
        let threshold = self.vt0 + body + self.k1 * ratio * sqrt0 * (lateral - 1.) + shift + width
            - short
            - dibl;
        let edge = self.get("cdsc", 2.4e-4) + self.z("cdscb") * v + self.z("cdscd") * drain;
        let slope = scale(
            (self.get("nfactor", 1.) * SI / depth + self.z("cit") + theta_l * edge) / self.cox,
        );
        Surface {
            threshold,
            slope,
            depth,
            root,
        }
    }
    // Re-evaluate both film interfaces after including front-gate
    // inversion and depletion in the surface potential (BSIM4SOI).
    fn depleted_film(&self, g: D<N>, d: D<N>, b: D<N>, e: D<N>) -> (D<N>, D<N>) {
        let csi = SI / self.tsi;
        let sheet = Q * self.n * 1e6 * self.tsi * (1. + self.get("lpe0", 1.74e-7) / self.l);
        let reach = (3. * self.get("xj", self.tsi) * self.tox).sqrt();
        let coupling = |key: &str| theta(D::<N>::c(-0.5 * self.z(key) * self.l / reach)).v;
        let barrier = self.z("dvbd0") * coupling("dvbd1");
        let back = e - self.vfbb;
        let interfaces = |potential: D<N>| {
            let offset = potential - 0.5 * sheet / csi + self.z("vbsa");
            if self.z("fdmod") == 0. {
                let upper = offset + barrier * (self.vbi - self.phi);
                let factor = self.get("k1b", 1.) - self.z("k2b") * coupling("dk2b");
                (
                    upper,
                    (upper * csi + back * self.cbox * factor) / (csi + self.cbox),
                )
            } else {
                let side = self.z("cdsbs");
                let total = csi + self.cbox + side;
                let upper = (csi * offset + side * barrier * (d + self.z("vsce"))) / total;
                (upper, upper + back * self.cbox / total)
            }
        };
        let effective = |top: D<N>, bottom: D<N>| {
            bottom - 0.5 * csi / sheet * knee(top - bottom - 0.005, 2.5e-5).sq()
        };
        let (top, bottom) = interfaces(self.phi);
        let limit = self.phi - 0.02;
        let intrinsic = limit - knee(limit - effective(top, bottom) - 0.005, 0.02);
        let drive = g - self.surface(intrinsic, intrinsic, d).threshold;
        let t = self.vt * self.get("nofffd", 1.);
        let smooth = |x: D<N>| t * (1. + soi_exp((x - self.z("vofffd")) / t)).ln();
        let strong = smooth(drive);
        let kox = self.k1 * self.tox / self.get("toxm", self.tox);
        let rise = strong * (strong + 2. * self.k1 * self.phi.sqrt())
            / (self.get("moinfd", 1000.) * kox * self.vt * self.vt);
        let divider = self.cox / (self.cox + csi * self.cbox / (csi + self.cbox));
        let (top, bottom) =
            interfaces(self.phi + self.vt * (1. + rise).ln() - divider * smooth(-drive));
        let pinned = bottom + 0.02;
        let diode = if self.soimod == 2 {
            pinned
        } else {
            pinned + knee(b - pinned - 0.01, 1e-4)
        };
        (effective(top, diode), pinned)
    }
    // Solve the depleted film from the two interfaces. The dynamic
    // model also permits the body contact to raise the diode potential.
    fn film(
        &self,
        g: D<N>,
        d: D<N>,
        b: D<N>,
        e: D<N>,
        diag: Diagnostics<'_>,
    ) -> (D<N>, D<N>, D<N>, [D<N>; 4]) {
        if !self.mode.thin() {
            let (raw, pinned) = if self.soimod == 0 {
                (b, b)
            } else {
                self.depleted_film(g, d, b, e)
            };
            let high = upper(-5. + knee(raw + 4.999, 0.02), D::c(1.5), 0.002);
            return (
                upper(high, 0.95 * self.phi, 0.002),
                high,
                D::c(0.),
                [pinned; 4],
            );
        }
        let rho = self.n * Q * 1e6;
        let loss = self.tsi * self.tsi * rho / (2. * SI);
        let vbsa = self.z("vbsa");
        let thick = if loss > vbsa {
            self.tsi * (1. - vbsa / loss).sqrt()
        } else {
            self.tsi
        };
        let csi = SI / thick;
        let reach = (3. * self.get("xj", self.tsi) * self.tox).sqrt();
        let barrier = self.z("dvbd0")
            * theta(D::<N>::c(-0.5 * self.z("dvbd1") * self.l / reach)).v
            * (self.vbi - self.phi);
        let top = self.phi - loss + vbsa + barrier;
        let hi = self.phi - self.get("delp", 0.02);
        let bottom = top + self.get("kb1", 1.) * (e - self.vfbb - top) / (1. + csi / self.cbox);
        let bottom = hi - knee(hi - bottom - 0.005, 0.02);
        let mos = |u: D<N>, l: D<N>| {
            l - 0.5 * csi / (rho * thick) * knee(u - l - 0.005, 0.005 * 0.005).sq()
        };
        let virtual_body = mos(top, bottom);
        let preliminary = self.surface(virtual_body, virtual_body, d);
        let under = knee(preliminary.threshold - g - 0.02, 0.0004);
        let feedback = 1.
            + self.get("kb3", 1.) * self.cbox / self.cox
                * (1.
                    + 4. * (self.phi - virtual_body + self.k1 * preliminary.root)
                        / self.k1.powi(2))
                .sqrt();
        let reference = bottom - under / feedback;
        let diode = if self.mode == Film::Full {
            reference
        } else {
            reference + 0.02 + knee(b - reference - 0.03, 0.0001)
        };
        if let Some(out) = diag {
            out.extend([
                ("vbs", diode.v),
                ("vbs0eff", reference.v),
                ("vbs0teff", (top - under).v),
            ]);
        }
        let body = upper(mos(top - under, diode), hi, 0.005);
        (
            body,
            body,
            diode - reference,
            [reference, bottom, virtual_body, top],
        )
    }
    // Direct tunneling through the gate dielectric. Components are
    // ordered source, drain and body in the local channel direction.
    fn tunneling(
        &self,
        [g, d, b, raw]: [D<N>; 4],
        body: D<N>,
        over: D<N>,
        width: D<N>,
        so: usize,
    ) -> [D<N>; 3] {
        let channel = self.z("igcmod") != 0.;
        let film = self.soimod != 2 && self.z("igbmod") != 0.;
        let mut currents = [D::c(0.); 3];
        if !channel && !film {
            return currents;
        }
        let tox = self.get("toxqm", self.tox);
        let ratio = |thickness: f64| {
            (self.get("toxref", 2.5e-9) / thickness).powf(self.get("ntox", 1.)) / thickness.powi(2)
        };
        let fb = self.vt0 - self.phi - self.k1 * self.phi.sqrt();
        let gb = g - b;
        let delta = fb - gb - 0.02;
        let accumulation =
            0.5 * (delta + (delta.sq() + 0.08 * if fb.v < 0. { -fb } else { fb }).sqrt());
        let depletion = g - over - fb + accumulation - body;
        let k = self.k1 * self.tox / self.get("toxm", self.tox);
        let oxide = if k == 0. {
            D::c(0.)
        } else {
            let band = if depletion.v < 0. {
                depletion / k
            } else {
                (0.25 * k * k + depletion).sqrt() - 0.5 * k
            };
            gb - fb - band.sq()
        };
        if film {
            let inverse = gb.v >= 0.;
            let potential = upper(
                if inverse { oxide } else { accumulation },
                D::c(self.get("voxh", 5.)),
                self.get("deltavox", 0.005),
            );
            let (a, b, alpha, beta, limit, t, drive) = if inverse {
                (
                    3.7622e-7,
                    -3.1051e10,
                    self.get("alphagb1", 0.35),
                    self.get("betagb1", 0.03),
                    self.get("vgb1", 300.),
                    self.get("vevb", 0.075),
                    potential - self.get("ebg", 1.2),
                )
            } else {
                (
                    4.9758e-7,
                    -2.357e10,
                    self.get("alphagb2", 0.43),
                    self.get("betagb2", 0.05),
                    self.get("vgb2", 17.),
                    self.get("vecb", 0.026),
                    fb - gb,
                )
            };
            let reduction = if limit == 0. {
                D::c(1.)
            } else {
                (1. - potential / limit).maxf(0.01)
            };
            let transmission = soi_exp(b * tox * (alpha - beta * potential) / reduction);
            let population = t * (1. + soi_exp(drive / t)).ln();
            currents[2] = a
                * ratio(tox)
                * (self.l * width / self.segments + self.dc_contact)
                * gb
                * population
                * transmission;
        }
        if channel {
            let (a, b, x, y, z) = if self.sign > 0. {
                (4.97232e-7, 7.45669e11, 0.43, 0.054, 0.075)
            } else {
                (3.42537e-7, 1.16645e12, 0.31, 0.024, 0.03)
            };
            let transmission = |v: D<N>, t: f64, keys: [&str; 3]| {
                let barrier = (self.get(keys[0], x) - self.get(keys[1], y) * v)
                    * (1. + self.get(keys[2], z) * v);
                a * ratio(t) * (-b * t * barrier).minf(100.).maxf(-100.).exp()
            };
            let t = self.vt * self.get("nigc", 1.);
            let drive = g - self.vt0;
            let supply = if drive.v > 100. * t.v {
                drive
            } else {
                t * (1. + (drive / t).exp()).ln()
            };
            let total = (self.l * self.w / self.segments + self.dc_contact)
                * g
                * supply
                * transmission(oxide, tox, ["aigc", "bigc", "cigc"]);
            let slope = -self.get("pigcd", 1.) * d;
            let decay = slope.maxf(-100.).minf(100.).exp();
            let partition = total / (slope.sq() + 2e-4);
            let edge = |u: D<N>, pin: usize| {
                let offset = if self.z("ngate") > 0. {
                    KQ * self.device.temp / (1. + self.device.dt) * (self.z("ngate") / 1e20).ln()
                } else {
                    0.
                };
                let effective = ((u - offset).sq() + 1e-4).sqrt();
                let t = tox * self.get("poxedge", 1.);
                self.edge_width(pin, self.w)
                    * self.get("dlcig", self.z("lint"))
                    * u
                    * effective
                    * transmission(effective, t, ["aigsd", "bigsd", "cigsd"])
            };
            currents[0] = edge(raw, so) + partition * (decay - 1. + 1e-4 - slope);
            currents[1] = edge(
                raw - d,
                if so == self.source {
                    self.drain
                } else {
                    self.source
                },
            ) + partition * (1. + 1e-4 + (slope - 1.) * decay);
        }
        currents
    }
    #[allow(clippy::too_many_arguments)]
    fn channel(
        &self,
        raw: D<N>,
        d: D<N>,
        b: D<N>,
        e: D<N>,
        so: usize,
        ac: bool,
        mut diag: Diagnostics<'_>,
    ) -> Channel<N> {
        // Depletion of the poly gate reduces the field across the oxide.
        let ng = self.z("ngate");
        let edge = self.get(
            "vfb",
            self.vt0 - self.device.phi - self.k1 * self.device.phi.sqrt(),
        ) + self.phi;
        let g = if ng > 1e18 && ng < 1e25 && raw.v > edge.v {
            let scale = 1e6 * Q * SI * ng / self.cox.powi(2);
            let potential = scale * ((1. + 2. * (raw - edge) / scale).sqrt() - 1.);
            raw - upper(0.5 * potential.sq() / scale, D::c(1.12), 0.05)
        } else {
            raw
        };
        let (body, high, vcs, interfaces) = self.film(g, d, b, e, diag.as_deref_mut());
        let Surface {
            threshold,
            slope,
            depth,
            root,
        } = self.surface(body, high, d);
        let x = g - threshold;
        let thermal = slope * self.vt;
        let mstar = 0.5 + self.z("minv").atan() / std::f64::consts::PI;
        let depletion = SI
            / if self.mode == Film::Fourth {
                self.xd
            } else {
                D::c(self.device.xd)
            };
        let a = mstar * x / thermal;
        let voff = self.get("voff", -0.08);
        let h = (voff - (1. - mstar) * x) / thermal;
        let bound = if self.mode.thin() { 34. } else { 100. };
        let over = if a.v > bound {
            x
        } else if h.v > bound {
            self.vt * depletion / self.cox * ((x - voff) / thermal).exp()
        } else {
            thermal * (1. + a.exp()).ln() / (mstar + slope * self.cox / depletion * h.exp())
        };
        let drive = over + 2. * self.vt;
        let change = root - self.phi.sqrt();
        let w = self.w - 2. * (self.z("dwg") * over + self.z("dwb") * change);
        let width = if w.v < 2e-8 {
            2e-8 * (4e-8 - w) / (6e-8 - 2. * w)
        } else {
            w
        };
        let r = self.rds * series(self.z("prwg") * over + self.z("prwb") * change);
        let xj = self.get("xj", self.tsi);
        let geometry = self.l / (self.l + 2. * (xj * depth).sqrt());
        let a0 = self.get("a0", 1.);
        let geom = a0 * geometry + self.z("b0") / (self.w + self.z("b1"));
        let reduced = geom - self.z("ags") * a0 * geometry.sq() * geometry * over;
        let keta = self.get("keta", -0.6);
        let (base, bulk) = if self.mode.thin() {
            let coeff = |geom: D<N>| {
                1. + limited(0.5 * self.k1 / self.phi.sqrt() * geom) / series(keta * body)
            };
            // BSIM3SOI differentiates the neutral-film fraction through
            // the overdrive and contact voltages, holding 2*Vt fixed.
            let span = self.get("abp", 1.) * (over + 2. * self.vt.v);
            let mix = 1. - knee(0.8 - vcs / span, 0.04);
            let fraction = mix * (1. + self.get("mxc", -0.9) * (mix - 1.));
            if let Some(out) = diag.as_deref_mut() {
                out.insert("xcsat", fraction.v);
            }
            let buried = 1. / (1. / self.cbox + self.tsi / SI);
            let ideal = self.get("adice0", 1.) / (1. + buried / self.cox);
            (coeff(geom), ideal + (coeff(reduced) - ideal) * fraction)
        } else if a0 == 0. {
            (D::c(1.), D::c(1.))
        } else {
            let potential = if self.mode == Film::Partial {
                D::c(self.device.phi)
            } else {
                self.phi
            } + self.z("ketas");
            let t = high / (potential * series(keta * high));
            let shape = if t.v < 0.96 {
                1. / (1. - t).sqrt()
            } else if self.mode == Film::Fourth {
                (6.0169491525 - 6.3559322034 * t) / (1. - 1.0593220339 * t)
            } else {
                (6.00167 - 6.26044 * t) / (1. - 1.043406 * t)
            };
            let factor = 0.5 * self.k1 * self.tox / self.get("toxm", self.tox)
                * ((1. + self.z("lpeb") / self.l) / potential).sqrt()
                * shape;
            (limited(1. + factor * geom), limited(1. + factor * reduced))
        };
        let mob = self.get("mobmod", 1.);
        let mob = if mob == 0. { 3. } else { mob };
        let field = if mob == 2. {
            over / self.tox
        } else {
            (over + 2. * threshold) / self.tox
        };
        let ua = self.get("ua", 2.25e-9) + self.get("ua1", 4.31e-9) * self.dt;
        let ub = self.get("ub", 5.87e-19) + self.get("ub1", -7.61e-18) * self.dt;
        let k = if mob == 3. { 1. } else { 1e-9 };
        let uc = self.get("uc", -0.0465 * k) + self.get("uc1", -0.056 * k) * self.dt;
        let loss = field
            * if mob == 3. {
                (ua + ub * field) * (1. + uc * body)
            } else {
                ua + ub * field + uc * body
            };
        let mu = self.mobility
            / if loss.v >= -0.8 {
                1. + loss
            } else {
                (0.6 + loss) / (7. + 10. * loss)
            };
        let esat = 2. * self.vsat * self.l / mu;
        let load = width * self.vsat * self.cox * r;
        let a1 = self.z("a1");
        let a2 = self.get("a2", 1.);
        let lambda = if a1 == 0. {
            D::c(a2)
        } else if a1 > 0. {
            1. - knee(1. - a2 - a1 * over - 1e-4, 4e-4 * (1. - a2))
        } else {
            knee(a2 + a1 * over - 1e-4, 4e-4 * a2)
        };
        let quad = bulk * (bulk * load - 1. + 1. / lambda);
        let linear = drive * (2. / lambda - 1.) + bulk * (esat + 3. * drive * load);
        let constant = drive * (esat + 2. * drive * load);
        let sat = 2. * constant / (linear + (linear.sq() - 4. * quad * constant).sqrt());
        let effective = drain_limit(d, sat, self.get("delta", 0.01));
        let excess = d - effective;
        let va = (esat + sat + 2. * load * over * (1. - 0.5 * bulk * sat / drive))
            / (2. / lambda - 1. + bulk * load);
        let pclm = self.get("pclm", 1.3);
        let reach = (3. * xj * self.tox).sqrt();
        let max = if self.mode.thin() {
            5.834617425e14
        } else {
            2.688117142e43
        };
        let clm = if pclm > 0. && excess.v > 1e-10 {
            self.l * excess * (1. + over / (bulk * esat)) / (pclm * reach)
        } else {
            D::c(max)
        };
        let rout = self.get("pdiblc1", 0.39) * self.short(self.get("drout", 0.56))
            + self.get("pdiblc2", 0.0086);
        let dibl = if rout.v > 0. {
            drive.sq() / ((drive + bulk * sat) * rout * series(self.z("pdiblcb") * body))
        } else {
            D::c(max)
        };
        let early = va + series(self.z("pvag") * over / esat) / (1. / clm + 1. / dibl);
        let conductance =
            mu * self.cox * width / self.l * over * (1. - 0.5 * bulk * effective / drive)
                / (1. + effective / esat);
        let current = conductance * effective / (1. + conductance * r) * (1. + excess / early)
            / self.segments;
        if self.z("xpart") < 0. {
            if let Some(out) = diag.as_deref_mut() {
                out.extend([
                    ("vgsteff", over.v),
                    ("vdscv", 0.),
                    ("qac0", 0.),
                    ("qsub0", 0.),
                ]);
            }
        }
        let [gate, film_charge, back, src, inversion] = self.charge(
            [g, d, b, e],
            body,
            interfaces,
            vcs,
            x,
            thermal,
            threshold,
            base,
            [sat, effective],
            diag.as_deref_mut(),
        );
        let impact = if self.mode == Film::Dynamic {
            // DD models the lateral field for impact ionization separately
            // from the channel-length modulation voltage.
            let excess = if self.z("aii") > 0. {
                let c = self.z("cii");
                let floor = c / 3_f64.sqrt();
                let span = floor + knee(d - self.z("dii") - floor - 0.1, 0.4);
                let weight = if c == 0. {
                    D::c(1.)
                } else {
                    1. + (c / span).sq()
                };
                let onset =
                    over * esat / (weight * over + (self.z("aii") + self.z("bii") / self.l) * esat);
                d - drain_limit(d, onset, self.get("delta", 0.01))
            } else {
                excess
            };
            let alpha = self.get("alpha1", 1.) + self.z("alpha0") / self.l;
            let beta = self.get("beta0", 30.);
            if beta > 0. && alpha > 0. {
                current
                    * alpha
                    * excess
                    * if excess.v > beta / 34. {
                        (-beta / excess).exp()
                    } else {
                        D::c((-34.0f64).exp())
                    }
            } else {
                D::c(0.)
            }
        } else if !self.mode.thin() && self.soimod != 2 && self.z("alpha0") > 0. {
            // Fraction of channel and bipolar collector currents generating
            // carriers near the drain. The junction model supplies the latter.
            let field = self.get("esatii", 1e7) * self.l;
            // BSIM4SOI's small-signal onset includes the effective film
            // coupling a second time in the raw gate overdrive term. Keep
            // the DC current and its Newton derivatives unchanged.
            let mut step = x;
            if let Some(pin) = self.body.filter(|_| ac && self.mode == Film::Fourth) {
                let sensitivity = x.g[pin] * self.sign;
                let dr = if so == self.source {
                    self.drain
                } else {
                    self.source
                };
                for n in [pin, 1, dr, 3] {
                    let value = if n == pin || n == 3 { 0. } else { x.g[n] };
                    step.g[n] = value + sensitivity * body.g[n];
                    step.g[so] -= step.g[n] - x.g[n];
                }
            }
            let onset = self.get("vdsatii0", 0.9) * (1. + self.z("tii") * self.dt)
                - self.z("lii") / self.l
                + self.get("sii0", 0.5) * field / (1. + field)
                    * step
                    * (1. / (1. + self.get("sii1", 0.1) * over) + self.z("sii2"))
                    / (1. + self.z("siid") * d);
            let v = d - onset;
            let slope = (self.get("beta2", 0.1) + self.z("beta1") * v + self.z("beta0") * v.sq())
                .maxf(1e-5);
            (self.z("alpha0") * soi_exp(v / slope)).minf(10.)
        } else {
            D::c(0.)
        };
        let film_bias = if self.soimod == 2 { interfaces[0] } else { b };
        let gidl = [-g, d - g].map(|bias| {
            let field = (bias - self.get("ngidl", 1.2)) / (3. * self.tox);
            if self.mode == Film::Partial
                && self.z("agidl") > 0.
                && self.z("bgidl") > 0.
                && field.v > 0.
            {
                self.w / self.segments * self.z("agidl") * field * soi_exp(-self.z("bgidl") / field)
            } else {
                D::c(0.)
            }
        });
        if let Some(out) = diag {
            out.extend([
                ("abeff", bulk.v),
                ("vbseff", body.v),
                ("vth", threshold.v),
                ("ids", current.v),
                ("iii", impact.v),
                ("igidl", gidl[1].v),
            ]);
        }
        Channel {
            gidl,
            reference: interfaces[0],
            vcs,
            leak: self.tunneling([g, d, film_bias, raw], body, over, width, so),
            current,
            impact,
            gate,
            bulk: film_charge,
            back,
            src,
            effective_vds: effective.v,
            id_over_vds: conductance.v / (1. + conductance.v * r.v) * (1. + excess.v / early.v)
                / self.segments,
            field_ratio: over.v / esat.v,
            thermal: mu.v * inversion.v.abs() / (self.l * self.l + mu.v * inversion.v.abs() * r.v),
            flicker: if self.mode == Film::Fourth && self.get("fnoimod", 1.) == 1. {
                self.trap_noise(
                    current.v.abs(),
                    over.v,
                    bulk.v,
                    mu.v,
                    depth.v,
                    effective.v,
                    excess.v,
                    reach,
                )
            } else {
                let id = if self.mode == Film::Fourth {
                    current.v
                } else {
                    self.m * current.v
                };
                let ratio = if self.z("w0flk") > 0. {
                    self.w / self.z("w0flk")
                } else {
                    1.
                };
                self.z("kf") * ratio * (id / ratio).abs().max(1e-38).powf(self.get("af", 1.))
                    / (self.l.powf(self.get("bf", 2.)) * self.cox)
                    * if self.mode == Film::Fourth {
                        1.
                    } else {
                        1. / self.m
                    }
            },
        }
    }
    /// Return inversion capacitance, corrected overdrive and the sum
    /// of accumulation and depletion charges for CAPMOD=3.
    fn centroid_charge(
        &self,
        g: D<N>,
        body: D<N>,
        threshold: D<N>,
        over: D<N>,
        area: f64,
        body_ratio: f64,
    ) -> (D<N>, D<N>, D<N>) {
        // Accumulation and inversion have different mean carrier depths.
        // In each case the intervening silicon is in series with the oxide.
        let oxide = self.tox - self.z("dtoxcv");
        let series = |z: D<N>| area / (oxide / OX + z / SI);
        let zero = D::c(0.);
        // The C-V zero-bias flat band uses the physical oxide width
        // correction and excludes the transport body-effect term.
        let width = self.z("k3") * self.z("dtoxcv") * self.phi / (self.w + self.get("w0", 2.5e-6));
        let body_shift = self.k1
            * (self.tox / self.get("toxm", self.tox) - 1.)
            * self.phi.sqrt()
            * (1. + self.z("lpeb") / self.l).sqrt();
        let fb = self.surface(zero, zero, zero).threshold - self.phi - self.k1 * self.phi.sqrt()
            + self.z("delvt")
            - width
            - body_shift;
        let flat = fb
            - 0.5
                * (fb - g + body - 0.02
                    + ((fb - g + body - 0.02).sq() + 0.08 * if fb.v < 0. { -fb } else { fb })
                        .sqrt());
        let debye =
            (SI * KQ * self.device.temp / ((1. + self.device.dt) * Q * self.n * 1e6)).sqrt() / 3.;
        let slope = self.get("acde", 1.) * (self.n / 2e16).powf(-0.25);
        let depth = debye * soi_exp(slope * (g - body - fb) / (1e8 * oxide));
        let z = upper(depth, D::c(debye), 1e-3 * oxide).maxf(1e-15);
        let k = self.k1 * self.tox / self.get("toxm", self.tox);
        let bias = g - flat - body - over;
        let dep = if k == 0. {
            zero
        } else if bias.v < 0. {
            bias
        } else {
            k * ((0.25 * k * k + bias).sqrt() - 0.5 * k)
        };
        let stored = body_ratio * series(z) * (flat - fb + dep);
        let k = if k > 0. { k } else { 0.5 };
        let delta = self.vt
            * (1.
                + over * (2. * k * self.phi.sqrt() + over)
                    / (self.get("moin", 15.) * self.vt * k * k))
                .ln();
        let field = (over + knee(4. * (threshold - fb - self.phi), 1e-4)) / (2e8 * oxide);
        let cap = series(1.9e-9 / (1. + field.powf(0.7)));
        (cap, over - delta, stored)
    }

    #[allow(clippy::too_many_arguments)]
    fn charge(
        &self,
        [g, d, b, e]: [D<N>; 4],
        body: D<N>,
        [reference, bottom, virtual_body, top]: [D<N>; 4],
        vcs: D<N>,
        x: D<N>,
        thermal: D<N>,
        threshold: D<N>,
        base: D<N>,
        [iv_sat, iv_drop]: [D<N>; 2],
        mut diag: Diagnostics<'_>,
    ) -> [D<N>; 5] {
        let part = self.z("xpart");
        if part < 0. {
            return [D::c(0.); 5];
        }
        let width = self.wcv / self.segments;
        let length = self.lcv - self.z("dlcb");
        let area = self.lcv * width + self.gate_contact;
        let body_ratio = self.get("fbody", 1.) * (length * width + self.gate_contact) / area;
        let back_area =
            self.get("fbody", 1.) * ((length + 2. * self.z("dlbg")) * width + self.back_contact);
        let centroid = self.mode == Film::Fourth && self.z("capmod") == 3.;
        let t = thermal * self.get("noff", 1.);
        let del = self.z("delvt");
        let arg = (x - del) / t;
        let mut over = if arg.v > 40. {
            x - del
        } else {
            t * (1. + arg.exp()).ln()
        };
        let thin = self.mode.thin();
        if thin {
            over = over + 1e-4;
        }
        let ratio = self.get("clc", 1e-8) / self.l;
        let bulk = base
            * if thin {
                (1. + ratio).powf(self.z("cle"))
            } else {
                1. + ratio.powf(self.z("cle"))
            };
        let (cap, over, stored) = if centroid {
            self.centroid_charge(g, body, threshold, over, area, body_ratio)
        } else {
            (D::c(area * self.cox), over, D::c(0.))
        };
        let sat = over / bulk + if thin { 1e-5 } else { 0. };
        let drop = drain_limit(d, sat, 0.02);
        let span = bulk * drop;
        let mid = over - 0.5 * span + 1e-20;
        let mean = drop * (0.5 - span / (12. * mid));
        let inversion = cap
            * (over
                - if self.mode == Film::Fourth {
                    bulk * mean
                } else {
                    mean
                });
        let film = body_ratio * cap * (1. - bulk) * mean;
        let src = if part > 0.5 {
            -cap * (0.5 * over + 0.25 * span - span.sq() / (24. * mid))
        } else if part < 0.5 {
            -0.5 * cap
                * (over * (over.sq() - 4. / 3. * over * span + 2. / 3. * span.sq())
                    - 2. / 15. * span.sq() * span)
                / mid.sq()
        } else if thin || centroid {
            -0.5 * inversion
        } else {
            -0.5 * (inversion + film)
        };
        if self.soimod == 2 {
            return [
                inversion,
                D::c(0.),
                D::c(0.),
                if part == 0.5 { -0.5 * inversion } else { src },
                inversion,
            ];
        }
        let back = self.get("kb1", 1.) * self.cbox * back_area * (e - self.vfbb - b);
        if centroid {
            return [
                inversion + stored - film,
                film - stored - back,
                back,
                src,
                inversion,
            ];
        }
        let fb = threshold - self.phi - self.k1 * (self.phi - body).sqrt() + del;
        let delta = if thin { 0.02 } else { 0.08 };
        let u = fb - g + body - delta;
        let flat = fb - 0.5 * (u + (u.sq() + 4. * delta * if fb.v < 0. { -fb } else { fb }).sqrt());
        let charge = g - flat - body - over;
        let depletion = if self.k1 == 0. {
            D::c(0.)
        } else if charge.v < 0. {
            charge
        } else {
            self.k1 * ((0.25 * self.k1 * self.k1 + charge).sqrt() - 0.5 * self.k1)
        };
        let acc = body_ratio * cap * (flat - fb + depletion);
        if let Some(out) = diag.as_deref_mut() {
            out.extend([
                ("vgsteff", over.v),
                ("qac0", (cap * (flat - fb)).v),
                ("qsub0", (-cap * depletion).v),
            ]);
        }
        // Legacy CAPMOD 3 maps the transport drop to the depletion
        // saturation voltage using a parabola with unit slope at zero.
        // The inversion term above still uses the unmodified CV drop.
        let physical = thin && self.z("capmod") == 3.;
        let phis = self.phi - body;
        let root = phis.sqrt();
        let k = self.k1;
        let layer_drop = if physical {
            let limit = over + k * root + 0.5 * k * k - k * (over + (root + 0.5 * k).sq()).sqrt();
            let delta = limit - iv_sat;
            let u = if delta.v < 0. && -2. * delta.v * iv_drop.v > iv_sat.v * iv_sat.v {
                -0.25 * iv_sat.sq() / delta
            } else {
                iv_drop + delta * (iv_drop / iv_sat).sq()
            };
            let u = u.maxf(0.) + 1e-4;
            if u.v > limit.v - 1e-7 {
                limit - 1e-7
            } else {
                u
            }
        } else {
            drop
        };
        if let Some(out) = diag.as_deref_mut() {
            out.insert("vdscv", layer_drop.v);
        }
        if self.mode == Film::Full {
            let back = area
                * (self.get("kb3", 1.) * self.cbox * (e - self.vfbb - reference)
                    - 0.5 * layer_drop / (1. / self.cbox + self.tsi / SI));
            return [inversion, -back, back, src, inversion];
        }
        if self.mode == Film::Dynamic {
            // Portion of the inversion layer above a neutral film.
            let drain = if physical {
                layer_drop
            } else if drop.v + 1e-5 > sat.v - 1e-7 {
                sat - 1e-7
            } else {
                drop + 1e-5
            };
            let delta = drain - vcs - 0.0004 * drain.sq();
            let contact = vcs + 0.5 * (delta - (delta.sq() + 0.0008 * drain.sq()).sqrt());
            let contact = if physical {
                contact
            } else if contact.v > drain.v {
                drain
            } else {
                contact.maxf(0.)
            };
            let (f, neutral) = if physical {
                // Integrate the mobile and depletion sheets up to the
                // point where the neutral film meets the depleted tail.
                let drive = over + k * root;
                let cube = phis * root;
                let mobile = |v: D<N>| {
                    let z = phis + v;
                    v * (drive - 0.5 * v) - (2. / 3.) * k * (z * z.sqrt() - cube)
                };
                let total = mobile(drain);
                let fraction = mobile(contact) / total;
                let z = phis + contact;
                let end = z * z.sqrt();
                let integral = k
                    * ((2. / 3.) * (drive + phis) * (end - cube)
                        - 0.4 * (z * end - phis * cube)
                        - k * contact * (phis + 0.5 * contact));
                // The depleted tail uses the smoothed reference-film
                // potential, with a 100 µV offset in the DD model.
                let front = -cap * integral / total;
                let tail = -cap * k * (1. - fraction) * (self.phi - reference + 1e-4).sqrt();
                if let Some(out) = diag.as_deref_mut() {
                    out.extend([("qsubs1", front.v), ("qsubs2", tail.v)]);
                }
                (fraction, front + tail + cap * k * root - acc)
            } else {
                let f = contact * (2. * sat - contact) / (drain * (2. * sat - drain));
                let span = bulk * contact;
                let avg = contact * (0.5 - span / (12. * (over - 0.5 * span + 1e-20)));
                if let Some(out) = diag.as_deref_mut() {
                    out.extend([
                        ("qsubs1", (cap * (1. - bulk) * avg * f).v),
                        ("qsubs2", (cap * (1. - bulk) * vcs * (1. - f)).v),
                    ]);
                }
                (f, cap * (1. - bulk) * (avg * f + vcs * (1. - f)) - acc)
            };
            if let Some(out) = diag {
                out.extend([
                    ("xc", f.v),
                    ("vdscv", drain.v),
                    ("vcscv", contact.v),
                    ("qbf", neutral.v),
                ]);
                let drain = if d.g[self.drain] * self.sign > 0. {
                    self.drain
                } else {
                    self.source
                };
                for (key, pin) in [
                    ("cbg", 1),
                    ("cbe", 3),
                    ("cbb", self.body.expect("DD film node")),
                    ("cbd", drain),
                ] {
                    out.insert(key, neutral.g[pin] * self.sign);
                }
            }
            let film_charge =
                self.k1 * cap * ((self.phi - top).sqrt() - (self.phi - virtual_body).sqrt());
            let diode = reference + vcs;
            let buried =
                film_charge - self.get("kb3", 1.) * self.cbox * area * (diode - bottom) * f;
            let field =
                -0.5 * area * (1. - f) * (drain - contact) / (1. / self.cbox + self.tsi / SI);
            let excess = 20. * self.k1 * cap * (b - diode);
            return [
                inversion - neutral - field,
                neutral - buried + excess,
                buried + field - excess,
                src,
                inversion,
            ];
        }

        [inversion + acc, film - acc - back, back, src, inversion]
    }
    /// Combine mobility fluctuations along the channel with weak-inversion
    /// carrier-number fluctuations, at 1 Hz. The host applies the spectrum.
    #[allow(clippy::too_many_arguments)]
    fn trap_noise(
        &self,
        id: f64,
        over: f64,
        bulk: f64,
        mu: f64,
        depth: f64,
        drop: f64,
        excess: f64,
        reach: f64,
    ) -> f64 {
        let nmos = self.sign > 0.;
        let a = self.get("noia", if nmos { 6.25e41 } else { 6.188e40 });
        let b = self.get("noib", if nmos { 3.125e26 } else { 1.5e25 });
        let c = self.get("noic", 8.75e9);
        let charge = super::Q;
        let n0 = self.cox * over / charge;
        let nl = n0 * (1. - bulk * drop / (over + 2. * self.vt.v));
        let star = self.vt.v / Q * (self.cox + SI / depth + self.z("cit"));
        let em = self.get("em", 4.1e7);
        let delta = if em > 0. {
            reach
                * ((excess / reach + em) * mu / (2. * self.vsat.v))
                    .max(1e-38)
                    .ln()
        } else {
            0.
        };
        let energy = KB * self.temp.v / (1e10 * self.l * self.l);
        let integral = a * ((n0 + star) / (nl + star)).ln() + (n0 - nl) * (b + 0.5 * c * (n0 + nl));
        let strong = energy
            * (charge * charge * id * mu * integral / (bulk * self.cox)
                + id * id * delta * (a + nl * (b + c * nl)) / (self.w * (nl + star).powi(2)));
        let weak = energy * self.l * a * id * id / (self.w * star * star);
        if strong + weak > 0. {
            strong * weak / (strong + weak)
        } else {
            0.
        }
    }
    fn junctions(
        &self,
        b: D<N>,
        d: D<N>,
        so: usize,
        dr: usize,
        diag: Diagnostics<'_>,
    ) -> ([D<N>; 3], [D<N>; 2]) {
        let area = self.w / self.segments * self.tsi;
        let ideal = self.get("ndiode", 1.);
        let nv = self.vt * ideal;
        let [es, ed] = [b, b - d].map(|v| (v / nv).lexp());
        let dd = self.mode == Film::Dynamic;
        let scale = 1.115 / self.vt * self.dt;
        let xbjt = self.get("xbjt", if dd { 2. } else { 1. });
        let bjt = self.get("isbjt", 1e-6) * area * (xbjt * scale / ideal).exp();
        let diff = self.z("isdif") * area * (self.get("xdif", xbjt) * scale / ideal).exp();
        let generation = self.get("isrec", 1e-5) * area;
        let tunnel = self.z("istun") * area * (self.z("xtun") * self.dt).exp();
        let nt = self.get("ntun", 10.);
        if dd {
            let tr = 1. + self.dt;
            let tn = self.temp / tr;
            let eg = 1.16 - 7.02e-4 * tn * tn / (tn + 1108.);
            let factor = (eg * self.dt / nv).exp();
            let bjt = self.get("isbjt", 1e-6) * area * tr.powf(xbjt / ideal) * factor;
            let diff = self.z("isdif") * area * tr.powf(self.get("xdif", 2.) / ideal) * factor;
            let generation =
                generation * tr.powf(self.get("xrec", 20.) / (2. * ideal)) * factor.sqrt();
            let tunnel = self.z("istun") * area * tr.powf(self.z("xtun") / nt);
            let ratio = (self.l - self.z("kbjt1") * d) / self.get("edl", 2e-6);
            let ratio = if ratio.v < 1e-3 {
                (2e-3 - ratio) / (3. - 2000. * ratio)
            } else {
                ratio.minf(1.)
            };
            let dd_exp = |v: D<N>| {
                if v.v >= 30. {
                    1.0686e13 * (v - 29.)
                } else {
                    v.maxf(-100.).exp()
                }
            };
            let [es, ed] = [b, b - d].map(|v| dd_exp(v / nv));
            // The DD parasitic transistor has no injection at zero Vds.
            let no_injection = self.off_bjt || d.v == 0.;
            let base = if no_injection {
                D::c(0.)
            } else {
                0.5 * bjt * ratio.sq()
            };
            if let Some(out) = diag {
                let reverse = tunnel * (1. - dd_exp((d - b) / (nt * self.vt)));
                out.extend([
                    ("dum1", (base * es + reverse).v),
                    ("dum2", (diff * (es - 1.)).v),
                    (
                        "dum3",
                        if no_injection {
                            0.
                        } else {
                            (bjt * (es - ed)).v
                        },
                    ),
                    ("itun", (-base * ed - reverse).v),
                ]);
            }
            let current = |v: D<N>, exp: D<N>| {
                diff * (exp - 1.)
                    + generation * (exp.sqrt() - 1.)
                    + base * exp
                    + tunnel * (1. - dd_exp(-v / (nt * self.vt)))
            };
            return (
                [
                    current(b, es),
                    current(b - d, ed),
                    if no_injection {
                        D::c(0.)
                    } else {
                        (bjt - base) * (es - ed)
                    },
                ],
                [es, ed].map(|x| self.get("tt", 1e-12) * diff * (x - 1.)),
            );
        }
        let ln = self.get("ln", 2e-6);
        let beta = (-0.5 * (self.l / ln).powi(2)).exp();
        // BSIM3SOI-PD cuts off small neutral-body recombination terms.
        let lost = 1. - beta;
        let lost = if self.mode == Film::Partial && lost < 1e-2 {
            0.
        } else {
            lost
        };
        let ratio = self.get("lbjt0", 2e-7) * (1. / self.l + 1. / ln);
        let injection = bjt * ratio.powf(self.get("nbjt", 1.));
        // Excess carriers stored in the parasitic bipolar junctions.
        let storage = self.get("tt", 1e-12)
            * bjt
            * (1. + self.get("ldif0", 1.) * ratio.powf(self.get("ndif", -1.)));
        let early = (self.get("vabjt", 10.) + self.z("aely") * self.l).max(1.);
        let [hs, hd] = [es, ed].map(|exp| {
            let high = self.z("ahli") * (xbjt * scale / ideal).exp() * (exp - 1.);
            if high.v < 1e-5 {
                D::c(0.)
            } else {
                high
            }
        });
        let gain = 1. + (2. * b - d) / early;
        let gain = if hs.v + hd.v > 0. {
            0.5 * (gain + (gain.sq() + 4. * (hs + hd)).sqrt())
        } else {
            gain
        };
        let collector = if self.off_bjt {
            D::c(0.)
        } else {
            beta * injection * (es - ed) / gain.maxf(0.1)
        };
        let nf = self.get("nrecf0", 2.);
        let rec = generation * (self.get("xrec", 1.) * scale / nf).exp();
        let current = |v: D<N>, exp: D<N>, pin: usize| {
            let reverse =
                |limit: f64, n: D<N>| (-v * limit / (0.026 * n * (limit - v).maxf(1e-3))).lexp();
            let scale = self.edge_width(pin, self.w) * self.segments / self.w;
            lost * injection * (exp - 1.) / (1. + if pin == so { hs } else { hd }).sqrt()
                + scale
                    * (diff * (exp - 1.)
                        + rec
                            * ((v / (0.026 * nf * (1. + self.z("ntrecf") * self.dt))).lexp()
                                - reverse(
                                    self.z("vrec0"),
                                    self.get("nrecr0", 10.) * (1. + self.z("ntrecr") * self.dt),
                                ))
                        + tunnel * (1. - reverse(self.z("vtun0"), D::c(nt))))
        };
        (
            [current(b, es, so), current(b - d, ed, dr), collector],
            [(es, hs), (ed, hd)].map(|(exp, h)| storage * (exp - 1.) / (1. + h).sqrt()),
        )
    }
    fn eval(
        &self,
        v: &[D<N>],
        lam: f64,
        noise: bool,
        gmin: f64,
        ac: bool,
        mut diag: Diagnostics<'_>,
    ) -> Out<N> {
        let mut i = vec![D::c(0.); v.len()];
        let mut q = i.clone();
        let mut src = Vec::new();
        let pair = |rows: &mut [D<N>], p: usize, n: usize, current: D<N>| {
            rows[p] = rows[p] + current;
            rows[n] = rows[n] - current;
        };
        let (dr, so) = if self.sign * v[self.drain].v >= self.sign * v[self.source].v {
            (self.drain, self.source)
        } else {
            (self.source, self.drain)
        };
        let local = |pin: usize| self.sign * (v[pin] - v[so]);
        let [g, d, b, e] = [1, dr, self.body.unwrap_or(so), 3].map(local);
        let pt = self.channel(g, d, b, e, so, ac, diag.as_deref_mut());
        let orient = if dr == self.drain {
            self.sign
        } else {
            -self.sign
        };
        if let Some(out) = diag.as_deref_mut() {
            out.extend([
                ("gm", pt.current.g[1] * orient),
                ("gds", pt.current.g[dr] * self.sign),
                ("gme", pt.current.g[3] * orient),
                ("qbody", pt.bulk.v),
                ("qgate", pt.gate.v),
                ("qdrn", -(pt.gate + pt.src + pt.back + pt.bulk).v),
                ("qsub", pt.back.v),
            ]);
        }
        let scale = self.sign * self.m;
        let mut channel = pt.current;
        let mut drain_current = channel.v;
        let mut ids = pt.current;
        if let Some(h) = &self.heating {
            let rise = v[h.node] - v[h.ambient];
            let mut power = pt.current * d;
            // The legacy FD/DD p-channel and reverse PD Norton
            // sources include the temperature term twice. Keep the
            // original small-signal slope in the temperature column.
            if (self.mode.thin() && self.sign < 0.)
                || (self.mode == Film::Partial && dr == self.source)
            {
                ids.v += 2. * pt.current.g[h.node] * rise.v;
            }
            // BSIM3SOI forms its thermal row in channel polarity.
            if self.mode != Film::Fourth && self.sign < 0. {
                for (j, entry) in power.g.iter_mut().enumerate() {
                    if j != h.node && j != h.ambient {
                        *entry = -*entry;
                    }
                }
            }
            pair(
                &mut i,
                h.node,
                h.ambient,
                self.m * (rise / h.resistance - power),
            );
            pair(&mut q, h.node, h.ambient, self.m * rise * h.capacitance);
        }
        pair(&mut i, dr, so, scale * ids);
        if let (Some(c), Some(body)) = (&self.contact, self.body) {
            let p = local(c.node);
            let current = if self.mode == Film::Dynamic {
                let tie = knee(p - pt.reference + 1e-7, 1e-14);
                let potential = if pt.vcs.v > tie.v { pt.vcs } else { tie };
                (pt.vcs - tie) / (c.intrinsic / potential.sqrt() + c.sheet).maxf(1e-30)
            } else {
                let min = if self.mode == Film::Fourth {
                    1e-3
                } else {
                    1e-30
                };
                let r = if c.intrinsic < min {
                    c.sheet.max(min)
                } else {
                    c.intrinsic + c.sheet
                };
                (b - p) / r
            };
            if let Some(out) = diag.as_deref_mut() {
                out.insert("ibp", current.v);
            }
            pair(&mut i, body, c.node, scale * current);
        }
        for (pin, leak) in [so, dr, self.body.unwrap_or(so)].into_iter().zip(pt.leak) {
            pair(&mut i, 1, pin, scale * leak);
            if noise && self.mode == Film::Fourth && leak.v != 0. {
                src.push(Src {
                    p: 1,
                    q: pin,
                    white: 2. * super::Q * self.m * leak.v.abs(),
                    flick: None,
                });
            }
        }
        pair(&mut q, 1, dr, scale * pt.gate);
        pair(&mut q, so, dr, scale * pt.src);
        pair(&mut q, 3, dr, scale * pt.back);
        if ac && self.soimod != 0 {
            // BSIM4SOI's AC gate/back-gate entry contains overlap
            // capacitance only. Transfer the intrinsic term to the
            // source row and balance on the film contact.
            let mut delta = D::c(0.);
            delta.g[3] = pt.gate.g[3];
            if let Some(body) = self.body {
                delta.g[body] = -delta.g[3];
            }
            pair(&mut q, so, 1, scale * delta);
        }
        if let Some(body) = self.body {
            pair(&mut q, body, dr, scale * pt.bulk);
            let ([mut js, mut jd, ic], [qs, qd]) =
                self.junctions(b, d, so, dr, diag.as_deref_mut());
            if let Some(out) = diag.as_deref_mut() {
                out.extend([
                    ("ic", ic.v),
                    ("ibs", js.v),
                    ("ibd", jd.v),
                    ("dum4", ic.v),
                    ("gmbs", (pt.current + ic).g[body] * orient),
                ]);
            }
            pair(&mut q, body, so, scale * qs);
            pair(&mut q, body, dr, scale * qd);
            if self.mode == Film::Dynamic {
                let floor =
                    0.025 * self.w * self.tsi * self.z("isdif").max(self.get("isrec", 1e-5));
                js = js - floor;
                jd = jd - floor - pt.impact;
            }
            if noise && !self.mode.thin() {
                // Floating-body shot noise. BSIM3SOI-PD combines the two
                // junctions at the source. BSIM4SOI treats each separately.
                let mut shot = |pin, current: f64| {
                    src.push(Src {
                        p: pin,
                        q: body,
                        white: 2. * super::Q * self.m * (self.get("noif", 1.) * current).abs(),
                        flick: None,
                    })
                };
                if self.mode == Film::Partial {
                    shot(self.source, 2. * js.v);
                } else {
                    // Only the junction currents generate floating-body
                    // shot noise. Impact ionization enters the DC current below.
                    shot(so, js.v);
                    shot(dr, jd.v);
                }
            }
            if !self.mode.thin() {
                js = js - pt.gidl[0];
                jd = jd - pt.gidl[1];
                jd = jd - pt.impact * (pt.current + self.z("fbjtii") * ic);
                channel = channel + ic;
                drain_current = channel.v - jd.v;
            }
            pair(&mut i, body, so, scale * js);
            pair(&mut i, body, dr, scale * jd);
            pair(&mut i, dr, so, scale * ic);
            pair(
                &mut i,
                body,
                self.source,
                gmin * 1e-6 * (v[body] - v[self.source]),
            );
            for pin in [self.source, self.drain] {
                let u = self.sign * (v[body] - v[pin]);
                let drain = pin == self.drain;
                let junction = |k: &str, kd: &str, x| {
                    if drain {
                        self.get(kd, self.get(k, x))
                    } else {
                        self.get(k, x)
                    }
                };
                let offset = self.temp - self.device.temp / (1. + self.device.dt);
                let phi = (junction("pbswg", "pbswgd", 0.7) - self.z("tpbswg") * offset).maxf(1e-6);
                let grade = junction("mjswg", "mjswgd", 0.5);
                let width = if self.mode == Film::Dynamic {
                    self.w
                } else {
                    self.edge_width(pin, self.wcv)
                };
                let cap = width * self.tsi / 1e-7
                    * junction("cjswg", "cjswgd", 1e-10)
                    * (1. + self.z("tcjswg") * offset);
                let y = if u.v > 0.9 * phi.v { 0.9 * phi } else { u };
                let stored = cap * phi * (1. - (1. - y / phi).powf(1. - grade)) / (1. - grade)
                    + cap * 0.1_f64.powf(-grade) * (u - y);
                // DD extends the reverse-bias depletion charge by its
                // quadratic Taylor expansion on the forward side.
                let stored = if self.mode == Film::Dynamic && u.v >= 0. {
                    cap * u * (1. + 0.5 * grade * u / phi)
                } else {
                    stored
                };
                if let Some(out) = diag.as_deref_mut() {
                    let junction = stored + if pin == so { qs } else { qd };
                    out.insert(if pin == so { "qjs" } else { "qjd" }, junction.v);
                    *out.get_mut("qbody").unwrap() += junction.v;
                    if pin == dr {
                        *out.get_mut("qdrn").unwrap() -= junction.v;
                    }
                }
                pair(&mut q, body, pin, scale * stored);
            }
        } else {
            pair(&mut q, self.film_return.unwrap_or(so), dr, scale * pt.bulk);
        }
        let cf = self.get(
            "cf",
            2. * OX / std::f64::consts::PI * (1. + 4e-7 / self.tox).ln(),
        );
        for (pin, o, l) in [(self.drain, "cgdo", "cgdl"), (self.source, "cgso", "cgsl")] {
            let u = self.sign * (v[1] - v[pin]);
            let fringe = self.z(l);
            let nominal = if self.z("dlc") > 0. {
                self.z("dlc") * self.cox - fringe
            } else {
                0.6 * self.get("xj", self.tsi) * self.cox
            };
            let ck = self.get("ckappa", 0.6);
            let t = -knee(-u - 0.02, 0.08);
            let charge = (self.get(o, nominal) + cf + fringe) * u
                - fringe * (t + 0.5 * ck * ((1. - 4. * t / ck).sqrt() - 1.));
            pair(
                &mut q,
                1,
                pin,
                scale * self.edge_width(pin, self.wcv) * charge,
            );
            // The legacy FD/DD transient equations include the bottom
            // junctions, but their small-signal matrices omit them.
            if let Some(bottom) = self.bottom.as_ref().filter(|_| !ac || !self.mode.thin()) {
                let side = usize::from(pin == self.drain);
                pair(&mut q, pin, 3, self.m * bottom.charge(side, v[pin] - v[3]));
            }
        }
        pair(
            &mut q,
            1,
            3,
            self.m * self.z("cgeo") * self.lcv * (v[1] - v[3]),
        );
        let shunt = if self.mode == Film::Fourth {
            gmin * 1e-6
        } else {
            gmin
        };
        pair(
            &mut i,
            1,
            self.drain,
            D::c(shunt * (v[1].v - v[self.drain].v)),
        );
        let kt = 4. * KB * self.temp.v * self.m;
        let partition = noise && self.mode == Film::Fourth && self.z("tnoimod") == 1.;
        let (beta, theta) = if partition {
            let scale = pt.field_ratio.powi(2) * self.l;
            (
                self.get("rnoia", 0.577) * (1. + self.get("tnoia", 1.5) * scale),
                self.get("rnoib", 0.37) * (1. + self.get("tnoib", 3.5) * scale),
            )
        } else {
            (0., 0.)
        };
        for (p, n, r) in [(0, self.drain, self.rd), (2, self.source, self.rs)] {
            if p != n {
                pair(&mut i, p, n, (v[p] - v[n]) * self.m / (r * lam));
                if noise {
                    src.push(Src {
                        p,
                        q: n,
                        white: if partition && n == so && pt.id_over_vds > 0. {
                            let share = theta.min(0.9).min(0.9 * beta);
                            kt / r * (1. + share.powi(2) / (r * pt.id_over_vds))
                        } else {
                            kt / r
                        },
                        flick: None,
                    });
                }
            }
        }
        if noise {
            let gm_body = channel.g[1] + self.body.map_or(0., |j| channel.g[j]);
            let gds = channel.g[dr];
            let strength = if partition {
                // The SOI channel uses the unclipped partition factors.
                // Only the series source branch above limits theta.
                let resistance = if drain_current != 0. {
                    (pt.effective_vds / drain_current).min(1e9)
                } else {
                    1e9
                };
                resistance * ((beta * gm_body + gds).powi(2) - (theta * (gm_body + gds)).powi(2))
            } else if self.mode == Film::Fourth && self.z("tnoimod") == 0. {
                pt.thermal * self.get("ntnoi", 1.)
            } else {
                2. / 3. * (gm_body + gds).abs() * self.get("ntnoi", 1.)
            };
            src.push(Src {
                p: dr,
                q: so,
                white: kt * strength,
                flick: None,
            });
            if pt.flicker > 0. {
                let k = self.m * pt.flicker;
                src.push(Src {
                    p: dr,
                    q: so,
                    white: 0.,
                    flick: Some((k, self.get("ef", 1.))),
                });
            }
        }
        // Legacy negative debug mode computes charge diagnostics but
        // disables charge integration in the circuit equations.
        if self.debug_static && !ac {
            q.fill(D::c(0.));
        }
        // Body, gate and drain. A film without a body node keeps its body
        // charge in the balance of the other pins.
        let body = self.body.map_or_else(
            || {
                -[1, self.drain, self.source, 3]
                    .iter()
                    .map(|&n| q[n].v)
                    .sum::<f64>()
            },
            |n| q[n].v,
        );
        let track = [body, q[1].v, q[self.drain].v].map(|x| x / self.m).to_vec();
        Out { i, q, track, src }
    }
}

#[cfg(test)]
mod tests {
    use super::{build, Bias, Kind};
    use std::sync::atomic::AtomicBool;

    #[test]
    fn coefficients_preserve_exact_names_and_value_bits() {
        use super::{packed, Coefficients, Params};

        let names = [
            "a",
            "0a",
            "a0",
            "z",
            "zzzzzzzzzzzz",
            "",
            "vth_0",
            "VTH0",
            "é",
            "zzzzzzzzzzzzz",
        ];
        let mut params = Params::new();
        for (i, name) in names.into_iter().enumerate() {
            params.insert(
                name.into(),
                f64::from_bits(0x7ff8_0000_0000_0000 | i as u64),
            );
        }
        let size = (2 * params.len() + 1).next_power_of_two();
        let slot = Coefficients::slot(packed("a").unwrap(), size - 1);
        let colliding_name = (0..1000)
            .map(|i| format!("k{i}"))
            .find(|name| Coefficients::slot(packed(name).unwrap(), size - 1) == slot)
            .unwrap();
        params.insert(colliding_name, -0.);

        let coefficients = Coefficients::new(params.clone());
        for (name, value) in params.iter() {
            assert_eq!(
                coefficients.read(name, 1.).to_bits(),
                value.to_bits(),
                "{name}"
            );
        }
        for absent in ["vth0", "z0", "é0", "zzzzzzzzzzzzzz"] {
            assert_eq!(coefficients.read(absent, -1.), -1.);
        }
        assert_eq!(Coefficients::new(Params::new()).read("a", -1.), -1.);
    }

    #[test]
    fn five_pin_evaluation_preserves_channel_derivatives() {
        let c = crate::parse::parse(
            &[
                "m1 d g s 0 mm w=4u l=0.15u".into(),
                ".model mm nmos(level=55 capmod=3)".into(),
                ".op".into(),
            ],
            crate::Limits::Bounded,
        )
        .unwrap();
        let core = build(&c.devices[0], 27., 27., "m1", true).unwrap();
        let Kind::Soi(device) = &core.kind else {
            panic!("expected SOI model");
        };
        for v in [[1.3, 1.1, 0.1, -0.2, 0.], [0.1, 1.1, 1.3, -0.2, 0.]] {
            let mut pins = super::super::vars(&v);
            for wider_seed in [0., 0.5] {
                pins[1].g[5] = wider_seed;
                let actual = device.eval(&pins, 1., false, core.gmin, false);
                let expected =
                    Bias::new(device, None).eval(&pins, 1., false, core.gmin, false, None);
                assert_eq!(actual.track, expected.track);
                for (actual, expected) in actual
                    .i
                    .iter()
                    .chain(&actual.q)
                    .zip(expected.i.iter().chain(&expected.q))
                {
                    assert_eq!(actual.v.to_bits(), expected.v.to_bits());
                    assert_eq!(actual.g, expected.g);
                }
            }
        }
    }

    fn sample(deck: &str, name: &str, index: usize) -> f64 {
        let (plots, _) = crate::run(deck, &AtomicBool::new(false)).unwrap();
        plots[0]
            .traces
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .values[index]
    }

    // Reference samples from ngspice 47 batch raw files.
    #[test]
    fn short_channel_neutral_body_recombination() {
        for (level, body_pins, expected) in [(57, "b 0 b", 0.), (10, "b", -7.636143961476786e-10)] {
            let deck = format!(
                "Short-channel SOI body recombination
.options reltol=1e-9 abstol=1e-18 vntol=1e-12 gmin=1e-20
vd d 0 0.1
vb b 0 0.6
m1 d 0 0 0 {body_pins} m w=4u l=100n
.model m nmos(level={level} tox=5n tsi=60n tbox=120n isbjt=1e-4 isdif=0 isrec=0 istun=0)
.op
.end"
            );
            let current = sample(&deck, "i(vb)", 0);
            assert!(
                (current - expected).abs() < 1e-16,
                "level {level}, body current {current:e}, expected {expected:e}"
            );
        }
    }

    #[test]
    fn cold_intrinsic_resistance_cannot_boost_bsim4soi_current() {
        let deck = "Cold channel resistance
.options reltol=1e-9 abstol=1e-15 vntol=1e-12
.temp -50
vd d 0 .1
vg g 0 1.6
m1 d g 0 0 mm w=0.2u l=0.04u
.model mm nmos(level=10 rdsw=0.695 prt=51.149 paramchk=0 tox=2n vth0=0.42 nch=1e19 k1=.6 k2=1e-10)
.dc vd 0.1 0.2 0.1
.end
";
        // ngspice 47, drain at 0.1 V. Rds(T) would be -62.13 ohms.
        assert!((sample(deck, "i(vd)", 0) + 3.018115323336576e-5).abs() < 1e-13);
    }

    #[test]
    fn legacy_soi_ionization_and_body_readback() {
        let thin = "capmod=3 alpha1=.8 beta0=19 aii=1.3 bii=25n cii=.7 dii=.55";
        let partial="capmod=2 alpha0=1.5e-8 beta0=0 beta1=.06 beta2=.085 vdsatii0=.75 esatii=7e6 ahli=1e-9 agidl=2e-15 bgidl=1e9 ngidl=1.1";
        for (level, options, source, body) in [
            (55, thin, 0.0008308035952630152, 0.),
            (56, thin, 0.0009387651077938971, 0.6632228355869761),
            (57, partial, 0.000677813255988385, 0.6572608031843179),
        ] {
            let deck = format!(
                "SOI ionization and floating film
vd d 0 2.3
vg g 0 1.5 ac 1
ve e 0 -.3
vs s 0 0
m1 d g s e m w=4u l=.32u debug=-1
.options reltol=1e-8 abstol=1e-16 vntol=1e-10 gmin=1e-22
.model m nmos level={level} tox=5n tsi=60n tbox=120n vth0=.48 k1=.4 k2=.05
+ nch=2e17 ngate=1e20 u0=340 ua=5e-11 ub=2e-18 uc=-4e-10 mobmod=0
+ isbjt=5e-6 isdif=8e-6 isrec=1e-4 ndiode=1.1 tt=.4n {options}
.save all @m1[vbs]
.op
.end"
            );
            assert!((sample(&deck, "i(vs)", 0) / source - 1.).abs() < 1e-8);
            assert!((sample(&deck, "@m1[vbs]", 0) - body).abs() < 1e-8);
            let ac = deck
                .replace(" debug=-1", "")
                .replace(".save all @m1[vbs]\n.op", ".ac lin 1 1meg 1meg");
            let gate = match level {
                55 => 5.5760148687358944e-8,
                56 => 4.5589127585414125e-11f64.hypot(5.9269414502535025e-8),
                _ => 2.8119184747065986e-11f64.hypot(6.723219313136289e-8),
            };
            assert!((sample(&ac, "i(vg)", 0) / gate - 1.).abs() < 2e-4);
        }
    }
    #[test]
    fn legacy_soi_diagnostics() {
        // ngspice 47, channel and film diagnostics before overlap charges.
        for (level, film, ids, xc, qgate, gme) in [
            (
                55,
                0.2101565634816718,
                0.0008308035952630158,
                0.,
                6.343113750377846e-15,
                4.91687906788584e-5,
            ),
            (
                56,
                0.653281919732208,
                0.0009387235945461796,
                0.7472260965842509,
                9.763299549206152e-15,
                1.515523665053039e-5,
            ),
        ] {
            let deck=format!("SOI diagnostics
vd d 0 2.3
vg g 0 1.5
ve e 0 -.3
vs s 0 0
m1 d g s e m w=4u l=.32u debug=-1
.options reltol=1e-8 abstol=1e-16 vntol=1e-10 gmin=1e-22
.model m nmos level={level} tox=5n tsi=60n tbox=120n vth0=.48 k1=.4 k2=.05
+ nch=2e17 ngate=1e20 u0=340 ua=5e-11 ub=2e-18 uc=-4e-10 mobmod=0
+ isbjt=5e-6 isdif=8e-6 isrec=1e-4 ndiode=1.1 tt=.4n capmod=3 alpha1=.8 beta0=19 aii=1.3 bii=25n cii=.7 dii=.55
.op
.end");
            let run = |text: &str| {
                crate::run(text, &AtomicBool::new(false))
                    .unwrap()
                    .0
                    .remove(0)
            };
            let plot = run(&deck);
            for name in super::DEBUG {
                assert!(plot.traces.iter().any(|t| t.name == format!("v(m1#{name})")
                    && t.values[0].is_finite()
                    && t.unit == "V"));
            }
            for (name, expected) in [
                ("vbs", film),
                ("ids", ids),
                ("xc", xc),
                ("qgate", qgate),
                ("gme", gme),
            ] {
                let measured = plot
                    .traces
                    .iter()
                    .find(|t| t.name == format!("v(m1#{name})"))
                    .unwrap()
                    .values[0];
                assert!(
                    (measured - expected).abs() <= 2e-6 * expected.abs(),
                    "{level} {name} {measured}"
                );
            }
            let saved = run(&deck.replace(".op\n", ".save v(m1#vbs) v(m1#vbs,e)\n.op\n"));
            assert_eq!(saved.traces.len(), 2);
            assert!((saved.traces[1].values[0] - film - 0.3).abs() < 1e-7);
            assert!(!run(&deck.replace(" debug=-1", ""))
                .traces
                .iter()
                .any(|t| t.name == "v(m1#ids)"));
        }
    }

    #[test]
    fn legacy_positional_thermal_resistance() {
        let deck = "SOI legacy thermal card
m1 d g 0 0 m
vd d 0 1
vg g 0 1
.model m nmos level=55 rth0 20 = 0.02 tox=4n
.op
.end";
        let (_, log) = crate::run(deck, &AtomicBool::new(false)).unwrap();
        assert!(log.contains("using positional rth0=20"));
        let invalid = deck.replace("level=55", "level=1");
        assert!(crate::run(&invalid, &AtomicBool::new(false)).is_err());
    }

    #[test]
    fn impact_ionization_body_feedback_noise() {
        // ngspice 47 drain current noise under strong impact ionization.
        for (mode, low, high) in [
            (0, 9.4721725509e-11, 9.4243711904e-11),
            (1, 9.9396391935e-11, 9.8963449457e-11),
            (2, 9.6294075892e-11, 9.5833763484e-11),
        ] {
            let deck = format!(
                "SOI impact noise
.options reltol=1e-9 abstol=1e-15 vntol=1e-12
vd d 0 1.5
vg g 0 1.05 ac 1
m1 d g 0 0 mm w=10u l=0.5u
.model mm nmos(level=10 tox=4n tsi=55n tbox=120n vth0=0.42 k1=0.55 k2=-0.02
+ u0=450 vsat=100000 nch=2e17 capmod=2 rsh=12 alpha0=0.01 tnoimod={mode} fnoimod=0 kf=0)
hn 0 out vd 1
.noise v(out) vg dec 1 1k 100meg
.end"
            );
            let (plots, _) = crate::run(&deck, &AtomicBool::new(false)).unwrap();
            let trace = plots[0]
                .traces
                .iter()
                .find(|t| t.name == "onoise_spectrum")
                .unwrap();
            for (index, expected) in [(0, low), (5, high)] {
                let value = trace.values[index];
                assert!(
                    (value / expected - 1.).abs() < 1e-7,
                    "{mode} {index} {value}"
                );
            }
        }
    }

    #[test]
    fn floating_body_and_channel_noise() {
        // ngspice 47 drain current noise at 1 kHz and 100 MHz. The low
        // frequency end is dominated by floating-body junction noise.
        for (mode, low, high) in [
            (0, 9.2644054611e-10, 5.9193908354e-12),
            (1, 9.2642591541e-10, 3.0428114955e-12),
            (2, 9.2643194582e-10, 4.3790056080e-12),
        ] {
            let deck = format!(
                "SOI noise
.options reltol=1e-9 abstol=1e-15 vntol=1e-12
vd d 0 1.5
vg g 0 1.05 ac 1
m1 d g 0 0 mm w=10u l=0.5u
.model mm nmos(level=10 tox=4n tsi=55n tbox=120n vth0=0.42 k1=0.55 k2=-0.02
+ u0=450 vsat=100000 nch=2e17 capmod=2 rsh=12 alpha0=1e-8 tnoimod={mode} fnoimod=0 kf=0)
hn 0 out vd 1
.noise v(out) vg dec 1 1k 100meg
.end"
            );
            let (plots, _) = crate::run(&deck, &AtomicBool::new(false)).unwrap();
            let trace = plots[0]
                .traces
                .iter()
                .find(|t| t.name == "onoise_spectrum")
                .unwrap();
            for (index, reference, tolerance) in [(0, low, 0.003), (5, high, 1e-6)] {
                let actual = trace.values[index];
                assert!(
                    (actual / reference - 1.).abs() < tolerance,
                    "{mode} {index} {actual}"
                );
            }
        }
    }

    #[test]
    fn floating_film_probe_follows_series_nodes() {
        for (level, expected) in [
            (10, 0.04201152978363389),
            (56, 0.07802443856608525),
            (57, 0.04201152978363259),
            (58, 0.04201152978363389),
        ] {
            let deck = format!(
                "Floating SOI film
.options reltol=1e-9 abstol=1e-15 vntol=1e-12
vd d 0 1.5
vg g 0 1.05
vs s 0 0
ve e 0 -0.4
m1 d g s e mm w=10u l=0.5u
.model mm nmos(level={level} tox=4n tsi=55n tbox=120n vth0=0.42 k1=0.55 k2=-0.02
+ u0=450 vsat=100000 nch=2e17 capmod=2 rsh=12)
.save v(m1#body)
.op
.end"
            );
            let got = sample(&deck, "v(m1#body)", 0);
            assert!((got - expected).abs() < 1e-8, "level {level} {got}");
        }
    }

    #[test]
    fn asymmetric_bottom_diffusions_and_contact_edges() {
        for (instance, model, drive, probe, expected) in [
            (
                "ad=8p as=4p pd=16u ps=13u",
                "csdesw=5e-10",
                "d",
                "i(ve)",
                1.9091675822259392e-5,
            ),
            (
                "ad=8p as=4p pd=16u ps=13u",
                "csdesw=5e-10 asd=.4 csdmin=.00012 vsdfb=-1 vsdth=2.2",
                "d",
                "i(ve)",
                1.3267210897485807e-5,
            ),
            (
                "nbc=1 nseg=2 pdbcp=2u psbcp=.3u agbcp=1p aebcp=.7p",
                "dwbc=.2u wint=.1u dwc=.3u dlbg=15n dlcb=20n fbody=.94",
                "g",
                "i(vg)",
                1.6911901604915112e-4,
            ),
        ] {
            let deck = format!(
                "SOI geometry
vd d 0 1.5 ac {}
vg g 0 1.05 ac {}
vs s 0 0
ve e 0 -0.4
vb b 0 -0.1
m1 d g s e b mm w=10u l=0.5u {instance}
.model mm nmos(level=10 tox=4n tsi=55n tbox=120n vth0=0.42 k1=0.55 k2=-0.02
+ u0=450 vsat=100000 nch=2e17 capmod=3 {model})
.ac lin 1 1g 1g
.end",
                u8::from(drive == "d"),
                u8::from(drive == "g")
            );
            let got = sample(&deck, probe, 0);
            assert!((got / expected - 1.).abs() < 1e-7, "{model} {got}");
        }
    }

    #[test]
    fn physical_centroid_and_body_geometry() {
        for (gate, drive, pin, expected) in [
            (-1.6, "g", "i(vg)", 2.918490292735917e-4),
            (1.05, "g", "i(vg)", 2.7001465636049884e-4),
            (1.05, "b", "i(ve)", 8.139507449680755e-6),
        ] {
            let deck = format!(
                "BSIM4SOI accumulation and inversion
vd d 0 1.5
vg g 0 {gate} ac {}
vs s 0 0
ve e 0 -0.4
vb b 0 -0.1 ac {}
m1 d g s e b mm w=10u l=0.5u
.model mm nmos(level=10 tox=4n tsi=55n tbox=120n vth0=0.42 k1=0.55 k2=-0.02 u0=450
+ vsat=100000 nch=2e17 capmod=3 xpart=1 ngate=4e20 dlcb=11n dlbg=30n fbody=.82
+ dtoxcv=0.4n acde=1.2 moin=12)
.ac lin 1 1g 1g
.end",
                u8::from(drive == "g"),
                u8::from(drive == "b")
            );
            let got = sample(&deck, pin, 0);
            assert!((got / expected - 1.).abs() < 1e-7, "{gate} {pin} {got}");
        }
    }

    #[test]
    fn drain_impact_current_reaches_body() {
        let deck = "BSIM4SOI impact ionization
vd d 0 1.5
vg g 0 1.05
vs s 0 0
ve e 0 -0.4
vb b 0 -0.1
m1 d g s e b mm w=10u l=0.5u
.model mm nmos(level=10 tox=4n tsi=55n tbox=120n vth0=0.42 k1=0.55 k2=-0.02 u0=450
+ vsat=100000 nch=2e17 capmod=3 ngate=4e20 alpha0=1e-7 beta2=.15 vdsatii0=.7 fbjtii=.1)
.op
.end";
        let got = sample(deck, "i(vb)", 0);
        assert!((got / 2.408644334114453e-9 - 1.).abs() < 1e-7, "{got}");
    }

    #[test]
    fn soi_film_response_to_back_gate_bias() {
        for (level, low, high) in [
            (10, 399.408405013762, 399.408405013762),
            (55, 664.761749291983, 756.960368356767),
            (56, 672.1677718609831, 764.520871270915),
            (57, 454.50970639305144, 454.50970639305144),
            (58, 399.408405013762, 399.408405013762),
        ] {
            let body = if level == 55 { "" } else { "b" };
            for (bias, expected_ua) in [(-0.4, low), (0.5, high)] {
                let deck = format!("SOI
.options reltol=1e-9 abstol=1e-15 vntol=1e-12
vd d 0 1.5
vg g 0 1.05
vs s 0 0
ve e 0 {bias}
vb b 0 -0.1
m1 d g s e {body} mm w=10u l=0.5u
.model mm nmos(level={level} tox=4n tsi=55n tbox=120n vth0=0.42 k1=0.55 k2=-0.02 u0=450 vsat=100000 nch=2e17 capmod=2)
.dc vg 0 1.8 0.1
.end\n");
                let ua = -1e6 * sample(&deck, "i(vd)", 10);
                assert!(
                    (ua - expected_ua).abs() < 1e-5,
                    "level {level}, bias {bias}, got {ua}"
                );
            }
        }
    }

    #[test]
    fn soi_inverter_transfer_at_half_supply() {
        for (level, expected) in [
            (10, 0.17590023716407543),
            (55, 1.2377735840294264),
            (56, 1.2397861711982618),
            (57, 0.18374919395433514),
            (58, 0.17590023716407543),
        ] {
            let (n, p) = if level == 55 { ("", "") } else { ("0", "vdd") };
            let deck = format!("SOI inverter
.options reltol=1e-9 abstol=1e-15 vntol=1e-12
vp vdd 0 1.5
vg g 0 0
mn out g 0 0 {n} mm w=10u l=0.5u
mp out g vdd 0 {p} pp w=20u l=0.5u
.model mm nmos(level={level} tox=4n tsi=55n tbox=120n vth0=0.42 k1=0.55 k2=-0.02 u0=450 vsat=100000 nch=2e17 capmod=2)
.model pp pmos(level={level} tox=4n tsi=55n tbox=120n vth0=-0.44 k1=0.55 k2=-0.02 u0=210 vsat=90000 nch=2e17 capmod=2)
.dc vg 0 1.5 0.05
.end\n");
            let v = sample(&deck, "v(out)", 15);
            assert!((v - expected).abs() < 1e-8, "level {level}, got {v}");
        }
    }

    #[test]
    fn depleted_film_and_auto_selection() {
        for (mode, thickness, expected) in [
            (1, 55, -523.0437103996397),
            (2, 55, -523.0023258577473),
            (3, 55, -523.0437103996397),
            (3, 20, -613.4475900331641),
            (3, 110, -408.98268848911637),
        ] {
            let deck = format!(
                "SOI
.options reltol=1e-9 abstol=1e-15 vntol=1e-12
vd d 0 1.5
vg g 0 1.05
ve e 0 -0.4
vb b 0 -0.1
m1 d g 0 e b mm w=10u l=0.5u
.model mm nmos(level=58 tox=4n tsi={thickness}n tbox=120n vth0=0.42 k1=0.55 k2=-0.02 u0=450
+ vsat=100000 nch=2e17 capmod=2 soimod={mode})
.dc vg 0 1.8 0.1
.end
"
            );
            let ua = 1e6 * sample(&deck, "i(vd)", 10);
            assert!(
                (ua - expected).abs() < 1e-5,
                "soimod {mode}, tsi {thickness} nm, got {ua}"
            );
        }
    }

    #[test]
    fn direct_tunneling_in_accumulation_and_inversion() {
        for (params,neg,pos) in [
            ("igbmod=1",30.43364608029337,-518.816619460583),
            ("igcmod=1 aigc=0.02 bigc=0.003 cigc=0.05 aigsd=0.023 bigsd=0.004 cigsd=0.05 dlcig=20n",29.602496106360447,-12.021831953965554),
        ] {
            let deck=format!("SOI
.options reltol=1e-9 abstol=1e-15 vntol=1e-12
vd d 0 1.5
vg g 0 1.05
ve e 0 -0.4
vb b 0 -0.1
m1 d g 0 e b mm w=10u l=0.5u
.model mm nmos(level=10 tox=1.6n tsi=55n tbox=120n vth0=0.42 k1=0.55 k2=-0.02 u0=450
+ vsat=100000 nch=2e17 capmod=2 {params})
.dc vg -1.2 1.8 0.1
.end
");
            for (index,value) in [(0,neg),(30,pos)]{
                let na=1e9*sample(&deck,"i(vg)",index);
                assert!((na-value).abs()<1e-6,"{params}, got {na}");
            }
        }
    }

    #[test]
    fn floating_body_inverter_stores_diffusion_charge() {
        let deck="SOI inverter
.options reltol=1e-4
vp vdd 0 1.5
vg g 0 pulse(0 1.5 1n 2n 2n 5n 20n)
c1 out 0 200f
mn out g 0 0 0 mm w=10u l=0.5u
mp out g vdd 0 vdd pp w=20u l=0.5u
.model mm nmos(level=57 tox=4n tsi=55n tbox=120n vth0=0.42 k1=0.55 k2=-0.02 u0=450 vsat=100000 nch=2e17 capmod=2)
.model pp pmos(level=57 tox=4n tsi=55n tbox=120n vth0=-0.44 k1=0.55 k2=-0.02 u0=210 vsat=90000 nch=2e17 capmod=2)
.tran 20p 3n 0 10p
.end
";
        let (plots, _) = crate::run(deck, &AtomicBool::new(false)).unwrap();
        let x = &plots[0].x;
        let y = &plots[0]
            .traces
            .iter()
            .find(|t| t.name == "v(out)")
            .unwrap()
            .values;
        let t = 2.5e-9;
        let i = x.partition_point(|&u| u < t);
        let v = y[i - 1] + (y[i] - y[i - 1]) * (t - x[i - 1]) / (x[i] - x[i - 1]);
        assert!((v - 0.2879559743413737).abs() < 1e-4, "got {v}");
    }

    #[test]
    fn heated_transfer_uses_last_accepted_film_potential() {
        // ngspice 47. The step size matters on BSIM3SOI since the
        // preceding solution sets the next surface potential.
        for (level, expected) in [
            (55, -2.2833852023090295),
            (56, -2.293999115159446),
            (57, -1.8714031024730923),
            (58, -1.7869887792274816),
            (10, -1.7869887792274816),
        ] {
            let contact = if level == 55 { "" } else { "b" };
            let deck = format!(
                "Heated NMOS
.options reltol=1e-9 abstol=1e-15 vntol=1e-12
vd d 0 1.5
vg g 0 1.05
vs s 0 0
ve e 0 -0.4
vb b 0 -0.1
m1 d g s e {contact} mm w=10u l=0.5u
.model mm nmos(level={level} tox=4n tsi=55n tbox=120n vth0=0.42 k1=0.55 k2=-0.02 u0=450
+ vsat=100000 nch=2e17 capmod=2 shmod=1 rth0=.025 cth0=1e-5)
.dc vg 0 1.8 0.1
.end
"
            );
            let ma = 1e3 * sample(&deck, "i(vd)", 18);
            assert!((ma - expected).abs() < 1e-7, "level {level}, got {ma}");
        }
    }

    #[test]
    fn external_body_and_thermal_terminal_order() {
        for (level, pins, flag, trace, expected) in [
            (58, "b", "tnodeout", "v(b)", 6.84471808344199),
            (58, "b t", "tnodeout", "v(t)", 6.7641061776376485),
            (58, "b t y", "", "v(y)", 6.764106177636649),
            (57, "b t", "", "v(t)", 6.850531262604006),
            (57, "b t y", "", "v(t)", 6.769457888938874),
        ] {
            let deck = format!(
                "SOI thermal port
.options reltol=1e-9 abstol=1e-15 vntol=1e-12
vd d 0 1.5
vg g 0 1.05
ve e 0 -0.4
rb b 0 100k
rt t 0 100k
ry y 0 100k
m1 d g 0 e {pins} mm w=10u l=0.5u {flag}
.model mm nmos(level={level} tox=4n tsi=55n tbox=120n vth0=0.42 k1=0.55 k2=-0.02 u0=450
+ vsat=100000 nch=2e17 capmod=2 shmod=1 rth0=.025 cth0=1e-5 rbody=10)
.dc vg 0 1.8 0.1
.end
"
            );
            let rise = sample(&deck, trace, 18);
            assert!(
                (rise - expected).abs() < 2e-7,
                "{level}, {pins}, got {rise}"
            );
        }
    }

    #[test]
    fn temperature_follows_the_thermal_capacitance() {
        let deck = "SOI thermal transient
.options reltol=1e-4
vd d 0 1.5
vg g 0 pulse(0.5 1.8 0.1n 1n 1n 3n 8n)
vs s 0 0
ve e 0 -0.4
vb b 0 -0.1
rt t 0 100k
m1 d g s e b t mm w=10u l=0.5u tnodeout
.model mm nmos(level=58 tox=4n tsi=55n tbox=120n vth0=0.42 k1=0.55 k2=-0.02 u0=450
+ vsat=100000 nch=2e17 capmod=2 shmod=1 rth0=.025 cth0=1e-5)
.tran 50p 6n 0 25p
.end
";
        let (plots, _) = crate::run(deck, &AtomicBool::new(false)).unwrap();
        let x = &plots[0].x;
        let y = &plots[0]
            .traces
            .iter()
            .find(|t| t.name == "v(t)")
            .unwrap()
            .values;
        let t = 3e-9;
        let j = x.partition_point(|&v| v < t);
        let rise = y[j - 1] + (y[j] - y[j - 1]) * (t - x[j - 1]) / (x[j] - x[j - 1]);
        assert!((rise - 0.06969167900321914).abs() < 1e-7, "got {rise}");
    }
}
