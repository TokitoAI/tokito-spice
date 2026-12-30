//! Numerical semiconductor devices. A one- or two-dimensional finite-volume mesh contributes
//! Poisson and two carrier continuity rows per interior point to the MNA
//! system. Constants and input conventions follow Berkeley CIDER. Distances
//! are centimetres internally, concentrations cm^-3 and contact areas cm^2.
use crate::{system::Load, Device, Limits};
use std::sync::Arc;

// CIDER reads a decimal mantissa and a power of ten separately. The
// rounding of a card coordinate matters at an abrupt implant boundary.
fn num(token: &str) -> Result<f64, String> {
    let v = crate::parse::num(token)?;
    let unsigned = token.trim_start_matches(['+', '-']);
    if let Some((whole, frac)) = unsigned.split_once('.') {
        if unsigned.len() <= 16
            && !frac.is_empty()
            && whole
                .bytes()
                .chain(frac.bytes())
                .all(|c| c.is_ascii_digit())
        {
            let mantissa = whole
                .bytes()
                .chain(frac.bytes())
                .fold(0., |v, c| 10. * v + f64::from(c - b'0'));
            return Ok((mantissa * 10_f64.powf(-(frac.len() as f64))).copysign(v));
        }
    }
    Ok(v)
}

const Q: f64 = 1.602191770e-19;
#[path = "cider_material.rs"]
mod material;
use material::{Law, Medium, Transport};

#[path = "cider2.rs"]
mod cider2;
pub(crate) use cider2::planar_delta;
use cider2::{Plane, Rect};
#[path = "nbjt.rs"]
mod nbjt;
pub(crate) use nbjt::{carrier_control, carrier_limit};
use nbjt::{Base, Contact};
#[path = "planar.rs"]
mod planar;
use planar::{Builder, Layout};
const MAX: usize = crate::sparse::MAX_SIZE / 3;

/// A whole number from 1 up to the mesh ceiling the policy applies. Unbounded
/// runs accept any count a `usize` holds. Memory then decides, through
/// [`reserve`] and [`filled`].
fn whole(x: f64, limits: Limits) -> Option<usize> {
    (x.fract() == 0. && x >= 1. && x < usize::MAX as f64 && !limits.exceeds_f64(x, MAX as f64))
        .then_some(x as usize)
}
/// `Vec::reserve` that reports a failed allocation instead of aborting.
fn reserve<T>(v: &mut Vec<T>, extra: usize) -> Result<(), String> {
    v.try_reserve(extra)
        .map_err(|_| "CIDER mesh does not fit in memory".into())
}
/// `vec![value; n]` that reports a failed allocation instead of aborting.
fn filled<T: Clone>(n: usize, value: T) -> Result<Vec<T>, String> {
    let mut v = Vec::new();
    reserve(&mut v, n)?;
    v.resize(n, value);
    Ok(v)
}
/// Node count of an `nx` by `ny` grid, or an error if it overflows.
fn grid_size(nx: usize, ny: usize) -> Result<usize, String> {
    nx.checked_mul(ny)
        .ok_or_else(|| "CIDER mesh size overflows".into())
}

#[derive(Debug)]
struct Implant {
    value: f64,
    bounds: Rect,
    ratio: f64,
    length: Option<f64>,
}
#[derive(Debug)]
pub(crate) struct Spec {
    points: Vec<f64>,
    plane: Option<Plane>,
    layout: Option<Layout>,
    base: Option<Base>,
    law: [Option<Law>; 2],
    medium: Medium,
    poly: Vec<bool>,
    devtol: f64,
    itlim: usize,
    tempmob: bool,
    pub(crate) dump: bool,
    implants: Vec<Implant>,
    area: f64,
    bgn: bool,
    avalanche: bool,
    srh: bool,
    auger: bool,
    conctau: bool,
    concmob: bool,
    fieldmob: bool,
}
#[derive(Debug, Clone, Copy)]
struct Point {
    psi: f64,
    ni: f64,
    n: f64,
    p: f64,
    dop: f64,
    total: f64,
    tau: [f64; 2],
}
#[derive(Debug)]
struct Edge {
    ends: [usize; 2],
    area: f64,
    dx: f64,
    mobility: [f64; 2],
    offset: f64,
}
#[derive(Debug)]
pub(crate) struct Mesh {
    spec: Arc<Spec>,
    transport: Transport,
    contact: Option<Contact>,
    single: Option<usize>,
    points: Vec<Point>,
    edges: Vec<Edge>,
    area: f64,
    temp: f64,
    nominal: f64,
    vt: f64,
    density: f64,
    carrier_floor: f64,
}
impl Spec {
    pub(crate) fn unknowns(&self) -> usize {
        if let Some(g) = &self.layout {
            return g.unknowns;
        }
        self.plane
            .as_ref()
            .map_or_else(|| 3 * (self.points.len() - 2), |p| p.unknowns)
    }
    #[cfg(test)]
    pub(crate) fn parse(body: &str, kind: &str) -> Result<Self, String> {
        Self::parse_with(body, kind, Limits::Bounded)
    }
    pub(crate) fn parse_with(body: &str, kind: &str, limits: Limits) -> Result<Self, String> {
        let bipolar = matches!(kind, "nbjt" | "nbjt2" | "numbjt");
        let mos = kind == "numos";
        let mut grid = Builder::new(limits);
        let mut spec = Self {
            points: Vec::new(),
            plane: None,
            layout: None,
            base: bipolar.then_some(Base {
                area: 1.,
                ..Default::default()
            }),
            law: [None; 2],
            medium: Medium::new(false),
            poly: Vec::new(),
            devtol: 1e-12,
            itlim: 100,
            tempmob: false,
            dump: false,
            implants: Vec::new(),
            area: 1.,
            bgn: false,
            avalanche: false,
            srh: false,
            auger: false,
            conctau: false,
            concmob: false,
            fieldmob: false,
        };
        let mut planar = mos || kind == "nbjt2";
        let mut vertical = Vec::new();
        let mut contacts = vec![];
        let mut layers = material::Layers::new(limits);
        let mut domain = None;
        let mut material = None;
        let mut mobility = None;
        let mut it = body.split_whitespace().peekable();
        let mut sections = std::collections::BTreeSet::new();
        let mut first = true;
        while let Some(card) = it.next() {
            if first && card.starts_with("level=") {
                first = false;
                planar = match num(&card[6..])? {
                    1. if kind != "nbjt2" => mos,
                    2. => true,
                    _ => return Err("CIDER requires level 1 or 2".into()),
                };
                continue;
            }
            first = false;
            let mixed = planar && (mos || bipolar);
            if mixed {
                spec.base = None;
            }
            let repeatable = matches!(
                card,
                "x.mesh" | "doping" | "electrode" | "y.mesh" | "mobility"
            ) || !planar && matches!(card, "domain" | "region" | "material")
                || mixed && matches!(card, "elec" | "domain" | "region" | "material" | "contact");
            if !repeatable && !sections.insert(card) {
                return Err(format!("CIDER duplicate {card} section"));
            }
            let mut args = std::collections::BTreeMap::new();
            while let Some(&key) = it.peek() {
                if key == "elec"
                    && card == "mobility"
                    && !it.clone().nth(1).is_some_and(|v| v.starts_with("num="))
                {
                    it.next();
                    if args.insert(key, "1").is_some() {
                        return Err("CIDER duplicate mobility carrier selector".into());
                    }
                    continue;
                }
                if matches!(
                    key,
                    "options"
                        | "x.mesh"
                        | "y.mesh"
                        | "electrode"
                        | "elec"
                        | "contact"
                        | "output"
                        | "domain"
                        | "region"
                        | "material"
                        | "doping"
                        | "models"
                        | "method"
                        | "mobility"
                ) {
                    break;
                }
                it.next();
                if key == "+" && planar && card == "doping" {
                    continue;
                }
                let (k, v) = key.split_once('=').unwrap_or((key, "1"));
                if args.insert(k, v).is_some() {
                    return Err(format!("CIDER duplicate {card} parameter {k}"));
                }
            }
            let take =
                |args: &mut std::collections::BTreeMap<&str, &str>, k: &str, default: f64| {
                    args.remove(k).map_or(Ok(default), num)
                };
            let flag =
                |args: &mut std::collections::BTreeMap<&str, &str>, k: &str| match args.remove(k) {
                    Some("1") => Ok(true),
                    None | Some("0") => Ok(false),
                    _ => Err(format!("CIDER expected a flag for {k}")),
                };
            match card {
                "options" => {
                    // Resistor selects an upstream voltage limiter. Both use the same transport equations.
                    let _ = flag(&mut args, "resistor")?;
                    if mixed && bipolar {
                        // Planar damping already limits both gate junctions.
                        let _ = flag(&mut args, "jfet")?;
                    }
                    if let Some(ref mut base) = spec.base {
                        base.area = take(&mut args, "base.area", 1.)?;
                        base.length = take(&mut args, "base.length", 0.)? * 1e-4;
                        base.depth = args.remove("base.depth").map(num).transpose()?;
                        if base.area <= 0. || base.length < 0. {
                            return Err("Invalid CIDER base geometry".into());
                        }
                    }
                    spec.area = take(&mut args, if planar { "defw" } else { "defa" }, 1.)?;
                }
                "elec" | "electrode" | "domain" | "region" | "material" | "contact" if mixed => {
                    grid.card(card, &mut args)?
                }
                "output" if !planar => {
                    spec.dump = args.remove("rootfile").is_some();
                    for key in ["psi", "n.conc", "p.conc"] {
                        spec.dump |= flag(&mut args, key)?;
                    }
                }
                "output" if mixed => {
                    spec.dump = args.remove("rootfile").is_some();
                    for k in [
                        "statistics",
                        "dc.debug",
                        "tran.debug",
                        "phin",
                        "phip",
                        "equ.psi",
                        "vac.psi",
                    ] {
                        spec.dump |= flag(&mut args, k)?;
                    }
                }
                "x.mesh" | "y.mesh"
                    if (mixed || card == "x.mesh" && !planar)
                        && (args.contains_key("w") || args.contains_key("wid")) =>
                {
                    planar::grade(
                        limits,
                        if card == "x.mesh" {
                            &mut spec.points
                        } else {
                            &mut vertical
                        },
                        &mut args,
                    )?;
                }
                "output" if planar && args.remove("rootfile").is_some() => spec.dump = true,
                "electrode" if planar => {
                    let pin = match take(&mut args, "num", 0.)? {
                        1. => 0,
                        2. => 1,
                        _ => return Err("CIDER needs electrodes 1 and 2".into()),
                    };
                    contacts.push((pin, Rect::parse(&mut args, true)?));
                }
                "x.mesh" | "y.mesh" if planar || card == "x.mesh" => {
                    let axis = if card == "x.mesh" {
                        &mut spec.points
                    } else {
                        &mut vertical
                    };
                    let key = if args.contains_key("l") { "l" } else { "loc" };
                    let loc = take(&mut args, key, f64::NAN)?;
                    let n_key = if args.contains_key("node") {
                        "node"
                    } else if args.contains_key("num") {
                        "num"
                    } else {
                        "n"
                    };
                    let n = take(&mut args, n_key, 0.)?;
                    let i = axis.len();
                    let prev = axis.last().copied().unwrap_or(loc);
                    let count = whole(n, limits).filter(|&n| n > i);
                    if !(count.is_some()
                        && loc.is_finite()
                        && if i == 0 { n == 1. } else { loc > prev })
                    {
                        return Err("CIDER requires increasing mesh coordinates and node numbers starting at one".into());
                    }
                    let count = count.unwrap_or_default();
                    // CIDER accumulates each step before testing the hard
                    // boundary of a uniform implant. Endpoints stay exact.
                    let spacing = (loc - prev) / (count - i) as f64;
                    if count - i > 1 && !spacing.is_finite() {
                        return Err("CIDER mesh coordinates overflow".into());
                    }
                    reserve(axis, count - i)?;
                    let mut v = prev;
                    for _ in i + 1..count {
                        v += spacing;
                        axis.push(v);
                    }
                    axis.push(loc);
                }
                "domain" | "region" if !planar => {
                    layers.domain(
                        take(&mut args, "num", 0.)?,
                        take(&mut args, "material", 0.)?,
                        take(&mut args, "x.l", f64::NEG_INFINITY)?,
                        take(&mut args, "x.h", f64::INFINITY)?,
                    )?;
                }
                "material" if !planar => {
                    let id = take(&mut args, "num", 0.)?;
                    let gaas = flag(&mut args, "gaas")?;
                    let poly = flag(&mut args, "polysilicon")?;
                    let si = flag(&mut args, "silicon")?;
                    if [gaas, poly, si].into_iter().filter(|v| *v).count() != 1 {
                        return Err("CIDER requires exactly one semiconductor type".into());
                    }
                    let mut medium = Medium::new(gaas);
                    medium.read(&mut args)?;
                    layers.material(id, medium, poly)?;
                }
                "domain" | "region" => {
                    if domain.is_some() || take(&mut args, "num", 0.)? != 1. {
                        return Err("CIDER needs a single semiconductor domain".into());
                    }
                    domain = Some(take(&mut args, "material", 0.)?);
                }
                "material" => {
                    let gaas = flag(&mut args, "gaas")?;
                    if material.is_some() || gaas == flag(&mut args, "silicon")? {
                        return Err("CIDER requires exactly one semiconductor".into());
                    }
                    material = Some(take(&mut args, "num", 0.)?);
                    spec.medium = Medium::new(gaas);
                    spec.medium.read(&mut args)?;
                }
                "mobility" => {
                    let card_has_material = args.contains_key("material");
                    let mat = take(
                        &mut args,
                        if card_has_material { "material" } else { "mat" },
                        0.,
                    )?;
                    if planar && mobility.is_some_and(|v| v != mat) {
                        return Err("CIDER requires one mobility material".into());
                    }
                    mobility = Some(mat);
                    let laws = if planar {
                        &mut spec.law
                    } else {
                        layers.law(mat)?
                    };
                    // A bare carrier selector preserves the material defaults.
                    let carrier = [flag(&mut args, "elec")?, flag(&mut args, "hole")?];
                    let kind = [flag(&mut args, "major")?, flag(&mut args, "minor")?];
                    if carrier == [true, true] || kind == [true, true] {
                        return Err("Conflicting mobility selectors".into());
                    }
                    for (i, key) in ["concmod", "fieldmod"].into_iter().enumerate() {
                        if let Some(v) = args.remove(key) {
                            laws[i] = Some(match v {
                                "ct" => Law::Ct,
                                "ga" => Law::Ga,
                                "sg" => Law::Sg,
                                _ => return Err(format!("CIDER unsupported {key}")),
                            });
                        }
                    }
                }
                "doping" => {
                    let acceptor = flag(&mut args, "p.type")?;
                    let gauss = flag(&mut args, "gauss")?;
                    let value = take(&mut args, "conc", 0.)?;
                    if acceptor == flag(&mut args, "n.type")?
                        || gauss == flag(&mut args, "unif")?
                        || value <= 0.
                    {
                        return Err(
                            "CIDER requires n.type or p.type, gauss or unif, and positive conc"
                                .into(),
                        );
                    }
                    let bounds = Rect::parse(&mut args, planar)?;
                    // With zero peak displacement, rotating the Gaussian or multiplying
                    // its two axial factors yields the same elliptical profile.
                    let ratio = if planar && gauss {
                        let _ = flag(&mut args, "lat.rotate")?;
                        take(&mut args, "ratio", 1.)?
                    } else {
                        1.
                    };
                    let length = if gauss {
                        let key = if args.contains_key("char.l") {
                            "char.l"
                        } else {
                            "char.len"
                        };
                        Some(take(&mut args, key, 0.)?)
                    } else {
                        None
                    };
                    if ratio <= 0. || length.is_some_and(|v| v <= 0.) {
                        return Err("Invalid CIDER doping profile".into());
                    }
                    spec.implants.push(Implant {
                        value: if acceptor { -value } else { value },
                        bounds,
                        ratio,
                        length,
                    });
                }
                "models" => {
                    spec.bgn = flag(&mut args, "bgn")? || flag(&mut args, "bgnw")?;
                    spec.avalanche = flag(&mut args, "aval")?;
                    if !spec.avalanche {
                        let _ = flag(&mut args, "^aval")?;
                    }
                    spec.srh = flag(&mut args, "srh")?;
                    spec.auger = flag(&mut args, "auger")?;
                    spec.conctau = flag(&mut args, "conctau")?;
                    spec.tempmob = flag(&mut args, "tempmob")? || flag(&mut args, "tmpmob")?;
                    spec.concmob = flag(&mut args, "concmob")? || flag(&mut args, "conmob")?;
                    spec.fieldmob = flag(&mut args, "fieldmob")? || flag(&mut args, "fldmob")?;
                }
                "method" => {
                    if !planar {
                        // The local nonlinear solve is the equilibrium Poisson
                        // problem. The biased mesh shares circuit Newton limits.
                        let limit = take(&mut args, "itlim", 100.)?;
                        let tol = take(&mut args, "devtol", 1e-12)?;
                        if limit.fract() != 0. || limit < 1. || tol <= 0. {
                            return Err("Invalid CIDER local solver settings".into());
                        }
                        spec.devtol = tol.min(1e-12);
                        spec.itlim = (limit as usize).min(100);
                    }
                    if mixed {
                        grid.one = flag(&mut args, "onec")?;
                        if let Some(v) = args.remove("itlim") {
                            if num(v)? <= 0. {
                                return Err("Invalid CIDER iteration limit".into());
                            }
                        }
                    }
                    if args.get("ac") == Some(&"direct") {
                        args.remove("ac");
                    }
                }
                _ => return Err(format!("CIDER unsupported card {card}")),
            }
            if let Some(key) = args.keys().next() {
                return Err(format!("CIDER unsupported {card} parameter {key}"));
            }
        }
        let mixed = planar && (mos || bipolar);
        if (planar
            && !mixed
            && (domain != material
                || domain.unwrap_or(0.) <= 0.
                || mobility.is_some() && mobility != material))
            || spec.points.len() < if planar { 2 } else { 3 }
            || spec.area <= 0.
            || spec.implants.is_empty()
        {
            return Err(
                "CIDER requires a valid mesh, domain, semiconductor material and doping profiles"
                    .into(),
            );
        }
        if !planar {
            layers.assign(&mut spec)?;
        }
        if planar {
            if spec.avalanche {
                return Err("CIDER planar avalanche generation is unsupported".into());
            }
            if mixed {
                spec.medium = grid.medium()?;
                spec.layout =
                    Some(grid.build(&spec.points, vertical, if mos { 4 } else { 3 }, mobility)?);
            } else {
                spec.plane = Some(Plane::new(&spec.points, vertical, contacts, limits)?);
            }
        }
        Ok(spec)
    }
    pub(crate) fn build(
        self: &Arc<Self>,
        d: &Device,
        temp: f64,
        nominal: f64,
    ) -> Result<Mesh, String> {
        for k in d.params.keys() {
            if !(matches!(k.as_str(), "area" | "temp" | "save")
                || ((self.plane.is_some() || self.layout.is_some())
                    && matches!(k.as_str(), "w" | "cideric")))
            {
                return Err(format!("CIDER unsupported device parameter {k}"));
            }
        }
        let area = self.area
            * if self.plane.is_some() || self.layout.is_some() {
                100. * d.params.get("w").copied().unwrap_or(1.)
            } else {
                1e4
            }
            * d.params.get("area").copied().unwrap_or(1.);
        let t = d.params.get("temp").copied().unwrap_or(temp) + 273.15;
        let t0 = nominal + 273.15;
        let vt = t * 1.38062259e-23 / Q;
        let (eg, [mn, mp]) = self.medium.bands(t, t0);
        let tr = t / t0;
        let transport = Transport::new(self.medium.gaas, self.law, self.tempmob.then_some(t));
        let ni0 = 2.509e19 * tr.powf(1.5) * (mn * mp).powf(0.75) * (-eg / (2. * vt)).exp();
        if !(area.is_finite() && area > 0. && t > 0. && t0 > 0. && ni0.is_finite() && ni0 > 0.) {
            return Err("CIDER invalid semiconductor temperature or area".into());
        }
        let mut points = Vec::new();
        let ys = if let Some(g) = &self.layout {
            g.y.as_slice()
        } else {
            self.plane.as_ref().map_or(&[0.][..], |p| p.y.as_slice())
        };
        for &y in ys {
            for &x in &self.points {
                let (mut dop, mut total) = (0., 0.);
                for profile in &self.implants {
                    let distance = profile.bounds.distance(x, y, profile.ratio);
                    let dose = profile.value
                        * match profile.length {
                            Some(l) => (-(distance / l).powi(2)).exp(),
                            None => {
                                if distance == 0. {
                                    1.
                                } else {
                                    0.
                                }
                            }
                        };
                    dop += dose;
                    total += dose.abs();
                }
                let narrow = if self.bgn && dop != 0. {
                    let k = usize::from(dop < 0.);
                    let (ref_dop, scale) = (self.medium.ref_bgn[k], self.medium.narrowing[k]);
                    let u = (dop.abs() / ref_dop).ln();
                    scale * (u + u.hypot(0.5f64.sqrt()))
                } else {
                    0.
                };
                let ni = ni0 * (narrow / (2. * vt)).exp();
                let psi = (dop / (2. * ni)).asinh();
                let tau = std::array::from_fn(|j| {
                    let v = self.medium.lifetime[j];
                    v * (3.8667 * (1. / tr - 1.)).exp()
                        / tr.sqrt()
                        / if self.conctau {
                            1. + total / self.medium.ref_srh[j]
                        } else {
                            1.
                        }
                });
                points.push(Point {
                    psi,
                    ni,
                    n: 0.,
                    p: 0.,
                    dop,
                    total,
                    tau,
                });
            }
        }
        let mut single = None;
        let edges: Vec<_> = if let Some(g) = &self.layout {
            let intrinsic = self.medium.affinity + 0.5 * eg + 0.75 * vt * (mn / mp).ln();
            single = g.surface(&mut points, intrinsic, vt)?;
            g.edges(self, &points, area, &transport)
        } else if let Some(ref plane) = self.plane {
            plane.edges(&self.points, &points, area, self.concmob, &transport)
        } else {
            points
                .windows(2)
                .zip(self.points.windows(2))
                .enumerate()
                .map(|(i, (pair, x))| {
                    let impurity = if self.concmob {
                        0.5 * (pair[0].total + pair[1].total)
                    } else {
                        0.
                    };
                    let mut mobility = transport.mobility(impurity);
                    if self.poly[i] {
                        mobility = mobility.map(|m| 0.07 * m);
                    }
                    Edge {
                        ends: [i, i + 1],
                        area,
                        dx: (x[1] - x[0]) * 1e-4,
                        mobility,
                        offset: (pair[1].ni / pair[0].ni).ln(),
                    }
                })
                .collect()
        };
        if edges.iter().any(|e| !e.dx.is_finite() || e.dx <= 0.) {
            return Err("CIDER invalid mesh spacing".into());
        }
        if let Some(g) = &self.layout {
            g.equilibrium(&mut points, &edges, area, vt, self.medium.eps)?;
        } else if let Some(ref plane) = self.plane {
            plane.equilibrium(&mut points, &edges, area, vt, self.medium.eps)?;
        } else {
            // Zero terminal bias: Boltzmann statistics reduce the system to a
            // scalar tridiagonal Poisson equation with neutral ohmic contacts.
            let end = points.len() - 1;
            let mut tri = vec![[0., 0.]; points.len()];
            for iter in 0..self.itlim {
                for pt in &mut points {
                    pt.n = pt.ni * pt.psi.exp();
                    pt.p = pt.ni * (-pt.psi).exp();
                }
                for i in 1..end {
                    let pt = points[i];
                    let l = edges[i - 1].dx;
                    let r = edges[i].dx;
                    let a = self.medium.eps * vt / l;
                    let b = self.medium.eps * vt / r;
                    let w = 0.5 * Q * (l + r);
                    let residual = a * (pt.psi - points[i - 1].psi)
                        + b * (pt.psi - points[i + 1].psi)
                        + w * (pt.n - pt.p - pt.dop);
                    let diag = a + b + w * (pt.n + pt.p) - a * tri[i - 1][0];
                    tri[i] = [b / diag, (a * tri[i - 1][1] - residual) / diag];
                }
                let mut step = 0.;
                let mut norm = 0f64;
                for i in (1..end).rev() {
                    step = tri[i][1] + step * tri[i][0];
                    norm = norm.max(step.abs());
                    points[i].psi += step.clamp(-2., 2.);
                }
                if norm < self.devtol {
                    break;
                }
                if !norm.is_finite() || iter + 1 == self.itlim {
                    return Err("CIDER equilibrium Poisson solve failed".into());
                }
            }
        }
        let contact = self
            .base
            .as_ref()
            .map(|base| base.locate(&self.points, &points, &edges, area))
            .transpose()?;
        Ok(Mesh {
            transport,
            single,
            carrier_floor: 1e-12 * Medium::normalization(t),
            contact,
            density: points.iter().map(|p| p.total).fold(ni0, f64::max).min(1e19),
            spec: self.clone(),
            points,
            edges,
            area,
            temp,
            nominal,
            vt,
        })
    }
}

// Bernoulli function and voltage derivative for exponential fitting.
fn bern(t: f64) -> (f64, f64) {
    if t.abs() < 1e-4 {
        return (1. - t / 2. + t * t / 12., -0.5 + t / 6. - t * t * t / 180.);
    }
    if t > 80. {
        return (0., 0.);
    }
    let den = t.exp_m1();
    let b = t / den;
    (b, (1. - b) / den - b)
}

#[derive(Clone, Copy)]
struct Flux {
    current: f64,
    d: [f64; 6],
}
/// A converged trapezoidal update can extrapolate a depleted cell into
/// negative density. Reject it just like a Newton failure, so the retry
/// uses a shorter backward Euler step and retains the last valid history.
pub(crate) fn check_carriers(c: &crate::Circuit, x: &[f64]) -> Result<(), String> {
    for d in &c.devices {
        let Some(m) = &d.cider else { continue };
        let Some(g) = &m.spec.layout else { continue };
        let mut negative = false;
        g.carriers(m, d, |row, eq, _| {
            if row != 0 {
                // The unknown represents a change from equilibrium. Allow
                // cancellation roundoff in reconstructing the density.
                let change = m.density * x[row];
                negative |= eq + change < -32. * f64::EPSILON * eq;
            }
        });
        if negative {
            return Err(format!("Negative carrier concentration in {}", d.name));
        }
    }
    Ok(())
}

impl Mesh {
    // Limit the Newton move in junction bias rather than treating
    // normalized carrier density as an electrical voltage.
    pub(crate) fn damping(&self, d: &Device, x: &[f64], delta: &[f64]) -> f64 {
        if let Some(g) = &self.spec.layout {
            return g.damping(self, d, x, delta);
        }
        if let Some(ref base) = self.contact {
            return base.damping(self, d, x, delta);
        }
        let step = delta[d.nodes[0]] - delta[d.nodes[1]];
        let slope = if let Some(ref plane) = self.spec.plane {
            plane.polarity(&self.points)
        } else {
            self.points[0].dop - self.points[self.points.len() - 1].dop
        };
        let limit = if step * slope < 0. {
            1.5 * self.vt
        } else {
            0.25
        };
        (limit / step.abs()).min(1.)
    }
    pub(crate) fn unknowns(&self) -> usize {
        self.spec.unknowns()
    }
    fn pins(&self, d: &Device, i: usize) -> [usize; 3] {
        if self.contact.is_some() {
            if i == 0 {
                return [d.nodes[2], 0, 0];
            }
            if i + 1 == self.points.len() {
                return [d.nodes[0], 0, 0];
            }
            let k = 3 * i;
            return [d.nodes[k], d.nodes[k + 1], d.nodes[k + 2]];
        }
        if i == 0 {
            return [d.nodes[0], 0, 0];
        }
        if i + 1 == self.points.len() {
            return [d.nodes[1], 0, 0];
        }
        let k = 2 + 3 * (i - 1);
        [d.nodes[k], d.nodes[k + 1], d.nodes[k + 2]]
    }
    pub(crate) fn charge(&self, d: &Device, x: &[f64]) -> f64 {
        if let Some(ref plane) = self.spec.plane {
            return plane.charge(self, d, x);
        }
        if let Some(g) = &self.spec.layout {
            return g.charge(self, d, x);
        }
        if self.contact.is_some() {
            return self.collector_charge(d, x);
        }
        self.spec.medium.eps * self.area / self.edges[0].dx * (x[d.nodes[0]] - x[d.nodes[2]])
    }
    fn recombination(&self, a: Point, dn: f64, dp: f64, tr: f64) -> (f64, [f64; 2]) {
        let n = a.n + dn;
        let p = a.p + dp;
        let pairs = a.p * dn + a.n * dp + dn * dp;
        let mut rate = 0.;
        let mut deriv = [0.; 2];
        if self.spec.srh {
            let [tn, tp] = a.tau;
            let denom = tp * (n + a.ni) + tn * (p + a.ni);
            rate = pairs / denom;
            deriv = [(p - tp * rate) / denom, (n - tn * rate) / denom];
        }
        if self.spec.auger && pairs >= 0. {
            let cn = self.spec.medium.auger[0] * tr.powf(0.14);
            let cp = self.spec.medium.auger[1] * tr.powf(0.18);
            let u = cn * n + cp * p;
            rate += pairs * u;
            deriv[0] += p * u + cn * pairs;
            deriv[1] += n * u + cp * pairs;
        }
        (rate, deriv)
    }
    fn storage(
        &self,
        a: Point,
        [pot, nrow, prow]: [usize; 3],
        vol: f64,
        x: &[f64],
        tr: f64,
        y: &mut Load,
    ) {
        let dn = self.density * x[nrow];
        let dp = self.density * x[prow];
        y.f[pot] += vol * (dn - dp);
        y.stamp(pot, nrow, vol * self.density, 0.);
        y.stamp(pot, prow, -vol * self.density, 0.);
        let (rate, deriv) = self.recombination(a, dn, dp, tr);
        for row in [nrow, prow] {
            y.f[row] += rate * vol;
            y.q[row] += vol * self.density * x[row];
            y.stamp(row, row, 0., vol * self.density);
            y.stamp(row, nrow, deriv[0] * vol * self.density, 0.);
            y.stamp(row, prow, deriv[1] * vol * self.density, 0.);
        }
    }
    fn transport(
        &self,
        i: usize,
        left: [usize; 3],
        right: [usize; 3],
        x: &[f64],
    ) -> ([Flux; 2], [usize; 6], f64) {
        let edge = &self.edges[i];
        let (a, b) = (self.points[edge.ends[0]], self.points[edge.ends[1]]);
        let du = (x[right[0]] - x[left[0]]) / self.vt;
        let potential = b.psi - a.psi + du;
        let field = -potential * self.vt / edge.dx;
        let index = [left[0], left[1], left[2], right[0], right[1], right[2]];
        // Scharfetter-Gummel current. The fitted expression subtracts
        // equilibrium analytically, preserving reverse-bias leakage.
        let flux = |hole: bool| {
            let j = hole as usize;
            let z = potential + if hole { -edge.offset } else { edge.offset };
            let (bp, dbp) = bern(z);
            let (bm, dbm) = bern(-z);
            let (u, v, iu, iv) = if hole {
                (a.p, b.p, 2, 5)
            } else {
                (b.n, a.n, 4, 1)
            };
            let dn = self.density * x[index[iu]];
            let dp = self.density * x[index[iv]];
            let delta = bp * dn - bm * dp
                + if du.abs() < 1. {
                    -bp * u * du.exp_m1()
                } else {
                    bp * u - bm * v
                };
            let mu = edge.mobility[j];
            let (reduction, dlog) = if self.spec.fieldmob {
                self.transport.field(j, mu * self.vt / edge.dx, z)
            } else {
                (1., 0.)
            };
            let k = Q * edge.area * self.vt * mu * reduction / edge.dx;
            let mut g = [0.; 6];
            g[iu] = k * self.density * bp;
            g[iv] = -k * self.density * bm;
            g[3] = k * (dbp * (u + dn) + dbm * (v + dp) + delta * dlog) / self.vt;
            g[0] = -g[3];
            Flux {
                current: k * delta,
                d: g,
            }
        };
        let now = [flux(false), flux(true)];

        (now, index, field)
    }
    pub(crate) fn probe(&self, d: &Device, x: &[f64]) -> Vec<(usize, f64, f64)> {
        if let Some(g) = &self.spec.layout {
            return g.probe(self, d, x);
        }
        if let Some(ref plane) = self.spec.plane {
            return plane.probe(self, d, x);
        }
        let (i, sign) = if self.contact.is_some() {
            (self.edges.len() - 1, -1.)
        } else {
            (0, 1.)
        };
        let (flow, index, _) = self.transport(i, self.pins(d, i), self.pins(d, i + 1), x);
        let cap = sign * self.area * self.spec.medium.eps / self.edges[i].dx;
        index
            .into_iter()
            .enumerate()
            .filter(|&(_, node)| node != 0)
            .map(|(j, node)| {
                (
                    node,
                    sign * (flow[0].d[j] + flow[1].d[j]),
                    match j {
                        0 => cap,
                        3 => -cap,
                        _ => 0.,
                    },
                )
            })
            .collect()
    }
    pub(crate) fn load(
        &self,
        d: &Device,
        x: &[f64],
        temp: f64,
        nominal: f64,
        y: &mut Load,
    ) -> Result<(f64, f64), String> {
        if temp != self.temp || nominal != self.nominal {
            return self
                .spec
                .build(d, temp, nominal)?
                .load(d, x, temp, nominal, y);
        }
        let tr = (d.params.get("temp").copied().unwrap_or(temp) + 273.15) / (nominal + 273.15);
        if let Some(g) = &self.spec.layout {
            return Ok(g.load(self, d, x, tr, y));
        }
        if let Some(ref plane) = self.spec.plane {
            return Ok(plane.load(self, d, x, tr, y));
        }
        let mut prev: Option<([Flux; 2], [usize; 6])> = None;
        let mut terminal = 0.;
        let end = self.edges.len();
        let mut left = self.pins(d, 0);
        let mut field_l = 0.;
        for (i, edge) in self.edges.iter().enumerate() {
            let right = self.pins(d, i + 1);
            let a = self.points[i];
            let (now, index, field) = self.transport(i, left, right, x);
            let cap = self.area * self.spec.medium.eps / edge.dx;
            // Contact current includes Maxwell displacement. At any converged
            // point Poisson and continuity make this independent of the edge.
            if let Some(ref base) = self.contact {
                if i == base.index {
                    base.inject(self, d, x, y);
                }
                if i == 0 || i + 1 == end {
                    let (pin, s) = if i == 0 {
                        (d.nodes[2], 1.)
                    } else {
                        (d.nodes[0], -1.)
                    };
                    let current = now[0].current + now[1].current;
                    if i + 1 == end {
                        terminal = -current;
                    }
                    for (row, dir) in [(pin, s), (d.nodes[1], -s)] {
                        y.f[row] += dir * current;
                        y.q[row] += dir * cap * (x[left[0]] - x[right[0]]);
                        y.stamp(row, left[0], 0., dir * cap);
                        y.stamp(row, right[0], 0., -dir * cap);
                        for (j, &col) in index.iter().enumerate() {
                            y.stamp(row, col, dir * (now[0].d[j] + now[1].d[j]), 0.);
                        }
                    }
                }
            } else if i == 0 {
                terminal = now[0].current + now[1].current;
                for (pin, sign) in [(d.nodes[0], 1.), (d.nodes[1], -1.)] {
                    y.f[pin] += sign * terminal;
                    y.q[pin] += sign * self.charge(d, x);
                    for (j, &column) in index.iter().enumerate() {
                        y.stamp(
                            pin,
                            column,
                            sign * (now[0].d[j] + now[1].d[j]),
                            sign * cap
                                * match j {
                                    0 => 1.,
                                    3 => -1.,
                                    _ => 0.,
                                },
                        );
                    }
                }
            }
            for (point, pins, sign) in [(i, left, 1.), (i + 1, right, -1.)] {
                if point == 0 || point == end {
                    continue;
                }
                let row = pins[0];
                y.f[row] += sign * cap * (x[left[0]] - x[right[0]]);
                y.stamp(row, left[0], sign * cap, 0.);
                y.stamp(row, right[0], -sign * cap, 0.);
                for j in 0..2 {
                    let eq = pins[j + 1];
                    let s = if j == 0 { -sign } else { sign };
                    y.f[eq] += s * now[j].current;
                    for (l, &column) in index.iter().enumerate() {
                        y.stamp(eq, column, s * now[j].d[l], 0.);
                    }
                }
            }
            if let Some((prior, prior_index)) = prev {
                let [_, nrow, prow] = left;
                let dl = self.edges[i - 1].dx;
                let dr = edge.dx;
                let width = 0.5 * (dl + dr);
                let vol = Q * self.area * width;
                self.storage(a, left, vol, x, tr, y);
                if self.spec.avalanche {
                    let wl = dr / (dl + dr);
                    let wr = 1. - wl;
                    let e: f64 = wl * field_l + wr * field;
                    for (carrier, pref, barrier) in [(0, 7.03e5, 1.231e6), (1, 1.582e6, 2.036e6)] {
                        let j = wl * prior[carrier].current + wr * now[carrier].current;
                        if e * j <= 0. || e.abs() * 80. < barrier {
                            continue;
                        }
                        let gain = width * pref * (-barrier / e.abs()).exp();
                        let generation = gain * j.abs();
                        for eq in [nrow, prow] {
                            y.f[eq] -= generation;
                            for (wt, dx, col, flow) in [
                                (wl, dl, prior_index, prior[carrier]),
                                (wr, dr, index, now[carrier]),
                            ] {
                                let df = generation * barrier * wt / (dx * e.abs() * e);
                                y.stamp(eq, col[0], -df, 0.);
                                y.stamp(eq, col[3], df, 0.);
                                for (k, &column) in col.iter().enumerate() {
                                    y.stamp(eq, column, -gain * j.signum() * wt * flow.d[k], 0.);
                                }
                            }
                        }
                    }
                }
            }
            prev = Some((now, index));
            field_l = field;
            left = right;
        }
        Ok((terminal, self.charge(d, x)))
    }
}

#[cfg(test)]
mod tests {
    use super::{Limits, Spec, MAX};
    use std::sync::atomic::AtomicBool;
    const PN: &str = "* short silicon pn diode
vd a 0 0.7 (ac 1)
d1 a 0 diode area=100
.model diode numd level=1
+ options defa=1p
+ x.mesh n=1 loc=0
+ x.mesh n=51 loc=1.3
+ domain material=1 num=1
+ material silicon num=1
+ mobility mat=1 fieldmod=ct concmod=ct
+ doping p.type gauss char.l=.1 conc=1e20 x.h=0
+ doping n.type unif conc=1e16
+ doping n.type gauss conc=5e19 x.l=1.3 char.l=.1
+ models aval bgn srh auger concmob conctau fieldmob
+ method ac=direct
";
    fn simulate(card: &str) -> crate::Plot {
        crate::run(card, &AtomicBool::new(false))
            .unwrap()
            .0
            .remove(0)
    }
    fn check(plot: &crate::Plot, name: &str, expected: &[f64]) {
        let values = &plot.traces.iter().find(|t| t.name == name).unwrap().values;
        assert_eq!(values.len(), expected.len());
        for (x, r) in values.iter().zip(expected) {
            assert!((x / r - 1.).abs() < 0.001, "{name}: {x} vs {r}");
        }
    }
    #[test]
    fn ngspice47_carrier_transport() {
        for (v, t, i) in [
            (0.7, 27., -5.389310950233727e-6),
            (0.7, 75., -8.952434887450102e-5),
            (-1., 27., 1.1259656794206255e-15),
        ] {
            let deck =
                PN.replace("0.7 (ac", &format!("{v} (ac")) + &format!(".temp {t}\n.op\n.end");
            check(&simulate(&deck), "i(vd)", &[i]);
        }
    }
    #[test]
    fn ngspice47_admittance_includes_displacement() {
        let p = simulate(&format!(
            "{PN}.ac dec 1 1meg 1g\n.options savecurrents\n.save i(vd) i(d1)\n.end"
        ));
        let y = [
            (0.00020768138400156745f64, 1.1296244244790654e-05),
            (0.00020841726230121517, 0.00011295676388839173),
            (0.00028155919544079784, 0.0011239244602094078),
            (0.004859628530258657, 0.007765949575838429),
        ];
        let magnitude = y.map(|(g, b)| g.hypot(b));
        check(&p, "i(vd)", &magnitude);
        check(&p, "i(d1)", &magnitude);
        check(&p, "phase(i(d1))", &y.map(|(g, b)| b.atan2(g).to_degrees()));
    }
    #[test]
    fn ngspice47_reverse_recovery() {
        let deck = PN
            .replace(
                "vd a 0 0.7 (ac 1)",
                "vd x 0 0.7 (pwl 0 3 100p 3 110p -6)\nr x a 1k",
            )
            .replace("1e20", "3e20")
            + ".tran 5p 200p\n.end";
        let p = simulate(&deck);
        let trace = &p.traces.iter().find(|t| t.name == "i(vd)").unwrap().values;
        assert!(trace[0] < 0.);
        assert!((trace.last().unwrap() / 0.006821052570328045 - 1.).abs() < 0.001);
    }
    const GAAS: &str = "Transport check
v1 a 0 .1 ac 1
d1 a 0 m area=1
.model m numd level=1
+ options resistor defa=1p
+ x.mesh loc=0 num=1
+ x.mesh loc=1 num=11
+ domain num=1 material=1
+ material num=1 gaas
+ doping unif n.type conc=2.5e16
+ models fieldmob srh auger conctau
+ method ac=direct
";
    #[test]
    fn ngspice47_transferred_electrons() {
        // Rising and falling branches, symmetric reverse field, hole transport,
        // then combined temperature and concentration dependence.
        for (bias, kind, model, temp, current) in [
            (".1", "n", "", 27, -0.00020051083474916445),
            (".42", "n", "", 27, -0.0006249545981149011),
            (".8", "n", "", 27, -0.0004379197257078379),
            ("-.8", "n", "", 27, 0.00043791972570783784),
            (".8", "p", "concmob", 27, -0.00010513762641351883),
            (".1", "n", "concmob tempmob", 85, -0.00011395418516056559),
        ] {
            let card = GAAS
                .replace("0 .1 ac", &format!("0 {bias} ac"))
                .replace("n.type", &format!("{kind}.type"))
                .replace("conctau", &format!("conctau {model}"));
            let plot = simulate(&format!("{card}.temp {temp}\n.op\n.end"));
            check(&plot, "i(v1)", &[current]);
        }
    }
    #[test]
    fn ngspice47_negative_differential_conductance() {
        for (extra, susceptance) in [
            ("", -6.063814175364617e-7),
            ("epsilon=12.6", -7.009546661430628e-7),
        ] {
            let card = GAAS
                .replace("0 .1 ac", "0 .6 ac")
                .replace("gaas", &format!("gaas {extra}"));
            let plot = simulate(&(card + ".ac lin 1 1g 1g\n.end"));
            let conductance = 0.0006250774694003998f64;
            check(&plot, "i(v1)", &[conductance.hypot(susceptance)]);
            check(
                &plot,
                "phase(i(v1))",
                &[susceptance.atan2(conductance).to_degrees()],
            );
        }
    }
    #[test]
    fn ngspice47_nonuniform_gaas() {
        let card = PN
            .replace("silicon", "gaas")
            .replace("0.7 (ac 1)", "1 ac 1")
            .replace("+ mobility mat=1 fieldmod=ct concmod=ct", "")
            .replace("models aval", "models");
        for (t, i) in [(27, -1.6650856878007792e-8), (75, -3.035785027736241e-7)] {
            check(
                &simulate(&format!("{card}.temp {t}\n.op\n.end")),
                "i(vd)",
                &[i],
            );
        }
        let custom=card.replace("gaas num=1","gaas num=1 epsilon=12.1 eg=1.38 tn=50n tp=40n cn=1e-31 cp=2e-31 nsrhn=1e17 nsrhp=2e17")
                       .replace("n=51","n=81");
        check(
            &simulate(&(custom + ".op\n.end")),
            "i(vd)",
            &[-1.316810592337946e-7],
        );
    }

    #[test]
    fn invalid_or_unsupported_mesh_is_rejected() {
        for deck in [
            PN.replace("n=51", "n=1"),
            PN.replace("n=51", "n=99999999"),
            PN.replace("silicon", "silicon gaas"),
            PN.replace("silicon", "gaas epsilon=-1"),
            PN.replace("level=1", "level=2"),
            PN.replace("gauss char.l=.1", "file=foo"),
        ] {
            assert!(crate::run(&(deck + ".op\n.end"), &AtomicBool::new(false)).is_err());
        }
    }

    const MESH_TEST: &str = "level=1 x.mesh n=1 loc=0 {x} domain material={id} num={id} \
        material silicon num={id} mobility mat={id} fieldmod=ct concmod=ct \
        doping n.type unif conc=1e16";
    fn mesh_body(x: &str, id: usize) -> String {
        MESH_TEST.replace("{x}", x).replace("{id}", &id.to_string())
    }
    fn parse_both(text: &str) -> (Result<Spec, String>, Result<Spec, String>) {
        (
            Spec::parse_with(text, "numd", Limits::Bounded),
            Spec::parse_with(text, "numd", Limits::Unbounded),
        )
    }
    #[test]
    fn a_uniform_mesh_past_the_bounded_ceiling_parses_only_unbounded() {
        let (bounded, open) = parse_both(&mesh_body("x.mesh n=2000 loc=1.3", 1));
        assert!(bounded.is_err());
        let open = open.unwrap();
        assert_eq!(open.points.len(), 2000);
        assert_eq!(open.unknowns(), 3 * 1998);
        assert_eq!(open.points[1999], 1.3);
    }
    #[test]
    fn a_graded_mesh_past_the_bounded_ceiling_parses_only_unbounded() {
        let text = mesh_body("x.mesh wid=10 h.s=.0001 h.m=.004 r=1.2", 1);
        let (bounded, open) = parse_both(&text);
        assert!(bounded.is_err());
        let open = open.unwrap();
        assert!(open.points.len() > MAX);
        assert_eq!(open.points[0], 0.);
        assert_eq!(*open.points.last().unwrap(), 10.);
        assert!(open.points.windows(2).all(|w| w[0] < w[1]));
    }
    #[test]
    fn material_and_domain_numbers_past_the_bounded_ceiling_parse_only_unbounded() {
        let (bounded, open) = parse_both(&mesh_body("x.mesh n=11 loc=1.3", MAX + 1));
        assert!(bounded.is_err());
        assert_eq!(open.unwrap().points.len(), 11);
        let (bounded, open) = parse_both(&mesh_body("x.mesh n=11 loc=1.3", MAX));
        assert!(bounded.is_ok() && open.is_ok());
    }
    #[test]
    fn unbounded_meshes_still_reject_unrepresentable_counts() {
        for n in ["0", "1.5", "-3", "1e30", "inf", "nan"] {
            let text = mesh_body(&format!("x.mesh n={n} loc=1.3"), 1);
            assert!(parse_both(&text).1.is_err(), "n={n}");
        }
        // The interval between the two ends is not a finite number.
        let text = mesh_body("x.mesh n=3 loc=1.7e308", 1).replace("loc=0", "loc=-1.7e308");
        assert!(parse_both(&text).1.is_err());
        // Three nodes are required. Two finite intervals avoid overflowing the span.
        let text = mesh_body("x.mesh n=2 loc=0 x.mesh n=3 loc=1.7e308", 1).replacen(
            "loc=0",
            "loc=-1.7e308",
            1,
        );
        assert!(parse_both(&text).1.is_ok());
    }
    #[test]
    fn a_mesh_too_large_to_allocate_is_an_error_not_an_abort() {
        let text = mesh_body("x.mesh n=1e15 loc=1.3", 1);
        assert!(parse_both(&text).1.is_err());
        assert!(super::filled(usize::MAX / 2, 0_u64).is_err());
        assert!(super::grid_size(usize::MAX, 2).is_err());
    }
    const PLANE_TEST: &str = "level=2 x.mesh n=1 loc=0 x.mesh n={n} loc=1 \
        y.mesh n=1 loc=0 y.mesh n={n} loc=1 domain num=1 material=1 \
        material silicon num=1 mobility mat=1 fieldmod=ct concmod=ct \
        doping n.type unif conc=1e16 electrode num=1 x.l=0 x.h=0 \
        electrode num=2 x.l=1 x.h=1";
    #[test]
    fn a_plane_past_the_bounded_ceiling_parses_only_unbounded() {
        let (bounded, open) = parse_both(&PLANE_TEST.replace("{n}", "40"));
        assert!(bounded.is_err());
        // 1600 nodes, 80 of them on the two contacts.
        assert_eq!(open.unwrap().unknowns(), 3 * 1520);
        let (bounded, open) = parse_both(&PLANE_TEST.replace("{n}", "20"));
        assert_eq!(bounded.unwrap().unknowns(), open.unwrap().unknowns());
    }
}
