//! Three-terminal Parker-Skellern JFET (J level 2), Statz GaAs MESFET
//! (Z level 1) and MESA (Z levels 2 through 4). Device currents and internal
//! relaxation states use forward-mode derivatives in the local voltage basis.
use super::*;
const GAAS: f64 = 12.244 * 8.85418e-12;

macro_rules! params{
    ($($key:literal $(= $alias:literal)?),*)=>{&[("level",&[]),("vto",&["vt0"]),("lambda",&[]),("rd",&[]),("rs",&[]),("beta",&[]),("n",&[]),$(($key,&[$($alias)?]),)*]};
}
const PS: Table = &[
    ("level", &[]),
    ("vto", &["vt0"]),
    ("lambda", &[]),
    ("rd", &[]),
    ("rs", &[]),
    ("beta", &[]),
    ("n", &[]),
    ("pb", &["vbi"]),
    ("cgs", &[]),
    ("cgd", &[]),
    ("cds", &[]),
    ("fc", &[]),
    ("is", &[]),
    ("kf", &[]),
    ("af", &[]),
    ("tnom", &[]),
    ("acgam", &[]),
    ("delta", &[]),
    ("hfeta", &[]),
    ("hfe1", &[]),
    ("hfe2", &[]),
    ("hfg1", &[]),
    ("hfg2", &[]),
    ("hfgam", &[]),
    ("lfgam", &[]),
    ("lfg1", &[]),
    ("lfg2", &[]),
    ("mvst", &[]),
    ("mxi", &[]),
    ("ibd", &[]),
    ("p", &[]),
    ("q", &[]),
    ("taud", &[]),
    ("taug", &[]),
    ("vbd", &[]),
    ("ver", &[]),
    ("vst", &[]),
    ("xc", &[]),
    ("xi", &[]),
    ("z", &[]),
];
const MES: Table = params!("b", "alpha", "pb", "cgs", "cgd", "is", "fc", "kf", "af");
const MESA: Table = params!(
    "lambdahf",
    "vs",
    "rg",
    "ri",
    "rf",
    "rdi",
    "rsi",
    "phib",
    "phib1" = "tphib",
    "astar",
    "ggr",
    "del",
    "xchi" = "tggr",
    "eta",
    "m",
    "mc",
    "alpha",
    "sigma0",
    "vsigmat",
    "vsigma",
    "mu",
    "theta",
    "mu1",
    "mu2",
    "d",
    "nd",
    "du",
    "ndu",
    "th",
    "ndelta",
    "delta",
    "tc",
    "tvto" = "alphat",
    "tlambda",
    "teta0",
    "teta1",
    "tmu",
    "xtm0",
    "xtm1",
    "xtm2",
    "ks",
    "vsg",
    "tf",
    "flo",
    "delfo",
    "ag",
    "rtc1",
    "rtc2",
    "zeta",
    "nmax",
    "gamma",
    "epsi",
    "cas",
    "cbs"
);
/// Model keys of a FET family read here, and the ngspice keys it refuses.
pub(super) fn model_keys(kind: &str, level: f64) -> Option<(Table, &'static [&'static str])> {
    match level {
        2. if kind.ends_with("jf") => Some((PS, &["type", "njf", "pjf"])),
        _ if kind.ends_with("jf") => None,
        1. => Some((MES, &["type", "nmf", "pmf"])),
        2. | 3. | 4. => Some((MESA, &["type", "nmf", "pmf"])),
        _ => None,
    }
}
#[derive(Clone, Copy, PartialEq)]
enum Model {
    Ps,
    Mes,
    Mesa(i64),
}
pub(crate) fn gate_history(d: &Device) -> bool {
    d.name.starts_with('z') || d.name.starts_with('j') && d.model.params.get("level") == Some(&2.)
}
pub(super) struct Fet {
    history: Option<Meyer>,
    model: Model,
    p: Pm,
    ty: f64,
    area: f64,
    gmin: f64,
    mult: f64,
    t: f64,
    td: f64,
    nom: f64,
    width: f64,
    length: f64,
    dp: usize,
    gp: usize,
    sp: usize,
    dc: usize,
    sc: usize,
    branches: Vec<(usize, usize, f64)>,
    traps: Option<(usize, usize)>,
    power: Option<usize>,
    pb: f64,
    cgs: f64,
    cgd: f64,
    isat: f64,
}
impl Fet {
    pub(super) fn iteration(&self) -> Option<super::limit::zfet::Channel> {
        if self.model != Model::Mes {
            return None;
        }
        let vt = KOQ * REFTEMP;
        Some(super::limit::zfet::Channel {
            nodes: [self.dp, self.gp, self.sp],
            ty: self.ty,
            mult: self.mult,
            threshold: self.p.or("vto", -2.),
            junction: Some((vt, super::limit::critical(vt, self.isat))),
            contacts: None,
        })
    }

    pub(super) fn signal_nodes(&self) -> [(usize, &'static str); 5] {
        [
            (self.dp, "drain"),
            (self.gp, "gate"),
            (self.sp, "source"),
            (self.sc, "gs"),
            (self.dc, "gd"),
        ]
    }
}

fn phi_offset(t: f64) -> f64 {
    let eg = 1.16 - 7.02e-4 * t * t / (t + 1108.);
    eg - 1.1150877 * t / REFTEMP - 3. * KOQ * t * (t / REFTEMP).ln()
}
pub(super) fn build(
    d: &Device,
    temp: f64,
    tnom: f64,
    label: &str,
    n: bool,
    ps: bool,
) -> Result<Core, String> {
    need(d.nodes.len() - d.internal == 3, || {
        format!("{label}: expected three terminals")
    })?;
    let level = d
        .model
        .params
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("level"))
        .map_or(1., |(_, v)| *v);
    let (model, table) = if ps {
        (Model::Ps, PS)
    } else {
        match level {
            1. => (Model::Mes, MES),
            2. | 3. | 4. => (Model::Mesa(level as i64), MESA),
            _ => return Err(format!("{label}: unsupported MESFET level {level}")),
        }
    };
    let mesa = matches!(model, Model::Mesa(_));
    let p = Pm::parse(&d.model.params, table, &[], label)?;
    let inst: Table = if mesa {
        &[
            ("l", &[]),
            ("w", &[]),
            ("m", &[]),
            ("td", &[]),
            ("ts", &[]),
            ("dtemp", &[]),
            ("icvds", &[]),
            ("icvgs", &[]),
        ]
    } else {
        &[
            ("area", &[]),
            ("off", &[]),
            ("m", &[]),
            ("temp", &[]),
            ("dtemp", &[]),
            ("icvds", &[]),
            ("icvgs", &[]),
        ]
    };
    let ip = Pm::parse(&d.params, inst, &[], label)?;
    let nom = nominal_kelvin(&p, tnom, label)?;
    let area = ip.or("area", 1.);
    let mult = ip.or("m", 1.);
    let width = ip.or("w", 20e-6);
    let length = ip.or("l", 1e-6);
    let ambient = instance_kelvin(&ip, temp, label)?;
    let t = ip.or("ts", ambient - CTOK) + CTOK;
    let td = ip.or("td", ambient - CTOK) + CTOK;
    need(
        area > 0. && mult > 0. && width > 0. && length > 0. && t > 1. && td > 1.,
        || format!("{label}: invalid device size or temperature"),
    )?;
    let mut pb = p.or("pb", 1.);
    let mut factor = 1.;
    let mut isat = p.or("is", 1e-14);
    if ps {
        let reference = (pb - phi_offset(nom)) * REFTEMP / nom;
        let adjusted = reference * t / REFTEMP + phi_offset(t);
        let f = |u: f64, v: f64| 1. + 0.5 * (4e-4 * (u - REFTEMP) - (v - reference) / reference);
        factor = f(t, adjusted) / f(nom, pb);
        pb = adjusted;
        isat *= ((t / nom - 1.) * 1.11 / (KOQ * t)).exp();
        need(
            pb > p.or("vto", -2.)
                && p.or("vbd", 1.) > 0.
                && p.or("xi", 1000.) > 0.
                && p.or("q", 2.) > 0.
                && p.or("p", 2.) > 0.
                && p.or("z", 1.) >= 0.,
            || format!("{label}: invalid JFET2 threshold or saturation parameters"),
        )?;
    }
    need(pb > 0. && p.or("n", 1.) > 0., || {
        format!("{label}: invalid gate potential or ideality")
    })?;
    if model == Model::Mes {
        need(p.or("alpha", 2.) > 0., || {
            format!("{label}: alpha must be positive")
        })?;
    }
    if mesa {
        for name in [
            "d", "du", "th", "nd", "ndu", "ndelta", "vsigma", "mc", "m", "gamma", "eta", "mu",
            "vs", "epsi", "nmax", "cas", "cbs",
        ] {
            need(p.or(name, 1.) > 0., || {
                format!("{label}: {name} must be positive")
            })?;
        }
    }
    let cgs = p.or("cgs", 0.) * factor;
    let cgd = p.or("cgd", 0.) * factor;
    let mut owner = vec![0, 1, 2];
    let mut branches = vec![];
    let mut add = |base: usize, key: &str, temp: f64| -> Result<usize, String> {
        let r = p.or(key, 0.);
        if r == 0. {
            return Ok(base);
        }
        let dt = temp - nom;
        let r = r * (1. + dt * (p.or("rtc1", 0.) + dt * p.or("rtc2", 0.)));
        need(r > 0., || format!("{label}: invalid resistance {key}"))?;
        let j = owner.len();
        owner.push(owner[base]);
        branches.push((base, j, 1. / r));
        Ok(j)
    };
    let dp = add(0, "rd", td)?;
    let gp = add(1, "rg", t)?;
    let sp = add(2, "rs", t)?;
    let dc = add(dp, "rf", td)?;
    let sc = add(sp, "ri", t)?;
    let traps = (p.or("taug", 0.) > 0.).then(|| {
        let j = owner.len();
        owner.extend([1, 1]);
        (j, j + 1)
    });
    let power = (p.or("taud", 0.) > 0. && p.or("delta", 0.) != 0.).then(|| {
        owner.push(2);
        owner.len() - 1
    });
    let fet = Fet {
        history: d.meyer_state.as_deref().copied(),
        gmin: d.gmin / mult,
        model,
        p,
        ty: if n || mesa { 1. } else { -1. },
        area,
        mult,
        t,
        td,
        nom,
        width,
        length,
        dp,
        gp,
        sp,
        dc,
        sc,
        branches,
        traps,
        power,
        pb,
        cgs,
        cgd,
        isat,
    };
    Ok(Core {
        gmin: d.gmin,
        kind: Kind::Fet(Box::new(fet)),
        nt: 3,
        ni: owner.len() - 3,
        owner,
        label: label.into(),
    })
}

fn limited_exp(z: D) -> D {
    if z.v <= -10. {
        D::c(0.)
    } else if z.v >= 40. {
        (z - 39.) * 40f64.exp()
    } else {
        z.exp()
    }
}

impl Fet {
    fn gate(&self, u: D, t: f64) -> D {
        let p = &self.p;
        let vt = KOQ * t;
        let i = match self.model {
            Model::Ps => {
                self.isat * (limited_exp(u / (vt * p.or("n", 1.))) - 1.)
                    - p.or("ibd", 0.) * (limited_exp(-u / p.or("vbd", 1.)) - 1.)
            }
            Model::Mes => {
                let v = KOQ * REFTEMP;
                if u.v <= -3. * v {
                    -self.isat * (1. + (3. * v / (E * u)).powf(3.))
                } else {
                    self.isat * ((u / v).lexp() - 1.)
                }
            }
            Model::Mesa(_) => {
                let dt = self.t - self.nom;
                let barrier = p.or("phib", 0.5) - p.or("phib1", 0.) * dt;
                let leakage = p.or("ggr", 40.) * (p.or("xchi", 0.033) * dt).exp();
                let sat = 0.5 * p.or("astar", 4e4) * t * t * (-barrier / vt).exp();
                self.length
                    * self.width
                    * (sat * ((u / (vt * p.or("n", 1.))).lexp() - 1.)
                        + leakage * u * (-u * p.or("del", 0.04) / vt).lexp())
            }
        };
        // The shunt belongs to the instance, not to each unit of junction area.
        i + u * (self.gmin / self.area)
    }
    /// Channel current before thermal feedback in the positive Vds frame.
    fn ps(&self, gs: D, ds: D, ts: D, td: D) -> D {
        let p = &self.p;
        let threshold = p.or("vto", -2.);
        let lf = p.or("lfgam", 0.);
        let slow = lf - p.or("lfg1", 0.) * ts + p.or("lfg2", 0.) * td;
        let source = p.or("hfeta", 0.) - p.or("hfe1", 0.) * td + p.or("hfe2", 0.) * ts;
        let drain = p.or("hfgam", lf) - p.or("hfg1", 0.) * ts + p.or("hfg2", 0.) * td;
        let over = gs - threshold - slow * td + source * (ts - gs) + drain * (td - gs + ds);
        let width = p.or("vst", 0.) * (1. + p.or("mvst", 0.) * ds);
        if over.v <= -10. * width.v {
            return D::c(0.);
        }
        let u = if width.v <= 0. || over.v > 40. * width.v {
            over
        } else {
            width * (1. + (over / width).exp()).ln()
        };
        let (a, b) = (p.or("p", 2.), p.or("q", 2.));
        let phi = self.pb - threshold;
        let xi = p.or("xi", 1000.);
        let sat = u / (1. + u / (p.or("mxi", 0.) * u + xi * phi));
        let z = p.or("z", 1.);
        let x = ds * (a / b) * (u / phi).powf(a - b) * (1. + z).sqrt();
        let smooth = |y: D| (y.sq() + z * sat.sq()).maxf(1e-60).sqrt();
        let drop = 0.5 * (smooth(x + sat) - smooth(x - sat));
        p.or("beta", 1e-4)
            * (1. + p.or("lambda", 0.) * ds)
            * (u.powf(b) - (u - drop).maxf(1e-30).powf(b))
    }
    fn statz(&self, gs: D, ds: D) -> D {
        let p = &self.p;
        let v = (gs - p.or("vto", -2.)).maxf(0.);
        let x = (1. - ds * p.or("alpha", 2.) / 3.).maxf(0.);
        p.or("beta", 0.0025) * v.sq() * (1. + p.or("lambda", 0.) * ds) * (1. - x * x * x)
            / (1. + p.or("b", 0.3) * v)
    }

    /// Total gate charge as a function of the two independent junction
    /// voltages. Its gradient gives the two AC branch capacitances.
    fn gate_charge(&self, gs: D, gd: D) -> D {
        let p = &self.p;
        let threshold = p.or("vto", -2.);
        let xi = p.or("xi", 1000.);
        let ps = self.model == Model::Ps;
        let round = if ps {
            0.5 * (self.pb - threshold) * xi / (xi + 1.)
        } else {
            1. / p.or("alpha", 2.)
        };
        let gap = ((gs - gd).sq() + round * round).sqrt();
        let effective = (gs + gd + gap) * 0.5 + p.or("acgam", 0.) * (gs - gd);
        let a = (1. - p.or("xc", 0.)) * (effective - threshold);
        let u = effective + 0.5 * ((a.sq() + 0.04).sqrt() - a);
        let max = if ps {
            self.pb * p.or("fc", 0.5).min(0.95)
        } else {
            0.5f64.min(self.pb * 0.99)
        };
        let excess = (u - max).maxf(0.);
        let root = (1. - u.minf(max) / self.pb).sqrt();
        let extra = if ps {
            excess.sq() / (4. * (self.pb - max))
        } else {
            D::c(0.)
        };
        self.cgs * (2. * self.pb * (1. - root) + (excess + extra) / (1. - max / self.pb).sqrt())
            + self.cgd * (effective - gap)
    }
}

impl Fet {
    /// MESA: obtain sheet charge and its limiting high-field current for
    /// each layer structure, then apply the common drain knee and partition.
    fn mesa(&self, level: i64, gs: D, ds: D, source: D) -> (D, f64, f64, [f64; 2]) {
        let p = &self.p;
        let (w, l) = (self.width, self.length);
        let (t, vt) = (self.t, self.t * KOQ);
        let dt = t - self.nom;
        let eta =
            p.or("eta", 1.73) * (1. + t / (p.or("teta0", f64::MAX) + CTOK)) + p.or("teta1", 0.) / t;
        let swing = eta * vt;
        let lambda = p.or("lambda", 0.045) * (1. - t / (p.or("tlambda", f64::MAX) + CTOK));
        let threshold = p.or("vto", -1.26) - p.or("tvto", 0.) * dt
            + p.or("ks", 0.) * (source - p.or("vsg", 0.));
        let over = gs - threshold;
        let sigma = p.or("sigma0", 0.081)
            / (1. + ((over - p.or("vsigmat", 1.01)) / p.or("vsigma", 0.1)).lexp());
        let u = over + sigma * ds;
        let vt2 = if level == 4 { 2. * vt } else { vt };
        let x = u - vt2;
        let width = vt2 * p.or("delta", 5.);
        let effective = 0.5 * (u + vt2 + (x.sq() + width * width).sqrt());
        let d = p.or("d", 120e-9);
        let du = p.or("du", 35e-9);
        let th = p.or("th", 10e-9);
        let eps = if level == 4 { p.or("epsi", GAAS) } else { GAAS };
        let fringe = 0.5 * eps * w;
        let depth = match level {
            3 => du,
            4 => 2. * d,
            _ => d,
        };
        let n0 = eps * swing / (Q * depth);
        let temp_mult = |temp: f64| {
            1. + (temp - self.nom) * (p.or("rtc1", 0.) + p.or("rtc2", 0.) * (temp - self.nom))
        };
        let rs = p.or("rsi", 0.) * temp_mult(t);
        let rd = p.or("rdi", 0.) * temp_mult(self.td);
        let velocity = p.or("vs", 1.5e5);
        let ratio = t / (p.or("tmu", 27.) + CTOK);
        let mut mobility = p.or("mu", 0.23) * ratio.powf(p.or("xtm0", 0.));
        let phonon = p.or("mu1", 0.) * ratio.powf(-p.or("xtm1", 0.))
            + p.or("mu2", 0.) * ratio.powf(-p.or("xtm2", 0.));
        if phonon > 0. {
            mobility = mobility * phonon / (mobility + phonon);
        }
        let conductance = Q * w / l;
        let population = (u / swing).lexp();
        if population.v < 1e-45 {
            return (D::c(0.), fringe, fringe, [0.; 2]);
        }
        let (g0, limit, cgc) = if level == 4 {
            let max = p.or("nmax", 2e16);
            let exponent = p.or("gamma", 3.);
            let density = 2. * n0 * (1. + 0.5 * population).ln();
            let norm = 1. + (density / max).powf(exponent);
            let gm = conductance * mobility * density;
            let field = effective * mobility / (velocity * l);
            let ids = gm * effective / (1. + gm * rs + (1. + 2. * gm * rs + field.sq()).sqrt());
            let sat =
                ids / (1. + (ids / (Q * max * velocity * w)).powf(exponent)).powf(1. / exponent);
            let c = w * l
                / (d / (p.or("cas", 1.) * eps) + swing / (p.or("cbs", 1.) * Q * n0 * population.v))
                / norm.v.powf(1. + 1. / exponent);
            (gm / norm.powf(1. / exponent), sat, c)
        } else {
            let (g0, cap, beta, sub) = if level == 2 {
                let nd = p.or("nd", 2e23);
                let pinch = Q * nd * d * d / (2. * GAAS);
                let mu = mobility + p.or("theta", 0.) * u;
                let beta = 2. * eps * velocity * p.or("zeta", 1.) * w
                    / d
                    / (pinch + 3. * velocity * l / mu);
                let sheet = nd * d * (1. - (1. - effective / pinch).maxf(1e-30).sqrt());
                let density = sheet * n0 * population / (sheet + n0 * population);
                let cap = w * l * eps / d / ((1. - u.v / pinch).max(0.).sqrt() + 1. / population.v);
                (
                    conductance * mu * density,
                    cap,
                    beta,
                    conductance * n0 * vt * mu * population,
                )
            } else {
                let ndu = p.or("ndu", 1e22);
                let ndelta = p.or("ndelta", 6e24);
                let upper = Q * ndu * du * du / (2. * eps);
                let lower = Q * ndelta * th * (2. * du + th) / (2. * eps);
                let (sheet, r) = if u.v > lower {
                    let r = ((upper + lower - effective) / upper).maxf(1e-30).sqrt();
                    (
                        ndelta * th + ndu * du * (1. - r),
                        if effective.v >= upper + lower {
                            1.
                        } else {
                            r.v
                        },
                    )
                } else if effective.v > lower {
                    (D::c(ndelta * (th - du)), 1.)
                } else {
                    let r = (1. + (ndu / ndelta) * (lower - effective) / upper).sqrt();
                    (ndelta * (th - du * (r - 1.)), r.v)
                };
                let b = eps * swing / (Q * (du + th)) * population;
                let density = sheet * b / (sheet + b);
                let cap = w * l * eps / (du * r + (du + th) / population.v);
                (
                    conductance * mobility * density,
                    cap,
                    D::c(p.or("beta", 0.0085)),
                    conductance * n0 * vt * population,
                )
            };
            let a = 2. * beta * effective;
            let strong = a * effective
                / ((1. + a * rs + (1. + 2. * a * rs).sqrt()) * (1. + p.or("tc", 0.) * effective));
            (g0, strong * sub / (strong + sub), cap)
        };
        if g0.v <= 1e-38 || limit.v <= 0. {
            return (D::c(0.), fringe, fringe, [0.; 2]);
        }
        let g = g0 / (1. + g0 * (rs + rd));
        let sat = limit / g;
        let exponent = D::c(p.or("m", 2.5))
            + if level == 2 {
                p.or("alpha", 0.) * effective
            } else {
                D::c(0.)
            };
        let normalized = (ds / sat).maxf(1e-30);
        let knee = ((1. + (normalized.ln() * exponent).lexp()).ln() / exponent).lexp();
        let current = g * ds * (1. + lambda * ds) / knee;
        let mc = p.or("mc", 3.);
        let ratio = normalized.v / (1. + normalized.v.powf(mc)).powf(1. / mc);
        let cap = |a: f64| fringe + (2. / 3.) * cgc * (1. - (a / (2. - ratio)).powi(2));
        // MESA's frequency-dependent lambda modifies the explicit
        // conductance terms. The saturation-voltage derivative stays
        // at its bias value. For AC the gate is independent variable 0.
        let slopes = [g.g[0] * ds.v * ds.v / knee.v, 2. * g.v * ds.v / knee.v];
        (current, cap(1. - ratio), cap(1.), slopes)
    }

    pub(super) fn eval(&self, v: &[D], lam: f64, noise: bool, next: Option<&mut Meyer>) -> Out {
        let mut i = vec![D::c(0.); v.len()];
        let mut q = i.clone();
        let mut src = vec![];
        let p = &self.p;
        let (d, g, s) = (self.dp, self.gp, self.sp);
        let ty = self.ty;
        let scale = self.area * self.mult;
        let gs = (v[g] - v[s]) * ty;
        let gd = (v[g] - v[d]) * ty;
        let reverse = gs.v < gd.v;
        let (gate, ds, sign) = if reverse {
            (gd, gd - gs, -1.)
        } else {
            (gs, gs - gd, 1.)
        };
        let (ids, cs, cd) = if let Model::Mesa(level) = self.model {
            let (channel, a, b, _) = self.mesa(level, gate, ds, v[s]);
            if reverse {
                (channel, b, a)
            } else {
                (channel, a, b)
            }
        } else {
            let charge = self.gate_charge(D::var(gs.v, 0), D::var(gd.v, 1));
            let channel = if self.model == Model::Ps {
                let (ts, td) = if let Some((a, b)) = self.traps {
                    for (k, u) in [(a, gs), (b, gd)] {
                        i[k] = v[k] - u;
                        q[k] = v[k] * p.or("taug", 0.);
                    }
                    if reverse {
                        (v[b], v[a])
                    } else {
                        (v[a], v[b])
                    }
                } else {
                    (gate, gate - ds)
                };
                let raw = self.ps(gate, ds, ts, td);
                let power = if let Some(k) = self.power {
                    i[k] = v[k] - ds * raw;
                    q[k] = v[k] * p.or("taud", 0.);
                    v[k]
                } else {
                    ds * raw
                };
                raw / (1. + p.or("delta", 0.) * power)
            } else {
                self.statz(gate, ds)
            };
            (channel, charge.g[0], charge.g[1])
        };
        let stamp = |rows: &mut [D], a: usize, b: usize, x: D| {
            rows[a] = rows[a] + x * scale;
            rows[b] = rows[b] - x * scale;
        };
        let igd = self.gate(gd, self.td);
        stamp(&mut i, g, d, igd * ty);
        stamp(&mut i, g, s, self.gate(gs, self.t) * ty);
        stamp(&mut i, d, s, ids * (sign * ty));
        let mut qs = (v[g] - v[self.sc]) * cs;
        let mut qd = (v[g] - v[self.dc]) * cd;
        let track;
        if matches!(self.model, Model::Mesa(_)) {
            // MESA integrates each gate capacitance against its voltage
            // increment. Only the accepted-point callback advances state.
            let volts = [v[g] - v[self.sc], v[g] - v[self.dc]];
            let prev = self.history.unwrap_or_default();
            if let Some(last) = prev.previous {
                qs = prev.charge[0] + cs * (volts[0] - last[0]);
                qd = prev.charge[1] + cd * (volts[1] - last[1]);
            }
            if let Some(state) = next {
                state.previous = Some([volts[0].v, volts[1].v, 0.]);
                state.charge = [qs.v, qd.v, 0.];
            }
            track = [qs.v, qd.v];
        } else {
            // ngspice splits each change of the total gate charge over the two
            // junctions, along a path that starts at the last accepted point.
            // Without a history the path starts at zero bias. AC uses the
            // individual branch capacitances.
            let last = self.history.unwrap_or_default();
            let [gs1, gd1, _] = last.previous.unwrap_or_default().map(D::c);
            let total = self.gate_charge(gs, gd).v;
            let change = total - self.gate_charge(gs1, gd1).v;
            let diff = self.gate_charge(gs, gd1).v - self.gate_charge(gs1, gd).v;
            let split = [0.5 * (change + diff), 0.5 * (change - diff)];
            let charge = [last.charge[0] + split[0], last.charge[1] + split[1]];
            // ngspice starts both charges at the total. The step control sees it.
            let offset = match last.previous {
                Some(_) => last.half,
                None => [total - charge[0], total - charge[1], 0.],
            };
            qs.v = ty * charge[0];
            qd.v = ty * charge[1];
            track = [charge[0] + offset[0], charge[1] + offset[1]];
            if let Some(state) = next {
                *state = Meyer {
                    previous: Some([gs.v, gd.v, 0.]),
                    charge: [charge[0], charge[1], 0.],
                    half: offset,
                };
            }
        }
        let track = track.map(|charge| charge * self.area).to_vec();
        stamp(&mut q, g, self.sc, qs);
        stamp(&mut q, g, self.dc, qd);
        stamp(&mut q, d, s, (v[d] - v[s]) * p.or("cds", 0.));
        let white = 4. * KB * self.t * scale;
        let include = noise && !matches!(self.model, Model::Mesa(_));
        for &(a, b, conductance) in &self.branches {
            stamp(&mut i, a, b, (v[a] - v[b]) * (conductance / lam));
            if include {
                src.push(Src {
                    p: a,
                    q: b,
                    white: white * conductance / lam,
                    flick: None,
                });
            }
        }
        if include {
            src.push(Src {
                p: d,
                q: s,
                white: white * (2. / 3.) * ids.g[g].abs(),
                flick: None,
            });
            let kf = p.or("kf", 0.);
            if kf > 0. {
                let id = (self.area * (sign * ids.v - igd.v)).abs().max(1e-38);
                src.push(Src {
                    p: d,
                    q: s,
                    white: 0.,
                    flick: Some((self.mult * kf * id.powf(p.or("af", 1.)), 1.)),
                });
            }
        }
        Out { i, q, track, src }
    }
}

/// ngspice-42 has a separate MESA AC stamp. Its reverse-leakage slope uses
/// the opposite field sign. Level 4 also leaves the AC channel coefficients
/// unset. Apply those conventions only after the DC operating point has
/// converged, keeping the actual current derivatives in Newton's method.
pub(crate) fn mesa_ac(
    c: &crate::Circuit,
    x: &[f64],
    g: &mut crate::system::Load,
) -> Result<(), String> {
    for device in c.devices.iter().filter(|d| d.name.starts_with('z')) {
        let core = super::build(
            device,
            c.temp,
            c.options.get("tnom").copied().unwrap_or(27.),
        )?;
        if let Kind::Hfet(model) = &core.kind {
            model.small_signal(&device.nodes, x, g);
            continue;
        }
        let Kind::Fet(f) = core.kind else { continue };
        let Model::Mesa(level) = f.model else {
            continue;
        };
        let (dp, gp, sp) = (f.dp, f.gp, f.sp);
        let nodes = &device.nodes;
        let v: Vec<_> = nodes
            .iter()
            .enumerate()
            .map(|(i, &node)| D::var(x[node], i))
            .collect();
        let mut stamp = |a: usize, b: usize, delta: D| {
            for (j, &col) in nodes.iter().enumerate() {
                if col == 0 {
                    continue;
                }
                if nodes[a] != 0 {
                    g.stamp(nodes[a], col, delta.g[j] * f.mult, 0.);
                }
                if nodes[b] != 0 {
                    g.stamp(nodes[b], col, -delta.g[j] * f.mult, 0.);
                }
            }
        };
        let leak =
            f.p.or("ggr", 40.) * f.length * f.width * (f.p.or("xchi", 0.033) * (f.t - f.nom)).exp();
        for (end, t) in [(dp, f.td), (sp, f.t)] {
            let u = v[gp] - v[end];
            let arg = -u.v * f.p.or("del", 0.04) / (KOQ * t);
            stamp(gp, end, u * (-2. * arg * arg.exp() * leak));
        }
        if level == 4 {
            let channel = if v[dp].v >= v[sp].v {
                f.mesa(level, v[gp] - v[sp], v[dp] - v[sp], v[sp]).0
            } else {
                -f.mesa(level, v[gp] - v[dp], v[sp] - v[dp], v[sp]).0
            };
            stamp(dp, sp, -channel);
        } else if f.p.or("delfo", 0.) != 0. && f.p.has("lambdahf") {
            let tf = f.p.or("tf", c.temp) + CTOK;
            let scale = (f.t / tf).exp();
            let center = f.p.or("flo", 0.) * scale;
            let width = f.p.or("delfo", 0.) * scale;
            if !center.is_finite() || !width.is_finite() || width == 0. {
                return Err(format!("{}: invalid MESA dispersion band", device.name));
            }
            let delta = (f.p.or("lambdahf", 0.) - f.p.or("lambda", 0.045))
                * (1. - f.t / (f.p.or("tlambda", f64::MAX) + CTOK));
            let (d, s) = if v[dp].v >= v[sp].v {
                (dp, sp)
            } else {
                (sp, dp)
            };
            let gate = D::var(v[gp].v - v[s].v, 0);
            let (_, _, _, [gm, gd]) = f.mesa(level, gate, D::c(v[d].v - v[s].v), D::c(v[sp].v));
            for (ctrl, slope) in [(gp, gm), (d, gd)] {
                hfet::Dispersion::register(
                    g,
                    [nodes[d], nodes[s], nodes[ctrl]],
                    0.5 * delta * f.mult * slope,
                    center,
                    width,
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    // ngspice-42 results, with all device currents sensed at the ideal sources.
    const J: &str = "j1 d g 0 qm
.model qm njf(level=2 vto=-1.6 beta=1.2m lambda=.025 rd=4 rs=3 cgs=4p cgd=2p is=2e-14
+ p=2.1 q=1.9 z=.5 xi=2 ibd=2e-13 vbd=1.5 vst=.05 mxi=.3 lfgam=.03 delta=1.5 xc=.2 cds=1p)";
    const Z:&str="z1 d g 0 qm
.model qm nmf(level=1 vto=-1.6 beta=1.2m lambda=.025 rd=4 rs=3 cgs=4p cgd=2p is=2e-14 b=.25 alpha=2.2)";
    fn models() -> [String; 5] {
        let mesa = |level| {
            format!("z1 d g 0 qm\n.model qm nmf(level={level} vto=-1.35 lambda=.032 rd=3 rs=2 rg=5 ri=1 rf=2 rdi=1 rsi=2 mu=.22 vs=1.45e5 eta=1.8 ggr=30)")
        };
        [J.to_owned(), Z.to_owned(), mesa(2), mesa(3), mesa(4)]
    }
    fn simulate(card: &str, analysis: &str) -> crate::Plot {
        let deck=format!("RF FET\n.options reltol=1e-8 abstol=1e-15 vntol=1e-12\n{card}\nvg g 0 -.2 ac 1\n{analysis}\n.end");
        crate::run(&deck, &std::sync::atomic::AtomicBool::new(false))
            .unwrap()
            .0
            .remove(0)
    }
    fn trace<'a>(plot: &'a crate::Plot, name: &str) -> &'a [f64] {
        &plot
            .traces
            .iter()
            .find(|tr| tr.name == name)
            .unwrap()
            .values
    }
    fn check(got: f64, expected: f64) {
        assert!(
            (got - expected).abs() < 1e-15 + expected.abs() * 1e-5,
            "{got:e} vs {expected:e}"
        );
    }
    #[test]
    fn gate_charge_follows_the_bias_path() {
        // ngspice 47 with a 2 ps step. The bias path is a loop, on which the
        // charge of each junction depends on the order of the changes.
        let times = [1.15e-9, 1.25e-9, 1.5e-9, 5.3e-9, 5.5e-9, 6e-9];
        for (card, expected) in [
            (
                "z1 o g 0 fet area=2 m=3
.model fet nmf(vto=.3 beta=.4m cgs=20f cgd=10f rd=5 rs=5)",
                [3.232183, 2.950176, 2.645637, 2.557861, 2.648153, 2.955570],
            ),
            (
                "j1 o g 0 fet
.model fet njf(level=2 vto=.3 beta=2m cgs=100f cgd=50f)",
                [3.200843, 2.863384, 2.543088, 2.477534, 2.624695, 2.969388],
            ),
        ] {
            let deck = format!(
                "gate charge
vdd vdd 0 3
v1 in 0 pulse(0 2 1n .2n .2n 4n 10n)
r1 in g 1k
r2 vdd o 2k
c2 o 0 20f
{card}
.options reltol=1e-6 abstol=1e-15 vntol=1e-9
.tran 20p 6.1n 0 2p
.end"
            );
            let plot = crate::run(&deck, &std::sync::atomic::AtomicBool::new(false))
                .unwrap()
                .0
                .remove(0);
            let y = trace(&plot, "v(o)");
            for (t, want) in times.into_iter().zip(expected) {
                let i = plot.x.partition_point(|x| *x < t);
                let part = (t - plot.x[i - 1]) / (plot.x[i] - plot.x[i - 1]);
                let got = y[i - 1] + part * (y[i] - y[i - 1]);
                assert!((got - want).abs() < 2e-5, "{card}: {t:e} {got} vs {want}");
            }
        }
    }
    #[test]
    fn mesa_dispersion_and_gate_history() {
        // ngspice 47. The sweep crosses the temperature-shifted band.
        for (level, magnitudes, voltages) in [
            (
                2,
                [0.06229643469337, 0.08196049876646, 0.09656353275741],
                [0.99093046548, 0.97230399184, 0.99895095200, 0.99926551007],
            ),
            (
                3,
                [0.51239874510, 0.59176521275, 0.64016403257],
                [0.90970194213, 0.77873330123, 0.99102261231, 0.99124969476],
            ),
        ] {
            let mut deck = format!(
                "MESA gate response
vg g 0 dc .4 ac 1 pulse(.1 .6 1n .1n .1n .7n 2n)
vd v 0 1
rd v d 100
z1 d g 0 mm w=12u l=1u
.model mm nmf(level={level} vto=.1 lambda=.02 lambdahf=1.2 flo=100k delfo=20k tf=1000)"
            );
            let simulate = |deck: &str, cmd: &str| {
                crate::run(
                    &format!("{deck}\n{cmd}\n.end"),
                    &std::sync::atomic::AtomicBool::new(false),
                )
                .unwrap()
                .0
                .remove(0)
            };
            let transient = simulate(&deck, ".tran .01n 2.5n");
            let y = trace(&transient, "v(d)");
            for (t, expected) in [1.05e-9, 1.14e-9, 1.9e-9, 2.3e-9].into_iter().zip(voltages) {
                let i = transient.x.partition_point(|x| *x < t);
                let fraction = (t - transient.x[i - 1]) / (transient.x[i] - transient.x[i - 1]);
                check(y[i - 1] + fraction * (y[i] - y[i - 1]), expected);
            }
            for extra in [0, crate::sparse::CROSSOVER] {
                for i in 0..extra {
                    deck.push_str(&format!("\nr{i} n{i} 0 1k"));
                }
                let ac = simulate(&deck, ".ac lin 3 10k 250k");
                for (&got, expected) in trace(&ac, "v(d)").iter().zip(magnitudes) {
                    check(got, expected);
                }
            }
        }
    }
    #[test]
    fn forward_reverse_and_hot_gate_leakage() {
        let reference = [
            (-2.36639322883e-3, 6.46646138029e-4, 2.81469938933e-11),
            (-1.81640390194e-3, 8.11835525847e-4, 2.43812990686e-12),
            (-1.87999132109e-3, 1.18078685688e-3, 1.43630629265e-7),
            (-1.12223398172e-2, 2.65482676274e-3, 1.37163910986e-7),
            (-1.86071840931e-3, 9.42780526647e-4, 1.43650874869e-7),
        ];
        for (card, (forward, reverse, gate)) in models().iter().zip(reference) {
            let sweep = simulate(card, "vd d 0 2\n.dc vd -.2 2 .1");
            let drain = trace(&sweep, "i(vd)");
            check(drain[0], reverse);
            check(*drain.last().unwrap(), forward);
            check(
                trace(&simulate(card, "vd d 0 2\n.temp 80\n.op"), "i(vg)")[0],
                gate,
            );
        }
    }
    #[test]
    fn drain_admittance_at_ten_ghz() {
        for (card, (re, im)) in models().iter().zip([
            (0.054584032267, 0.109642968660),
            (0.050484019667, 0.102397508029),
            (-0.00231090672627, 9.21597167146e-5),
            (-0.0122056880652, 4.09043698168e-4),
            (2.93595002362e-7, 7.18791167989e-5),
        ]) {
            let plot = simulate(card, "vd d 0 2\n.ac dec 1 10k 10g");
            let r = *trace(&plot, "i(vd)").last().unwrap();
            let theta = trace(&plot, "phase(i(vd))").last().unwrap().to_radians();
            check(r * theta.cos(), re);
            check(r * theta.sin(), im);
        }
    }
    #[test]
    fn channel_noise() {
        for (card, expected) in [(J, 1.66022769241e-8), (Z, 1.43910636966e-8)] {
            let model = card.replace(')', " kf=1e-17 af=1.2)");
            let plot = simulate(
                &model,
                "vcc vcc 0 3\nrd vcc d 200\n.noise v(d) vg dec 1 1 1e7 1",
            );
            check(trace(&plot, "onoise_spectrum")[0], expected);
        }
    }
}
