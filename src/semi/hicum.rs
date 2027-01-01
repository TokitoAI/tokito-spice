//! HICUM/L2 (BJT level 8). The unknown in the integral charge-control
//! relation is total weighted hole charge. Its implicit derivative feeds
//! the same local Jacobian as the junction and series-network equations.
use super::vbic::Branches;
use super::*;

pub(super) struct Model {
    params: Params,
    temp: f64,
    nominal: f64,
    scale: f64,
    mult: f64,
    polarity: f64,
    pub(super) nodes: [usize; 5], // collector, peripheral base, emitter, intrinsic base, substrate
    heat: Option<usize>,
    nqs: Option<usize>,
    substrate: bool,
    /// Whether this is the start of a transient with `uic`.
    cold: bool,
}

/// The direction of the dual numbers that no node of a device uses. It
/// carries the distance of the nodes from the voltages that an iteration holds.
const LANE: usize = ND - 1;

/// Slots of the held junction voltages.
const BE: usize = 0;
const BC: usize = 1;
const PE: usize = 2;
const PC: usize = 3;
const SC: usize = 4;
const PB: usize = 5;

const PARAMETERS:&str="level version tnom dt c10 qp0 ich hf0 hfe hfc hjei ahjei rhjei hjci ibeis mbei ireis mrei ibeps mbep ireps mrep mcf tbhrec ibcis mbci ibcxs mbcx ibets abet tunode favl qavl kavl alfav alqav alkav rbi0 rbx fgeo fdqr0 fcrbi fqi re rcx itss msf iscs msc tsf rsu csu cjei0 vdei zei ajei cjep0 vdep zep ajep cjci0 vdci zci vptci cjcx0 vdcx zcx vptcx fbcpar fbepar cjs0 vds zs vpts cscp0 vdsp zsp vptsp t0 dt0h tbvl tef0 gtfe thcs ahc fthc rci0 vlim vces vpt aick delck tr vcbar icbar acbar cbepar cbcpar alqf alit flnqs kf af cfbe flcono kfre afre latb latl vgb alt0 kt0 zetaci alvs alces zetarbi zetarbx zetarcx zetare zetacx vge vgc vgs f1vg f2vg zetact zetabet alb dvgbe zetahjei zetavgbe flsh rth zetarth alrth cth flcomp";

pub(super) fn build(
    d: &Device,
    temp: f64,
    tnom: f64,
    label: &str,
    npn: bool,
) -> Result<Core, String> {
    let nt = d.nodes.len() - d.internal;
    let p = &d.model.params;
    let get = |k: &str, v: f64| p.get(k).copied().unwrap_or(v);
    for (key, value) in p {
        if !value.is_finite() || !PARAMETERS.split_ascii_whitespace().any(|x| x == key) {
            return Err(format!("{label}: invalid HICUM parameter {key}"));
        }
    }
    for k in ["latb", "latl", "flcono"] {
        if get(k, 0.) != 0. {
            return Err(format!("{label}: HICUM {k} is not supported"));
        }
    }
    for k in [
        "qp0", "mbei", "mrei", "mrep", "mbep", "mbci", "mbcx", "msc", "msf", "mcf", "rci0",
        "delck", "vpt", "vlim", "rhjei", "vdei", "vdep", "vdci", "vdcx", "vds", "ajei", "ajep",
    ] {
        if get(k, 1.) <= 0. {
            return Err(format!("{label}: HICUM {k} must be positive"));
        }
    }
    for k in [
        "c10", "rcx", "re", "rbx", "rbi0", "rsu", "cth", "rth", "t0", "tr", "gtfe", "thcs", "ahc",
        "ich", "aick", "kf", "kfre", "acbar", "ibets", "abet", "fcrbi", "alit", "alqf",
    ] {
        if get(k, 0.) < 0. {
            return Err(format!("{label}: HICUM {k} must be nonnegative"));
        }
    }
    for k in ["zei", "zep", "zci", "zcx", "zs", "zsp"] {
        if !(0. < get(k, 0.5) && get(k, 0.5) < 1.) {
            return Err(format!("{label}: HICUM {k} must lie between 0 and 1"));
        }
    }
    for key in ["fbepar", "fbcpar", "fthc", "fqi"] {
        if !(0.0..=1.).contains(&get(key, 0.)) {
            return Err(format!("{label}: HICUM {key} must be a fraction"));
        }
    }
    if !matches!(get("flsh", 0.), 0. | 1. | 2.) || get("fdqr0", 0.) <= -1. {
        return Err(format!(
            "{label}: invalid HICUM heating or base resistance setting"
        ));
    }
    for key in ["flnqs", "tunode"] {
        if !matches!(get(key, 0.), 0. | 1.) {
            return Err(format!("{label}: {key} must be 0 or 1"));
        }
    }
    let ip = Pm::parse(&d.params, BJT_INST, BJT_INST_UNSUPPORTED, label)?;
    let mult = ip.or("m", 1.);
    let scale = mult * ip.or("area", 1.);
    let temp = instance_kelvin(&ip, temp, label)? + get("dt", 0.);
    let nominal = get("tnom", tnom) + CTOK;
    if !(3..=4).contains(&nt)
        || mult <= 0.
        || scale <= 0.
        || !scale.is_finite()
        || nominal <= 1.
        || temp <= 1.
    {
        return Err(format!(
            "{label}: invalid HICUM terminals, area or temperature"
        ));
    }
    if nt == 3
        && ["rsu", "cjs0", "cscp0", "itss", "iscs"]
            .iter()
            .any(|k| get(k, 0.) != 0.)
    {
        return Err(format!(
            "{label}: HICUM substrate parameters require a fourth terminal"
        ));
    }
    let mut owner: Vec<_> = (0..nt).collect();
    let mut add = |k: &str, external: usize, fallback: usize| {
        if get(k, 0.) > 0. {
            owner.push(external);
            owner.len() - 1
        } else {
            fallback
        }
    };
    let c = add("rcx", 0, 0);
    let bp = add("rbx", 1, 1);
    let e = add("re", 2, 2);
    let b = add("rbi0", 1, bp);
    let s = add("rsu", 3, if nt == 4 { 3 } else { 2 });
    let heat = if matches!(get("flsh", 0.), 1. | 2.) && get("rth", 0.) > 0. {
        owner.push(2);
        Some(owner.len() - 1)
    } else {
        None
    };
    // Earlier revisions enable the transit-time network implicitly.
    let nqs = if (get("flnqs", 0.) != 0. || get("flcomp", 0.) < 2.3)
        && get("t0", 0.) > 0.
        && (get("alit", 0.333) > 0. || get("alqf", 0.167) > 0.)
    {
        let first = owner.len();
        owner.extend([2; 3]);
        Some(first)
    } else {
        None
    };
    let model = Model {
        nqs,
        params: p.clone(),
        temp,
        nominal,
        scale,
        mult,
        polarity: if npn { 1. } else { -1. },
        nodes: [c, bp, e, b, s],
        heat,
        substrate: nt == 4,
        cold: d.initial.is_some(),
    };
    Ok(Core {
        gmin: d.gmin,
        nt,
        ni: owner.len() - nt,
        owner,
        label: label.into(),
        kind: Kind::Hicum(model),
    })
}

fn positive(x: D, width: f64) -> D {
    (x + (x.sq() + width).sqrt()) * 0.5
}
fn soft(x: D) -> (D, D) {
    if x.v > 40. {
        return (x, D::c(1.));
    }
    let a = x.exp();
    ((1. + a).ln(), a / (1. + a))
}

struct Junction {
    cap: D,
    built: D,
    z: f64,
    peak: D,
    punch: f64,
}
impl Junction {
    // Integrate C(V), continuing above the forward-bias knee with the
    // peak capacitance. Punch-through reduces the reverse-bias exponent.
    fn eval(&self, u: D, vt: D) -> (D, D) {
        let Self {
            cap,
            built,
            z,
            peak,
            punch,
        } = *self;
        if cap.v <= 0. {
            return (D::c(0.), D::c(0.));
        }
        let knee = built * (1. - peak.powf(-1. / z));
        let a = (knee - u) / vt;
        let integral = |v: D, m: f64| built * (1. - (1. - v / built).powf(1. - m)) / (1. - m);
        let slope = |v: D, m: f64| (1. - v / built).powf(-m);
        if punch >= 100. {
            let h = positive(a, 1.921812);
            let v = knee - vt * h;
            let weight = h / (a.sq() + 1.921812).sqrt();
            return (
                cap * (integral(v, z) + peak * (u - v)),
                cap * (slope(v, z) * weight + peak * (1. - weight)),
            );
        }
        let (drop, f) = soft(a);
        let v = knee - vt * drop;
        let d = punch - built;
        let spread = 0.1 * d + 4. * vt;
        let (rise, r) = soft((d + v) / spread);
        let w = spread * (rise - (-(d + knee) / spread).exp()) - d;
        let m = z * 0.25;
        let ratio = (punch / built).powf(m - z);
        (
            cap * (integral(w, z) + ratio * (integral(v, m) - integral(w, m)) + peak * (u - v)),
            cap * (slope(w, z) * f * r + ratio * slope(v, m) * (1. - r) + peak * (1. - f)),
        )
    }
}

fn pair(rows: &mut [D], a: usize, b: usize, x: D) {
    rows[a] = rows[a] + x;
    rows[b] = rows[b] - x;
}

impl Model {
    pub(super) fn label_nodes(&self, name: &str, nt: usize, labels: &mut [String]) {
        // Zero base spreading resistance aliases BI to BP.
        for (pin, suffix) in self
            .nodes
            .into_iter()
            .zip(["collci", "basebp", "emitei", "basebi", "subssi"])
        {
            if pin >= nt && labels[pin - nt].is_empty() {
                labels[pin - nt] = format!("{name}#{suffix}");
            }
        }
        if let Some(heat) = self.heat {
            labels[heat - nt] = format!("{name}#dt");
        }
        if let Some(first) = self.nqs {
            for (offset, suffix) in ["xf1", "xf2", "xf"].into_iter().enumerate() {
                labels[first - nt + offset] = format!("{name}#{suffix}");
            }
        }
    }

    fn param(&self, name: &str, default: f64) -> f64 {
        self.params.get(name).copied().unwrap_or(default)
    }

    /// Whether the iteration of ngspice 47 can be followed. It has no working
    /// PNP, tests the emitter drop of a fully heated device with the wrong sign,
    /// and loses the saturation current of an older substrate transistor.
    pub(super) fn sound(&self) -> bool {
        let get = |name: &str| self.param(name, 0.);
        let modern = get("flcomp") >= 2.3;
        // Smaller resistances are left out of the dissipated power.
        let counted = |name: &str| get(name) == 0. || get(name) / self.scale >= 1e-3;
        let heating = self.heat.is_none()
            || counted("rth")
                && (get("flsh") != 2. || get("re") == 0. && counted("rcx") && counted("rbx"));
        self.polarity > 0.
            && self.param("ibeis", 1e-18) > 0.
            && (175.0..=599.).contains(&self.temp)
            && (modern || get("itss") == 0.)
            && (get("favl") <= 0. || get("qavl") > 0.)
            && heating
    }

    /// The device temperature, which saturates at 600 K.
    fn heated(&self, rise: D) -> D {
        let temp = (self.temp + rise).maxf(73.15);
        if temp.v > 599. {
            600. - (599. - temp).exp()
        } else {
            temp
        }
    }

    /// The built-in voltage `vd` of a junction at the temperature `temp`.
    fn barrier(&self, temp: D, vd: f64, gap: f64) -> D {
        let (vt, ratio) = (temp * KOQ, temp / self.nominal);
        let nominal = vd + 2. * KOQ * self.nominal * (1. - (-vd / (KOQ * self.nominal)).exp()).ln();
        let mg = 3. - self.param("f1vg", -1.02377e-4) / KOQ;
        let raw = nominal * ratio + gap * (1. - ratio) - mg * vt * ratio.ln();
        raw + 2. * vt * ((1. + (1. + 4. * (-raw / vt).lexp()).sqrt()) * 0.5).ln()
    }

    /// The thermal voltage and the saturation current that set the critical
    /// voltage of every junction, for a device warmer by `rise`. The last value is
    /// the base-collector voltage below which avalanche moves the limits.
    pub(super) fn junction(&self, rise: f64) -> (f64, f64, Option<f64>) {
        let temp = self.heated(D::c(rise));
        let gap = 0.5 * (self.param("vgb", 1.17) + self.param("vgc", 1.17));
        let breakdown = self.params.contains_key("favl").then(|| {
            let vd = self.param("vdci", 0.7);
            let built = if self.param("cjci0", 1e-20) > 0. {
                self.barrier(temp, vd, gap).v
            } else {
                vd
            };
            -3. * built
        });
        let saturation = self.scale * self.param("ibeis", 1e-18);
        (temp.v * KOQ, saturation, breakdown)
    }

    /// The branch voltages at the local voltages `x`. A transient with `uic`
    /// starts from the outer nodes, and its substrate junction from the
    /// collector voltage against the substrate, as in ngspice.
    pub(super) fn branches(&self, x: &[f64], cold: bool) -> Branches {
        let [c, bp, e, b, s] = self.nodes;
        let substrate = |pin: usize| if self.substrate { x[pin] } else { 0. };
        if cold {
            let (be, bc) = (x[1] - x[2], x[1] - x[0]);
            return Branches {
                junctions: [be, bc, be, bc, x[0] - substrate(3), 0.],
                ..Branches::default()
            };
        }
        Branches {
            junctions: [
                x[b] - x[e],
                x[b] - x[c],
                x[bp] - x[e],
                x[bp] - x[c],
                substrate(s) - x[c],
                x[bp] - x[b],
            ],
            heat: self.heat.map_or(0., |node| x[node]),
            ..Branches::default()
        }
    }

    /// The local voltages `x` with the outer voltages on the private nodes, for
    /// a transient that starts with `uic`.
    pub(super) fn cold_start(&self, x: &[f64]) -> Vec<f64> {
        let [c, bp, e, b, s] = self.nodes;
        let mut local = x.to_vec();
        local
            .iter_mut()
            .skip(if self.substrate { 4 } else { 3 })
            .for_each(|v| *v = 0.);
        for (node, outer) in [(c, 0), (bp, 1), (b, 1), (e, 2)] {
            local[node] = x[outer];
        }
        if self.substrate {
            local[s] = x[3];
        }
        local
    }

    /// The branch voltages that an operating point starts from.
    pub(super) fn starting(&self, edge: f64) -> Branches {
        Branches {
            junctions: [edge, 0., edge, 0., 0., 0.],
            ..Branches::default()
        }
    }

    /// The tangent of ngspice at the branch voltages `held`, extrapolated to
    /// the node voltages `x`, with `gmin` across every junction. At `rest` the
    /// linear branches and the delayed states are held at zero too. Also returns
    /// the currents that decide convergence, each with its change on the way to
    /// `x`.
    pub(super) fn held(
        &self,
        x: &[f64],
        held: &Branches,
        rest: bool,
        gmin: f64,
    ) -> (Out, Vec<(f64, f64)>) {
        let gmin = self.junction_gmin(gmin);
        let local = vars(x);
        let (mut out, mut tests) = self.biased(&local, 1., false, false, Some((held, rest)));
        for value in out.i.iter_mut().chain(&mut out.q) {
            value.v += std::mem::take(&mut value.g[LANE]);
        }
        let present = self.branches(x, false).junctions;
        for (slot, (current, change)) in tests.iter_mut().enumerate().take(5) {
            *current += gmin * held.junctions[slot];
            *change += gmin * (present[slot] - held.junctions[slot]);
        }
        self.shunt(&local, &mut out, gmin);
        (out, tests)
    }

    pub(super) fn junction_gmin(&self, scaled_gmin: f64) -> f64 {
        // ngspice adds CKTgmin after scaling the HICUM parameters by m.
        scaled_gmin / self.mult
    }

    pub(super) fn shunt(&self, x: &[D], out: &mut Out, gmin: f64) {
        let [c, bp, e, b, s] = self.nodes;
        for (p, n) in [(b, e), (b, c), (bp, e), (bp, c)] {
            let current = (x[p] - x[n]) * gmin;
            out.i[p] = out.i[p] + current;
            out.i[n] = out.i[n] - current;
        }
        // The substrate of a device without that terminal is ground.
        let substrate = if self.substrate { x[s] } else { D::c(0.) };
        let current = (x[c] - substrate) * gmin;
        out.i[c] = out.i[c] + current;
        if self.substrate {
            out.i[s] = out.i[s] - current;
        }
    }

    pub(super) fn eval(&self, x: &[D], lam: f64, noise: bool, ac: bool) -> Out {
        if !self.cold {
            return self.biased(x, lam, noise, ac, None).0;
        }
        let at: Vec<f64> = x.iter().map(|x| x.v).collect();
        let bias = self.branches(&at, true);
        let mut out = self.biased(x, lam, noise, ac, Some((&bias, false))).0;
        for value in out.i.iter_mut().chain(&mut out.q) {
            value.g[LANE] = 0.;
        }
        out
    }

    fn biased(
        &self,
        x: &[D],
        lam: f64,
        noise: bool,
        ac: bool,
        bias: Option<(&Branches, bool)>,
    ) -> (Out, Vec<(f64, f64)>) {
        let p = |k: &str, def: f64| self.param(k, def);
        let get = |k: &str| p(k, 0.);
        let [c, bp, e, b, s] = self.nodes;
        let sign = self.polarity;
        let a = self.scale;
        let m = self.mult;
        // A held branch keeps its voltage, with the way to the nodes apart.
        let moved = |mut u: D, to: f64| {
            u.g[LANE] = u.v - to;
            u.v = to;
            u
        };
        let hold = |u: D, slot: usize| match bias {
            Some((held, _)) => moved(u, held.junctions[slot]),
            None => u,
        };
        let free = |u: D| match bias {
            Some((_, true)) => moved(u, 0.),
            _ => u,
        };
        // ngspice integrates a charge along its own branch alone.
        let along = |charge: D, slope: f64, u: D| match bias {
            Some(_) => D {
                v: charge.v,
                g: u.g.map(|g| slope * g),
            },
            None => charge,
        };
        let rise = self.heat.map_or(D::c(0.), |i| match bias {
            Some((held, _)) => moved(x[i], held.heat),
            None => x[i],
        });
        let temp = self.heated(rise);
        let vt = temp * KOQ;
        let dt = temp - self.nominal;
        let ratio = temp / self.nominal;
        let log = ratio.ln();
        let inv = (ratio - 1.) / vt;
        let modern = get("flcomp") >= 2.3;
        let (gb, ge, gc, gs) = (
            p("vgb", 1.17),
            p("vge", 1.17),
            p("vgc", 1.17),
            p("vgs", 1.17),
        );
        let mg = 3. - p("f1vg", -1.02377e-4) / KOQ;
        let scale = |z: f64, g: f64| (z * log + g * inv).lexp();
        let junction = |id: &str, c0: f64, vd: f64, z: f64, gap: f64, emitter: bool| {
            let vd = p(&format!("vd{id}"), vd);
            let z = p(&format!("z{id}"), z);
            let cap = p(&format!("cj{id}0"), c0);
            let built = if cap == 0. {
                D::c(vd)
            } else {
                self.barrier(temp, vd, gap)
            };
            let peak = if emitter {
                p(&format!("aj{id}"), 2.5) * built / vd
            } else {
                D::c(2.4)
            };
            Junction {
                cap: cap * (vd / built).powf(z),
                built,
                z,
                peak,
                punch: p(&format!("vpt{id}"), 100.),
            }
        };
        let mut be_j = junction("ei", 1e-20, 0.9, 0.5, (gb + ge) * 0.5, true);
        be_j.cap = be_j.cap * a;
        let mut bc_j = junction("ci", 1e-20, 0.7, 0.4, (gb + gc) * 0.5, false);
        bc_j.cap = bc_j.cap * a;
        let voltage = |i: usize, j: usize| (x[i] - x[j]) * sign;
        let be = hold(voltage(b, e), BE);
        let bc = hold(voltage(b, c), BC);
        let ce = if bias.is_some() {
            be - bc
        } else {
            voltage(c, e)
        };
        let pe = hold(voltage(bp, e), PE);
        let pc = hold(voltage(bp, c), PC);
        let (qbe, cbe) = be_j.eval(be, vt);
        let (qbc, cbc) = bc_j.eval(bc, vt);
        bc_j.punch = 100.;
        let low_cap = bc_j.eval(bc, vt).1;
        let width = if low_cap.v > 0. {
            bc_j.cap / low_cap
        } else {
            D::c(1.)
        };
        let built_ratio = be_j.built / p("vdei", 0.9);
        let equilibrium = p("qp0", 2e-14)
            * a
            * if modern {
                2. - built_ratio.powf(be_j.z)
            } else {
                1. + 0.5 * be_j.z * (1. - built_ratio)
            };
        let mut weight = D::c(p("hjei", 1.));
        if get("ahjei") != 0. {
            let smooth = p("rhjei", 1.) * vt;
            let barrier = be_j.built - smooth * positive((be_j.built - be) / smooth, 1.921812);
            let limited = vt * (1. + positive(barrier / vt - 1., 1.921812));
            let f = get("ahjei")
                * ratio.powf(p("zetahjei", 1.))
                * (1. - (1. - limited / be_j.built).maxf(1e-18).powf(be_j.z));
            weight = weight * (get("dvgbe") * (ratio.powf(p("zetavgbe", 1.)) - 1.) / vt).lexp();
            if f.v.abs() > 1e-10 {
                weight = weight * (f.lexp() - 1.) / f;
            }
        }
        let floor = 0.05 * equilibrium;
        let base = floor
            * (1.
                + positive(
                    (equilibrium + qbe * weight + p("hjci", 1.) * qbc) / floor - 1.,
                    1.921812,
                ));
        let tau = get("t0") * (1. + get("alt0") * dt + get("kt0") * dt.sq())
            + get("dt0h") * (width - 1.)
            + get("tbvl") * (1. / width - 1.);
        let tr = get("tr");
        let zeta = get("zetaci");
        let lim = p("vlim", 0.5)
            * if modern {
                ratio.powf(zeta - get("alvs") * self.nominal)
            } else {
                (1. - get("alvs") * dt) * ratio.powf(zeta)
            };
        let lim = if modern {
            lim
        } else {
            vt * (1. + soft(lim / vt - 1.).0)
        };
        let vce = vt
            * (1.
                + positive(
                    (ce - p("vces", 0.1) * (1. + get("alces") * dt)) / vt - 1.,
                    1.921812,
                ));
        let delta = p("delck", 2.);
        let critical = a * vce / (p("rci0", 150.) * ratio.powf(zeta))
            * (1. + positive((vce - lim) / p("vpt", 100.), p("aick", 0.001)))
            / (1. + (vce / lim).powf(delta)).powf(1. / delta);
        let injection = p("c10", 2e-30) * a * a * scale(p("zetact", 3.), gb);
        let forward = injection * (be / (vt * p("mcf", 1.))).lexp();
        let reverse = injection * (bc / vt).lexp();
        let hf = p("hf0", 1.) * (get("dvgbe") * inv).lexp();
        let he = p("hfe", 1.)
            * if modern {
                ((gb - ge) * inv).lexp()
            } else {
                D::c(1.)
            };
        let hc = p("hfc", 1.)
            * if modern {
                ((gb - gc) * inv).lexp()
            } else {
                D::c(1.)
            };
        let th = get("thcs") * ratio.powf(zeta - 1.);
        let partition = get("fthc");
        let gt = p("gtfe", 1.);
        let origin = if modern {
            D::c(get("tef0"))
        } else {
            get("tef0") * ratio / positive(1. + get("alb") * dt, 0.01)
        };
        let transport = |q: D| {
            let low = forward / q;
            let f = if get("ich") > 0. {
                low * (1. + low / get("ich"))
            } else {
                low
            };
            let r = reverse / q;
            let diffusion = tau * f;
            let ratio = f / critical;
            if ratio.v < 1e-6 {
                return (f, r, diffusion, D::c(0.), diffusion + tr * r, tau);
            }
            let emitter = origin * f * ratio.powf(gt) / (1. + gt);
            let (barrier, slope) =
                if get("icbar") * a >= 0.05 * p("vlim", 0.5) * a / p("rci0", 150.) {
                    let bound = get("icbar") * a;
                    let over = (f - critical) / bound;
                    let smooth = p("acbar", 0.01);
                    let drive = positive(over, smooth).maxf(1e-20);
                    let rise = get("vcbar") * (-1. / drive).exp();
                    (
                        rise,
                        rise / (drive * bound * (over.sq() + smooth).sqrt().maxf(1e-20)),
                    )
                } else {
                    (D::c(0.), D::c(0.))
                };
            let spread =
                positive(1. - 1. / ratio, p("ahc", 0.1)) / positive(D::c(1.), p("ahc", 0.1));
            let stored = th * f * spread.sq() * ((barrier - get("vcbar")) / vt).lexp();
            let collector = partition * stored;
            let excess = (1. - partition) * (stored + th * f * ((barrier / vt).lexp() - 1.));
            // Differential forward transit time dQf/dIf at fixed
            // collector field, including barrier and spreading charge.
            let delay = if self.nqs.is_some() {
                let root = ((1. - 1. / ratio).sq() + p("ahc", 0.1)).sqrt().maxf(1e-20);
                let dbar = f * slope / vt;
                tau + origin * ratio.powf(gt)
                    + (stored / f) * (1. + 2. / (ratio * root) + dbar)
                    + (1. - partition) * th * ((barrier / vt).lexp() * (1. + dbar) - 1.)
            } else {
                tau
            };
            let weighted = hf * diffusion + he * emitter + hc * collector + excess;
            (
                f,
                r,
                diffusion + emitter + collector + excess,
                excess,
                weighted + tr * r,
                delay,
            )
        };
        // Solve q = base + weighted stored charge. A unit perturbation in
        // one derivative lane isolates d(stored)/dq at fixed terminal bias.
        let total = |base: D| {
            base * 0.5
                + ((base * 0.5).sq() + tau * forward + tr * reverse)
                    .maxf(1e-60)
                    .sqrt()
        };
        let mut q = total(base);
        let initial = transport(q);
        // ngspice solves for the charge only where the stored charge or the high
        // current correction matters.
        let (ich, small) = (get("ich"), 1e-5 * q.v);
        if initial.2.v <= small && (ich == 0. || forward.v <= small * ich) {
            if bias.is_some() {
                // At low currents ngspice takes the product of the hole charge
                // and the voltage for the slope of this charge.
                let excess = base.v * be.v + base.g[e];
                let mut skewed = base;
                for (slope, along) in skewed.g.iter_mut().zip(be.g) {
                    *slope += excess * along;
                }
                q = total(skewed);
            }
        } else {
            for k in 0..40 {
                let held = transport(D::c(q.v)).4;
                let slope = transport(D::var(q.v, 0)).4.g[0] - held.g[0];
                let correction = (base + held - q.v) / (1. - slope);
                if correction.v < -0.8 * q.v {
                    q = q * 0.2;
                    continue;
                }
                q = q.v + correction;
                if k > 0 && correction.v.abs() < 1e-12 * q.v {
                    break;
                }
            }
        }
        let (fwd, rev, qf, excess, _, delay) = transport(q);
        let transfer = fwd - rev;
        let diode = |v: D, n: f64, saturation: D| saturation * ((v / (vt * n)).lexp() - 1.);
        let emitter_current = |u: D, js: f64, n: f64, recomb: bool| {
            let sat = if !modern {
                ((3. * log + gb * inv) * p("mcf", 1.) / n - get("alb") * dt).lexp()
            } else if recomb {
                scale(mg / n, (ge + gb) / (2. * n))
            } else {
                scale(p("zetabet", 3.5), ge)
            };
            diode(u, n, js * sat)
        };
        let collector_current = |u: D, js: f64, n: f64, z: f64| {
            let sat = if modern {
                scale(mg + 1. - z, gc)
            } else {
                scale(3. / n, gb / n)
            };
            diode(u, n, js * sat)
        };
        let ibe = emitter_current(be, a * p("ibeis", 1e-18), p("mbei", 1.), false);
        let mut ibe_total = ibe + emitter_current(be, a * get("ireis"), p("mrei", 2.), true);
        if get("tbhrec") > 0. {
            ibe_total = ibe_total + excess / get("tbhrec");
        }
        let ipe = emitter_current(pe, m * get("ibeps"), p("mbep", 1.), false);
        let ipe_total = ipe + emitter_current(pe, m * get("ireps"), p("mrep", 2.), true);
        let ibc = collector_current(bc, a * p("ibcis", 1e-16), p("mbci", 1.), zeta);
        let ipc = collector_current(pc, m * get("ibcxs"), p("mbcx", 1.), p("zetacx", 1.));
        let field = bc_j.built - bc;
        let mut avalanche = D::c(0.);
        if get("favl") > 0. && cbc.v > 0. && field.v > 0. && get("qavl") > 0. {
            let qav = a * get("qavl") * (get("alqav") * dt).lexp();
            let knee = qav / bc_j.cap;
            let drop = qav / cbc;
            let barrier = if field.v > knee.v { knee } else { field };
            let av = get("favl")
                * (get("alfav") * dt - drop / barrier).lexp()
                * (field + (field - barrier) * drop / barrier);
            avalanche = fwd * av;
            if get("kavl") > 0. {
                avalanche =
                    avalanche / positive(1. - get("kavl") * (get("alkav") * dt).lexp() * av, 0.01);
            }
        }

        let mut out = Out {
            i: vec![D::c(0.); x.len()],
            q: vec![D::c(0.); x.len()],
            track: Vec::new(),
            src: Vec::new(),
        };
        // Two coupled first-order equations give a second-order current
        // delay. A separate pole delays charge. Keep xf in coulombs for probes
        // and normalize its equation by t0 for Newton convergence.
        let (delayed, stored) = if let Some(i) = self.nqs {
            let t0 = get("t0");
            let gain = t0 / delay.maxf(1e-24);
            let transit = p("alit", 0.333) * t0;
            let [first, last, charge] = [free(x[i]), free(x[i + 1]), free(x[i + 2]) / t0];
            out.i[i] = gain * (last - fwd);
            out.i[i + 1] = gain * (last - first);
            out.i[i + 2] = gain * (charge - qf / t0);
            out.q[i] = transit * first;
            out.q[i + 1] = transit * last / 3.;
            out.q[i + 2] = p("alqf", 0.167) * t0 * charge;
            (last - rev, charge * t0)
        } else {
            (transfer, qf)
        };
        // Every junction, transit and substrate charge limits the step on its
        // own. Constant parasitic capacitances and the delay states do not.
        out.track = vec![0.; 11];
        let mut shot = |i, j, current: D, noise_current: D| {
            pair(&mut out.i, i, j, current * sign);
            if noise && noise_current.v != 0. {
                out.src.push(Src {
                    p: i,
                    q: j,
                    white: 2. * Q * noise_current.v.abs(),
                    flick: None,
                });
            }
        };
        shot(c, e, delayed, delayed);
        // The intrinsic base shot source excludes recombination and
        // high-injection excess current. Both still contribute to KCL.
        shot(b, e, ibe_total, ibe);
        shot(bp, e, ipe_total, ipe_total);
        shot(b, c, ibc, ibc);
        shot(c, b, avalanche, avalanche);
        shot(bp, c, ipc, ipc);
        let mut power = transfer * ce + avalanche * field;
        let full = get("flsh") == 2.;
        if full {
            power = power + ibe * be + ibc * bc + ipe * pe + ipc * pc;
        }
        let mut below = [D::c(0.); 2];
        if self.substrate {
            let sc = hold(voltage(s, c), SC);
            let substrate_scale = |gap, n: f64| {
                if modern {
                    scale(mg - 1.5, gap)
                } else {
                    scale(3. / n, gb / n)
                }
            };
            let isc = diode(
                sc,
                p("msc", 1.),
                get("iscs") * substrate_scale(gs, p("msc", 1.)),
            );
            shot(s, c, isc, isc);
            if full {
                power = power + isc * sc;
            }
            let sat = get("itss") * substrate_scale(gc, p("msf", 1.));
            let sf = diode(pc, p("msf", 1.), sat);
            let sr = diode(sc, p("msf", 1.), sat);
            // Substrate transport is not an independent shot source.
            pair(&mut out.i, bp, s, sign * (sf - sr));
            below = [sf - sr, isc];
            let (qs, cs) = junction("s", 0., 0.6, 0.5, (gs + gc) * 0.5, false).eval(sc, vt);
            pair(&mut out.q, s, c, sign * along(qs, cs.v, sc));
            let transit = get("tsf") * ratio.powf(p("zetacx", 1.) - 1.) * (sf + sat);
            pair(&mut out.q, bp, c, sign * along(transit, transit.g[bp], pc));
            out.track[0] = qs.v;
            out.track[1] = transit.v;
            if get("cscp0") > 0. {
                // A nonpositive VDSP selects a constant external
                // substrate capacitance instead of a depletion junction.
                let v = voltage(3, 0);
                let charge = if p("vdsp", 0.6) > 0. {
                    let (charge, cap) =
                        junction("sp", get("cscp0"), 0.6, 0.5, (gs + gc) * 0.5, false).eval(v, vt);
                    along(charge, cap.v, v)
                } else {
                    get("cscp0") * v
                };
                pair(&mut out.q, 3, 0, sign * charge);
                out.track[2] = charge.v;
            }
            if s != 3 {
                pair(&mut out.q, 3, s, get("csu") * (x[3] - x[s]));
            }
        }
        let (held_be, held_stored) = if self.nqs.is_some() {
            (along(qbe, cbe.v, be), stored)
        } else {
            (along(qbe, cbe.v, be), along(stored, -stored.g[e], be))
        };
        pair(&mut out.q, b, e, sign * (held_be + held_stored));
        // The HICUM small-signal punch-through capacitance uses the
        // smoothed capacitance profile directly. Keep the charge's
        // temperature derivative and use this profile for electrical bias.
        let mut stored_bc = qbc;
        stored_bc.g[b] = sign * cbc.v;
        stored_bc.g[c] = -sign * cbc.v;
        let returned = along(tr * rev, -tr * rev.g[c], bc);
        pair(
            &mut out.q,
            b,
            c,
            sign * (along(stored_bc, cbc.v, bc) + returned),
        );
        let ext_be = junction("ep", 1e-20, 0.9, 0.5, (gb + ge) * 0.5, true);
        let (qpe, cpe) = ext_be.eval(pe, vt);
        pair(&mut out.q, bp, e, sign * m * along(qpe, cpe.v, pe));
        out.track[3..8].copy_from_slice(&[qbe.v, stored.v, qbc.v, (tr * rev).v, m * qpe.v]);
        let mut tunnels = [D::c(0.); 2];
        if get("ibets") > 0. && (be.v < 0. || pe.v < 0.) {
            let (node, u, j, cap, v0) = if p("tunode", 1.) == 1. {
                (bp, pe, &ext_be, cpe, p("vdep", 0.9))
            } else {
                (b, be, &be_j, cbe, p("vdei", 0.9))
            };
            if j.cap.v > 0. && cap.v > 0. {
                // Temperature scaling of the band gap, depletion width,
                // and field enhancement at the selected emitter junction.
                let gap = |t: D| {
                    0.5 * (gb + ge) + t * (p("f1vg", -1.02377e-4) * t.ln() + p("f2vg", 4.3215e-4))
                };
                let eg = gap(D::c(self.nominal)) / gap(temp);
                let built = j.built / v0;
                let width = built.powf(-j.z);
                let density = get("ibets") * a * width * eg.sqrt() * built.sq();
                let exponent = p("abet", 40.) * eg.powf(-1.5) / (built * width);
                // The reference stamps treat Cj as a bias value.
                let cap = if ac || bias.is_some() {
                    D::c(cap.v)
                } else {
                    cap
                };
                let field = (cap / j.cap).powf(1. - 1. / j.z);
                let tunnel = density * (u / j.built) * field * (-exponent / field).exp();
                pair(&mut out.i, node, e, sign * tunnel);
                tunnels[usize::from(p("tunode", 1.) == 1.)] = tunnel;
            }
        }
        if bp != b && get("fcrbi") > 0. {
            let capacitance = get("fcrbi") * (cbe + cbc + (tau * fwd + tr * rev) / vt);
            let drop = hold(x[bp] - x[b], PB);
            let charge = along(drop * capacitance, capacitance.v, drop);
            pair(&mut out.q, bp, b, charge);
            out.track[8] = charge.v;
        }
        let ext_bc = junction("cx", 1e-20, 0.7, 0.4, (gb + gc) * 0.5, false);
        // Partition the total external BC capacitance, assigning the
        // fixed overlap component to the outside contact first.
        let cj = p("cjcx0", 1e-20);
        let overlap = get("cbcpar");
        let outside = (1. - get("fbcpar")) * (cj + overlap);
        let first = outside.min(overlap);
        let fraction = if cj > 0. { (outside - first) / cj } else { 0. };
        let split = p("fbepar", 1.);
        for (slot, i, u, frac, cap, fe) in [
            (9, 1, voltage(1, c), fraction, first, 1. - split),
            (10, bp, pc, 1. - fraction, overlap - first, split),
        ] {
            let (charge, profile) = ext_bc.eval(u, vt);
            let depletion = frac * along(charge, profile.v, u);
            out.track[slot] = m * depletion.v;
            pair(&mut out.q, i, c, sign * m * (depletion + cap * u));
            pair(&mut out.q, i, 2, m * fe * get("cbepar") * (x[i] - x[2]));
        }
        let mut resistor = |i: usize, j: usize, drop: D, r: D| {
            let g = 1. / (lam.max(1e-12) * r);
            pair(&mut out.i, i, j, g * drop);
            // The substrate resistance does not heat the device.
            if full && i != 3 {
                power = power + g * drop.sq();
            }
            if noise {
                out.src.push(Src {
                    p: i,
                    q: j,
                    // Use the instance temperature for Johnson noise and
                    // the heated resistance for its conductance.
                    white: 4. * KB * (self.temp - get("dt")) * g.v,
                    flick: None,
                });
            }
        };
        for (i, j, key, z) in [
            (0, c, "rcx", "zetarcx"),
            (1, bp, "rbx", "zetarbx"),
            (2, e, "re", "zetare"),
        ] {
            if i != j {
                resistor(i, j, free(x[i] - x[j]), get(key) * ratio.powf(get(z)) / a);
            }
        }
        if self.substrate && s != 3 {
            resistor(3, s, free(x[3] - x[s]), D::c(get("rsu") / m));
        }
        if b != bp {
            // HICUM linearizes spreading resistance with the collector
            // junction charge and the crowding current held at their bias values.
            let fixed = ac || bias.is_some();
            let qbc = if fixed { D::c(qbc.v) } else { qbc };
            let ibe = if fixed { D::c(ibe.v) } else { ibe };
            let modulation = positive(
                1. + (qbe + qbc + qf) / (equilibrium * (1. + get("fdqr0"))),
                0.01,
            );
            let mut r = get("rbi0") * ratio.powf(get("zetarbi")) / (a * modulation);
            let crowd = r * ibe * p("fgeo", 0.6557) / vt;
            if crowd.v >= 1e-6 {
                r = r * (1. + crowd).ln() / crowd;
            } else if crowd.v > 0. {
                r = r * (1. - 0.5 * crowd);
            }
            if (qbe + qf).v > 0. {
                r = r * (qbe + qf * p("fqi", 1.)) / (qbe + qf);
            }
            resistor(bp, b, hold(x[bp] - x[b], PB), r);
        }
        if noise {
            for (i, j, current, key, exponent) in [
                (
                    if p("cfbe", -1.) == -1. { b } else { bp },
                    e,
                    (ibe + ipe_total).v,
                    "kf",
                    "af",
                ),
                (2, e, out.i[2].v, "kfre", "afre"),
            ] {
                if get(key) > 0. && i != j {
                    let amplitude = m * get(key) * (current.abs() / m).powf(p(exponent, 2.));
                    out.src.push(Src {
                        p: i,
                        q: j,
                        white: 0.,
                        flick: Some((amplitude, 1.)),
                    });
                }
            }
        }
        if let Some(i) = self.heat {
            let rth = get("rth") * (1. + get("alrth") * dt) * ratio.powf(get("zetarth")) / a;
            out.i[i] = rise / rth - power;
            out.q[i] = rise * (get("cth").max(1e-12) * a);
        }
        if bias.is_none() {
            return (out, Vec::new());
        }
        // The prediction of the outer base-collector current takes the step of
        // the inner junction, and the delayed transfer current is left out.
        let moving = if self.nqs.is_some() { -rev } else { transfer };
        let mut tests: Vec<_> = [
            ibe_total - tunnels[0],
            ibc - avalanche,
            ipe_total - tunnels[1],
            ipc,
            below[1],
            moving,
            below[0],
        ]
        .iter()
        .map(|current| (current.v, current.g[LANE]))
        .collect();
        if self.heat.is_some() {
            tests.push((power.v, power.g[LANE]));
        }
        (out, tests)
    }
}

#[cfg(test)]
mod tests {
    use crate::{run, AtomicBool, Plot};
    const HIGH:&str="flcomp=2.3 c10=8e-30 qp0=100f ibeis=1e-19 mbei=1.02 ireis=15f cjei0=9f vdei=.71 zei=.25 ajei=1.65 cjci0=3.5f vdci=.82 zci=.29 vptci=1.8 t0=.2p dt0h=.08p tbvl=.08p tef0=.3p gtfe=3 thcs=5p ahc=.05 fthc=.7 rci0=10 vlim=.7 vces=.01 vpt=2 hf0=40 hfe=10 hfc=20 hjei=3 ahjei=3 rhjei=2 hjci=.2 tbhrec=.1n";
    fn simulate(model: &str, analysis: &str) -> Plot {
        run(&format!("test\nq1 c b 0 0 mod1\n.model mod1 npn level=8 {model}\nvc c 0 1\nvb b 0 .85 ac 1\n{analysis}\n.save i(vc) i(vb)\n.end\n"),&AtomicBool::new(false)).unwrap().0.remove(0)
    }
    fn values<'a>(p: &'a Plot, key: &str) -> &'a [f64] {
        &p.traces.iter().find(|t| t.name == key).unwrap().values
    }
    fn close(a: f64, b: f64, tol: f64) {
        assert!(
            (a - b).abs() <= tol * b.abs() + 2e-12,
            "{a:e} vs reference {b:e}"
        );
    }
    // ngspice 42 and 47, raw i(vc), i(vb). Series and thermal references
    // use reltol=1e-10, abstol=1e-15, vntol=1e-12 to resolve small currents.
    #[test]
    fn hicum_dc() {
        let p = simulate("", ".dc vb .7 1 .1");
        for (i, want) in [5.663194266e-5, 0.002704882882, 0.1291919578, 6.17053035]
            .into_iter()
            .enumerate()
        {
            close(-values(&p, "i(vc)")[i], want, 1e-6);
        }
        let p = simulate(HIGH, ".dc vb .7 1 .1");
        for (i, want) in [2.903906061e-5, 0.001116568407, 0.02509544611, 0.1239862861]
            .into_iter()
            .enumerate()
        {
            close(-values(&p, "i(vc)")[i], want, 1e-5);
        }
        for (i, want) in [4.46499455e-8, 1.554825903e-6, 6.59457837e-5, 0.003345882626]
            .into_iter()
            .enumerate()
        {
            close(-values(&p, "i(vb)")[i], want, 1e-5);
        }
    }
    #[test]
    fn hicum_ac() {
        let p = simulate(HIGH, ".ac lin 3 1g 3g");
        for (name, re, im) in [
            ("i(vc)", -0.1908783952, 2.09232484e-5),
            ("i(vb)", -0.0003764429206, -0.0003545429079),
        ] {
            let mag = values(&p, name)[0];
            let phase = values(&p, &format!("phase({name})"))[0].to_radians();
            close(mag * phase.cos(), re, 1e-5);
            close(mag * phase.sin(), im, 1e-5);
        }
    }
    #[test]
    fn hicum_thermal() {
        let p = simulate(&format!("{HIGH} flsh=2 rth=100 cth=1n"), ".dc vb .7 .9 .1");
        for (i, want) in [2.904469621e-5, 0.001123132077, 0.02711424267]
            .into_iter()
            .enumerate()
        {
            close(-values(&p, "i(vc)")[i], want, 1e-5);
        }
    }
    #[test]
    fn hicum_series() {
        let p = simulate(
            &format!("{HIGH} rcx=1 rbx=4 re=.5 rbi0=15"),
            ".dc vb .7 1 .1",
        );
        for (i, want) in [2.902267823e-5, 0.001093926917, 0.01916641197, 0.07333795951]
            .into_iter()
            .enumerate()
        {
            close(-values(&p, "i(vc)")[i], want, 1e-5);
        }
    }

    #[test]
    fn high_injection_noise_integrates_each_source() {
        // ngspice 47. The individual sources have different slopes near
        // the high-frequency rolloff, even when the total looks flat.
        let deck=format!("HICUM integrated noise\nq1 c b 0 0 mod1\n.model mod1 npn level=8 {HIGH} rbx=30 rbi0=50 re=1 rcx=2\nvc c 0 1\nvb b 0 1.1 ac 1\nhn 0 out vc 1\n.noise v(out) vb dec 2 1k 100g\n.end");
        let plots = run(&deck, &AtomicBool::new(false)).unwrap().0;
        let spectrum = values(&plots[0], "onoise_spectrum");
        for (actual, reference) in [
            (spectrum[0], 2.93529689247e-10),
            (spectrum[16], 1.36310410638e-10),
            (values(&plots[1], "v(onoise_total)")[0], 4.62971307486e-5),
        ] {
            assert!(
                (actual / reference - 1.).abs() < 1e-4,
                "{actual:e} vs {reference:e}"
            );
        }
    }

    #[test]
    fn hicum_noise_and_thermal_step() {
        for noise in [true, false] {
            let (options, source, analysis) = if noise {
                ("kf=1e-12", ".85 ac 1", ".noise v(c) vb lin 3 1k 3k")
            } else {
                (
                    "flsh=2 rth=100 cth=1n",
                    "pulse(.7 .85 1n 1n 1n 200n 400n)",
                    ".tran .2n 100n",
                )
            };
            let deck=format!("test\nq1 c b 0 0 mod1\n.model mod1 npn level=8 {HIGH} {options}\nvc in 0 1\nr in c 10\nvb b 0 {source}\n{analysis}\n.end\n");
            let plots = run(&deck, &AtomicBool::new(false)).unwrap().0;
            let p = &plots[0];
            if noise {
                close(values(p, "onoise_spectrum")[0], 6.001577666091029e-10, 1e-5);
                close(values(p, "inoise_spectrum")[0], 3.144283371572494e-10, 1e-5);
            } else {
                close(*values(p, "v(c)").last().unwrap(), 0.9384100562810217, 1e-6);
            }
        }
    }

    // ngspice-47 raw vectors at 80 C, intrinsic and peripheral emitter
    // tunneling with different grading and built-in potentials.
    #[test]
    fn hicum_reverse_tunneling() {
        for (node, expected) in [
            (0, [2.09419137333e-5, 2.87743399310e-6, 1.49799704117e-7]),
            (1, [5.41093574475e-6, 7.41805789731e-7, 4.18332572360e-8]),
        ] {
            let p = simulate(
                &format!("{HIGH} ibets=.02 abet=24 tunode={node} cjep0=2f vdep=.85 zep=.27"),
                ".temp 80\n.dc vb -2 -1 .5",
            );
            assert_eq!(values(&p, "i(vb)").len(), expected.len());
            for (&value, want) in values(&p, "i(vb)").iter().zip(expected) {
                close(value, want, 1e-7);
            }
        }
    }
    const FULL_NQS: &str = "flnqs=1 alit=.33 alqf=.167 fcrbi=.6 rsu=500 cscp0=14f vdsp=0 csu=65f rbi0=5 rbx=3 rcx=2 re=1 flsh=1 rth=250 cth=5p";

    #[test]
    fn hicum_collector_admittance_with_fixed_substrate_capacitance() {
        // Collector drive excites Cscp when the substrate is grounded.
        let deck=format!("test\nq1 c b 0 0 mod1\n.model mod1 npn level=8 {HIGH} {FULL_NQS}\nvc c 0 1 ac 1\nvb b 0 .85\n.ac lin 3 100g 102g\n.save i(vc)\n.end\n");
        let plot = run(&deck, &AtomicBool::new(false)).unwrap().0.remove(0);
        let mag = values(&plot, "i(vc)")[0];
        let angle = values(&plot, "phase(i(vc))")[0].to_radians();
        close(mag * angle.cos(), -0.0007685953371, 1e-6);
        close(mag * angle.sin(), -0.012948984683, 1e-6);
    }

    #[test]
    fn hicum_high_frequency_delays() {
        // ngspice-47 complex short-circuit currents at 100 GHz.
        for (params, collector, base) in [
            (
                "rbi0=15 fcrbi=.6",
                (-0.14504405625, 0.05593705091),
                (-0.01039113283, -0.02697713411),
            ),
            (
                "flnqs=1 alit=.33 alqf=.167",
                (-0.19065863995, 0.0100210998),
                (-0.0008816770733, -0.03544366418),
            ),
            (
                FULL_NQS,
                (-0.13411010544, 0.03978521590),
                (-0.00690153564, -0.02691176561),
            ),
        ] {
            let plot = simulate(&format!("{HIGH} {params}"), ".ac lin 3 100g 102g");
            for (name, (re, im)) in [("i(vc)", collector), ("i(vb)", base)] {
                let mag = values(&plot, name)[0];
                let angle = values(&plot, &format!("phase({name})"))[0].to_radians();
                close(mag * angle.cos(), re, 1e-6);
                close(mag * angle.sin(), im, 1e-6);
            }
        }
    }
    #[test]
    fn hicum_delayed_pulse() {
        for (params, expected) in [
            ("flnqs=1 alit=.33 alqf=.167", -0.00607257838147),
            ("rbi0=15 fcrbi=.6", -0.00348061141952),
        ] {
            let deck=format!("test\nq1 c b 0 0 mod1\n.model mod1 npn level=8 {HIGH} {params}\nvc c 0 1\nvb b 0 pulse(.8 .85 1p .2p .2p 10p 15p)\n.tran .025p 8p 0 .025p\n.save i(vc)\n.end\n");
            let plot = run(&deck, &AtomicBool::new(false)).unwrap().0.remove(0);
            let i = plot.x.partition_point(|&t| t < 1.5e-12);
            let v = values(&plot, "i(vc)");
            let value = v[i - 1]
                + (v[i] - v[i - 1]) * (1.5e-12 - plot.x[i - 1]) / (plot.x[i] - plot.x[i - 1]);
            close(value, expected, 2e-4);
        }
    }
    #[test]
    fn hicum_polarity_and_validation() {
        let deck = |kind: &str, v: f64, extra: &str| {
            format!("test\nq1 c b 0 0 mod1\n.model mod1 {kind} level=8 {HIGH} {extra}\nvc c 0 {v}\nvb b 0 {}\n.op\n.end\n",v*0.85)
        };
        let solve = |kind, v, extra| run(&deck(kind, v, extra), &AtomicBool::new(false));
        let npn = solve("npn", 1., "").unwrap().0.remove(0);
        let pnp = solve("pnp", -1., "").unwrap().0.remove(0);
        for key in ["i(vc)", "i(vb)"] {
            close(values(&npn, key)[0], -values(&pnp, key)[0], 1e-9);
        }
        for extra in [
            "rcx=-1", "mbci=0", "flsh=7", "latb=1", "flnqs=2", "tunode=2",
        ] {
            assert!(solve("npn", 1., extra).is_err(), "{extra}");
        }
    }

    #[test]
    fn hicum_charge_and_current_states_keep_physical_scales() {
        let deck = format!(
            "check
q1 c b 0 0 mod1
.model mod1 npn level=8 {HIGH} flnqs=1
vc c 0 1
vb b 0 .85 ac 1
.op
.save v(q1#xf) v(q1#xf1) v(q1#xf2)
.end"
        );
        let p = run(&deck, &AtomicBool::new(false)).unwrap().0.remove(0);
        for (name, expected) in [
            ("v(q1#xf)", 1.2154218491622447e-15),
            ("v(q1#xf1)", 0.006069407713451705),
            ("v(q1#xf2)", 0.006069407713451704),
        ] {
            assert!((values(&p, name)[0] - expected).abs() < expected * 1e-7);
        }
    }
}
