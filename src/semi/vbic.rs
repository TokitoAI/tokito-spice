//! VBIC 1.2, levels 4 and 9. All intrinsic voltages
//! use NPN polarity. The same dual-number equations give Newton currents,
//! terminal charge derivatives and differential conductances for noise.
//! The optional fifth terminal is a temperature rise. Two private dynamic
//! states implement the forward transport delay when TD is positive.
use super::*;

const K_Q: f64 = 1.380662e-23 / 1.602189e-19;

pub(super) fn matches(d: &Device) -> bool {
    d.model
        .params
        .iter()
        .any(|(k, v)| k.eq_ignore_ascii_case("level") && matches!(*v, 4.0 | 9.0))
}

// Keep the public parameter spelling and default together. Only the fields
// used in the bias equations survive temperature preprocessing.
macro_rules! model {
    ($($name:ident $([$($alias:literal),+])? : $default:expr),* $(,)?)=>{
        #[derive(Clone)]
        struct Card { $( $name:f64, )* }
        impl Card {
            fn parse(d:&Device,label:&str)->Result<(Self,Pm),String>{
                let table:Table=&[
                    $( (stringify!($name),&[$($($alias),+)?]), )*
                    ("level",&[]),("tnom",&["tref"]),("dtemp",&[]),
                    ("selft",&[]),("cth",&[]),("rth",&[]),("td",&[]),
                    ("vers",&[]),("vref",&[]),("ebbe",&[]),
                    ("vbe_max",&["bvbe"]),("vbc_max",&["bvbc"]),("vce_max",&["bvce"]),("vsub_max",&["bvsub"]),
                    ("vbefwd",&[]),("vbcfwd",&[]),("vsubfwd",&[]),
                    ("xre",&[]),("xrbi",&[]),("xrci",&[]),("xrs",&[]),("xvo",&["xv0"]),("xikf",&[]),
                    ("xrcx",&["xrc"]),("xrbx",&["xrb"]),("xrbp",&[]),
                    ("ea",&[]),("eap",&[]),("eaie",&[]),("eaic",&[]),("eais",&[]),
                    ("eane",&[]),("eanc",&[]),("eans",&[]),("dear",&[]),
                    ("xis",&[]),("xii",&[]),("xin",&[]),("xisr",&[]),("tnf",&[]),
                    ("tavc",&[]),("tvbbe1",&[]),("tvbbe2",&[]),("tnbbe",&[]),
                ];
                let input=Pm::parse(&d.model.params,table,&[],label)?;
                Ok((Self{$($name:input.or(stringify!($name),$default),)*},input))
            }
        }
    }
}
model! {
    rcx:0.,rci:0.1,rbx:0.,rbi:0.1,re:0.,rs:0.,rbp:0.1,
    vo["v0"]:0.,gamm:0.,hrcf:1.,is:1e-16,nf:1.,nr:1.,fc:0.9,
    cbeo["cbe0"]:0.,cje:0.,pe:0.75,me:0.33,aje:-0.5,cbco["cbc0"]:0.,
    cjc:0.,qco["qc0"]:0.,cjep:0.,pc:0.75,mc:0.33,ajc:-0.5,
    cjcp:0.,ps:0.75,ms:0.33,ajs:-0.5,
    ibei:1e-18,wbe:1.,nei:1.,iben:0.,nen:2.,ibci:1e-16,nci:1.,ibcn:0.,ncn:2.,
    avc1:0.,avc2:0.,isp:0.,wsp:1.,nfp:1.,ibeip:0.,ibenp:0.,ibcip:0.,ncip:1.,
    ibcnp:0.,ncnp:2.,vef:0.,ver:0.,ikf:0.,ikr:0.,ikp:0.,
    tf:0.,qtf:0.,xtf:0.,vtf:0.,itf:0.,tr:0.,kfn:0.,afn:1.,bfn:1.,
    vrt:0.,art:0.1,ccso:0.,qbm:0.,nkf:0.5,isrr:1.,
    vbbe:0.,nbbe:1.,ibbe:1e-6,
}

impl Card {
    fn temperature(&mut self, input: &Pm, t: f64, nom: f64, label: &str) -> Result<(), String> {
        let k = t / nom;
        let dt = t - nom;
        let vt = K_Q * t;
        let par = |name| input.or(name, 0.);
        let power = |name| k.powf(par(name));
        for (r, name, exponent) in [
            (&mut self.rcx, "rcx", "xrcx"),
            (&mut self.rci, "rci", "xrci"),
            (&mut self.rbx, "rbx", "xrbx"),
            (&mut self.rbi, "rbi", "xrbi"),
            (&mut self.re, "re", "xre"),
            (&mut self.rs, "rs", "xrs"),
            (&mut self.rbp, "rbp", "xrbp"),
        ] {
            if input.has(name) || *r > 0. {
                *r = r.max(0.01) * power(exponent);
            }
        }
        self.vo *= power("xvo");
        self.ikf *= power("xikf");
        let activation = |ea, x, n: f64| {
            ((k.ln() * input.or(x, 3.) + input.or(ea, 1.12) * (k - 1.) / vt) / n).exp()
        };
        self.is *= activation("ea", "xis", self.nf);
        self.gamm *= activation("ea", "xis", 1.);
        self.isrr *= ((k.ln() * par("xisr") + par("dear") * (k - 1.) / vt) / self.nr).exp();
        self.isp *= activation("eap", "xis", self.nfp);
        self.ibei *= activation("eaie", "xii", self.nei);
        self.iben *= activation("eane", "xin", self.nen);
        self.ibci *= activation("eaic", "xii", self.nci);
        self.ibcn *= activation("eanc", "xin", self.ncn);
        self.ibeip *= activation("eaic", "xii", self.nci);
        self.ibenp *= activation("eanc", "xin", self.ncn);
        self.ibcip *= activation("eais", "xii", self.ncip);
        self.ibcnp *= activation("eans", "xin", self.ncnp);
        self.nf *= 1. + dt * par("tnf");
        self.nr *= 1. + dt * par("tnf");
        self.avc2 *= 1. + dt * par("tavc");
        self.vbbe *= 1. + dt * (par("tvbbe1") + dt * par("tvbbe2"));
        self.nbbe *= 1. + dt * par("tnbbe");
        // Built-in potentials via intrinsic carrier density, with the
        // low-barrier correction expressed using inverse hyperbolic sine.
        let potential = |p: f64, ea: &str| {
            let psi = p * k + 2. * vt * (-(-p / (nom * K_Q)).exp()).ln_1p()
                - 3. * vt * k.ln()
                - input.or(ea, 1.12) * (k - 1.);
            2. * vt * (0.5 * (psi / (2. * vt)).exp()).asinh()
        };
        let pe = potential(self.pe, "eaie");
        let pc = potential(self.pc, "eaic");
        let ps = potential(self.ps, "eais");
        self.cje *= (self.pe / pe).powf(self.me);
        let factor = (self.pc / pc).powf(self.mc);
        self.cjc *= factor;
        self.cjep *= factor;
        self.cjcp *= (self.ps / ps).powf(self.ms);
        (self.pe, self.pc, self.ps) = (pe, pc, ps);
        need(
            [
                pe, pc, ps, self.nf, self.nr, self.nei, self.nen, self.nci, self.ncn, self.nfp,
                self.ncip, self.ncnp, self.nbbe, self.nkf,
            ]
            .iter()
            .all(|x| x.is_finite() && *x > 0.),
            || {
                format!(
                    "{label}: VBIC junction potentials, ideality factors and nkf must be positive"
                )
            },
        )?;
        need((0.0..1.).contains(&self.fc), || {
            format!("{label}: VBIC fc must be in [0,1)")
        })
    }
}

struct Heating {
    params: Pm,
    resistance: f64,
    capacitance: f64,
}
/// Branch voltages that an iteration holds in place of those of the nodes, in
/// NPN polarity.
#[derive(Clone, Copy, Default)]
pub(super) struct Branches {
    /// The junctions `be`, `bex`, `bc`, `bcx`, `bep` and `bcp`.
    pub(super) junctions: [f64; 6],
    /// The resistances `rci`, `rbi` and `rbp`.
    pub(super) drops: [f64; 3],
    /// Temperature rise.
    pub(super) heat: f64,
}
struct Phase {
    first: usize,
    second: usize,
    delay: f64,
}
pub(super) struct Vbic {
    /// Whether the device has a temperature terminal.
    fifth: bool,
    heat: Option<Heating>,
    phase: Option<Phase>,
    gmin: f64,
    p: Card,
    ty: f64,
    temp: f64,
    area: f64,
    mult: f64,
    /// Thermal voltage of the junction limits, at the temperature of the
    /// instance without the `dtemp` of the card.
    vt: f64,
    /// Critical voltage of every junction, from the saturation current of the
    /// card.
    vcrit: f64,
    /// Whether this is the start of a transient with `uic`.
    cold: bool,
    cx: usize,
    ci: usize,
    bx: usize,
    bi: usize,
    ei: usize,
    bp: usize,
    si: usize,
}
impl Vbic {
    pub(super) fn signal_nodes(&self) -> Vec<(usize, &'static str)> {
        let mut nodes = vec![
            (self.cx, "collector"),
            (self.ci, "collci"),
            (self.bx, "base"),
            (self.bi, "basebi"),
            (self.ei, "emitter"),
            (self.bp, "basebp"),
            (self.si, "substrate"),
        ];
        if let Some(x) = &self.phase {
            nodes.extend([(x.first, "xf1"), (x.second, "xf2")]);
        }
        nodes
    }
}

pub(super) fn build(d: &Device, temp: f64, label: &str, npn: bool) -> Result<Core, String> {
    let nt = d.nodes.len() - d.internal;
    need(matches!(nt, 4 | 5), || {
        format!(
            "{label}: VBIC requires collector, base, emitter, substrate and optional temperature"
        )
    })?;
    let (mut p, mp) = Card::parse(d, label)?;
    let rth = mp.or("rth", 0.);
    let cth = mp.or("cth", 0.);
    let delay = mp.or("td", 0.);
    let enabled = mp.or("selft", 1.);
    need(
        matches!(enabled, 0. | 1.) && rth >= 0. && cth >= 0. && delay >= 0.,
        || format!("{label}: invalid VBIC selft, rth, cth or td"),
    )?;
    // A missing temperature terminal is grounded by SPICE. With no
    // temperature rise the nominal four-terminal equations suffice.
    let heating = nt == 5 && d.nodes[4] != 0 && enabled == 1. && rth > 0.;
    let ip = Pm::parse(
        &d.params,
        &[
            ("area", &[]),
            ("m", &[]),
            ("temp", &[]),
            ("dtemp", &[]),
            ("off", &[]),
            ("icvbe", &["ic"]),
            ("icvce", &[]),
        ],
        &[],
        label,
    )?;
    let ambient = ip.or("temp", temp) + ip.or("dtemp", 0.) + CTOK;
    let temp = ambient + mp.or("dtemp", 0.);
    let area = ip.or("area", 1.);
    let mult = ip.or("m", 1.);
    need(area > 0. && mult > 0. && (1.0..1e4).contains(&temp), || {
        format!("{label}: invalid VBIC area, m or temperature")
    })?;
    let nominal = nominal_kelvin(&mp, 27., label)?;
    let vt = ambient * KOQ;
    let vcrit = vt * (vt / (std::f64::consts::SQRT_2 * p.is * area * mult)).ln();
    p.temperature(&mp, temp, nominal, label)?;
    let heat = heating.then(|| Heating {
        params: mp,
        resistance: rth,
        capacitance: cth.max(1e-12),
    });
    let mut owner: Vec<_> = (0..nt).collect();
    let mut private = |r: f64, external| {
        if r > 0. {
            owner.push(external);
            owner.len() - 1
        } else {
            external
        }
    };
    let model = Vbic {
        fifth: nt == 5,
        gmin: d.gmin / mult,
        cx: private(p.rcx, 0),
        ci: private(p.rci, 0),
        bx: private(p.rbx, 1),
        bi: private(p.rbi, 1),
        ei: private(p.re, 2),
        bp: private(p.rbp, 0),
        si: private(p.rs, 3),
        phase: (delay > 0.).then(|| Phase {
            first: private(1., 2),
            second: private(1., 2),
            delay,
        }),
        heat,
        ty: if npn { 1. } else { -1. },
        temp,
        area,
        mult,
        vt,
        vcrit,
        cold: d.initial.is_some(),
        p,
    };
    Ok(Core {
        gmin: d.gmin,
        kind: Kind::Vbic(Box::new(model)),
        nt,
        ni: owner.len() - nt,
        owner,
        label: label.into(),
    })
}

fn reciprocal(x: f64) -> f64 {
    if x > 0. {
        x.recip()
    } else {
        0.
    }
}

/// Voltage integral of a normalized junction capacitance. The positive
/// smoothing parameters select a differentiable knee. Reach-through can also
/// limit the capacitance at large reverse bias.
fn depletion(v: D, phi: f64, m: f64, fc: f64, smooth: f64, vrt: f64, art: f64) -> D {
    let knee = phi * fc;
    let cap = (1. - fc).powf(-m);
    let primitive = |u: D| {
        let z = 1. - u / phi;
        if m == 1. {
            -phi * z.ln()
        } else {
            phi * (1. - z.powf(1. - m)) / (1. - m)
        }
    };
    if smooth <= 0. {
        if v.v > knee {
            let excess = v - knee;
            return primitive(D::c(knee)) + cap * excess * (1. + excess * (0.5 * m / (phi - knee)));
        }
        if vrt > 0. && v.v < -vrt {
            return primitive(D::c(-vrt)) + (v + vrt) * (1. + vrt / phi).powf(-m);
        }
        return primitive(v);
    }
    if vrt > 0. && art > 0. {
        let center = (knee - vrt) * 0.5;
        let width = (knee + vrt) * 0.5;
        let limited = |u: D| {
            let z = (u - center) / width;
            let upper = ((z - 1.).sq() + 4. * smooth * smooth).sqrt();
            let lower = ((z + 1.).sq() + 4. * art * art).sqrt();
            2. * z / (upper + lower)
        };
        let z = limited(v);
        let u = z * width + center;
        let u0 = limited(D::c(0.)) * width + center;
        let c = 0.5 * ((1. + z) * cap + (1. - z) * (1. + vrt / phi).powf(-m));
        return primitive(u) - primitive(u0) + (v - u + u0) * c;
    }
    let soft = |u: D| 0.5 * (u + knee - ((u - knee).sq() + 4. * smooth * smooth).sqrt());
    let u = soft(v);
    let u0 = soft(D::c(0.));
    primitive(u) - primitive(u0) + (v - u + u0) * cap
}

impl Vbic {
    /// Whether ngspice solves the equations of the model. It does not for the
    /// transport delay and the heat of a PNP, whose stamps lack the polarity,
    /// nor for the charge of the epitaxial layer.
    pub(super) fn sound(&self) -> bool {
        self.p.qco == 0. && (self.ty > 0. || self.phase.is_none() && self.heat.is_none())
    }
    /// The thermal voltage and the critical voltage of the junctions, which do
    /// not follow the temperature rise.
    pub(super) fn junction(&self) -> (f64, f64) {
        (self.vt, self.vcrit)
    }
    /// The branch voltages at the local voltages `x`. A transient with `uic`
    /// starts from the inner junctions alone.
    pub(super) fn branches(&self, x: &[f64], cold: bool) -> Branches {
        let across = |a: usize, b: usize| (x[a] - x[b]) * self.ty;
        let (be, bc) = (across(self.bi, self.ei), across(self.bi, self.ci));
        if cold {
            return Branches {
                junctions: [be, be, bc, bc, 0., 0.],
                ..Branches::default()
            };
        }
        Branches {
            junctions: [
                be,
                across(self.bx, self.ei),
                bc,
                across(self.bi, self.cx),
                across(self.bx, self.bp),
                across(self.si, self.bp),
            ],
            drops: [
                across(self.cx, self.ci),
                across(self.bx, self.bi),
                across(self.bp, self.cx),
            ],
            heat: self.heat.as_ref().map_or(0., |_| x[4]),
        }
    }
    /// The branch voltages that an operating point starts from.
    pub(super) fn starting(&self) -> Branches {
        let edge = self.ty * self.vcrit;
        Branches {
            junctions: [edge, edge, -edge, 0., 0., -edge],
            ..Branches::default()
        }
    }
    /// Sets the private nodes of the local voltages `x` for a start with the
    /// base-emitter voltage `be` and the collector-emitter voltage `ce`.
    pub(super) fn start(&self, x: &mut [f64], be: f64, ce: f64) {
        for (node, outer) in [(self.cx, 0), (self.bx, 1), (self.ei, 2), (self.si, 3)] {
            x[node] = x[outer];
        }
        x[self.bp] = x[1];
        x[self.bi] = x[2] + be;
        x[self.ci] = x[2] + ce;
        if self.heat.is_some() {
            x[4] = 0.;
        }
        if let Some(phase) = &self.phase {
            [x[phase.first], x[phase.second]] = [0.; 2];
        }
    }
    /// A direction of the dual numbers that no electrical equation of a device
    /// with `size` nodes uses.
    fn lane(&self, size: usize) -> usize {
        if self.fifth {
            4
        } else {
            size
        }
    }
    /// The tangent of ngspice at the branch voltages `held`, extrapolated to
    /// the node voltages `x`. Also returns the currents that decide
    /// convergence, each with its change on the way to `x`.
    pub(super) fn held(&self, x: &[f64], held: &Branches) -> (Out, Vec<(f64, f64)>) {
        // One free direction of the dual numbers carries the distance of the
        // nodes from the held voltages.
        let lane = self.lane(x.len());
        let mut v = vars(x);
        if self.heat.is_some() {
            v[4] = D::c(held.heat);
        }
        let at = |rise: f64| match self.warmed(self.temp + rise) {
            Some(p) => self.biased(&p, self.temp + rise, &v, 1., false, Some((held, lane))),
            None => (self.unknown(x.len()), Vec::new()),
        };
        let (mut out, tests) = at(held.heat);
        let scale = self.area * self.mult;
        let tests = tests
            .iter()
            .map(|d| (scale * d.v, scale * d.g[lane]))
            .collect();
        for value in out.i.iter_mut().chain(&mut out.q) {
            value.v += value.g[lane];
        }
        let Some(h) = &self.heat else {
            for value in out.i.iter_mut().chain(&mut out.q) {
                value.g[lane] = 0.;
            }
            return (out, tests);
        };
        let moved = x[4] - held.heat;
        // The slopes of the heat have the wrong sign in ngspice.
        let heat = &mut out.i[4];
        heat.v -= 2. * heat.g[lane];
        for slope in &mut heat.g {
            *slope = -*slope;
        }
        let dt = 1e-3;
        let (cooler, hotter) = (at(held.heat - dt).0, at(held.heat + dt).0);
        for (row, value) in out.i.iter_mut().enumerate() {
            let slope = (hotter.i[row].v - cooler.i[row].v) / (2. * dt);
            let slope = if row == 4 { -slope } else { slope };
            value.g[lane] = slope;
            value.v += slope * moved;
        }
        for value in &mut out.q {
            value.g[lane] = 0.;
        }
        for (row, y) in [
            (&mut out.i[4], scale / h.resistance),
            (&mut out.q[4], scale * h.capacitance),
        ] {
            row.g[4] += y;
            row.v += y * moved;
        }
        (out, tests)
    }
    /// The card at `temperature` in kelvin, if it is defined there.
    fn warmed(&self, temperature: f64) -> Option<std::borrow::Cow<'_, Card>> {
        let Some(h) = &self.heat else {
            return Some(std::borrow::Cow::Borrowed(&self.p));
        };
        // As in ngspice, the rise scales the card of the ambient temperature.
        let mut p = self.p.clone();
        let valid = temperature > 1.
            && p.temperature(&h.params, temperature, self.temp, "VBIC")
                .is_ok();
        valid.then_some(std::borrow::Cow::Owned(p))
    }
    fn unknown(&self, size: usize) -> Out {
        Out {
            i: vec![D::c(f64::NAN); size],
            q: vec![D::c(0.); size],
            track: vec![],
            src: vec![],
        }
    }
    pub(super) fn eval(&self, v: &[D], lam: f64, noise: bool, ac: bool) -> Out {
        if self.cold {
            let x: Vec<f64> = v.iter().map(|v| v.v).collect();
            let lane = self.lane(x.len());
            let bias = Some((&self.branches(&x, true), lane));
            let mut out = self.biased(&self.p, self.temp, v, lam, noise, bias).0;
            for value in out.i.iter_mut().chain(&mut out.q) {
                value.g[lane] = 0.;
            }
            if let Some(h) = &self.heat {
                let scale = self.area * self.mult;
                out.i[4].g[4] = scale / h.resistance;
                out.q[4].g[4] = scale * h.capacitance;
            }
            return out;
        }
        let Some(h) = &self.heat else {
            return self.stamp(&self.p, self.temp, v, lam, noise);
        };
        // Perturb only temperature; the electrical Jacobian and the
        // power derivatives with respect to bias are differentiated by AD.
        let at = |temperature: f64, noise| match self.warmed(temperature) {
            Some(p) => self.stamp(&p, temperature, v, lam, noise),
            None => self.unknown(v.len()),
        };
        let t = self.temp + v[4].v;
        let mut out = at(t, noise);
        let dt = 1e-3;
        let lo = at(t - dt, false);
        let hi = at(t + dt, false);
        for ((value, l), r) in out
            .i
            .iter_mut()
            .chain(&mut out.q)
            .zip(lo.i.iter().chain(&lo.q))
            .zip(hi.i.iter().chain(&hi.q))
        {
            value.g[4] += (r.v - l.v) / (2. * dt);
        }
        if ac {
            // The reference small-signal and pole-zero loaders use
            // the opposite sign for the heat-source Jacobian, keeping
            // the shunt conductance and thermal capacitance unchanged.
            for slope in &mut out.i[4].g {
                *slope = -*slope;
            }
            out.i[4].g[4] += 2. * self.area * self.mult / h.resistance;
        }
        out
    }
    fn stamp(&self, p: &Card, temperature: f64, v: &[D], lam: f64, noise: bool) -> Out {
        self.biased(p, temperature, v, lam, noise, None).0
    }
    /// The equations at the node voltages `v`, or at held branch voltages. The
    /// direction next to those gets the distance of the nodes from them. Also
    /// returns the currents that decide convergence.
    fn biased(
        &self,
        p: &Card,
        temperature: f64,
        v: &[D],
        lam: f64,
        noise: bool,
        bias: Option<(&Branches, usize)>,
    ) -> (Out, Vec<D>) {
        let (ci, cx, bi, bx, ei, bp, si) = (
            self.ci, self.cx, self.bi, self.bx, self.ei, self.bp, self.si,
        );
        let voltage = |a: usize, b: usize| (v[a] - v[b]) * self.ty;
        let branch = |a: usize, b: usize, of: fn(&Branches) -> f64| {
            let mut u = voltage(a, b);
            if let Some((held, lane)) = bias {
                u.g[lane] = u.v - of(held);
                u.v = of(held);
            }
            u
        };
        let be = branch(bi, ei, |b| b.junctions[0]);
        let bex = branch(bx, ei, |b| b.junctions[1]);
        let bc = branch(bi, ci, |b| b.junctions[2]);
        let bcx = branch(bi, cx, |b| b.junctions[3]);
        let bep = branch(bx, bp, |b| b.junctions[4]);
        let bcp = branch(si, bp, |b| b.junctions[5]);
        let vt = temperature * K_Q;
        let zero = D::c(0.);
        let junction = |u: D, n: f64| (u / (n * vt)).lexp() - 1.;
        let dep_be = |u| depletion(u, p.pe, p.me, p.fc, p.aje, 0., 0.);
        let dep_bc = |u| depletion(u, p.pc, p.mc, p.fc, p.ajc, p.vrt, p.art);
        let qbe = dep_be(be);
        let qbc = dep_bc(bc);
        let forward = p.is * junction(be, p.nf);
        let back = |bc: D| p.is * p.isrr * junction(bc, p.nr);
        let reverse = back(bc);
        // Base charge: smooth lower bound on Early modulation, followed by
        // either the VBIC or Gummel-Poon high-injection law.
        let base = |be: D, bc: D| {
            let early = 1. + dep_be(be) * reciprocal(p.ver) + dep_bc(bc) * reciprocal(p.vef);
            let q1 = 0.5 * (early + 1e-4 + ((early - 1e-4).sq() + 1e-8).sqrt());
            let injection = 4. * (forward * reciprocal(p.ikf) + back(bc) * reciprocal(p.ikr));
            let qb = if p.qbm < 0.5 {
                (q1 + (q1.powf(1. / p.nkf) + injection).maxf(1e-30).powf(p.nkf)) * 0.5
            } else {
                q1 * (1. + (1. + injection).maxf(1e-30).powf(p.nkf)) * 0.5
            };
            (q1, qb)
        };
        let (q1, qb) = base(be, bc);
        let transport = (forward - reverse) / qb;
        let below = |bep: D, bc: D| {
            p.isp * (p.wsp * junction(bep, p.nfp) + (1. - p.wsp) * junction(bc, p.nfp))
        };
        let parasitic = below(bep, bc);
        let qbp = 0.5 * (1. + (1. + 4. * parasitic * reciprocal(p.ikp)).maxf(1e-30).sqrt());
        let iccp = (parasitic - p.isp * junction(bcp, p.nfp)) / qbp;
        let emitter = |u: D| {
            let mut current = p.ibei * junction(u, p.nei) + p.iben * junction(u, p.nen);
            if p.vbbe > 0. {
                let scale = p.nbbe * vt;
                current =
                    current - p.ibbe * (((-u - p.vbbe) / scale).lexp() - (-p.vbbe / scale).exp());
            }
            current
        };
        let ibe = p.wbe * emitter(be);
        let ibex = (1. - p.wbe) * emitter(bex);
        let mut ibc = p.ibci * junction(bc, p.nci) + p.ibcn * junction(bc, p.ncn);
        if p.avc1 > 0. {
            let barrier = p.pc - bc;
            let field = 0.5 * (barrier + (barrier.sq() + 0.01).sqrt());
            ibc =
                ibc - (transport - ibc) * p.avc1 * field * (-p.avc2 * field.powf(p.mc - 1.)).lexp();
        }
        let ibep = p.ibeip * junction(bep, p.nci) + p.ibenp * junction(bep, p.ncn);
        let ibcp = p.ibcip * junction(bcp, p.ncip) + p.ibcnp * junction(bcp, p.ncnp);
        // Conductivity modulation and velocity saturation in the epitaxial layer.
        let kirk = |u: D| (1. + p.gamm * (u / vt).lexp()).sqrt();
        let (ki, kx) = (kirk(bc), kirk(bcx));
        let drop = branch(cx, ci, |b| b.drops[0]);
        let ohmic = drop + vt * (ki - kx - ((ki + 1.) / (kx + 1.)).ln());
        let field = reciprocal(p.vo);
        let factor = 0.5 * field * reciprocal(p.hrcf);
        let limit = |u: D, w: D| {
            let excess = field * w / (1. + factor * (u.sq() + 0.01).sqrt());
            w / (p.rci * lam * (1. + excess.sq()).sqrt())
        };
        let irci = limit(drop, ohmic);
        let scale = self.area * self.mult;
        let signed = scale * self.ty;
        let mut i = vec![zero; v.len()];
        let mut q = vec![zero; v.len()];
        let mut src = Vec::new();
        let stamp = |rows: &mut [D], a: usize, b: usize, x: D| {
            rows[a] = rows[a] + signed * x;
            rows[b] = rows[b] - signed * x;
        };
        // Delay only forward transport. Impact ionization, heat and
        // stored transit charge use the instantaneous, undelayed currents.
        let collector = if let Some(x) = &self.phase {
            let u = v[x.first];
            let w = v[x.second];
            i[x.first] = w - signed * forward / qb;
            i[x.second] = w - u;
            q[x.first] = u * x.delay;
            q[x.second] = w * (x.delay / 3.);
            w / signed - reverse / qb
        } else {
            transport
        };
        stamp(&mut i, ci, ei, collector);
        let mut tests = vec![collector, iccp];
        let mut power = transport * (be - bc);
        for (a, b, u, current) in [
            (bx, si, bep - bcp, iccp),
            (bi, ei, be, ibe),
            (bx, ei, bex, ibex),
            (bi, ci, bc, ibc),
            (bx, bp, bep, ibep),
            (si, bp, bcp, ibcp),
            (cx, ci, drop, irci),
        ] {
            power = power + current * u;
            stamp(&mut i, a, b, current);
        }
        for (a, b, u, current) in [
            (bi, ei, be, ibe),
            (bx, ei, bex, ibex),
            (bi, ci, bc, ibc),
            (bx, bp, bep, ibep),
            (si, bp, bcp, ibcp),
            (cx, ci, drop + bc + bcx, irci),
        ] {
            let leak = u * (self.gmin / scale);
            tests.push(current + leak);
            stamp(&mut i, a, b, leak);
        }
        let mut thermal = |a: usize, b: usize, g: f64| {
            if noise && a != b {
                src.push(Src {
                    p: a,
                    q: b,
                    white: 4. * KB * temperature * scale * g.abs(),
                    flick: None,
                });
            }
        };
        if noise {
            let z = D::var(drop.v, 0);
            let gr = limit(z, z + (ohmic.v - drop.v)).g[0];
            thermal(cx, ci, gr);
        }
        for (a, b, u, r, f) in [
            (0, cx, voltage(0, cx), p.rcx, D::c(1.)),
            (1, bx, voltage(1, bx), p.rbx, D::c(1.)),
            (2, ei, voltage(2, ei), p.re, D::c(1.)),
            (3, si, voltage(3, si), p.rs, D::c(1.)),
            (bx, bi, branch(bx, bi, |b| b.drops[1]), p.rbi, qb),
            (bp, cx, branch(bp, cx, |b| b.drops[2]), p.rbp, qbp),
        ] {
            if a == b {
                continue;
            }
            let g = f / (r * lam);
            power = power + u.sq() * g;
            stamp(&mut i, a, b, u * g);
            if [bx, bp].contains(&a) {
                tests.push(u * g);
            }
            // ngspice-42 refers the peripheral base thermal source to RE.
            if a == bp {
                thermal(2, ei, g.v);
            } else {
                thermal(a, b, g.v);
            }
        }
        if noise {
            for (a, b, current, flicker) in [
                (ci, ei, transport, false),
                (bi, ei, ibe, true),
                (bx, bp, ibep, true),
                (bx, si, iccp, false),
            ] {
                let amps = (scale * current.v).abs();
                let flick = if flicker && p.kfn > 0. {
                    Some((
                        self.mult * p.kfn * (amps / self.mult).max(1e-38).powf(p.afn),
                        p.bfn,
                    ))
                } else {
                    None
                };
                src.push(Src {
                    p: a,
                    q: b,
                    white: 2. * Q * amps,
                    flick: None,
                });
                if flick.is_some() {
                    src.push(Src {
                        p: a,
                        q: b,
                        white: 0.,
                        flick,
                    });
                }
            }
        }
        let onset = if forward.v <= 0. {
            zero
        } else if p.itf > 0. {
            (forward / (forward + p.itf)).sq()
        } else {
            D::c(1.)
        };
        let transit = |q1: D, qb: D, bc: D| {
            let time = p.tf
                * (1. + p.qtf * q1)
                * (1. + p.xtf * (bc * (reciprocal(p.vtf) / 1.44)).lexp() * onset);
            time * forward / qb
        };
        // The charges of the base-emitter and parasitic junctions have no slope
        // for the base-collector voltage in an iteration of ngspice.
        let still = D::c(bc.v);
        let (diffusion, buried) = if bias.is_some() {
            let (q1, qb) = base(be, still);
            (transit(q1, qb, still), below(bep, still))
        } else {
            (transit(q1, qb, bc), parasitic)
        };
        let stored = [
            (bi, ei, p.cje * p.wbe * qbe + diffusion),
            (bx, ei, p.cje * (1. - p.wbe) * dep_be(bex)),
            (bi, ci, p.cjc * qbc + p.tr * reverse + p.qco * ki),
            (bi, cx, p.qco * kx),
            (bx, bp, p.cjep * dep_bc(bep) + p.tr * buried),
            (1, 2, p.cbeo * voltage(1, 2)),
            (1, 0, p.cbco * voltage(1, 0)),
            (
                si,
                bp,
                p.cjcp * depletion(bcp, p.ps, p.ms, p.fc, p.ajs, 0., 0.) + p.ccso * bcp,
            ),
        ];
        for (a, b, charge) in stored {
            stamp(&mut q, a, b, charge);
        }
        let track = stored.iter().map(|(_, _, x)| scale * x.v).collect();
        if let Some(h) = &self.heat {
            i[4] = scale * (v[4] / h.resistance - power);
            q[4] = v[4] * (scale * h.capacitance);
        }
        (Out { i, q, track, src }, tests)
    }
}

#[cfg(test)]
mod tests {

    // Independent terminal measurements from ngspice-42. This card exercises
    // every series branch, the parasitic transistor and both depletion knees.
    const MODEL: &str = "is=2e-16 nf=1.01 nr=1.02 ibei=1e-18 iben=4e-15 nen=2 ibci=1e-16
+ ibcn=1e-14 ncn=2 vef=80 ver=15 ikf=3m ikr=2m cje=2p cjc=.5p pe=.78 pc=.69
+ me=.32 mc=.39 fc=.85 tf=50p tr=3n xtf=1.2 vtf=4 itf=1m qtf=.01 cbco=40f cbeo=.1p
+ rcx=2 rci=5 rbx=10 rbi=30 re=.8 rs=4 rbp=12 wbe=.8 qco=2p gamm=2e-13 vo=1
+ hrcf=1.5 cjep=.3p cjcp=1p ccso=.2p isp=1e-17 wsp=.6 ikp=5m ibeip=1e-17
+ ibcip=1e-16 avc1=.02 avc2=2 aje=.02 ajc=.01 vrt=3 art=.1 xre=1.5 xrbi=.8 tnf=.0001";
    fn simulate(deck: &str) -> crate::Plot {
        crate::run(deck, &std::sync::atomic::AtomicBool::new(false))
            .unwrap()
            .0
            .remove(0)
    }
    fn values<'a>(plot: &'a crate::Plot, name: &str) -> &'a [f64] {
        &plot.traces.iter().find(|t| t.name == name).unwrap().values
    }
    fn check(got: f64, expected: f64, rel: f64) {
        assert!(
            (got - expected).abs() <= rel * expected.abs() + 1e-15,
            "{got:e} vs {expected:e}"
        );
    }
    #[test]
    fn polarity_temperature_and_reverse_transport() {
        for (kind, level, sign) in [("npn", 4, 1.), ("pnp", 9, -1.)] {
            for (t, vc, ic, ib) in [
                (-40, 2., -1.32723878876e-6, 8.12326222954e-9),
                (27, 2., -1.69762431605e-4, 5.36184836711e-7),
                (125, 2., -4.77400469535e-3, -6.42866067050e-5),
                (27, -0.1, 2.00085830612e-3, -1.45488844321e-3),
            ] {
                let plot=simulate(&format!("VBIC\n.temp {t}\n.options reltol=1e-8 abstol=1e-15 vntol=1e-12\nvc c 0 {}\nvb b 0 {}\nve e 0 0\nvs s 0 {}\nq1 c b e s qm\n.model qm {kind}(level={level} {MODEL})\n.op\n.end",vc*sign,0.72*sign,-0.5*sign));
                check(values(&plot, "i(vc)")[0], ic * sign, 1e-6);
                check(values(&plot, "i(vb)")[0], ib * sign, 1e-6);
                let kcl: f64 = ["i(vc)", "i(vb)", "i(ve)", "i(vs)"]
                    .iter()
                    .map(|n| values(&plot, n)[0])
                    .sum();
                assert!(kcl.abs() < 1e-11);
            }
        }
    }

    fn deck(model: &str, ac: bool) -> String {
        let analysis = if ac { ".ac dec 1 1k 10g" } else { ".op" };
        format!("VBIC\nvc c 0 .12\nvb b 0 .72 ac 1\nvs s 0 -.5\nq1 c b 0 s qm\n.model qm npn(level=4 {model})\n.temp 60\n{analysis}\n.end")
    }
    fn setup_error(model: &str) -> String {
        match crate::run(
            &deck(model, false),
            &std::sync::atomic::AtomicBool::new(false),
        ) {
            Ok(_) => panic!("expected an error for {model}"),
            Err(e) => e.to_string(),
        }
    }

    const ALIASES: [(&str, &str); 11] = [
        ("vo", "v0"),
        ("cbeo", "cbe0"),
        ("cbco", "cbc0"),
        ("qco", "qc0"),
        ("xvo", "xv0"),
        ("xrcx", "xrc"),
        ("xrbx", "xrb"),
        ("vbe_max", "bvbe"),
        ("vbc_max", "bvbc"),
        ("vce_max", "bvce"),
        ("vsub_max", "bvsub"),
    ];
    // MODEL plus the temperature exponents and limits it lacks, hot enough to use them.
    const ALIAS_CARD: &str =
        "tnom=40 xvo=.7 xrcx=1.2 xrbx=.9 vbe_max=5 vbc_max=40 vce_max=50 vsub_max=60";

    fn respell(model: &str, from: impl Fn(&str) -> Option<&'static str>) -> String {
        model
            .split_whitespace()
            .map(|token| match token.split_once('=') {
                Some((name, value)) => match from(name) {
                    Some(to) => format!("{to}={value}"),
                    None => token.to_string(),
                },
                None => token.to_string(),
            })
            .collect::<Vec<_>>()
            .join(" ")
    }
    fn canonical_to_alias(name: &str) -> Option<&'static str> {
        ALIASES.iter().find(|(c, _)| *c == name).map(|(_, a)| *a)
    }

    #[test]
    fn upstream_aliases_match_canonical_dc_and_ac() {
        let canonical = format!("{} {ALIAS_CARD}", MODEL.replace("\n+", " "));
        let aliased = respell(&canonical, canonical_to_alias);
        for (_, alias) in ALIASES {
            assert!(
                aliased
                    .split_whitespace()
                    .any(|t| t.starts_with(&format!("{alias}="))),
                "{alias} not exercised"
            );
        }
        for ac in [false, true] {
            let (c, a) = (
                simulate(&deck(&canonical, ac)),
                simulate(&deck(&aliased, ac)),
            );
            let names: &[&str] = if ac {
                &["i(vc)", "i(vb)", "phase(i(vc))", "phase(i(vb))"]
            } else {
                &["i(vc)", "i(vb)", "i(vs)"]
            };
            for n in names {
                assert_eq!(values(&c, n), values(&a, n), "{n} ac={ac}");
            }
        }
    }

    #[test]
    fn aliases_reach_the_equations() {
        // Forward bias the base-collector junction to exercise quasi-saturation charge.
        let hot = format!("{} {ALIAS_CARD}", MODEL.replace("\n+", " "));
        let reference = |ac| simulate(&deck(&hot, ac));
        // Each alias is respelled with a different value; the answer must move.
        for (alias, name, value, ac, trace) in [
            ("v0", "vo", "5", false, "i(vc)"),
            ("cbe0", "cbeo", "5p", true, "i(vb)"),
            ("cbc0", "cbco", "5p", true, "i(vb)"),
            ("qc0", "qco", "9p", true, "i(vc)"),
            ("xv0", "xvo", "2", false, "i(vc)"),
            ("xrc", "xrcx", "3", false, "i(vc)"),
            ("xrb", "xrbx", "3", false, "i(vb)"),
        ] {
            let changed = hot
                .split_whitespace()
                .map(|t| match t.split_once('=') {
                    Some((n, _)) if n == name => format!("{alias}={value}"),
                    _ => t.to_string(),
                })
                .collect::<Vec<_>>()
                .join(" ");
            let (before, after) = (reference(ac), simulate(&deck(&changed, ac)));
            assert_ne!(values(&before, trace), values(&after, trace), "{alias}");
        }
    }

    #[test]
    fn duplicate_parameters_still_fail() {
        for (model, spelling) in [
            ("vo=1 v0=2", "vo"),
            ("v0=2 vo=1", "vo"),
            ("cbeo=1f cbe0=1f", "cbeo"),
            ("cbco=1f cbc0=1f", "cbco"),
            ("qco=1p qc0=1p", "qco"),
            ("xvo=1 xv0=1", "xvo"),
            ("xrcx=1 xrc=1", "xrcx"),
            ("xrbx=1 xrb=1", "xrbx"),
            ("vbe_max=5 bvbe=5", "vbe_max"),
            ("vbc_max=5 bvbc=5", "vbc_max"),
            ("vce_max=5 bvce=5", "vce_max"),
            ("vsub_max=5 bvsub=5", "vsub_max"),
        ] {
            let e = setup_error(model);
            assert!(
                e.contains(&format!("parameter `{spelling}` is given more than once")),
                "{model}: {e}"
            );
        }
    }

    #[test]
    fn complex_admittance() {
        let plot=simulate(&format!("VBIC\nvc c 0 2\nvb b 0 .72 ac 1\nvs s 0 -.5\nq1 c b 0 s qm\n.model qm npn(level=4 {MODEL})\n.ac dec 1 1k 10g\n.end"));
        for (name, re, im) in [
            ("i(vc)", 0.007033137152998809, 0.005254370769030094),
            ("i(vb)", -0.03933886213930661, -0.03548244375129726),
        ] {
            let r = *values(&plot, name).last().unwrap();
            let angle = values(&plot, &format!("phase({name})"))
                .last()
                .unwrap()
                .to_radians();
            check(r * angle.cos(), re, 1e-5);
            check(r * angle.sin(), im, 1e-5);
        }
    }
    #[test]
    fn thermal_shot_and_flicker() {
        for (kf, low, high) in [
            (0., 5.89028187870e-8, 7.70897504944e-9),
            (1e-15, 2.36713209396e-7, 7.70897590132e-9),
        ] {
            let plot=simulate(&format!("VBIC\nvcc vcc 0 3\nrc vcc c 2k\nvin in 0 .72 ac 1\nrb in b 1k\nq1 c b 0 qm\n.model qm npn(level=4 {MODEL} kfn={kf} afn=1.1 bfn=.95)\n.noise v(c) vin dec 2 1 1e8 1\n.end"));
            let spectrum = values(&plot, "onoise_spectrum");
            check(spectrum[0], low, 2e-4);
            check(*spectrum.last().unwrap(), high, 2e-4);
        }
    }

    const HEATED: &str = "Temperature and delay
vb b 0 0.72 ac 1
vc c 0 2
q1 c b 0 0 dt qmod
.model qmod npn level=4 is=1e-16 ibei=1e-18 rth=500 cth=1u td=10p";

    #[test]
    fn electrothermal_power_balance_and_dc_transport() {
        let p = simulate(&format!("{HEATED}\n.op\n.end"));
        let rise = values(&p, "v(dt)")[0];
        let power = -0.72 * values(&p, "i(vb)")[0] - 2. * values(&p, "i(vc)")[0];
        check(rise, 500. * power, 1e-6);
        check(rise, 0.1242455475773685, 5e-6);
        check(
            values(&p, "v(q1#xf1)")[0],
            values(&p, "v(q1#xf2)")[0],
            1e-10,
        );
    }

    #[test]
    fn excess_phase_and_thermal_feedback() {
        let p = simulate(&format!("{HEATED}\n.ac dec 1 1 1e11\n.end"));
        // ngspice 47, low frequency thermal feedback and forward delay at 100 GHz.
        for (name, k, re, im) in [
            ("v(dt)", 0, -4.765767467472397, 0.01485861602169253),
            ("v(q1#xf1)", 11, 2.553963602294421e-5, -8.108815284392874e-4),
            (
                "v(q1#xf2)",
                11,
                -3.105485025257809e-4,
                -1.604702656937498e-4,
            ),
        ] {
            let phase = values(&p, &format!("phase({name})"))[k].to_radians();
            let magnitude = values(&p, name)[k];
            check(magnitude * phase.cos(), re, 1e-5);
            check(magnitude * phase.sin(), im, 1e-5);
        }
    }

    #[test]
    fn shared_thermal_terminal_tracks_rc_step() {
        // Two unbiased devices sharing a heat source. Rth=50 K/W,
        // Cth=2 uJ/K gives a 100 us time constant.
        let p = simulate(
            "Thermal transient
.subckt package dt
q1 0 0 0 0 dt mod
.model mod npn level=9 rth=100 cth=1u
.ends
x1 dt package
x2 dt package
ip 0 dt pulse(0 0.1 1u 1n 1n 1m 2m)
.tran 1u 101u
.end",
        );
        check(
            *values(&p, "v(dt)").last().unwrap(),
            5. * (1. - (-1f64).exp()),
            1e-4,
        );
    }
}
