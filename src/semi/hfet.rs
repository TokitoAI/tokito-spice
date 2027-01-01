//! Heterostructure FETs (Z levels 5 and 6). The sheet density, transport
//! and gate charge partition share a channel, with separate gate junctions.
use super::*;

macro_rules! keys {
    ($($name:literal),*) => {&[
        ("level",&[]), ("vto",&["vt0"]), ("lambda",&[]), ("eta",&[]),
        ("mu",&[]), ("di",&[]), ("deltad",&[]), ("delta",&[]), ("vs",&[]),
        ("sigma0",&[]), ("vsigmat",&[]), ("vsigma",&[]), ("nmax",&[]),
        ("gamma",&[]), ("p",&[]), ("m",&[]), ("mc",&[]), ("eta1",&[]),
        ("eta2",&[]), ("d1",&[]), ("d2",&[]), ("vt1",&[]), ("vt2",&[]),
        ("epsi",&[]), ("rd",&[]), ("rs",&[]), ("rsi",&[]), ("rdi",&[]),
        ("kmu",&[]), ("kvto",&[]), ("klambda",&[]), ("ggr",&[]), ("del",&[]),
        $(($name,&[]),)*
    ]};
}
const HFET1: Table = keys!(
    "rg", "ri", "rf", "rgs", "rgd", "js1d", "js1s", "js2d", "js2s", "m1d", "m1s", "m2d", "m2s",
    "cds", "gatemod", "ck1", "ck2", "cm1", "cm2", "cm3", "mt1", "mt2", "mv1", "astar", "phib",
    "talpha", "a1", "a2", "tf", "fgds", "kappa", "delf"
);
const HFET2: Table = keys!("js", "n", "knmax", "cf");

pub(super) struct Hfet {
    p: Pm,
    first: bool,
    ty: f64,
    mult: f64,
    t: f64,
    w: f64,
    l: f64,
    mu: f64,
    threshold: f64,
    lambda: f64,
    nmax: f64,
    vs: f64,
    eps: f64,
    vt1: f64,
    vt2: f64,
    eta: f64,
    gmin: f64,
    dp: usize,
    gp: usize,
    sp: usize,
    dc: usize,
    sc: usize,
    branches: Vec<(usize, usize, f64)>,
    history: Option<Meyer>,
}

pub(super) fn build(
    d: &Device,
    temp: f64,
    tnom: f64,
    label: &str,
    negative: bool,
) -> Result<Core, String> {
    need(d.nodes.len() - d.internal == 3, || {
        format!("{label}: expected drain, gate and source")
    })?;
    let first = d.model.params.get("level") == Some(&5.);
    let p = Pm::parse(
        &d.model.params,
        if first { HFET1 } else { HFET2 },
        &[],
        label,
    )?;
    let ip = Pm::parse(
        &d.params,
        &[
            ("temp", &[]),
            ("dtemp", &[]),
            ("w", &[]),
            ("l", &[]),
            ("m", &[]),
            ("off", &[]),
            ("icvds", &[]),
            ("icvgs", &[]),
        ],
        &[],
        label,
    )?;
    let t = instance_kelvin(&ip, temp, label)?;
    let dt = t - (tnom + CTOK);
    let ty = if negative { -1. } else { 1. };
    let w = ip.or("w", 20e-6);
    let l = ip.or("l", 1e-6);
    let mult = ip.or("m", 1.);
    let vto = p.or("vto", 0.15 * ty);
    let base = if first { ty * vto } else { vto };
    let threshold = ty * vto - dt * p.or("kvto", 0.);
    let lambda = p.or("lambda", 0.15) + dt * p.or("klambda", 0.);
    let mu = p.or("mu", if negative { 0.03 } else { 0.4 }) - dt * p.or("kmu", 0.);
    let eta = p.or("eta", if negative { 1.4 } else { 1.28 });
    let vs = p.or("vs", if negative { 8e4 } else { 1.5e5 });
    let eps = p.or("epsi", 12.244 * 8.85418e-12);
    let nmax = p.or("nmax", 2e16) - dt * p.or("knmax", 0.);
    let vt1 = p.or(
        "vt1",
        base + Q * p.or("nmax", 2e16) * p.or("di", 40e-9) / eps,
    );
    let vt2 = p.or("vt2", base);
    need(
        [w, l, mult, mu, eta, vs, nmax, eps].iter().all(|x| *x > 0.),
        || format!("{label}: invalid HFET dimensions or transport parameters"),
    )?;
    for name in [
        "m", "mc", "gamma", "eta1", "eta2", "d1", "d2", "di", "vsigma", "n", "m1d", "m2d", "m1s",
        "m2s", "mt1", "mt2", "mv1", "tf",
    ] {
        need(p.or(name, 1.) > 0., || {
            format!("{label}: {name} must be positive")
        })?;
    }
    let mut owner = vec![0, 1, 2];
    let mut branches = vec![];
    let mut node = |base: usize, key: &str| -> Result<usize, String> {
        let r = p.or(key, 0.);
        need(r >= 0., || format!("{label}: negative {key}"))?;
        if r == 0. {
            return Ok(base);
        }
        let k = owner.len();
        owner.push(owner[base]);
        branches.push((base, k, 1. / r));
        Ok(k)
    };
    let dp = node(0, "rd")?;
    let gp = node(1, "rg")?;
    let sp = node(2, "rs")?;
    let dc = node(dp, "rf")?;
    let sc = node(sp, "ri")?;
    let model = Hfet {
        p,
        first,
        ty,
        mult,
        w,
        l,
        t,
        mu,
        threshold,
        lambda,
        nmax,
        vs,
        eps,
        vt1,
        vt2,
        eta,
        gmin: d.gmin / mult,
        dp,
        gp,
        sp,
        dc,
        sc,
        branches,
        history: d.meyer_state.as_deref().copied(),
    };
    Ok(Core {
        kind: Kind::Hfet(Box::new(model)),
        nt: 3,
        ni: owner.len() - 3,
        owner,
        label: label.into(),
        gmin: d.gmin,
    })
}

// Bounded power-law interpolation from x to the saturation limit.
fn limit(x: D, ceiling: D, power: f64) -> D {
    x / (1. + (x / ceiling).powf(power)).powf(1. / power)
}

struct Channel {
    id: D,
    sat: D,
    drive: D,
    cs: f64,
    cd: f64,
}
impl Hfet {
    fn channel(&self, gate: D, ds: D) -> Channel {
        let p = &self.p;
        let vt = KOQ * self.t;
        let excess = gate - self.threshold;
        let sub = p.or("sigma0", 0.057)
            / (1. + ((excess - p.or("vsigmat", 0.3)) / p.or("vsigma", 0.1)).lexp());
        let over = excess + ds * sub;
        let drive = 0.5
            * (over
                + 2. * vt
                + ((over - 2. * vt).sq() + (2. * vt * p.or("delta", 3.)).powi(2)).sqrt());
        let fringe = p.or(
            "cf",
            if self.first {
                0.5 * self.eps * self.w
            } else {
                0.
            },
        );
        let swing = self.eta * vt;
        let depth = p.or("di", 40e-9) + p.or("deltad", 4.5e-9);
        let normalized = over / swing;
        let soft = if normalized.v > 40. {
            normalized - std::f64::consts::LN_2
        } else {
            let e = 0.5 * normalized.exp();
            e.chain(e.v.ln_1p(), 1. / (1. + e.v))
        };
        let mut sheet = soft * (self.eps * swing / (Q * depth));
        if p.has("eta2") && p.has("d2") {
            let s = p.or("eta2", 2.) * vt;
            let second = self.eps * s / (2. * Q * p.or("d2", 2e-7))
                * ((over + self.threshold - self.vt2) / s).lexp();
            if sheet.v + second.v > 0. {
                sheet = sheet * (second / (sheet + second))
            }
        }
        if sheet.v < 1e-38 {
            return Channel {
                id: D::c(0.),
                sat: drive * 0.5,
                drive,
                cs: fringe,
                cd: fringe,
            };
        }
        let gamma = p.or("gamma", 3.);
        let bounded = limit(sheet, D::c(self.nmax), gamma);
        let factor = Q * self.w * self.mu / self.l;
        let rs = p.or("rsi", 0.);
        let g = bounded * factor / (1. + bounded * factor * (rs + p.or("rdi", 0.)));
        let raw = sheet * factor;
        let field = drive * (self.mu / (self.vs * self.l));
        let knee = raw * drive / (1. + raw * rs + (1. + 2. * raw * rs + field.sq()).sqrt());
        let sat = limit(knee, D::c(Q * self.nmax * self.vs * self.w), gamma) / g;
        let id = g * (1. + self.lambda * ds) * limit(ds, sat, p.or("m", 3.));

        // The gate derivative is local to the channel, even when updating
        // charge history from constant terminal voltages.
        let slope = p.or("eta1", 2.) * vt;
        let inversion =
            1. / (p.or("d1", 30e-9) / self.eps + slope * ((self.vt1 - gate.v) / slope).exp());
        let cg = self.w * self.l * (Q * bounded.g[0] + inversion);
        let fraction = limit(ds, sat, p.or("mc", 3.)).v / sat.v;
        let weight = p.or("p", 1.);
        let split = weight + (1. - weight) * (-ds.v / sat.v).exp();
        let scale = 4. * cg / (3. * (1. + split));
        let cs = fringe + scale * (1. - ((1. - fraction) / (2. - fraction)).powi(2));
        let cd = fringe + scale * split * (1. - (2. - fraction).powi(-2));
        Channel {
            id,
            sat,
            drive,
            cs,
            cd,
        }
    }

    fn junction(&self, u: D, source: bool) -> D {
        let p = &self.p;
        let vt = KOQ * self.t;
        let area = 0.5 * self.w * self.l;
        let arg = -u.v * p.or("del", 0.04) / vt;
        let leak = area * p.or("ggr", if self.first { 40. } else { 0. }) * arg.min(100.).exp();
        // The reference AC stamp uses the opposite sign for the exponential term.
        let background = u.chain(leak * u.v, leak * (1. - arg));
        if !self.first {
            return background + area * p.or("js", 0.) * ((u / (vt * p.or("n", 5.))).lexp() - 1.);
        }
        let [j1, j2, m1, m2, r] = if source {
            ["js1s", "js2s", "m1s", "m2s", "rgs"]
        } else {
            ["js1d", "js2d", "m1d", "m2d", "rgd"]
        };
        let a = area * p.or(j1, 1.);
        let b = area * p.or(j2, 1.15e6);
        if a == 0. || b == 0. {
            return background;
        }
        let x = vt * p.or(m1, 1.32);
        let y = vt * p.or(m2, 6.9);
        if u.v <= -10. * x {
            return background + self.gmin * u - a;
        }
        let r = p.or(r, 90.);
        // Fit the low and high injection limits separately. For a resistive
        // contact solve z + log(z) = h, keeping Newton iterates positive.
        let seed = |s: f64, t: f64| {
            if r <= 0. {
                return s * (u.v / t).min(100.).exp_m1();
            }
            let h = (u.v + r * s) / t + (r * s / t).ln();
            let mut z = if h >= 1. { h } else { h.exp() };
            for _ in 0..7 {
                z = z * (1. + h - z.ln()) / (1. + z)
            }
            z * t / r - s
        };
        let lo = seed(a, x);
        let hi = seed(b * (a / b).powf(x / (x + y)), x + y);
        let guess = if lo * hi == 0. {
            0.5 * (lo + hi)
        } else {
            lo * hi / (lo + hi)
        };
        let slope = |i: f64| 1. / (r + x / (i + a) + y / (i + b));
        let gap = u.v - r * guess - x * (guess / a).ln_1p() - y * (guess / b).ln_1p();
        let current = (guess + gap * slope(guess)).max(-a) * 0.99999;
        background + u.chain(current, slope(current))
    }

    fn heated(&self, gs: D, ds: D, ch: &mut Channel) -> (D, D) {
        let p = &self.p;
        let vt = KOQ * self.t;
        let scale = 0.5 * self.w * self.l * p.or("astar", 4e4);
        let barrier = p.or("phib", 0.5);
        let saturation = scale * self.t.powi(2) * (-barrier / vt).exp();
        let source = if gs.v <= -5. * vt {
            gs * (-saturation / gs.v + self.gmin)
        } else {
            saturation * ((gs / (p.or("m2s", 6.9) * vt)).lexp() - 1.) + gs * self.gmin
        };
        let maximum = p.or("cm1", 3.) * ch.sat + p.or("cm2", 0.);
        let knee = p.or("ck1", 1.) * ch.sat + p.or("ck2", 0.);
        let bias = limit(ds, maximum, p.or("mt2", 9.9));
        let hot = self.t + p.or("talpha", 1200.) * bias * limit(bias, knee, p.or("mt1", 3.5));
        let drain =
            scale * hot.sq() * (((gs - bias) / p.or("m2d", 6.9) - barrier) / (KOQ * hot)).lexp()
                - saturation;
        let correction = limit(ds, p.or("cm3", 0.17) * ch.sat, p.or("mv1", 3.));
        ch.id = ch.id
            + p.or("a1", 0.) * ((1. + p.or("a2", 0.) * ch.drive * correction) * drain - source);
        (source, drain)
    }

    pub(super) fn iteration(&self) -> super::limit::zfet::Channel {
        let vt = KOQ * REFTEMP;
        let edge = super::limit::critical(KOQ * self.t, 1e-11);
        super::limit::zfet::Channel {
            nodes: [self.dp, self.gp, self.sp],
            ty: self.ty,
            mult: self.mult,
            threshold: self.threshold,
            junction: (!self.first).then_some((vt, edge)),
            contacts: self.first.then_some([self.sc, self.dc]),
        }
    }

    pub(super) fn eval(&self, v: &[D], lam: f64, next: Option<&mut Meyer>) -> Out {
        self.load(v, lam, next, false, None)
    }

    pub(super) fn eval_iteration(&self, v: &[D], contacts: Option<[f64; 2]>) -> Out {
        self.load(v, 1., None, true, contacts)
    }

    fn load(
        &self,
        v: &[D],
        lam: f64,
        next: Option<&mut Meyer>,
        iteration: bool,
        contacts: Option<[f64; 2]>,
    ) -> Out {
        let mut i = vec![D::c(0.); v.len()];
        let mut q = i.clone();
        let mut add = |a: usize, b: usize, j: D| {
            i[a] = i[a] + self.mult * j;
            i[b] = i[b] - self.mult * j;
        };
        for &(a, b, g) in &self.branches {
            add(a, b, g * (v[a] - v[b]) / lam)
        }
        let gs = self.ty * (v[self.gp] - v[self.sp]);
        let gd = self.ty * (v[self.gp] - v[self.dp]);
        let sign = if gs.v < gd.v { -1. } else { 1. };
        let ds = sign * (gs - gd);
        let gate = D::var(gs.v, 0);
        let bias = D::var(ds.v, 1);
        let mut ch = self.channel(gate, bias);
        let project = |d: D| D::c(d.v) + (gs - gs.v) * d.g[0] + (ds - ds.v) * d.g[1];
        let (source, drain) = if self.p.or("gatemod", 0.) != 0. {
            let (s, d) = self.heated(gate, bias, &mut ch);
            (project(s), project(d))
        } else {
            (self.junction(gs, true), self.junction(gd, false))
        };
        let mut id = project(ch.id);
        if iteration && sign < 0. {
            // The reverse load changes the sign of the channel current,
            // but keeps the forward gate transconductance in the stamp.
            id = id - 2. * (gs - gs.v) * ch.id.g[0];
        }
        add(self.dp, self.sp, self.ty * sign * id);
        add(self.gp, self.sp, self.ty * source);
        add(self.gp, self.dp, self.ty * drain);

        let prev = self.history.unwrap_or_default();
        let mut state = Meyer::default();
        let pairs = [(self.gp, self.sc), (self.gp, self.dc), (self.dp, self.sp)];
        let mut volts = pairs.map(|(a, b)| v[a] - v[b]);
        if let Some(contacts) = contacts {
            [volts[0].v, volts[1].v] = contacts.map(|v| self.ty * v);
        }
        let mut caps = [ch.cs, ch.cd, self.p.or("cds", 0.)];
        if sign < 0. {
            caps.swap(0, 1)
        }
        for (k, (a, b)) in pairs.into_iter().enumerate() {
            let charge = match prev.previous {
                Some(last) => prev.charge[k] + caps[k] * (volts[k] - last[k]),
                None => volts[k] * caps[k],
            };
            state.charge[k] = charge.v;
            q[a] = q[a] + self.mult * charge;
            q[b] = q[b] - self.mult * charge;
        }
        state.previous = Some(volts.map(|u| u.v));
        if let Some(out) = next {
            *out = state
        }
        Out {
            i,
            q,
            track: state.charge[..2].to_vec(),
            src: vec![],
        }
    }
}

// The AC gate stamp omits the hot-carrier current derivatives. Keep those
// derivatives in the DC Newton matrix, where they help convergence.
impl Hfet {
    pub(super) fn small_signal(&self, nodes: &[usize], x: &[f64], load: &mut crate::system::Load) {
        let p = &self.p;
        let (d, g, s) = (nodes[self.dp], nodes[self.gp], nodes[self.sp]);
        let vgs = D::var(self.ty * (x[g] - x[s]), 0);
        let sign = if self.ty * (x[d] - x[s]) < 0. {
            -1.
        } else {
            1.
        };
        let vds = D::var((x[d] - x[s]).abs(), 1);
        let mut channel = self.channel(vgs, vds);
        if p.or("gatemod", 0.) != 0. {
            let (_, drain) = self.heated(vgs, vds, &mut channel);
            let [gm, gd] = [self.mult * drain.g[0], self.mult * sign * drain.g[1]];
            for (col, delta) in [(g, gm), (d, gd), (s, -gm - gd)] {
                load.stamp(g, col, -delta, 0.);
                load.stamp(d, col, delta, 0.);
            }
        }
        if sign < 0. {
            let delta = 2. * self.mult * channel.id.g[0];
            for (col, value) in [(g, delta), (s, -delta)] {
                load.stamp(d, col, value, 0.);
                load.stamp(s, col, -value, 0.);
            }
        }
        let width = p.or("delf", 0.);
        let kappa = p.or("kappa", 0.);
        if width != 0. && kappa != 0. {
            let scale = (self.t / p.or("tf", 300.15)).exp();
            Dispersion::register(
                load,
                [d, s, d],
                0.5 * kappa * self.mult * channel.id.g[1],
                p.or("fgds", 0.) * scale,
                width * scale,
            );
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Dispersion {
    ctrl: usize,
    d: usize,
    s: usize,
    response: Response,
}
#[derive(Clone, Copy, Debug)]
enum Response {
    Conductance { half: f64, center: f64, width: f64 },
    ExcessPhase { gain: f64, delay: f64 },
}
impl Dispersion {
    pub(super) fn register(
        load: &mut crate::system::Load,
        [d, s, ctrl]: [usize; 3],
        half: f64,
        center: f64,
        width: f64,
    ) {
        Self {
            d,
            s,
            ctrl,
            response: Response::Conductance {
                half,
                center,
                width,
            },
        }
        .push(load)
    }
    pub(super) fn excess_phase(
        load: &mut crate::system::Load,
        [d, s, ctrl]: [usize; 3],
        gain: f64,
        delay: f64,
    ) {
        Self {
            d,
            s,
            ctrl,
            response: Response::ExcessPhase { gain, delay },
        }
        .push(load)
    }
    fn push(self, load: &mut crate::system::Load) {
        let stamp = self;
        if let Some(m) = &mut load.jac {
            m.hfet.push(stamp)
        }
        if let Some(m) = &mut load.sparse {
            m.hfet.push(stamp)
        }
    }
}
pub(crate) fn ac_fixup(
    mut add: impl FnMut(usize, usize, crate::matrix::Z),
    list: &[Dispersion],
    frequency: f64,
) {
    use crate::matrix::Z;
    for &Dispersion {
        ctrl,
        d,
        s,
        response,
    } in list
    {
        let extra = match response {
            Response::Conductance {
                half,
                center,
                width,
            } => Z::new(half * (1. + ((frequency - center) / width).tanh()), 0.),
            Response::ExcessPhase { gain, delay } => {
                let (sin, cos) = (std::f64::consts::TAU * frequency * delay).sin_cos();
                Z::new(gain * (cos - 1.), -gain * sin)
            }
        };
        for (row, col, value) in [
            (d, ctrl, extra),
            (d, s, -extra),
            (s, ctrl, -extra),
            (s, s, extra),
        ] {
            if row != 0 && col != 0 {
                add(row, col, value)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    fn run(head: &str, cmd: &str) -> [f64; 2] {
        let deck = format!(
            "HFET\n.options reltol=1e-8 abstol=1e-15 vntol=1e-12\nz1 d g 0 mm\n{head}\n{cmd}\n.end"
        );
        let plot = crate::run(&deck, &std::sync::atomic::AtomicBool::new(false))
            .unwrap()
            .0
            .remove(0);
        ["i(vd)", "i(vg)"].map(|k| {
            *plot
                .traces
                .iter()
                .find(|tr| tr.name == k)
                .unwrap()
                .values
                .last()
                .unwrap()
        })
    }
    fn check(data: [f64; 2], reference: [f64; 2]) {
        for (actual, expected) in data.into_iter().zip(reference) {
            assert!(
                (actual - expected).abs() < expected.abs() * 3e-6 + 1e-15,
                "got {actual}, expected {expected}"
            );
        }
    }
    #[test]
    fn ngspice42_gate_models() {
        for (model, dc, ac) in [
            (
                "",
                [-0.0034672070847, -4.1873737981e-5],
                [0.00760216660765, 0.00233376426942],
            ),
            (
                "gatemod=1",
                [-0.00346637399059, -8.4269361025e-7],
                [0.007602164419, 0.002321866299],
            ),
        ] {
            let head = format!("vd d 0 2\nvg g 0 .8 ac 1\n.model mm nhfet(level=5 {model})");
            check(run(&head, ".op"), dc);
            check(run(&head, ".ac lin 1 10g 10g"), ac);
        }
    }
    #[test]
    fn ngspice42_p_channel_at_90c() {
        let head=".temp 90\nvd d 0 -2\nvg g 0 -.8 ac 1\n.model mm phfet(level=6 rd=4 rs=6 rsi=1 rdi=3 eta=1.32 delta=2.3 sigma0=.08 gamma=2.7 d2=120n eta2=1.6 kvto=.0003 klambda=.0001 kmu=.00001 cf=1p js=4 ggr=10 knmax=1e12)";
        check(run(head, ".op"), [0.00040170757144, 5.93835786255e-9]);
        check(
            run(head, ".ac lin 1 10g 10g"),
            [0.0613450982445, 0.12307786736],
        );
    }
    #[test]
    fn ngspice42_drain_dispersion_dense_and_sparse() {
        let mut head = String::from(
            "vd d 0 2 ac 1\nvg g 0 .8\n.model mm nhfet(level=5 kappa=.7 delf=500meg fgds=1g)",
        );
        let check_ac = |deck: &str| {
            check(
                run(deck, ".ac lin 1 1g 1g"),
                [0.00043720124832, 7.0182278854e-6],
            )
        };
        check_ac(&head);
        for i in 0..crate::sparse::CROSSOVER {
            head.push_str(&format!("\nr{i} n{i} 0 1k"));
        }
        check_ac(&head);
    }
}
