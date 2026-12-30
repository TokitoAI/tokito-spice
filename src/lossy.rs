//! Distributed lossy transmission lines.
//!
//! * `O` cards are the ngspice LTRA line (`.model <name> ltra r= l= g= c= len=`).
//!   The line is solved from its exact two port equations, never from lumped
//!   sections: DC is the through connection with series resistance, AC uses the
//!   characteristic admittance `Y0(s)` and propagation `exp(-lambda(s) len)`, and
//!   transient analysis convolves the recorded port voltages and currents with the
//!   impulse responses of the line (Bessel kernels for RLC lines, error function
//!   kernels for RC lines) or with the delayed incident wave of an LC line. The
//!   supported parameter combinations are those of ngspice: LC, RLC, RC and RG.
//! * `U` cards are the ngspice URC line, a geometrically scaled RC (or diode)
//!   ladder, generated here as ordinary `r`, `c` and `d` devices.
//!
//! Every `O` device owns six unknowns: its four terminals and two private
//! "port current" unknowns, named `<device>#i1` and `<device>#i2` as in ngspice.
//! Rows `i1`/`i2` hold the two line equations; `stamp` replaces their DC form
//! with the time step dependent convolution form during transient analysis.
use super::*;
use crate::matrix::Z;
use std::f64::consts::PI;

const GMIN: f64 = 1e-12;
/// Columns of an `O` device: p1, n1, p2, n2, i1, i2.
const COLS: usize = 6;
type Rows = [[f64; COLS]; 2];

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) enum Kind {
    #[default]
    Lc,
    Rlc,
    Rc,
    Rg,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) enum Interp {
    Lin,
    #[default]
    Quad,
    Mixed,
}

/// Resolved model of one lossy line (`ltratemp.c` quantities included).
#[derive(Debug, Clone, Default)]
pub(crate) struct Model {
    kind: Kind,
    r: f64,
    l: f64,
    c: f64,
    /// `g/c` of a TXL line. The other lines have no leakage.
    leak: f64,
    len: f64,
    td: f64,
    imped: f64,
    admit: f64,
    alpha: f64,
    beta: f64,
    atten: f64,
    c_by_r: f64,
    rcl_sqr: f64,
    int_h1: f64,
    int_h2: f64,
    int_h3: f64,
    cosh_gr: f64,
    rrs: f64,
    rgs: f64,
    interp: Interp,
    step_limit: bool,
    trunc_dont_cut: bool,
    bp_rel: f64,
    bp_abs: f64,
    st_rel: f64,
    st_abs: f64,
}

#[derive(Debug, Clone)]
struct Stamp {
    rows: Rows,
    rhs: [f64; 2],
}

#[derive(Debug, Clone, Default)]
struct Data {
    model: Model,
    ic: [f64; 4], // v1 i1 v2 i2 (instance initial conditions, used with uic)
    stamp: Option<Stamp>,
}

/// The `O` specific part of a [`Device`]; empty for every other device.
#[derive(Debug, Clone, Default)]
pub(crate) struct Line(Option<Box<Data>>);

const MODEL_FLAGS: [&str; 8] = [
    "ltra",
    "nocontrol",
    "steplimit",
    "nosteplimit",
    "lininterp",
    "quadinterp",
    "mixedinterp",
    "truncdontcut",
];
const MODEL_VALUES: [&str; 9] = [
    "r",
    "l",
    "g",
    "c",
    "len",
    "rel",
    "abs",
    "compactrel",
    "compactabs",
];

/// Words of an `ltra` or `urc` model card that carry no value.
pub(crate) fn is_flag(kind: &str, word: &str) -> bool {
    match kind {
        "ltra" => MODEL_FLAGS.contains(&word) || matches!(word, "truncnr" | "noprint"),
        "urc" => word == "urc",
        _ => false,
    }
}

/// Rejects parameters that the line models do not have.
pub(crate) fn check_model_names(kind: &str, params: &Params) -> Result<(), String> {
    let known: &[&str] = match kind {
        "ltra" => &MODEL_VALUES,
        _ => &["urc", "k", "fmax", "rperl", "cperl", "isperl", "rsperl"],
    };
    if let Some(bad) = params
        .keys()
        .find(|k| !known.contains(&k.as_str()) && !is_flag(kind, k))
    {
        return Err(format!(
            "parameter `{bad}` is not supported on a `{kind}` model"
        ));
    }
    Ok(())
}

impl Model {
    /// `LTRAsetup` and `LTRAtemp`: classify the line and derive its constants.
    pub(crate) fn new(p: &Params) -> Result<Model, String> {
        let get = |k: &str| p.get(k).copied();
        let flag = |k: &str| p.get(k).is_some_and(|v| *v != 0.);
        for k in [
            "r",
            "l",
            "g",
            "c",
            "len",
            "rel",
            "abs",
            "compactrel",
            "compactabs",
        ] {
            if let Some(v) = get(k) {
                if !v.is_finite() {
                    return Err(format!("`{k}` must be finite"));
                }
            }
        }
        for k in ["r", "l", "g", "c"] {
            if get(k).is_some_and(|v| v < 0.) {
                return Err(format!("`{k}` of a lossy line must not be negative"));
            }
        }
        let (r, l, g, c) = (
            get("r").unwrap_or(0.),
            get("l").unwrap_or(0.),
            get("g").unwrap_or(0.),
            get("c").unwrap_or(0.),
        );
        let len = get("len").ok_or("lossy line length (`len`) must be given")?;
        if len <= 0. {
            return Err("lossy line length (`len`) must be greater than zero".into());
        }
        let interps = ["lininterp", "quadinterp", "mixedinterp"]
            .iter()
            .filter(|k| flag(k))
            .count();
        if interps > 1 || (flag("steplimit") && flag("nosteplimit")) {
            return Err("choose one of lininterp, quadinterp, mixedinterp and one of steplimit, nosteplimit".into());
        }
        let interp = if flag("lininterp") {
            Interp::Lin
        } else if flag("mixedinterp") {
            Interp::Mixed
        } else {
            Interp::Quad
        };
        let mut m = Model {
            r,
            l,
            c,
            len,
            interp,
            step_limit: !flag("nosteplimit"),
            trunc_dont_cut: flag("truncdontcut"),
            bp_rel: get("rel").unwrap_or(1.),
            bp_abs: get("abs").unwrap_or(1.),
            st_rel: get("compactrel").unwrap_or(0.),
            st_abs: get("compactabs").unwrap_or(0.),
            ..Model::default()
        };
        let nz = |v: f64| v != 0.;
        m.kind = match (nz(r), nz(g), nz(c), nz(l)) {
            (false, false, true, true) => Kind::Lc,
            (true, false, true, true) => Kind::Rlc,
            (true, false, true, false) => Kind::Rc,
            (true, false, false, true) => return Err("RL line not supported".into()),
            _ if nz(g) && (nz(c) || nz(l)) => {
                return Err("Nonzero G (except RG) line not supported".into())
            }
            (true, true, false, false) => Kind::Rg,
            _ => return Err("at least two of R, L, G, C must be specified and nonzero".into()),
        };
        match m.kind {
            Kind::Lc | Kind::Rlc => {
                m.imped = (l / c).sqrt();
                m.admit = 1. / m.imped;
                m.td = (l * c).sqrt() * len;
                m.atten = 1.;
                if m.kind == Kind::Rlc {
                    m.alpha = 0.5 * (r / l);
                    m.beta = m.alpha;
                    m.atten = (-m.beta * m.td).exp();
                    m.int_h1 = -1.;
                    m.int_h2 = 1. - m.atten;
                    m.int_h3 = -m.atten;
                }
            }
            Kind::Rc => {
                m.c_by_r = c / r;
                m.rcl_sqr = r * c * len * len;
                m.int_h2 = 1.;
            }
            Kind::Rg => {
                let a = len * (r * g).sqrt();
                let (down, up) = ((-a).exp(), a.exp());
                m.cosh_gr = 0.5 * (up + down);
                m.rrs = if g <= 1e-10 {
                    len * r
                } else {
                    0.5 * (up - down) * (r / g).sqrt()
                };
                m.rgs = if r <= 1e-10 {
                    len * g
                } else {
                    0.5 * (up - down) * (g / r).sqrt()
                };
            }
        }
        if !(m.td.is_finite() && m.atten.is_finite() && m.cosh_gr.is_finite()) {
            return Err("lossy line constants are not finite".into());
        }
        Ok(m)
    }

    pub(crate) fn with_leak(mut self, leak: f64) -> Model {
        self.leak = leak;
        self
    }

    /// `LTRAmaxSafeStep`: the step over which `h2` stays close to a straight line.
    fn safe_step(&self, rel: f64, abs: f64) -> f64 {
        let (rel, abs) = (
            if self.st_rel == 0. { rel } else { self.st_rel },
            if self.st_abs == 0. { abs } else { self.st_abs },
        );
        let (td, alpha, beta) = (self.td, self.alpha, self.beta);
        let mut big = td + 9. * td;
        let small = td;
        let mut mid = 0.5 * (big + small);
        let y_small = h2_func(small, td, alpha, beta);
        let mut iters = 0;
        loop {
            iters += 1;
            let y_big = h2_func(big, td, alpha, beta);
            let y_mid = h2_func(mid, td, alpha, beta);
            let done = 2 * usize::from(straight_line(
                big, y_big, mid, y_mid, small, y_small, rel, abs,
            ));
            if done == 2 || iters > 50 {
                break;
            }
            big = mid;
            mid = 0.5 * (big + small);
        }
        big - td
    }
}

impl Line {
    pub(crate) fn new(m: Model, ic: [f64; 4]) -> Line {
        Line(Some(Box::new(Data {
            model: m,
            ic,
            stamp: None,
        })))
    }

    pub(crate) fn is_line(&self) -> bool {
        self.0.is_some()
    }

    /// Equation rows of the two port currents for DC (and the RG line at any time).
    fn dc_rows(m: &Model) -> Rows {
        if m.kind == Kind::Rg {
            let k = 1. + GMIN;
            return [
                [1., -1., -m.cosh_gr, m.cosh_gr, 0., k * m.rrs],
                [0., 0., -k * m.rgs, k * m.rgs, 1., m.cosh_gr],
            ];
        }
        // ngspice loads only the positive terminals into the second DC row.
        [
            [0., 0., 0., 0., 1., 1.],
            [1., 0., -1., 0., -m.r * m.len, 0.],
        ]
    }

    /// Port equations in the form `sum(row[k] * x[col[k]]) = rhs`.
    pub(crate) fn rows(&self) -> (Rows, [f64; 2]) {
        match &self.0 {
            Some(d) => match &d.stamp {
                Some(s) => (s.rows, s.rhs),
                None => (Self::dc_rows(&d.model), [0.; 2]),
            },
            None => ([[0.; COLS]; 2], [0.; 2]),
        }
    }

    /// At zero time the incident waves are independent of the
    /// small-signal solution. Only characteristic admittance remains.
    pub(crate) fn txl_rows(&self) -> (Rows, [f64; 2]) {
        let g = self.0.as_ref().unwrap().model.admit;
        (
            [[g, -g, 0., 0., -1., 0.], [0., 0., g, -g, 0., -1.]],
            [0.; 2],
        )
    }

    /// Frequency domain rows (`LTRAacLoad`) at angular frequency `w`.
    fn ac_rows(m: &Model, w: f64) -> [[Z; COLS]; 2] {
        let (y0, lambda) = match m.kind {
            Kind::Rg => {
                let r = Self::dc_rows(m);
                return [r[0].map(Z::from), r[1].map(Z::from)];
            }
            Kind::Lc => (Z::new(m.admit, 0.), Z::new(0., (m.l * m.c).sqrt() * w)),
            Kind::Rlc => {
                let mut theta = 0.5 * (m.r / (w * m.l)).atan();
                let mut mag = (w * m.c / (m.r * m.r + w * w * m.l * m.l).sqrt()).sqrt();
                let y0 = Z::new(mag * theta.cos(), mag * theta.sin());
                theta = PI / 2. - theta;
                mag *= (m.r * m.r + w * w * m.l * m.l).sqrt();
                (y0, Z::new(mag * theta.cos(), mag * theta.sin()))
            }
            Kind::Rc => {
                let y = (0.5 * w * m.c_by_r).sqrt();
                let s = (0.5 * w * m.r * m.c).sqrt();
                (Z::new(y, y), Z::new(s, s))
            }
        };
        let (er, ei) = (-lambda.re * m.len, -lambda.im * m.len);
        let e = Z::new(er.exp() * ei.cos(), er.exp() * ei.sin());
        let ye = y0 * e;
        let one = Z::ONE;
        let zero = Z::ZERO;
        [
            [y0, zero - y0, zero - ye, ye, zero - one, zero - e],
            [zero - ye, ye, y0, zero - y0, zero - e, zero - one],
        ]
    }
}

/// Small signal description of one line, kept in [`Linear`].
#[derive(Debug, Clone)]
pub(crate) struct AcLine {
    cols: [usize; COLS],
    model: Model,
}

impl Line {
    pub(crate) fn ac(&self, nodes: &[usize]) -> Option<AcLine> {
        let d = self.0.as_ref()?;
        Some(AcLine {
            cols: nodes.get(..COLS)?.try_into().ok()?,
            model: d.model.clone(),
        })
    }
}

/// Replaces the two port rows of every line by the frequency domain equations.
pub(crate) fn ac_fixup(mut stamp: impl FnMut(usize, usize, Z), lines: &[AcLine], w: f64) {
    for line in lines {
        let rows = Line::ac_rows(&line.model, w);
        let dc = Line::dc_rows(&line.model);
        for port in 0..2 {
            for (k, &col) in line.cols.iter().enumerate() {
                if col != 0 {
                    stamp(
                        line.cols[4 + port],
                        col,
                        rows[port][k] - Z::from(dc[port][k]),
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Parsing helpers
// ---------------------------------------------------------------------------

/// Instance fields after the model name of an `O` card: `v1=`, `i1=`, `v2=`, `i2=`
/// and `ic=v1,i1,v2,i2`.
pub(crate) fn parse_ic(tokens: &[String]) -> Result<[f64; 4], String> {
    let text = tokens.join(" ").replace(',', " ");
    let mut ic = [0.; 4];
    let mut vector: Option<usize> = None;
    let mut seen = [false; 4];
    for t in text.split_whitespace() {
        if let Some((k, v)) = t.split_once('=') {
            let value = number(v).map_err(|_| format!("`{t}` is not a number"))?;
            let slot = match k {
                "v1" => 0,
                "i1" => 1,
                "v2" => 2,
                "i2" => 3,
                "ic" => {
                    vector = Some(0);
                    ic[0] = value;
                    seen[0] = true;
                    continue;
                }
                _ => return Err(format!("parameter `{k}` is not supported on this device")),
            };
            vector = None;
            if std::mem::replace(&mut seen[slot], true) {
                return Err(format!("parameter `{k}` is given twice"));
            }
            ic[slot] = value;
        } else if let Some(n) = vector {
            if n + 1 >= 4 {
                return Err("`ic` takes at most four values".into());
            }
            ic[n + 1] = number(t).map_err(|_| format!("`{t}` is not a number"))?;
            vector = Some(n + 1);
        } else {
            return Err(format!("unexpected field `{t}`"));
        }
    }
    Ok(ic)
}

/// Devices and nodes of a `U` (URC) line: `u<name> n1 n2 gnd model [l=] [n=]`.
/// `node` creates or finds a named circuit node.
pub(crate) fn urc(
    name: &str,
    ends: [usize; 3],
    model: &Params,
    len: f64,
    lumps: Option<f64>,
    node: &mut dyn FnMut(&str) -> Result<usize, String>,
) -> Result<Vec<Device>, String> {
    let get = |k: &str, d: f64| model.get(k).copied().unwrap_or(d);
    let (p, fmax, rper, cper) = (
        get("k", 1.5),
        get("fmax", 1e9),
        get("rperl", 1000.),
        get("cperl", 1e-12),
    );
    let diode = model.contains_key("isperl");
    let (isper, rsper) = (get("isperl", 0.), get("rsperl", 0.));
    for (what, v) in [
        ("k", p),
        ("fmax", fmax),
        ("rperl", rper),
        ("cperl", cper),
        ("isperl", isper),
        ("rsperl", rsper),
        ("l", len),
    ] {
        if !v.is_finite() {
            return Err(format!("`{what}` must be finite"));
        }
    }
    if p <= 1. {
        return Err("URC model `k` must be greater than 1".into());
    }
    if rper <= 0. || cper < 0. || isper < 0. || rsper < 0. || fmax < 0. {
        return Err(
            "URC model rperl must be positive; cperl, isperl, rsperl and fmax must not be negative"
                .into(),
        );
    }
    if len <= 0. {
        return Err("URC length `l` must be greater than zero".into());
    }
    let (r0, c0, i0) = (len * rper, len * cper, len * isper);
    let lumps = match lumps {
        Some(n) => {
            if n < 1. || n.fract() != 0. || n > 500. {
                return Err("URC `n` must be a whole number from 1 to 500".into());
            }
            n as usize
        }
        None => {
            let wnorm = fmax * r0 * c0 * 2. * PI;
            let n = ((wnorm * ((p - 1.) / p).powi(2)).ln() / p.ln()).max(3.) as usize;
            if wnorm < 35. {
                3
            } else {
                n.min(500)
            }
        }
    };
    let pn = p.powi(lumps as i32);
    let r1 = r0 * (p - 1.) / (2. * pn - 2.);
    let denom = p.powi(lumps as i32 - 1) * (p + 1.) - 2.;
    let c1 = c0 * (p - 1.) / denom;
    let i1 = i0 * (p - 1.) / denom;
    let rd = len * lumps as f64 * rsper;
    let diode_model = Model_d { c1, rd, i1 };
    let (n1, n2, gnd) = (ends[0], ends[1], ends[2]);
    let mut out = Vec::new();
    let mut prop = 1.;
    let (mut lowl, mut hir) = (n1, n2);
    for i in 1..=lumps {
        let hil = node(&format!("{name}#hi{i}"))?;
        let lowr = if i == lumps {
            hil
        } else {
            node(&format!("{name}#lo{i}"))?
        };
        let rv = prop * r1;
        out.push(resistor(format!("r.{name}#rlo{i}"), lowl, lowr, rv));
        out.push(resistor(format!("r.{name}#rhi{i}"), hil, hir, rv));
        let shunt = |tag: &str, at: usize| {
            if diode {
                diode_model.device(format!("d.{name}#d{tag}{i}"), at, gnd, prop)
            } else {
                capacitor(format!("c.{name}#c{tag}{i}"), at, gnd, prop * c1)
            }
        };
        out.push(shunt("lo", lowr));
        if i != lumps {
            out.push(shunt("hi", hil));
        }
        prop *= p;
        lowl = lowr;
        hir = hil;
    }
    Ok(out)
}

#[allow(non_camel_case_types)]
struct Model_d {
    c1: f64,
    rd: f64,
    i1: f64,
}

impl Model_d {
    fn device(&self, name: String, anode: usize, cathode: usize, area: f64) -> Device {
        let mut params = Params::new();
        params.insert("cjo".into(), self.c1);
        params.insert("rs".into(), self.rd);
        params.insert("is".into(), self.i1);
        let mut instance = Params::new();
        instance.insert("area".into(), area);
        Device {
            name,
            nodes: vec![anode, cathode],
            model: crate::Model {
                kind: "d".into(),
                params,
            },
            params: instance,
            ..Device::default()
        }
    }
}

fn resistor(name: String, a: usize, b: usize, value: f64) -> Device {
    Device {
        name,
        nodes: vec![a, b],
        value,
        ..Device::default()
    }
}

fn capacitor(name: String, a: usize, b: usize, value: f64) -> Device {
    resistor(name, a, b, value)
}

// ---------------------------------------------------------------------------
// Return e^decay I_n(x) for orders 0 and 1. Use the defining positive
// series near zero and the asymptotic expansion for large positive x.
// Combine the exponents before evaluating to avoid overflow on long lines.
fn bessel(x: f64, decay: f64, order: f64) -> f64 {
    if x < 24. {
        let mut term = if order == 0. { 1. } else { 0.5 * x };
        let mut sum = term;
        for k in 1..=80 {
            let k = k as f64;
            term *= 0.25 * x * x / (k * (k + order));
            sum += term;
            if term <= f64::EPSILON * sum {
                break;
            }
        }
        sum * decay.exp()
    } else {
        let (mut term, mut sum) = (1., 1.);
        for k in 1..=24 {
            let k = k as f64;
            term *= ((2. * k - 1.).powi(2) - 4. * order * order) / (8. * k * x);
            sum += term;
            if term.abs() < f64::EPSILON {
                break;
            }
        }
        sum * (decay + x).exp() / (2. * PI * x).sqrt()
    }
}

fn scaled_i1_over_x(x: f64, decay: f64) -> f64 {
    if x == 0. {
        0.5 * decay.exp()
    } else {
        bessel(x, decay, 1.) / x
    }
}

/// Complementary error function with relative error near 1e-15.
pub(crate) fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x < 0. {
        return 2. - erfc(-x);
    }
    if x > 27. {
        return 0.;
    }
    if x < 2.5 {
        // erf(x) = 2/sqrt(pi) exp(-x^2) sum 2^n x^(2n+1) / (2n+1)!!, all terms positive.
        let mut term = x;
        let mut sum = x;
        let mut n = 0.;
        while term > 1e-17 * sum {
            n += 1.;
            term *= 2. * x * x / (2. * n + 1.);
            sum += term;
        }
        1. - 2. / PI.sqrt() * (-x * x).exp() * sum
    } else {
        // erfc(x) = exp(-x^2)/sqrt(pi) / (x + (1/2)/(x + 1/(x + (3/2)/(x + ...))))
        let mut t = x;
        for k in (1..=120).rev() {
            t = x + (k as f64 * 0.5) / t;
        }
        (-x * x).exp() / (PI.sqrt() * t)
    }
}

fn h2_func(time: f64, t: f64, alpha: f64, beta: f64) -> f64 {
    if alpha == 0. || time < t {
        return 0.;
    }
    let arg = if time != t {
        alpha * (time * time - t * t).sqrt()
    } else {
        0.
    };
    alpha * alpha * t * scaled_i1_over_x(arg, -beta * time)
}

fn lin_interp(t: f64, t1: f64, t2: f64) -> (f64, f64) {
    if t1 == t2 {
        return (0., 0.);
    }
    if t == t1 {
        return (1., 0.);
    }
    if t == t2 {
        return (0., 1.);
    }
    let x = (t - t1) / (t2 - t1);
    (1. - x, x)
}

fn quad_interp(t: f64, t1: f64, t2: f64, t3: f64) -> [f64; 3] {
    if t == t1 {
        return [1., 0., 0.];
    }
    if t == t2 {
        return [0., 1., 0.];
    }
    if t == t3 {
        return [0., 0., 1.];
    }
    if t2 - t1 == 0. || t3 - t2 == 0. || t1 - t3 == 0. {
        return [0.; 3];
    }
    let f1 = (t - t2) * (t - t3) / (t1 - t2) / (t1 - t3);
    let f2 = (t - t1) * (t - t3) / (t2 - t1) / (t2 - t3);
    let f3 = (t - t1) * (t - t2) / (t2 - t3) / (t1 - t3);
    [f1, f2, f3]
}

/// Integral of the linear function through `(t1, lo)` and `(t2, hi)`.
fn int_lin(lolimit: f64, hilimit: f64, lo: f64, hi: f64, t1: f64, t2: f64) -> f64 {
    let width = t2 - t1;
    if width == 0. {
        return 0.;
    }
    let m = (hi - lo) / width;
    (hilimit - lolimit) * lo
        + 0.5 * m * ((hilimit - t1) * (hilimit - t1) - (lolimit - t1) * (lolimit - t1))
}

/// Twice repeated integral of the same linear function.
fn twice_int_lin(
    lolimit: f64,
    hilimit: f64,
    otherlolimit: f64,
    lo: f64,
    hi: f64,
    t1: f64,
    t2: f64,
) -> f64 {
    let width = t2 - t1;
    if width == 0. {
        return 0.;
    }
    let m = (hi - lo) / width;
    let (a, b, c) = (hilimit - t1, lolimit - t1, otherlolimit - t1);
    let mut d = lo
        * ((hilimit - otherlolimit) * (hilimit - otherlolimit)
            - (lolimit - otherlolimit) * (lolimit - otherlolimit));
    d += m * ((a * a * a - b * b * b) / 3. - c * c * (hilimit - lolimit));
    d * 0.5
}

#[allow(clippy::too_many_arguments)]
fn straight_line(x1: f64, y1: f64, x2: f64, y2: f64, x3: f64, y3: f64, rel: f64, abs: f64) -> bool {
    let q1 = (y2.abs() + y1.abs()) * 0.5 * (x2 - x1).abs();
    let q2 = (y3.abs() + y2.abs()) * 0.5 * (x3 - x2).abs();
    let q3 = (y3.abs() + y1.abs()) * 0.5 * (x3 - x1).abs();
    let triangle = (q3 - q1 - q2).abs();
    (q1 + q2) * rel + abs > triangle
}

// ---------------------------------------------------------------------------
// Convolution coefficients
// ---------------------------------------------------------------------------

struct Coeffs {
    h1: Vec<f64>,
    h2: Vec<f64>,
    h3: Vec<f64>,
    first: [f64; 3],
    aux: usize,
}

/// `LTRArcCoeffsSetup`: kernels of an RC line.
fn rc_coeffs(m: &Model, cur: f64, times: &[f64], out: &mut Coeffs, reltol: f64) {
    let n = times.len() - 1;
    let (cbyr, rclsqr) = (m.c_by_r, m.rcl_sqr);
    out.h1.clear();
    out.h2.clear();
    out.h3.clear();
    out.h1.resize(n + 1, 0.);
    out.h2.resize(n + 1, 0.);
    out.h3.resize(n + 1, 0.);
    let (mut doh1, mut doh2, mut doh3) = (true, true, true);
    let delta0 = cur - times[n];
    let mut delta1 = delta0;
    let mut hilimit1 = delta0;
    let h1hi = (4. * cbyr * hilimit1 / PI).sqrt();
    let mut h1dummy1 = h1hi / delta1;
    let mut h1hivalue1 = h1hi;
    out.first[0] = h1dummy1;
    let h1relval = (h1dummy1 * reltol).abs();
    let mut temp = rclsqr / (4. * hilimit1);
    let mut temp2 = if temp >= 100. { 0. } else { erfc(temp.sqrt()) };
    let mut temp3 = (-temp).exp();
    let temp4 = rclsqr.sqrt();
    let temp5 = cbyr.sqrt();
    let h2_at = |h: f64, t2: f64, t3: f64| {
        if h != 0. {
            (h + rclsqr * 0.5) * t2 - (h * rclsqr / PI).sqrt() * t3
        } else {
            0.
        }
    };
    let h3_at = |h: f64, t2: f64, t3: f64| {
        if h != 0. {
            temp5 * (2. * (h / PI).sqrt() * t3 - temp4 * t2)
        } else {
            0.
        }
    };
    let mut h2hivalue1 = h2_at(hilimit1, temp2, temp3);
    let mut h2dummy1 = h2hivalue1 / delta1;
    out.first[1] = h2dummy1;
    let h2relval = (h2dummy1 * reltol).abs();
    let mut h3hivalue1 = h3_at(hilimit1, temp2, temp3);
    let mut h3dummy1 = h3hivalue1 / delta1;
    out.first[2] = h3dummy1;
    let h3relval = (h3dummy1 * reltol).abs();
    for i in (1..=n).rev() {
        delta1 = times[i] - times[i - 1];
        hilimit1 = cur - times[i - 1];
        if doh1 {
            let (lo, dummy2) = (h1hivalue1, h1dummy1);
            h1hivalue1 = (4. * cbyr * hilimit1 / PI).sqrt();
            h1dummy1 = (h1hivalue1 - lo) / delta1;
            out.h1[i] = h1dummy1 - dummy2;
            if out.h1[i].abs() < h1relval {
                doh1 = false;
            }
        }
        if doh2 || doh3 {
            temp = rclsqr / (4. * hilimit1);
            temp2 = if temp >= 100. { 0. } else { erfc(temp.sqrt()) };
            temp3 = (-temp).exp();
        }
        if doh2 {
            let (lo, dummy2) = (h2hivalue1, h2dummy1);
            h2hivalue1 = h2_at(hilimit1, temp2, temp3);
            h2dummy1 = (h2hivalue1 - lo) / delta1;
            out.h2[i] = h2dummy1 - dummy2;
            if out.h2[i].abs() < h2relval {
                doh2 = false;
            }
        }
        if doh3 {
            let (lo, dummy2) = (h3hivalue1, h3dummy1);
            h3hivalue1 = h3_at(hilimit1, temp2, temp3);
            h3dummy1 = (h3hivalue1 - lo) / delta1;
            out.h3[i] = h3dummy1 - dummy2;
            if out.h3[i].abs() < h3relval {
                doh3 = false;
            }
        }
    }
    out.aux = n;
}

/// `LTRArlcCoeffsSetup`: kernels of an RLC line.
fn rlc_coeffs(m: &Model, cur: f64, times: &[f64], out: &mut Coeffs, reltol: f64) {
    let n = times.len() - 1;
    let (t, alpha, beta) = (m.td, m.alpha, m.beta);
    out.h1.clear();
    out.h2.clear();
    out.h3.clear();
    out.h1.resize(n + 1, 0.);
    out.h2.resize(n + 1, 0.);
    out.h3.resize(n + 1, 0.);
    let aux = if t == 0. {
        n
    } else if cur - t <= 0. {
        0
    } else {
        let mut exact = false;
        let mut i = n as isize;
        while i >= 0 {
            let d = cur - times[i as usize];
            if d == t {
                exact = true;
                break;
            }
            if d > t {
                break;
            }
            i -= 1;
        }
        let i = i.max(0) as usize;
        if exact {
            i.saturating_sub(1)
        } else {
            i
        }
    };
    let (mut h2lovalue1, mut h2hivalue1, mut h2dummy1, mut h2relval) = (0., 0., 0., 0.);
    let (mut h3lovalue1, mut h3hivalue1, mut h3dummy1, mut h3relval) = (0., 0., 0., 0.);
    let (mut alphasq_t, mut exp_beta_t, mut besselarg) = (0., 0., 0.);
    let (mut lolimit1, mut hilimit1, mut delta1);
    if aux != 0 {
        lolimit1 = t;
        hilimit1 = cur - times[aux];
        delta1 = hilimit1 - lolimit1;
        h2lovalue1 = h2_func(t, t, alpha, beta);
        besselarg = if hilimit1 > t {
            alpha * (hilimit1 * hilimit1 - t * t).sqrt()
        } else {
            0.
        };
        alphasq_t = alpha * alpha * t;
        h2hivalue1 = if alpha == 0. || hilimit1 < t {
            0.
        } else {
            alphasq_t * scaled_i1_over_x(besselarg, -beta * hilimit1)
        };
        h2dummy1 = twice_int_lin(
            lolimit1, hilimit1, lolimit1, h2lovalue1, h2hivalue1, lolimit1, hilimit1,
        ) / delta1;
        out.first[1] = h2dummy1;
        h2relval = (reltol * h2dummy1).abs();
        exp_beta_t = (-beta * t).exp();
        h3hivalue1 = if hilimit1 <= t || beta == 0. {
            0.
        } else {
            bessel(besselarg, -beta * hilimit1, 0.) - exp_beta_t
        };
        h3dummy1 = int_lin(
            lolimit1, hilimit1, h3lovalue1, h3hivalue1, lolimit1, hilimit1,
        ) / delta1;
        out.first[2] = h3dummy1;
        h3relval = (h3dummy1 * reltol).abs();
    } else {
        out.first[1] = 0.;
        out.first[2] = 0.;
    }
    lolimit1 = 0.;
    hilimit1 = cur - times[n];
    delta1 = hilimit1 - lolimit1;
    let mut exparg = -beta * hilimit1;
    let h1_at = |h: f64, exparg: f64| {
        if beta == 0. {
            h
        } else if h == 0. {
            0.
        } else {
            (bessel(-exparg, exparg, 1.) + bessel(-exparg, exparg, 0.)) * h - h
        }
    };
    let mut h1hivalue1 = h1_at(hilimit1, exparg);
    let mut h1dummy1 = h1hivalue1 / delta1;
    out.first[0] = h1dummy1;
    let h1relval = (h1dummy1 * reltol).abs();
    let (mut lolimit2, mut hilimit2) = (0., 0.);
    let (mut doh1, mut doh2, mut doh3) = (true, true, true);
    for i in (1..=n).rev() {
        if doh1 || doh2 || doh3 {
            lolimit2 = lolimit1;
            hilimit2 = hilimit1;
            lolimit1 = hilimit2;
            hilimit1 = cur - times[i - 1];
            delta1 = times[i] - times[i - 1];
            exparg = -beta * hilimit1;
        }
        if doh1 {
            let (lo, dummy2) = (h1hivalue1, h1dummy1);
            h1hivalue1 = h1_at(hilimit1, exparg);
            h1dummy1 = (h1hivalue1 - lo) / delta1;
            out.h1[i] = h1dummy1 - dummy2;
            if out.h1[i].abs() <= h1relval {
                doh1 = false;
            }
        }
        if i <= aux {
            if doh2 || doh3 {
                besselarg = if hilimit1 > t {
                    alpha * (hilimit1 * hilimit1 - t * t).sqrt()
                } else {
                    0.
                };
            }
            if doh2 {
                let (lo2, hi2, dummy2) = (h2lovalue1, h2hivalue1, h2dummy1);
                h2lovalue1 = hi2;
                h2hivalue1 = if alpha == 0. || hilimit1 < t {
                    0.
                } else {
                    alphasq_t * scaled_i1_over_x(besselarg, -beta * hilimit1)
                };
                h2dummy1 = twice_int_lin(
                    lolimit1, hilimit1, lolimit1, h2lovalue1, h2hivalue1, lolimit1, hilimit1,
                ) / delta1;
                out.h2[i] =
                    h2dummy1 - dummy2 + int_lin(lolimit2, hilimit2, lo2, hi2, lolimit2, hilimit2);
                if out.h2[i].abs() <= h2relval {
                    doh2 = false;
                }
            }
            if doh3 {
                let (hi2, dummy2) = (h3hivalue1, h3dummy1);
                h3lovalue1 = hi2;
                h3hivalue1 = if hilimit1 <= t || beta == 0. {
                    0.
                } else {
                    bessel(besselarg, -beta * hilimit1, 0.) - exp_beta_t
                };
                h3dummy1 = int_lin(
                    lolimit1, hilimit1, h3lovalue1, h3hivalue1, lolimit1, hilimit1,
                ) / delta1;
                out.h3[i] = h3dummy1 - dummy2;
                if out.h3[i].abs() <= h3relval {
                    doh3 = false;
                }
            }
        }
    }
    out.aux = aux;
}

// ---------------------------------------------------------------------------
// Transient analysis: histories, convolution inputs, step limits, breakpoints
// ---------------------------------------------------------------------------

mod txl;
struct Hist {
    txl: Option<txl::State>,
    dev: usize,
    cols: [usize; COLS],
    v1: Vec<f64>,
    i1: Vec<f64>,
    v2: Vec<f64>,
    i2: Vec<f64>,
    init: [f64; 4],
    coeffs: Coeffs,
    safe: f64,
}

/// Recorded accepted time points and per line port histories.
pub(crate) struct Tran {
    times: Vec<f64>,
    lines: Vec<Hist>,
    coupled: Vec<crate::coupled::Track>,
    /// Accepted solution that the TXL and CPL histories take in with the next step.
    accepted: Option<Vec<f64>>,
    reltol: f64,
    abstol: f64,
}

/// Values of a history at the delayed time `t - td` (`LTRAload` interpolation).
struct Delayed {
    tdover: bool,
    at: usize,
    quad: [f64; 3],
    lin: (f64, f64),
    mode: Interp,
}

impl Delayed {
    fn new(m: &Model, times: &[f64], t: f64) -> Result<Delayed, String> {
        let mut d = Delayed {
            tdover: t > m.td,
            at: 0,
            quad: [0.; 3],
            lin: (0., 0.),
            mode: m.interp,
        };
        if !d.tdover {
            return Ok(d);
        }
        let n = times.len() - 1;
        let mut i = n as isize;
        while i >= 0 && times[i as usize] >= t - m.td {
            i -= 1;
        }
        if i == n as isize {
            i -= 1;
        }
        if i < 0 {
            return Err(
                "Lossy line: the time step exceeds the delay of the line at the start".into(),
            );
        }
        let i = i as usize;
        d.at = i;
        let (t2, t3) = (times[i], times[i + 1]);
        if i != 0 && m.interp != Interp::Lin {
            d.quad = quad_interp(t - m.td, times[i - 1], t2, t3);
        }
        if i == 0 || m.interp != Interp::Quad {
            d.lin = lin_interp(t - m.td, t2, t3);
        }
        Ok(d)
    }

    fn value(&self, s: &[f64]) -> f64 {
        let i = self.at;
        let mut v = 0.;
        let (mut max, mut min) = (0., 0.);
        let quadratic = i != 0 && self.mode != Interp::Lin;
        if quadratic {
            v = s[i - 1] * self.quad[0] + s[i] * self.quad[1] + s[i + 1] * self.quad[2];
            max = s[i - 1].max(s[i]).max(s[i + 1]);
            min = s[i - 1].min(s[i]).min(s[i + 1]);
        }
        if self.mode == Interp::Lin
            || i == 0
            || (quadratic && self.mode != Interp::Quad && (v > max || v < min))
        {
            v = s[i] * self.lin.0 + s[i + 1] * self.lin.1;
        }
        v
    }
}

/// Voltage and current at the near port, then at the far port.
fn port_state(t: &[usize; COLS], x: &[f64]) -> [f64; 4] {
    [x[t[0]] - x[t[1]], x[t[4]], x[t[2]] - x[t[3]], x[t[5]]]
}

impl Tran {
    /// History starts with the DC (or `uic`) solution at time zero.
    pub(crate) fn new(
        w: &Circuit,
        x0: &[f64],
        uic: bool,
        reltol: f64,
        abstol: f64,
    ) -> Result<Option<Tran>, String> {
        let mut lines = Vec::new();
        let mut coupled = Vec::new();
        for (dev, d) in w.devices.iter().enumerate() {
            if let Some(track) = crate::coupled::Track::new(dev, d, x0)? {
                coupled.push(track);
                continue;
            }
            let Some(data) = &d.lossy.0 else { continue };
            if data.model.kind == Kind::Rg {
                continue;
            }
            let cols = std::array::from_fn(|k| d.nodes[k]);
            let at = port_state(&cols, x0);
            let txl = d.txl.then(|| txl::State::new(&data.model, at)).flatten();
            if data.model.leak != 0. && txl.is_none() {
                return Err(format!(
                    "{}: no stable TXL fit for these parameters",
                    d.name
                ));
            }
            let safe = if data.model.kind == Kind::Rlc && !data.model.trunc_dont_cut {
                data.model.safe_step(reltol, abstol)
            } else {
                f64::INFINITY
            };
            lines.push(Hist {
                txl,
                dev,
                cols,
                v1: vec![at[0]],
                i1: vec![at[1]],
                v2: vec![at[2]],
                i2: vec![at[3]],
                init: if uic { data.ic } else { at },
                coeffs: Coeffs {
                    h1: Vec::new(),
                    h2: Vec::new(),
                    h3: Vec::new(),
                    first: [0.; 3],
                    aux: 0,
                },
                safe,
            });
        }
        Ok((!lines.is_empty() || !coupled.is_empty()).then(|| Tran {
            times: vec![0.],
            lines,
            coupled,
            accepted: None,
            reltol,
            abstol,
        }))
    }

    // Before two accepted samples exist the delayed value cannot be interpolated.
    pub(crate) fn first_step(&self, w: &Circuit) -> f64 {
        self.lines
            .iter()
            .filter(|h| h.txl.is_none())
            .filter_map(|h| w.devices[h.dev].lossy.0.as_ref())
            .map(|data| data.model.td)
            .filter(|&td| td > 0.)
            .fold(f64::INFINITY, f64::min)
    }

    /// Longest step for the rest of the run once a trial step outlasts the
    /// delay of a TXL or CPL line. ngspice keeps the long step itself and
    /// never limits a TXL line that it treats as lossless.
    pub(crate) fn ceiling(&self, w: &Circuit, step: f64) -> f64 {
        let lossy = |h: &Hist| {
            let m = &w.devices[h.dev].lossy.0.as_ref()?.model;
            (h.txl.is_some() && !txl::lossless(m)).then_some(m.td)
        };
        self.lines
            .iter()
            .filter_map(lossy)
            .chain(self.coupled.iter().map(|line| line.delay()))
            .filter(|&delay| step > delay)
            .fold(f64::INFINITY, f64::min)
            * 0.9
    }

    /// Port equations at the trial time `t` (`LTRAload`, first iteration).
    pub(crate) fn predict(
        &mut self,
        w: &mut Circuit,
        t: f64,
        step: f64,
        budget: &mut Budget<'_>,
    ) -> Result<(), String> {
        let n = self.times.len() - 1;
        // ngspice dates the accepted point by the step that follows it.
        // Its picosecond clock truncates, so the rounding of this
        // difference decides between two neighbouring picoseconds.
        if let Some(x) = self.accepted.take() {
            let start = t - step;
            for line in &mut self.coupled {
                line.accept(w, &x, start);
            }
            for h in &mut self.lines {
                if let Some(state) = &mut h.txl {
                    state.accept(start, port_state(&h.cols, &x));
                }
            }
        }
        for line in &mut self.coupled {
            budget.tick(line.work())?;
            line.predict(w, t, step)?;
        }
        for h in &mut self.lines {
            budget.tick(if h.txl.is_some() {
                32 + (n + 1).ilog2() as usize
            } else {
                4 * n + 8
            })?;
            let Some(data) = w.devices[h.dev].lossy.0.as_deref_mut() else {
                continue;
            };
            let m = &data.model;
            if let Some(state) = &mut h.txl {
                data.stamp = Some(state.predict(m, t, step));
                continue;
            }
            let [iv1, ii1, iv2, ii2] = h.init;
            let (mut in1, mut in2);
            let rows: Rows;
            if m.kind == Kind::Rc {
                rc_coeffs(m, t, &self.times, &mut h.coeffs, 0.);
                let c = &h.coeffs;
                let [h1f, h2f, h3f] = c.first;
                rows = [
                    [h1f, -h1f, -h3f, h3f, -1., -h2f],
                    [-h3f, h3f, h1f, -h1f, -h2f, -1.],
                ];
                let (mut a, mut b) = (0., 0.);
                for i in (1..=n).rev() {
                    if c.h1[i] != 0. {
                        a += c.h1[i] * (h.v1[i] - iv1);
                        b += c.h1[i] * (h.v2[i] - iv2);
                    }
                }
                a += iv1 * m.int_h1 - iv1 * h1f;
                b += iv2 * m.int_h1 - iv2 * h1f;
                in1 = -a;
                in2 = -b;
                let (mut a, mut b) = (0., 0.);
                for i in (1..=n).rev() {
                    if c.h2[i] != 0. {
                        a += c.h2[i] * (h.i2[i] - ii2);
                        b += c.h2[i] * (h.i1[i] - ii1);
                    }
                }
                a += ii2 * m.int_h2 - ii2 * h2f;
                b += ii1 * m.int_h2 - ii1 * h2f;
                in1 += a;
                in2 += b;
                let (mut a, mut b) = (0., 0.);
                for i in (1..=n).rev() {
                    if c.h3[i] != 0. {
                        a += c.h3[i] * (h.v2[i] - iv2);
                        b += c.h3[i] * (h.v1[i] - iv1);
                    }
                }
                a += iv2 * m.int_h3 - iv2 * h3f;
                b += iv1 * m.int_h3 - iv1 * h3f;
                in1 += a;
                in2 += b;
            } else {
                let delay = Delayed::new(m, &self.times, t)?;
                let tdover = delay.tdover;
                let mut yy = m.admit;
                in1 = 0.;
                in2 = 0.;
                let (v1d, i1d, v2d, i2d) = if tdover {
                    (
                        delay.value(&h.v1),
                        delay.value(&h.i1),
                        delay.value(&h.v2),
                        delay.value(&h.i2),
                    )
                } else {
                    (0., 0., 0., 0.)
                };
                if m.kind == Kind::Rlc {
                    rlc_coeffs(m, t, &self.times, &mut h.coeffs, 0.);
                    let c = &h.coeffs;
                    let [h1f, h2f, h3f] = c.first;
                    yy = m.admit * (1. + h1f);
                    let (mut a, mut b) = (0., 0.);
                    for i in (1..=n).rev() {
                        if c.h1[i] != 0. {
                            a += c.h1[i] * (h.v1[i] - iv1);
                            b += c.h1[i] * (h.v2[i] - iv2);
                        }
                    }
                    a += iv1 * m.int_h1 - iv1 * h1f;
                    b += iv2 * m.int_h1 - iv2 * h1f;
                    in1 -= a * m.admit;
                    in2 -= b * m.admit;
                    let (mut a, mut b) = (0., 0.);
                    if tdover {
                        a = (i2d - ii2) * h2f;
                        b = (i1d - ii1) * h2f;
                        for i in (1..=c.aux).rev() {
                            if c.h2[i] != 0. {
                                a += c.h2[i] * (h.i2[i] - ii2);
                                b += c.h2[i] * (h.i1[i] - ii1);
                            }
                        }
                    }
                    a += ii2 * m.int_h2;
                    b += ii1 * m.int_h2;
                    in1 += a;
                    in2 += b;
                    let (mut a, mut b) = (0., 0.);
                    if tdover {
                        a = (v2d - iv2) * h3f;
                        b = (v1d - iv1) * h3f;
                        for i in (1..=c.aux).rev() {
                            if c.h3[i] != 0. {
                                a += c.h3[i] * (h.v2[i] - iv2);
                                b += c.h3[i] * (h.v1[i] - iv1);
                            }
                        }
                    }
                    a += iv2 * m.int_h3;
                    b += iv1 * m.int_h3;
                    in1 += m.admit * a;
                    in2 += m.admit * b;
                }
                if tdover {
                    in1 += m.atten * (v2d * m.admit + i2d);
                    in2 += m.atten * (v1d * m.admit + i1d);
                } else {
                    in1 += m.atten * (iv2 * m.admit + ii2);
                    in2 += m.atten * (iv1 * m.admit + ii1);
                }
                rows = [[yy, -yy, 0., 0., -1., 0.], [0., 0., yy, -yy, 0., -1.]];
            }
            if !(in1.is_finite() && in2.is_finite()) {
                return Err("Lossy line history is not finite".into());
            }
            data.stamp = Some(Stamp {
                rows,
                rhs: [in1, in2],
            });
        }
        Ok(())
    }

    /// `LTRAtrunc`: largest step the lines allow for the trial solution `x` at `t`.
    pub(crate) fn limit(&self, w: &Circuit, x: &[f64], t: f64) -> f64 {
        let n = self.times.len() - 1;
        let mut bound = f64::INFINITY;
        for h in &self.lines {
            let Some(data) = &w.devices[h.dev].lossy.0 else {
                continue;
            };
            let m = &data.model;
            // ngspice estimates no truncation error for a TXL line.
            if h.txl.is_some() {
                continue;
            }
            if matches!(m.kind, Kind::Lc | Kind::Rlc) {
                if m.step_limit {
                    bound = bound.min(m.td);
                } else if n >= 1 {
                    let wave = |v: f64, i: f64| (v * m.admit + i) * m.atten;
                    let [v1, a1, v2, a2] = port_state(&h.cols, x);
                    let i1 = wave(v2, a2);
                    let i2 = wave(h.v2[n], h.i2[n]);
                    let i3 = wave(h.v2[n - 1], h.i2[n - 1]);
                    let i4 = wave(v1, a1);
                    let i5 = wave(h.v1[n], h.i1[n]);
                    let i6 = wave(h.v1[n - 1], h.i1[n - 1]);
                    let (dt1, dt2) = (t - self.times[n], self.times[n] - self.times[n - 1]);
                    let (d1, d2) = ((i1 - i2) / dt1, (i2 - i3) / dt2);
                    let (d3, d4) = ((i4 - i5) / dt1, (i5 - i6) / dt2);
                    let changed = |a: f64, b: f64| {
                        (a - b).abs() >= m.bp_rel * a.abs().max(b.abs()) + m.bp_abs
                    };
                    if changed(d1, d2) || changed(d3, d4) {
                        bound = bound.min(m.td);
                    }
                }
            }
            if m.kind == Kind::Rlc && !m.trunc_dont_cut {
                bound = bound.min(h.safe);
            }
        }
        bound
    }

    /// `LTRAaccept`: store the accepted point and ask for a breakpoint one delay
    /// after the previous point when the incident waves change slope.
    /// Returns true when `extra` received a new breakpoint.
    pub(crate) fn accept(&mut self, w: &Circuit, x: &[f64], t: f64, extra: &mut Vec<f64>) -> bool {
        self.times.push(t);
        let idx = self.times.len() - 1;
        let mut added = false;
        if !self.coupled.is_empty() || self.lines.iter().any(|h| h.txl.is_some()) {
            self.accepted = Some(x.to_vec());
        }
        for h in &mut self.lines {
            if h.txl.is_some() {
                continue;
            }
            let at = port_state(&h.cols, x);
            h.v1.push(at[0]);
            h.i1.push(at[1]);
            h.v2.push(at[2]);
            h.i2.push(at[3]);
            let Some(data) = &w.devices[h.dev].lossy.0 else {
                continue;
            };
            let m = &data.model;
            // TXL has no delayed breakpoint callback.
            if w.devices[h.dev].txl || idx == 0 || !matches!(m.kind, Kind::Lc | Kind::Rlc) {
                continue;
            }
            let wave = |v: &[f64], i: &[f64], k: usize| (v[k] + i[k] * m.imped) * m.atten;
            let pair = |v: &[f64], i: &[f64]| {
                let a = wave(v, i, idx);
                let b = wave(v, i, idx - 1);
                let c3 = if idx < 2 { b } else { wave(v, i, idx - 2) };
                (a, b, c3)
            };
            let (v1, v2, v3) = pair(&h.v1, &h.i1);
            let (v4, v5, v6) = pair(&h.v2, &h.i2);
            let dt1 = self.times[idx] - self.times[idx - 1];
            let dt2 = if idx < 2 {
                1.
            } else {
                self.times[idx - 1] - self.times[idx - 2]
            };
            let d1 = (v1 - v2) / dt1;
            let d2 = if idx < 2 { 0. } else { (v2 - v3) / dt2 };
            let d3 = (v4 - v5) / dt1;
            let d4 = if idx < 2 { 0. } else { (v5 - v6) / dt2 };
            let (rel, abs) = (self.reltol, self.abstol);
            let check = |a: f64, b: f64, c3: f64| {
                a.max(b).max(c3) - a.min(b).min(c3) >= (50. * (rel / 3. * (a + b + c3) + abs)).abs()
            };
            let differs =
                |a: f64, b: f64| (a - b).abs() >= m.bp_rel * a.abs().max(b.abs()) + m.bp_abs;
            if (differs(d1, d2) && check(v1, v2, v3)) || (differs(d3, d4) && check(v4, v5, v6)) {
                let at = self.times[idx - 1] + m.td;
                if at > t {
                    extra.push(at);
                    added = true;
                }
            }
        }
        added
    }
}
