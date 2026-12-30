//! XSPICE analog A cards. Inputs are differential voltages or branch
//! currents. A voltage output contributes an MNA constraint and a current
//! output contributes equal and opposite currents at its two terminals.
pub(crate) mod delay;
mod ilimit;
mod magnetic;
mod osc;
mod ota;
mod rf;
mod switch;
mod table;
pub(crate) use table::{ac_fixup, Stamp as TransferStamp};
mod zener;
use crate::{
    mixed::{self, PortSpec, Pt},
    number,
    system::Load,
    Circuit, Device,
};
pub(crate) use osc::Corners;
use std::{collections::BTreeMap, sync::Arc};

#[derive(Debug)]
pub(super) enum Model {
    Delay(delay::Delay),
    Pwlts(delay::Timeline),
    Meter(u8, f64),
    Ota(ota::Ota),
    Driver(ilimit::Driver),
    Switch(switch::Switch),
    Wave(osc::Wave),
    Zener(zener::Zener),
    Gain(f64, f64, f64, [f64; 4]),
    Combine {
        product: bool,
        offsets: Vec<f64>,
        gains: Vec<f64>,
        gain: f64,
        offset: f64,
    },
    Divide {
        num: [f64; 2],
        den: [f64; 2],
        gain: f64,
        offset: f64,
        floor: f64,
        width: f64,
    },
    Limit(f64, f64, Limits),
    Controlled {
        offset: f64,
        gain: f64,
        upper: f64,
        lower: f64,
        width: f64,
        fraction: bool,
    },
    Pwl {
        xs: Vec<f64>,
        ys: Vec<f64>,
        domain: f64,
        fraction: bool,
        hold: bool,
    },
    Hyst {
        input: Limits,
        shift: f64,
        offset: f64,
        slope: f64,
    },
    State(usize),
    Line(rf::Branch),
    Table(table::Transfer),
    Gate(table::Gate),
    Slew(f64, f64),
    Integral(f64, f64, f64, Limits),
    Derivative(f64, f64, Limits),
    Emf(f64),
    Transfer {
        num: Vec<f64>,
        den: Vec<f64>,
        ic: Vec<f64>,
        gain: f64,
        offset: f64,
    },
}

#[derive(Debug)]
pub(super) struct Limits {
    lo: f64,
    hi: f64,
    width: f64,
}
struct Fields(BTreeMap<String, String>, crate::Limits);
impl Fields {
    fn scalar(&mut self, key: &str, default: f64) -> Result<f64, String> {
        self.0.remove(key).as_deref().map_or(Ok(default), number)
    }
    fn flag(&mut self, key: &str, default: bool) -> Result<bool, String> {
        match self.0.remove(key).as_deref() {
            None => Ok(default),
            Some("1" | "t" | "true") => Ok(true),
            Some("0" | "f" | "false") => Ok(false),
            _ => Err(format!("{key} must be boolean")),
        }
    }
    fn vector(&mut self, key: &str) -> Result<Vec<f64>, String> {
        let Some(v) = self.0.remove(key) else {
            return Ok(vec![]);
        };
        let inner = v
            .strip_prefix('[')
            .and_then(|v| v.strip_suffix(']'))
            .ok_or_else(|| format!("{key} requires a vector in brackets"))?;
        let vals = inner
            .split_whitespace()
            .map(number)
            .collect::<Result<Vec<_>, _>>()?;
        if vals.is_empty() || self.1.exceeds(vals.len(), 4096) {
            return Err(format!("{key} requires 1–4096 values"));
        }
        Ok(vals)
    }
    fn limits(&mut self, fraction: bool) -> Result<Limits, String> {
        let lo = self.scalar("out_lower_limit", f64::NAN)?;
        let hi = self.scalar("out_upper_limit", f64::NAN)?;
        let mut width = self.scalar("limit_range", 1e-6)?;
        if fraction && self.flag("fraction", false)? {
            width *= hi - lo;
        }
        if !(lo < hi && width >= 0. && 2. * width <= hi - lo) {
            return Err("Provide increasing out_lower_limit and out_upper_limit with nonoverlapping limit_range".into());
        }
        Ok(Limits { lo, hi, width })
    }
}

#[derive(Debug)]
pub(super) enum CardModel {
    Signal(Arc<Model>),
    Core(Arc<Model>),
    Winding(f64),
}
/// Parses a code model card. Parameters the model does not have go to
/// `ignored`, as ngspice only warns about them.
pub(super) fn model(
    kind: &str,
    body: &str,
    ignored: &mut Vec<String>,
    limits: crate::Limits,
) -> Result<Option<CardModel>, String> {
    if !matches!(
        kind,
        "core"
            | "lcouple"
            | "ota"
            | "ilimit"
            | "cmeter"
            | "lmeter"
            | "zener"
            | "sine"
            | "triangle"
            | "square"
            | "oneshot"
            | "aswitch"
            | "pswitch"
            | "gain"
            | "summer"
            | "mult"
            | "divide"
            | "limit"
            | "climit"
            | "delay"
            | "pwlts"
            | "pwl"
            | "hyst"
            | "astate"
            | "mlin"
            | "cpmlin"
            | "cpline"
            | "tline"
            | "xfer"
            | "multi_input_pwl"
            | "slew"
            | "int"
            | "d_dt"
            | "s_xfer"
    ) {
        return Ok(None);
    }
    let mut p = Fields(BTreeMap::new(), limits);
    for (key, val) in mixed::fields(body)? {
        if p.0.insert(key.clone(), val).is_some() {
            return Err(format!("Duplicate {kind} parameter {key}"));
        }
    }
    if matches!(kind, "core" | "lcouple") {
        let m = if kind == "core" {
            CardModel::Core(Arc::new(magnetic::core(&mut p)?))
        } else {
            CardModel::Winding(p.scalar("num_turns", 1.)?)
        };
        ignored.extend(p.0.into_keys());
        return Ok(Some(m));
    }
    let model = match kind {
        "sine" | "triangle" | "square" | "oneshot" => Model::Wave(osc::Wave::parse(kind, &mut p)?),
        "ota" => Model::Ota(ota::Ota::parse(&mut p)?),
        "ilimit" => Model::Driver(ilimit::Driver::parse(&mut p)?),
        "cmeter" | "lmeter" => Model::Meter(kind.as_bytes()[0], p.scalar("gain", 1.)?),
        "zener" => Model::Zener(zener::Zener::parse(&mut p)?),
        "aswitch" | "pswitch" => Model::Switch(switch::Switch::parse(&mut p, kind == "pswitch")?),
        "gain" => {
            let noise = [
                p.scalar("noise_voltage", 0.)?,
                p.scalar("noise_current", 0.)?,
                p.scalar("noise_corner", 0.)?,
                p.scalar("noise_exponent", 1.)?,
            ];
            if noise.iter().any(|x| *x < 0.) {
                return Err("Negative gain noise parameter".into());
            }
            Model::Gain(
                p.scalar("in_offset", 0.)?,
                p.scalar("gain", 1.)?,
                p.scalar("out_offset", 0.)?,
                noise,
            )
        }
        "summer" | "mult" => Model::Combine {
            product: kind == "mult",
            offsets: p.vector("in_offset")?,
            gains: p.vector("in_gain")?,
            gain: p.scalar("out_gain", 1.)?,
            offset: p.scalar("out_offset", 0.)?,
        },
        "divide" => {
            let floor = p.scalar("den_lower_limit", 1e-10)?.max(1e-10);
            let mut width = p.scalar("den_domain", 1e-16)?;
            if p.flag("fraction", false)? {
                width *= floor;
            }
            if width < 0. || width > floor {
                return Err("den_domain must be between zero and the denominator limit".into());
            }
            Model::Divide {
                num: [p.scalar("num_offset", 0.)?, p.scalar("num_gain", 1.)?],
                den: [p.scalar("den_offset", 0.)?, p.scalar("den_gain", 1.)?],
                gain: p.scalar("out_gain", 1.)?,
                offset: p.scalar("out_offset", 0.)?,
                floor,
                width,
            }
        }
        "climit" => {
            let width = p.scalar("limit_range", 1e-6)?;
            let fraction = p.flag("fraction", false)?;
            if width < 0. || (fraction && width > 0.5) {
                return Err("Invalid climit limit_range".into());
            }
            Model::Controlled {
                offset: p.scalar("in_offset", 0.)?,
                gain: p.scalar("gain", 1.)?,
                upper: p.scalar("upper_delta", 0.)?,
                lower: p.scalar("lower_delta", 0.)?,
                width,
                fraction,
            }
        }
        "limit" => Model::Limit(
            p.scalar("in_offset", 0.)?,
            p.scalar("gain", 1.)?,
            p.limits(true)?,
        ),
        "delay" => Model::Delay(delay::Delay::parse(&mut p)?),
        "pwlts" => Model::Pwlts(delay::Timeline::parse(&mut p)?),
        "pwl" => {
            let xs = p.vector("x_array")?;
            let ys = p.vector("y_array")?;
            let fraction = p.flag("fraction", true)?;
            let domain = p.scalar("input_domain", 0.01)?.clamp(1e-12, 0.5);
            if xs.len() < 2
                || xs.len() != ys.len()
                || xs
                    .windows(2)
                    .any(|w| w[1] <= w[0] || (!fraction && w[1] - w[0] < 2. * domain))
            {
                return Err("pwl needs equal x_array and y_array lengths, increasing x and disjoint smoothing intervals".into());
            }
            Model::Pwl {
                xs,
                ys,
                domain,
                fraction,
                hold: p.flag("limit", false)?,
            }
        }
        "hyst" => {
            let lo = p.scalar("in_low", 0.)?;
            let hi = p.scalar("in_high", 1.)?;
            let shift = p.scalar("hyst", 0.1)?;
            let offset = p.scalar("out_lower_limit", 0.)?;
            let slope = (p.scalar("out_upper_limit", 1.)? - offset) / (hi - lo);
            let mut width = p.scalar("input_domain", 0.01)?;
            if p.flag("fraction", true)? {
                width *= hi - lo;
            }
            if !(hi > lo
                && shift >= 0.
                && width >= 0.
                && 2. * width <= hi - lo
                && slope.is_finite())
            {
                return Err("hyst requires increasing inputs, nonnegative hysteresis and nonoverlapping smoothing bands".into());
            }
            Model::Hyst {
                input: Limits { lo, hi, width },
                shift,
                offset,
                slope,
            }
        }
        "astate" => Model::State(p.scalar("astate_no", 1.)?.round().clamp(0., 3.) as usize),
        "mlin" | "cpmlin" | "cpline" | "tline" => Model::Line(rf::Branch::parse(kind, &mut p)?),
        "xfer" => Model::Table(table::Transfer::parse(&mut p)?),
        "multi_input_pwl" => Model::Gate(table::Gate::parse(&mut p)?),
        "slew" => {
            let rise = p.scalar("rise_slope", 1e-9)?;
            let fall = p.scalar("fall_slope", 1e-9)?;
            if rise < 0. || fall < 0. {
                return Err("slew slopes must be nonnegative".into());
            }
            Model::Slew(rise, fall)
        }
        "int" => Model::Integral(
            p.scalar("in_offset", 0.)?,
            p.scalar("gain", 1.)?,
            p.scalar("out_ic", 0.)?,
            p.limits(false)?,
        ),
        "d_dt" => Model::Derivative(
            p.scalar("out_offset", 0.)?,
            p.scalar("gain", 1.)?,
            p.limits(false)?,
        ),
        "s_xfer" => {
            let mut num = p.vector("num_coeff")?;
            let mut den = p.vector("den_coeff")?;
            let mut ic = p.vector("int_ic")?;
            let freq = p.scalar("denormalized_freq", 1.)?;
            if num.is_empty()
                || den.len() < 2
                || den.len() > 33
                || num.len() > den.len()
                || den[0] == 0.
                || freq <= 0.
            {
                return Err("s_xfer needs a proper transfer function of order 1–32, nonzero leading denominator and positive frequency".into());
            }
            if ic.is_empty() {
                ic.resize(den.len() - 1, 0.)
            }
            if ic.len() + 1 < den.len() {
                return Err("int_ic needs an initial value for every integrator".into());
            }
            // ngspice consumes the first N entries for an Nth-order system.
            ic.truncate(den.len() - 1);
            ic.reverse();
            // Coefficients on the card descend in powers of s. The controller
            // canonical state vector begins with the lowest derivative.
            for coeff in [&mut num, &mut den] {
                coeff.reverse();
                for (i, x) in coeff.iter_mut().enumerate() {
                    *x /= freq.powi(i as i32);
                }
            }
            let lead = den.pop().unwrap();
            for d in &mut den {
                *d /= lead;
            }
            let gain = p.scalar("gain", 1.)? / lead;
            if !gain.is_finite() || num.iter().chain(&den).any(|x| !x.is_finite()) {
                return Err("s_xfer coefficient overflow".into());
            }
            Model::Transfer {
                num,
                den,
                ic,
                gain,
                offset: p.scalar("in_offset", 0.)?,
            }
        }
        _ => unreachable!(),
    };
    ignored.extend(p.0.into_keys());
    Ok(Some(CardModel::Signal(Arc::new(model))))
}

#[derive(Clone, Debug, Default)]
struct History {
    waves: Option<std::collections::VecDeque<(f64, f64)>>,
    delay: Option<Box<delay::Samples>>,
    wave: Option<Box<osc::State>>,
    null_clear: bool,
    falling: bool,
    time: f64,
    taps: [f64; 3],
    input: f64,
    output: f64,
    previous: Vec<f64>,
    older: Vec<f64>,
    oldest: Vec<f64>,
    weights: [f64; 3],
}
#[derive(Clone, Debug)]
pub(super) struct Block {
    model: Arc<Model>,
    inputs: Vec<PortSpec>,
    rows: Vec<usize>,
    history: History,
    distortion: bool,
}
pub(super) fn instances(
    t: &[String],
    kind: &CardModel,
    host: &mut dyn mixed::Host,
) -> Result<Vec<(usize, Block)>, String> {
    if t.len() < 3 {
        return Err("Missing analog ports".into());
    }
    match kind {
        CardModel::Signal(m) => match &**m {
            Model::Line(a) => rf::ports(t, host, a),
            _ => Ok(vec![instance(t, m.clone(), host)?]),
        },
        _ => magnetic::magnetic(t, kind, host),
    }
}
fn instance(
    tokens: &[String],
    model: Arc<Model>,
    host: &mut dyn mixed::Host,
) -> Result<(usize, Block), String> {
    if tokens.len() < 3 {
        return Err("Missing analog ports".into());
    }
    if matches!(*model, Model::Ota(_)) {
        let fields = &tokens[1..tokens.len() - 1];
        let fields = if fields.first().is_some_and(|s| s == "%gd") {
            &fields[1..]
        } else {
            fields
        };
        let (a, b, out) = match fields {
            [a, b, out] => (a, b, out),
            [a, b, t, out] if t == "%g" => (a, b, out),
            _ => return Err("OTA requires a differential input and single-ended output".into()),
        };
        let node = host.analog(a)?;
        let neg = host.analog(b)?;
        let pin = host.analog(out)?;
        let output = host.source(b'i', format!("i{}#out_0_0", tokens[0]), pin, 0);
        let port = |node, neg| PortSpec {
            node,
            neg,
            ty: Pt::Vd,
            inv: false,
            dev: None,
            vnam: String::new(),
        };
        return Ok((
            output,
            Block {
                model,
                inputs: vec![port(node, neg), port(pin, 0)],
                rows: vec![],
                history: History::default(),
                distortion: false,
            },
        ));
    }
    if matches!(*model, Model::Zener(_)) {
        let pair = match &tokens[1..tokens.len() - 1] {
            [a, b] => [a, b],
            [t, a, b] if t == "%gd" => [a, b],
            _ => return Err("Zener needs a differential conductance port".into()),
        };
        let node = host.analog(pair[0])?;
        let neg = host.analog(pair[1])?;
        let output = host.source(b'i', format!("i{}#out_0_0", tokens[0]), node, neg);
        return Ok((
            output,
            Block {
                model,
                inputs: vec![PortSpec {
                    node,
                    neg,
                    ty: Pt::Vd,
                    inv: false,
                    dev: None,
                    vnam: String::new(),
                }],
                rows: vec![],
                history: History::default(),
                distortion: false,
            },
        ));
    }
    let mut null_clear = false;
    let mut conns = if matches!(*model, Model::Delay(_) | Model::Pwlts(_)) {
        mixed::timed_ports(tokens, host, matches!(*model, Model::Delay(_)))?
    } else if matches!(*model, Model::Gate(_)) {
        table::Gate::ports(tokens, host)?
    } else if matches!(*model, Model::Driver(_)) {
        ilimit::Driver::ports(tokens, host)?
    } else if let Model::Switch(sw) = &*model {
        sw.ports(tokens, host)?
    } else if matches!(&*model,Model::Wave(w) if w.shot()) {
        let (ports, clear) = osc::shot_ports(tokens, host)?;
        null_clear = clear;
        ports
    } else {
        mixed::analog_ports(
            tokens,
            host,
            matches!(*model, Model::Combine { .. }),
            match *model {
                Model::Divide { .. } => 2,
                Model::Controlled { .. } => 3,
                _ => 1,
            },
            !matches!(*model, Model::Transfer { .. } | Model::Table(_)),
        )?
    };
    let port = conns.last().ok_or("Missing output")?.ports[0].clone();
    let output = conns
        .pop()
        .and_then(|c| c.ports[0].dev)
        .ok_or("Missing output")?;
    let mut inputs: Vec<_> = conns.into_iter().flat_map(|c| c.ports).collect();
    if matches!(*model, Model::Switch(_) | Model::Driver(_)) {
        inputs.push(PortSpec {
            ty: Pt::Vd,
            dev: None,
            ..port
        });
    }
    if let Model::Combine { offsets, gains, .. } = &*model {
        if [offsets, gains]
            .iter()
            .any(|v| !v.is_empty() && v.len() != inputs.len())
        {
            return Err("in_offset and in_gain must match the input vector".into());
        }
    }
    Ok((
        output,
        Block {
            model,
            inputs,
            rows: Vec::new(),
            history: History {
                null_clear,
                ..History::default()
            },
            distortion: false,
        },
    ))
}

/// Current sensors and named voltage sources acquire their branch
/// indices after private semiconductor nodes have been allocated.
pub(super) fn resolve(c: &mut Circuit) -> Result<(), String> {
    for k in 0..c.devices.len() {
        let Some(mut a) = c.devices[k].analog.take() else {
            continue;
        };
        if matches!(&*a.model,Model::Delay(delay) if delay.negative()) {
            c.warnings.push(format!(
                "{}: negative fixed delay set to zero",
                c.devices[k].name
            ));
        }
        if let Model::Meter(kind, gain) = *a.model {
            let sensor = &a.inputs[0];
            if !matches!(sensor.ty, Pt::V | Pt::Vd) {
                return Err("Meter input must be a voltage port".into());
            }
            a.history.output = gain * meter(c, sensor.node, kind);
        }
        for p in &mut a.inputs {
            let src = match p.ty {
                Pt::I | Pt::Id => &c.devices[p.dev.ok_or("Missing current sensor")?],
                Pt::Vnam => c.device(&p.vnam)?,
                _ => continue,
            };
            p.node = src
                .branch
                .ok_or("Expected a voltage source for the current input")?;
            p.neg = 0;
        }
        c.devices[k].analog = Some(a);
    }
    Ok(())
}

// XSPICE cmmeters.c measures incident elements at the positive pin
// and one hop through zero-volt DC sense sources. It does not perform
// general impedance reduction through arbitrary networks.
fn meter(c: &Circuit, node: usize, kind: u8) -> f64 {
    let mut nodes = std::collections::BTreeSet::from([node]);
    for d in &c.devices {
        if d.name.starts_with('v')
            && d.analog.is_none()
            && d.value == 0.
            && !d.source.has_waveform()
        {
            let (p, n) = (d.nodes[0], d.nodes[1]);
            if p == node {
                nodes.insert(n);
            }
            if n == node {
                nodes.insert(p);
            }
        }
    }
    let mut sum = if kind == b'l' { 1e-12 } else { 0. };
    for d in &c.devices {
        if d.name.starts_with(kind as char) && d.nodes.iter().take(2).any(|n| nodes.contains(n)) {
            sum += if kind == b'l' {
                d.value.recip()
            } else {
                d.value
            };
        }
    }
    if kind == b'l' {
        sum.recip()
    } else {
        sum
    }
}

// Parabolic splice between two lines meeting at (x0,y0).
fn join(x: f64, x0: f64, y0: f64, w: f64, left: f64, right: f64) -> (f64, f64) {
    let dx = x - x0;
    if dx <= -w {
        return (y0 + dx * left, left);
    }
    if dx >= w {
        return (y0 + dx * right, right);
    }
    let a = (right - left) * (dx + w) / (4. * w);
    (y0 + left * dx + a * (dx + w), left + 2. * a)
}
impl Limits {
    fn apply(&self, x: f64) -> (f64, f64) {
        if x < self.lo + self.width {
            join(x, self.lo, self.lo, self.width, 0., 1.)
        } else if x > self.hi - self.width {
            join(x, self.hi, self.hi, self.width, 1., 0.)
        } else {
            (x, 1.)
        }
    }
}

struct Response {
    value: f64,
    grad: Vec<f64>,
    states: Vec<f64>,
}
impl Response {
    fn single(value: f64, slope: f64) -> Self {
        Self {
            value,
            grad: vec![slope],
            states: vec![],
        }
    }
    fn limited(raw: f64, slope: f64, limits: &Limits) -> Self {
        let (value, m) = limits.apply(raw);
        Self::single(value, slope * m)
    }
}

impl Block {
    pub(super) fn allocate(
        &mut self,
        nodes: &mut Vec<String>,
        limits: crate::Limits,
    ) -> Result<(), String> {
        let n = match &*self.model {
            Model::Integral(..) | Model::Table(_) => 1,
            Model::Transfer { den, .. } => den.len() + 1,
            _ => 0,
        };
        if limits.exceeds(nodes.len() + n, crate::sparse::MAX_SIZE) {
            return Err("Too many transfer function states".into());
        }
        self.rows = (nodes.len()..nodes.len() + n).collect();
        nodes.resize(nodes.len() + n, String::new());
        Ok(())
    }
    pub(super) fn damping(&self, x: &[f64], delta: &[f64]) -> f64 {
        let Model::Zener(z) = &*self.model else {
            return 1.;
        };
        let p = &self.inputs[0];
        let v = x[p.node] - x[p.neg];
        let dv = delta[p.node] - delta[p.neg];
        let limit = if z.limit { 0.1 * v.abs().max(1.) } else { 0.25 };
        if dv.abs() > limit {
            limit / dv.abs()
        } else {
            1.
        }
    }
    fn response(&self, time: f64, x: &[f64]) -> Response {
        let read = |i: usize| {
            let p = &self.inputs[i];
            x[p.node] - x[p.neg]
        };
        let u = if self.inputs.is_empty() { 0. } else { read(0) };
        let h = &self.history;
        let dt = time - h.time;
        if dt == 0.
            && time > 0.
            && matches!(
                *self.model,
                Model::State(_)
                    | Model::Derivative(..)
                    | Model::Emf(_)
                    | Model::Integral(..)
                    | Model::Slew(..)
                    | Model::Transfer { .. }
            )
        {
            // Recording device currents after acceptance must not advance a state.
            return Response::single(h.output, 0.);
        }
        match &*self.model {
            Model::State(k) if *k > 0 && dt > 0. => Response::single(h.taps[k - 1], 0.),
            Model::State(_) => Response::single(u, 1.),
            Model::Line(a) => a.response(time, read, h),
            Model::Table(h) => Response::single(u * h.dc(), h.dc()),
            Model::Gate(g) => g.eval(self.inputs.len(), read),
            Model::Pwlts(t) => Response::single(t.value(time), 0.),
            Model::Delay(model) => h.delay.as_ref().map_or_else(
                || Response::single(u, 1.),
                |s| {
                    s.response(
                        model,
                        time,
                        u,
                        if self.inputs.len() > 1 { read(1) } else { 0. },
                    )
                },
            ),
            Model::Ota(o) => Response {
                value: o.gm * u + o.go * read(1),
                grad: vec![o.gm, o.go],
                states: vec![],
            },
            Model::Driver(d) => d.current(&self.inputs, x),
            Model::Meter(..) => Response::single(h.output, 0.),
            Model::Zener(z) => z.current(u),
            Model::Switch(sw) => sw.current(u, read(1)),
            Model::Wave(w) => Response::single(w.advance(self, time, x).value, 0.),
            Model::Gain(b, g, o, _) => Response::single((u + b) * g + o, *g),
            Model::Combine {
                product,
                offsets,
                gains,
                gain,
                offset,
            } => {
                let n = self.inputs.len();
                let weight = |i| gains.get(i).copied().unwrap_or(1.);
                let term = |i| weight(i) * (read(i) + offsets.get(i).copied().unwrap_or(0.));
                let mut grad = vec![0.; n];
                let mut value = if *product { 1. } else { 0. };
                for (i, part) in grad.iter_mut().enumerate() {
                    *part = gain * weight(i);
                    if *product {
                        *part *= value;
                        value *= term(i);
                    } else {
                        value += term(i);
                    }
                }
                // Prefix/suffix products also differentiate correctly at zero.
                if *product {
                    let mut suffix = 1.;
                    for (i, part) in grad.iter_mut().enumerate().rev() {
                        *part *= suffix;
                        suffix *= term(i);
                    }
                }
                Response {
                    value: value * gain + offset,
                    grad,
                    states: vec![],
                }
            }
            Model::Divide {
                num,
                den,
                gain,
                offset,
                floor,
                width,
            } => {
                let a = (u + num[0]) * num[1];
                let b = (read(1) + den[0]) * den[1];
                let bound = if b < 0. { -*floor } else { *floor };
                // The negative transition uses the same 0-to-1 slope splice
                // as the positive transition in the XSPICE divide block.
                let (d, slope) = if b.abs() <= floor - width {
                    (bound, 0.)
                } else if b.abs() < floor + width {
                    join(b, bound, bound, *width, 0., 1.)
                } else {
                    (b, 1.)
                };
                Response {
                    value: offset + gain * a / d,
                    grad: vec![gain * num[1] / d, -gain * a * den[1] * slope / (d * d)],
                    states: vec![],
                }
            }
            Model::Controlled {
                offset,
                gain,
                upper,
                lower,
                width,
                fraction,
            } => {
                let lo = read(2) + lower;
                let hi = read(1) - upper;
                let w = if *fraction { width * (hi - lo) } else { *width };
                if hi - lo < 2. * w || lo > hi {
                    return Response {
                        value: 0.,
                        grad: vec![0.; 3],
                        states: vec![],
                    };
                }
                let z = (u + offset) * gain;
                let (value, slope) = Limits { lo, hi, width: w }.apply(z);
                if self.distortion {
                    // Distortion differentiates the actual parabolic splice.
                    // In fractional mode its width moves with both rails.
                    let low = z < lo + w;
                    let distance = if low { z - lo } else { z - hi };
                    let mut top = if low { 0. } else { 1. - slope };
                    if *fraction && distance.abs() < w {
                        let dw = 0.25 * (1. - (distance / w).powi(2));
                        top += if low { width * dw } else { -width * dw };
                    }
                    return Response {
                        value,
                        grad: vec![gain * slope, top, 1. - slope - top],
                        states: vec![],
                    };
                }
                // XSPICE uses a separate quadratic transition for the
                // AC gain from each moving rail to the output.
                let rail = |distance: f64| {
                    if distance >= w {
                        0.
                    } else if distance <= 0. {
                        1.
                    } else {
                        let f = distance / w;
                        if f <= 0.5 {
                            1. - 2. * f * f
                        } else {
                            2. * (1. - f).powi(2)
                        }
                    }
                };
                Response {
                    value,
                    grad: vec![gain * slope, rail(hi - z), rail(z - lo)],
                    states: vec![],
                }
            }
            Model::Limit(b, g, l) => Response::limited((u + b) * g, *g, l),
            Model::Pwl {
                xs,
                ys,
                domain,
                fraction,
                hold,
            } => {
                let right = xs.partition_point(|&xi| xi < u);
                let last = xs.len() - 1;
                let i = if right == 0 {
                    0
                } else if right > last || u - xs[right - 1] < xs[right] - u {
                    right - 1
                } else {
                    right
                };
                let len = |k: usize| xs[k + 1] - xs[k];
                let slope = |k: usize| (ys[k + 1] - ys[k]) / len(k);
                let a = i.saturating_sub(1);
                let b = i.min(last - 1);
                let w = if *fraction {
                    domain * len(a).min(len(b))
                } else {
                    *domain
                };
                let (value, m) = join(
                    u,
                    xs[i],
                    ys[i],
                    w,
                    if *hold && i == 0 { 0. } else { slope(a) },
                    if *hold && i == last { 0. } else { slope(b) },
                );
                Response::single(value, m)
            }
            Model::Hyst {
                input,
                shift,
                offset,
                slope,
            } => {
                let (value, gain) = input.apply(if h.falling { u + shift } else { u - shift });
                Response::single(offset + (value - input.lo) * slope, gain * slope)
            }
            Model::Slew(rise, fall) => {
                if dt > 0. {
                    let high = h.output + rise * dt;
                    let low = h.output - fall * dt;
                    let rate = (u - h.input) / dt;
                    if rate >= 0. {
                        if u < low {
                            return Response::single(low, 0.);
                        }
                        if rate > *rise || (rate < *rise && u >= high) {
                            return Response::single(high, 0.);
                        }
                    } else {
                        if u > high {
                            return Response::single(high, 0.);
                        }
                        if -rate > *fall || (-rate < *fall && u < low) {
                            return Response::single(low, 0.);
                        }
                    }
                }
                Response::single(u, 1.)
            }
            Model::Emf(turns) => {
                if dt > 0. {
                    Response::single(-turns * (u - h.input) / dt, -turns / dt)
                } else {
                    Response::single(0., 0.)
                }
            }
            Model::Derivative(off, gain, l) => {
                if dt > 0. {
                    Response::limited(off + gain * (u - h.input) / dt, gain / dt, l)
                } else {
                    Response::limited(0., 0., l)
                }
            }
            Model::Integral(off, gain, ic, l) => {
                let mut r = if time == 0. {
                    Response::limited(*ic, 0., l)
                } else {
                    let (v, s) = h.integrate(0, (u + off) * gain, *gain);
                    Response::limited(v, s, l)
                };
                r.states.push(r.value);
                r
            }
            Model::Transfer {
                num,
                den,
                ic,
                gain,
                offset,
            } => {
                let old = if time == 0. { ic } else { &h.previous };
                let mut states = old.clone();
                let mut v = (u + offset) * gain;
                for (a, b) in den.iter().zip(old) {
                    v -= a * b;
                }
                let mut slope = *gain;
                let mut y = 0.;
                let mut g = 0.;
                for i in (0..=den.len()).rev() {
                    if i < den.len() {
                        if time == 0. {
                            v = ic[i];
                            slope = 0.;
                        } else {
                            (v, slope) = h.integrate(i, v, slope);
                        }
                        states[i] = v;
                    }
                    if let Some(coeff) = num.get(i) {
                        y += coeff * v;
                        g += coeff * slope;
                    }
                }
                Response {
                    value: y,
                    grad: vec![g],
                    states,
                }
            }
        }
    }
    fn linear(&self, r: Response, ac: bool) -> Vec<(usize, f64, f64)> {
        let mut terms = Vec::new();
        let mut input = |p: &PortSpec, g: f64, c: f64| {
            terms.push((p.node, g, c));
            terms.push((p.neg, -g, -c));
        };
        if ac {
            match &*self.model {
                // These models supply no AC gain in ngspice 47.
                Model::Line(_) | Model::State(_) | Model::Gate(_) => return terms,
                Model::Delay(_) | Model::Pwlts(_) => return terms,
                // LCOUPLE in ngspice 47 uses +jωN on the magnetic
                // branch, despite the minus sign on the transient flux.
                Model::Emf(gain) | Model::Derivative(_, gain, _) => {
                    input(&self.inputs[0], 0., *gain);
                    return terms;
                }
                Model::Integral(..) | Model::Table(_) => return vec![(self.rows[0], 1., 0.)],
                Model::Transfer { num, .. } => {
                    return self
                        .rows
                        .iter()
                        .zip(num)
                        .map(|(&row, &g)| (row, g, 0.))
                        .collect()
                }
                _ => {}
            }
        }
        for (port, g) in self.inputs.iter().zip(r.grad) {
            input(port, g, 0.);
        }
        terms
    }
    pub(super) fn ac_terms(&self, x: &[f64]) -> Vec<(usize, f64, f64)> {
        self.linear(self.response(0., x), true)
    }
    pub(super) fn state_rows(&self) -> &[usize] {
        &self.rows
    }
    pub(super) fn has_port_impedance(&self) -> bool {
        matches!(*self.model, Model::Line(_))
    }
    pub(super) fn linear_dynamic(&self) -> bool {
        matches!(
            *self.model,
            Model::Integral(..)
                | Model::Derivative(..)
                | Model::Emf(_)
                | Model::Transfer { .. }
                | Model::Line(_)
                | Model::Table(_)
                | Model::State(_)
                | Model::Gate(_)
        )
    }
    pub(super) fn load(
        &self,
        c: &Circuit,
        d: &Device,
        x: &[f64],
        y: &mut Load,
        ac: bool,
    ) -> Result<(), String> {
        // These linear blocks are handled analytically by the distortion
        // solver. Sampling their high-gain state rows leaks roundoff into
        // harmonics whose nonlinear forcing is identically zero.
        if self.distortion && !ac && self.linear_dynamic() {
            return Ok(());
        }
        let (p, n) = (d.nodes[0], d.nodes[1]);
        if !ac {
            if let Model::Switch(sw) = &*self.model {
                sw.load_control(y, &self.inputs[0], x);
            }
        }
        if let Model::Ota(o) = &*self.model {
            let input = &self.inputs[0];
            let (a, b) = (input.node, input.neg);
            for (row, g) in [(a, o.gi), (b, -o.gi)] {
                y.f[row] += g * (x[a] - x[b]);
                y.stamp(row, a, g, 0.);
                y.stamp(row, b, -g, 0.);
            }
        }
        let r = self.response(c.time, x);
        if let Model::Driver(driver) = &*self.model {
            driver.supplies(y, &self.inputs, &r);
        }
        let value = r.value;
        if !value.is_finite() || r.grad.iter().any(|v| !v.is_finite()) {
            return Err(format!("{}: non-finite analog response", d.name));
        }
        // Use exact frequency-domain equations in AC. Elsewhere the
        // integrators use the accepted state history, with private rows pinned.
        if ac && !self.inputs.is_empty() {
            let u = &self.inputs[0];
            let mut drive = |row: usize, g: f64| {
                y.stamp(row, u.node, -g, 0.);
                y.stamp(row, u.neg, g, 0.);
            };
            match &*self.model {
                Model::Line(a) => {
                    TransferStamp::Line(a.clone(), std::array::from_fn(|i| self.inputs[i].node))
                        .push(y)
                }
                Model::Table(h) => TransferStamp::attach(y, self.rows[0], u, h),
                Model::Integral(_, gain, ..) => {
                    drive(self.rows[0], *gain);
                    y.stamp(self.rows[0], self.rows[0], 0., 1.);
                }
                Model::Transfer { den, gain, .. } => {
                    let top = self.rows[den.len()];
                    drive(top, *gain);
                    y.stamp(top, top, 1., 0.);
                    for (i, &coeff) in den.iter().enumerate() {
                        let row = self.rows[i];
                        y.stamp(top, row, coeff, 0.);
                        y.stamp(row, row, 0., 1.);
                        y.stamp(row, self.rows[i + 1], -1., 0.);
                    }
                }
                _ => {}
            }
        } else {
            for &row in &self.rows {
                y.f[row] += x[row];
                y.stamp(row, row, 1., 0.);
            }
        }
        for (j, g, cap) in self.linear(r, ac) {
            if let Some(row) = d.branch {
                y.stamp(row, j, -g, -cap);
            } else {
                y.stamp(p, j, g, cap);
                y.stamp(n, j, -g, -cap);
            }
        }
        let current = if let Some(row) = d.branch {
            y.f[row] += x[p] - x[n] - value;
            y.stamp(row, p, 1., 0.);
            y.stamp(row, n, -1., 0.);
            y.stamp(p, row, 1., 0.);
            y.stamp(n, row, -1., 0.);
            x[row]
        } else {
            value
        };
        y.f[p] += current;
        y.f[n] -= current;
        y.currents.push(current);
        Ok(())
    }
}

impl History {
    fn integrate(&self, i: usize, value: f64, slope: f64) -> (f64, f64) {
        let [a, b, c] = self.weights;
        let history = c * self.older[i] + b * self.previous[i];
        ((value - history) / a, slope / a)
    }
}

// Only the local distortion copy uses frequency-domain residuals.
pub(super) fn distortion(c: &mut Circuit) {
    for a in c.devices.iter_mut().filter_map(|d| d.analog.as_mut()) {
        a.distortion = true;
    }
}

// A small Newton update at a filter input may still move a high-gain
// internal integrator appreciably. Check the final candidate before accept.
pub(super) fn converged(c: &Circuit, x: &[f64], dx: &[f64], rel: f64, abs: f64) -> bool {
    let mut next = None;
    for a in c.devices.iter().filter_map(|d| d.analog.as_ref()) {
        if a.history.previous.is_empty() {
            continue;
        }
        let updated =
            next.get_or_insert_with(|| x.iter().zip(dx).map(|(v, d)| v + d).collect::<Vec<_>>());
        let old = a.response(c.time, x);
        let new = a.response(c.time, updated);
        if !old
            .states
            .into_iter()
            .zip(new.states)
            .all(|(u, v)| (v - u).abs() <= abs + rel * u.abs().max(v.abs()))
        {
            return false;
        }
    }
    true
}

// Trial integration states, newest first. Rejected steps must never enter
// the three accepted slots needed for a second-order divided difference.
// d_dt has no integrated state in ngspice 47 (its dummy is stack-local).
pub(super) fn trial(c: &Circuit, x: &[f64]) -> Result<Vec<[f64; 4]>, String> {
    let mut states = Vec::new();
    for d in &c.devices {
        let Some(a) = &d.analog else {
            continue;
        };
        let h = &a.history;
        if h.previous.is_empty() {
            continue;
        }
        let r = a.response(c.time, x);
        for (i, v) in r.states.into_iter().enumerate() {
            if !v.is_finite() {
                return Err(format!("{}: analog state overflow", d.name));
            }
            states.push([v, h.previous[i], h.older[i], h.oldest[i]]);
        }
    }
    Ok(states)
}

pub(super) fn step(c: &mut Circuit, ag: &[f64; 7], order: usize, trap: bool) {
    // XSPICE's integrator uses the previous state in place of the
    // previous derivative for second-order trapezoidal integration.
    let weights = if trap && order == 2 {
        [0.5 * ag[0], -0.5 * ag[0], 0.]
    } else {
        [ag[0], ag[1], ag[2]]
    };
    for d in &mut c.devices {
        if let Some(a) = &mut d.analog {
            a.history.weights = weights;
        }
    }
}

// Hysteresis switches legs only beyond the smoothing band. Never
// commit a trial Newton iterate or a rejected time step to this state.
pub(super) fn accept_hysteresis(c: &mut Circuit, x: &[f64]) {
    for d in &mut c.devices {
        let Some(a) = &mut d.analog else { continue };
        if let Model::Hyst { input, shift, .. } = &*a.model {
            let port = &a.inputs[0];
            let u = x[port.node] - x[port.neg];
            if u > input.hi + shift + input.width {
                a.history.falling = true;
            } else if u < input.lo - shift - input.width {
                a.history.falling = false;
            }
        }
    }
}

pub(super) fn accept(c: &mut Circuit, x: &[f64]) -> Result<(), String> {
    accept_hysteresis(c, x);
    let mut line_samples = 0;
    for d in &mut c.devices {
        let Some(a) = &mut d.analog else { continue };
        rf::accept(a, c.time, x, c.limits)?;
        if let Some(q) = &a.history.waves {
            line_samples += q.len();
            if c.limits.exceeds(line_samples, 4_194_304) {
                return Err("Transmission line histories exceed the circuit sample limit".into());
            }
        }
        delay::accept(a, c.time, x);
        osc::accept(a, c.time, x)?;
        if !matches!(
            *a.model,
            Model::State(_)
                | Model::Derivative(..)
                | Model::Emf(_)
                | Model::Integral(..)
                | Model::Slew(..)
                | Model::Transfer { .. }
        ) {
            continue;
        }
        let r = a.response(c.time, x);
        if !r.value.is_finite() || r.states.iter().any(|v| !v.is_finite()) {
            return Err(format!("{}: analog state overflow", d.name));
        }
        let u = &a.inputs[0];
        let h = &mut a.history;
        h.input = x[u.node] - x[u.neg];
        // Astate counts accepted steps, including the initial DC solution.
        if matches!(*a.model, Model::State(_)) {
            h.taps.rotate_right(1);
            h.taps[0] = h.input;
        }
        h.output = r.value;
        h.time = c.time;
        h.oldest = std::mem::take(&mut h.older);
        h.older = std::mem::replace(&mut h.previous, r.states);
        if c.time == 0. {
            h.older = h.previous.clone();
            h.oldest = h.previous.clone();
        }
    }
    Ok(())
}

impl Block {
    pub(super) fn gain_noise(&self) -> Option<(usize, usize, [f64; 4])> {
        if let Model::Gain(_, _, _, noise) = &*self.model {
            let input = &self.inputs[0];
            Some((input.node, input.neg, *noise))
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests;
