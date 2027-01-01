//! Transient analysis (`.tran tstep tstop [tstart [tmax]] [uic]`).
//!
//! The circuit equations are `F(x) + dQ(x)/dt = 0` (see `system`). Charges and
//! fluxes are advanced with the trapezoidal rule (order 1 is backward Euler,
//! order 2 is trapezoidal) or the variable-step Gear (BDF) formulas, following
//! the structure of ngspice `dctran.c`, `nicomcof.c`, `niinteg.c` and
//! `cktterr.c`:
//!
//! * the start point is the DC solution with sources evaluated at t = 0, with
//!   `.ic` node voltages forced, or with `uic` the user supplied initial state;
//! * every step solves `F + a0 Q + h = 0` through `newton`, where `h` collects
//!   the integration history of the accepted points;
//! * the local truncation error is estimated from divided differences of the
//!   charge history of every charge carrying row. A step is rejected and
//!   retried with a smaller one when the estimate asks for less than 90 % of
//!   the step used, and the next step may at most double;
//! * source waveform corners are breakpoints. Steps land on them exactly, the
//!   order is dropped to one directly after them and the next step is limited
//!   to a tenth of the distance to the following breakpoint;
//! * a step that fails to converge is divided by eight and retried; a step
//!   forced below the minimum step twice is an error.
//!
//! Capacitor (and semiconductor terminal) displacement currents are integrated
//! with the same coefficients so that `@c1[i]` and `@c1[p]` are available in
//! the recorded results.

use super::*;

mod linear;

/// Number of accepted charge points kept for the integration formulas.
const HISTORY: usize = 8;
/// Upper bound on attempted (accepted plus rejected) time steps.
const MAX_ATTEMPTS: usize = 20_000_000;
/// Upper bound on the ratio of the run length to the largest step.
const MAX_STEPS_ALONG_RUN: f64 = 1e7;
/// Highest integration order this engine uses (ngspice `dctran` never exceeds 2).
const MAX_ORDER: usize = 2;
const GEAR_LTE: [f64; 6] = [
    0.5,
    0.2222222222,
    0.1363636364,
    0.096,
    0.07299270073,
    0.0583090379,
];
const TRAP_LTE: [f64; 2] = [0.5, 0.08333333333];

#[derive(Debug, Clone, Copy, PartialEq)]
enum Method {
    Trapezoidal,
    Gear,
}

/// Integration controls. Use tighter truncation control for short nonlinear edges.
#[derive(Debug, Clone)]
struct Settings {
    method: Method,
    max_order: usize,
    xmu: f64,
    reltol: f64,
    abstol: f64,
    chgtol: f64,
    trtol: f64,
}

impl Settings {
    fn new(c: &Circuit) -> Result<Self, String> {
        let get = |name: &str, default: f64| c.options.get(name).copied().unwrap_or(default);
        let positive = |name: &str, default: f64| -> Result<f64, String> {
            let v = get(name, default);
            if v.is_finite() && v > 0. {
                Ok(v)
            } else {
                Err(format!("Option {name} must be a positive number"))
            }
        };
        let method = match c.options.get("method") {
            None => Method::Trapezoidal,
            Some(&2.) => Method::Trapezoidal,
            Some(&1.) => Method::Gear,
            Some(_) => return Err("Option method must select trap or gear".into()),
        };
        let max_order = match c.options.get("maxord") {
            None => MAX_ORDER,
            Some(&m) if m == 1. || m == 2. => m as usize,
            Some(&m) if m == m.trunc() && (3. ..=6.).contains(&m) => {
                // maxord is a ceiling. Like ngspice 47 dctran.c, we
                // promote backward Euler to order two after an LTE trial.
                MAX_ORDER
            }
            Some(_) => return Err("Option maxord must be an integer from 1 to 6".into()),
        };
        let xmu = get("xmu", 0.5);
        if !(0. ..1.).contains(&xmu) {
            return Err("Option xmu must lie in [0, 1)".into());
        }
        // Mixed bridges stamp ordinary V/I sources, so their A-device
        // origin is absent from the device names below.
        let mut trtol = positive("trtol", if c.mixed.active() { 1. } else { 7. })?;
        if c.devices.iter().any(|d| d.name.starts_with('a')) {
            trtol = trtol.min(1.);
        }
        Ok(Self {
            method,
            max_order,
            xmu,
            reltol: positive("reltol", 1e-3)?,
            abstol: positive("abstol", 1e-12)?,
            chgtol: positive("chgtol", 1e-14)?,
            trtol,
        })
    }
}

/// The parsed `.tran` card.
#[derive(Debug, Clone, Copy)]
struct Card {
    origin: f64,
    tstep: f64,
    tstop: f64,
    tstart: f64,
    max_step: f64,
    uic: bool,
}

impl Card {
    fn parse(args: &[String], limits: crate::Limits) -> Result<Self, String> {
        let usage = "Expected .tran tstep tstop [tstart [tmax]] [uic]";
        let mut numbers = Vec::new();
        let mut uic = false;
        for (i, a) in args.iter().enumerate() {
            if a == "uic" {
                if i + 1 != args.len() {
                    return Err(usage.into());
                }
                uic = true;
            } else {
                numbers.push(number(a)?);
            }
        }
        if !(2..=4).contains(&numbers.len()) {
            return Err(usage.into());
        }
        let (tstep, tstop) = (numbers[0], numbers[1]);
        let tstart = numbers.get(2).copied().unwrap_or(0.);
        let tmax = numbers.get(3).copied().unwrap_or(0.);
        if tstep <= 0. {
            return Err("Transient time step must be positive".into());
        }
        if tstop <= 0. {
            return Err("Transient stop time must be positive".into());
        }
        if !(0. ..tstop).contains(&tstart) {
            return Err("Transient start time must be in [0, tstop)".into());
        }
        if tmax < 0. {
            return Err("Transient maximum step must not be negative".into());
        }
        // ngspice traninit.c: tmax = 0 selects min(tstep, (tstop - tstart) / 50).
        let span = tstop - tstart;
        let max_step = if tmax > 0. {
            tmax
        } else if tstep < span / 50. {
            tstep
        } else {
            span / 50.
        };
        if !max_step.is_finite()
            || max_step <= 0.
            || limits.exceeds_f64(tstop / max_step, MAX_STEPS_ALONG_RUN)
        {
            return Err("Transient analysis needs too many time points".into());
        }
        Ok(Self {
            origin: 0.,
            tstep,
            tstop,
            tstart,
            max_step,
            uic,
        })
    }
}

/// Accepted charges (newest first) and the derivative at the newest point.
struct Integrator {
    method: Method,

    q: Vec<Vec<f64>>,
    qdot: Vec<f64>,
}

impl Integrator {
    fn new(method: Method, q0: Vec<f64>) -> Self {
        Self {
            method,

            qdot: vec![0.; q0.len()],
            q: vec![q0; HISTORY],
        }
    }

    /// Vector `h` with `dQ/dt(n) = ag[0] Q(n) + h`.
    fn history(&self, ag: &[f64; 7], order: usize) -> Vec<f64> {
        let mut out = vec![0.; self.qdot.len()];
        match self.method {
            Method::Trapezoidal if order == 1 => {
                for (o, q) in out.iter_mut().zip(&self.q[0]) {
                    *o = ag[1] * q;
                }
            }
            Method::Trapezoidal => {
                for ((o, q), d) in out.iter_mut().zip(&self.q[0]).zip(&self.qdot) {
                    *o = -ag[0] * q - ag[1] * d;
                }
            }
            Method::Gear => {
                for (a, hist) in ag[1..=order].iter().zip(&self.q) {
                    for (o, q) in out.iter_mut().zip(hist) {
                        *o += a * q;
                    }
                }
            }
        }
        out
    }

    fn derivative(ag0: f64, q: &[f64], history: &[f64]) -> Vec<f64> {
        q.iter().zip(history).map(|(q, h)| ag0 * q + h).collect()
    }

    fn accept(&mut self, q: Vec<f64>, qdot: Vec<f64>) {
        self.q.insert(0, q);
        self.q.truncate(HISTORY);
        self.qdot = qdot;
    }
}

/// Integration coefficients `ag` such that `dq/dt = sum ag[i] q(n-i)`
/// (ngspice `NIcomCof`). `old[i]` is the step between points n-i-1 and n-i,
/// so `old[0]` is the step being attempted.
fn coefficients(
    method: Method,
    order: usize,
    xmu: f64,
    h: f64,
    old: &[f64; 7],
) -> Result<[f64; 7], String> {
    let mut ag = [0.; 7];
    match (method, order) {
        (Method::Trapezoidal, 1) => {
            ag[0] = 1. / h;
            ag[1] = -1. / h;
        }
        (Method::Trapezoidal, 2) => {
            ag[0] = 1. / (h * (1. - xmu));
            ag[1] = xmu / (1. - xmu);
        }
        (Method::Gear, 1..=6) => {
            // The derivative of the interpolating polynomial through
            // t_n, t_n - tau_1, ... must equal q'(t_n) for degree <= order.
            let n = order + 1;
            let mut s = [0.; 7];
            let mut arg = 0.;
            for i in 1..n {
                arg += old[i - 1];
                s[i] = arg / h;
            }
            let mut m = [[0.; 8]; 7];
            for (j, row) in m.iter_mut().enumerate().take(n) {
                for i in 0..n {
                    row[i] = if j == 0 { 1. } else { s[i].powi(j as i32) };
                }
                row[n] = if j == 1 { -1. } else { 0. };
            }
            for col in 0..n {
                let pivot = (col..n)
                    .max_by(|&a, &b| m[a][col].abs().total_cmp(&m[b][col].abs()))
                    .unwrap_or(col);
                if m[pivot][col].abs().partial_cmp(&1e-300) != Some(std::cmp::Ordering::Greater) {
                    return Err("Gear integration coefficients are singular".into());
                }
                m.swap(col, pivot);
                for r in col + 1..n {
                    let f = m[r][col] / m[col][col];
                    let pivot_row = m[col];
                    for (dst, src) in m[r][col..=n].iter_mut().zip(&pivot_row[col..=n]) {
                        *dst -= f * src;
                    }
                }
            }
            for i in (0..n).rev() {
                let mut v = m[i][n];
                for k in i + 1..n {
                    v -= m[i][k] * ag[k] * h;
                }
                ag[i] = v / m[i][i] / h;
            }
            if ag.iter().any(|v| !v.is_finite()) {
                return Err("Gear integration coefficients are not finite".into());
            }
        }
        _ => return Err("Unsupported integration order".into()),
    }
    Ok(ag)
}

/// Largest step the truncation error allows, from the divided differences of
/// every controlled charge (ngspice `CKTterr`, entry 0 is unused).
#[allow(clippy::too_many_arguments)]
fn truncation(
    s: &Settings,
    order: usize,
    delta: f64,
    old: &[f64; 7],
    qn: &[f64],
    hist: &[Vec<f64>],
    qdot_n: &[f64],
    qdot_p: &[f64],
) -> f64 {
    let error = StateError::new(s, order, old);
    let mut least = f64::INFINITY;
    for j in 1..qn.len() {
        let mut q = [0.; POINTS];
        q[0] = qn[j];
        for (slot, past) in q[1..order + 2].iter_mut().zip(hist) {
            *slot = past[j];
        }
        if q.iter().all(|v| *v == 0.) {
            continue;
        }
        let volttol = s.abstol + s.reltol * qdot_n[j].abs().max(qdot_p[j].abs());
        let chargetol = s.reltol * qn[j].abs().max(hist[0][j].abs()).max(s.chgtol) / delta;
        least = least.min(error.ratio(q, volttol.max(chargetol)));
    }
    error.step(least)
}

// MIFterr uses the same divided difference as CKTterr but estimates
// the derivative from the trial state and most recent accepted state.
fn analog_limit(s: &Settings, order: usize, old: &[f64; 7], states: &[[f64; 4]]) -> f64 {
    let error = StateError::new(s, order, old);
    let mut least = f64::INFINITY;
    for q in states {
        let delta = old[0];
        let rate = s.abstol + s.reltol * (q[0] - q[1]).abs() / delta;
        let charge = s.reltol * q[0].abs().max(q[1].abs()).max(s.chgtol) / delta;
        least = least.min(error.ratio(*q, rate.max(charge)));
    }
    error.step(least)
}

/// Charges in a divided difference of the highest order.
const POINTS: usize = MAX_ORDER + 2;

/// Truncation error of a charge at one order and set of steps.
struct StateError {
    order: usize,
    factor: f64,
    abstol: f64,
    trtol: f64,
    /// Time between the charges of each difference, by level.
    spans: [[f64; POINTS]; POINTS],
}

impl StateError {
    fn new(s: &Settings, order: usize, old: &[f64; 7]) -> Self {
        let mut spans = [[0.; POINTS]; POINTS];
        spans[0][..=order].copy_from_slice(&old[..=order]);
        for level in 1..=order {
            for i in 0..=order - level {
                spans[level][i] = spans[level - 1][i + 1] + old[i];
            }
        }
        Self {
            order,
            factor: match s.method {
                Method::Gear => GEAR_LTE[order - 1],
                Method::Trapezoidal => TRAP_LTE[order - 1],
            },
            abstol: s.abstol,
            trtol: s.trtol,
            spans,
        }
    }

    /// The allowed step to the power of the order, for the charges `q` with
    /// the newest first. The caller takes the root of the smallest one.
    #[inline]
    fn ratio(&self, mut q: [f64; POINTS], tol: f64) -> f64 {
        for (level, spans) in self.spans.iter().enumerate().take(self.order + 1) {
            for i in 0..=self.order - level {
                q[i] = (q[i] - q[i + 1]) / spans[i];
            }
        }
        self.trtol * tol / self.abstol.max(self.factor * q[0].abs())
    }

    fn step(&self, ratio: f64) -> f64 {
        if self.order == 1 {
            ratio
        } else {
            ratio.sqrt()
        }
    }
}

fn is_source(d: &Device) -> bool {
    matches!(d.name.as_bytes().first(), Some(b'v' | b'i'))
}

/// Explicitly evaluate every independent source at `time`.
fn set_sources(w: &mut Circuit, time: f64, card: &Card) -> Result<(), String> {
    let time = time + card.origin;
    w.time = time;
    for d in w.devices.iter_mut().filter(|d| is_source(d)) {
        let v = d.source.at(time, card.tstep, card.tstop);
        if !v.is_finite() {
            return Err(format!("Source {} is not finite at t = {time:e} s", d.name));
        }
        d.value = v;
    }
    Ok(())
}

/// The next corner of each source, requested when it has passed the last one.
#[derive(Default)]
struct Requests {
    due: Vec<Option<f64>>,
    /// Whether a corner was too close to the present time to be one. Rounding
    /// can put the present time just before the end of a period, and ngspice
    /// then skips the first corner of the next one.
    skipped: bool,
}

impl Requests {
    /// The first forced time that is more than `apart` after the accepted
    /// time `t`, never later than the stop time.
    fn next(&mut self, w: &Circuit, t: f64, card: &Card, extra: &[f64], apart: f64) -> f64 {
        let now = t + card.origin;
        self.due.resize(w.devices.len(), None);
        let mut skipped = false;
        let corners = w.devices.iter().zip(&mut self.due).filter_map(|(d, slot)| {
            if !is_source(d) {
                return d.analog.as_ref()?.timed_break(now + apart);
            }
            if !d.source.asks_from_now() {
                return d.source.next_break(now + apart, card.tstep, card.tstop);
            }
            if slot.is_none_or(|due| now >= due - apart) {
                *slot = d.source.corner(now, apart, card.tstep, card.tstop);
            }
            // A repeating waveform has no corner left just before the end of a
            // period, so it asks again after the next step.
            skipped |= slot.map_or(d.source.repeats(), |due| due <= now + apart);
            *slot
        });
        let next = corners
            .map(|due| due - card.origin)
            .chain(extra.iter().copied())
            .filter(|&due| due > t + apart)
            .fold(card.tstop, f64::min);
        self.skipped = skipped;
        next
    }
}

fn tnom(c: &Circuit) -> f64 {
    c.options.get("tnom").copied().unwrap_or(27.)
}

/// Charge stored in each capacitor and in terminal 0 of each semiconductor.
fn device_charges(c: &Circuit, x: &[f64]) -> Result<Vec<f64>, String> {
    let mut q = vec![0.; c.devices.len()];
    for (slot, d) in q.iter_mut().zip(&c.devices) {
        match d.name.as_bytes()[0] {
            b'c' => *slot = d.value * (x[d.nodes[0]] - x[d.nodes[1]]),
            b'd' | b'q' | b'm' if d.cider.is_some() => {
                *slot = d.cider.as_ref().unwrap().charge(d, x)
            }
            b'd' | b'q' | b'j' | b'z' | b'm' => {
                let r = semi::evaluate(d, &d.local(x), c.temp, tnom(c))?;
                *slot = *r.charges.first().ok_or("Device returned no charges")?;
            }
            _ => {}
        }
    }
    Ok(q)
}

/// DC solution with the t = 0 source values; `.ic` nodes are held at their
/// value by ideal sources that exist only for this solve.
fn dc_start(w: &Circuit, budget: &mut Budget<'_>) -> Result<Vec<f64>, String> {
    if w.ic.is_empty() {
        return system::starting_point(w, budget);
    }
    if w.limits
        .exceeds(w.size() + w.ic.len(), crate::sparse::MAX_SIZE)
    {
        return Err("Initial conditions exceed the matrix dimension limit".into());
    }
    let mut forced = w.clone();
    for (k, (name, &v)) in w.ic.iter().enumerate() {
        let node = w.node(name)?;
        if node == 0 {
            return Err("Cannot set an initial condition on ground".into());
        }
        let branch = forced.size();
        forced.devices.push(Device {
            name: format!("vic.{k}"),
            nodes: vec![node, 0],
            value: v,
            branch: Some(branch),
            ..Default::default()
        });
    }
    let mut x = system::starting_point(&forced, budget)?;
    x.truncate(w.size());
    Ok(x)
}

/// Initial state under `uic`: nodeset, then `.ic` node voltages, then inductor
/// currents. Capacitor charges are overridden separately.
fn uic_start(w: &Circuit) -> Result<Vec<f64>, String> {
    let mut x = vec![0.; w.size()];
    crate::dynamic::initial(w, &mut x);
    for (name, &v) in w.nodeset.iter().chain(&w.ic) {
        let node = w.node(name)?;
        if node == 0 {
            return Err("Cannot set an initial condition on ground".into());
        }
        x[node] = v;
    }
    for d in w.devices.iter().filter(|d| d.name.starts_with('l')) {
        if let (Some(i), Some(&v)) = (d.branch, d.params.get("ic")) {
            x[i] = v;
        }
    }
    Ok(x)
}

fn finite(v: &[f64], what: &str) -> Result<(), String> {
    if v.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(format!("Non-finite {what} in transient analysis"))
    }
}

#[cfg(test)]
fn run(c: &Circuit, args: &[String], budget: &mut Budget<'_>) -> Result<Plot, String> {
    run_seeded(c, args, budget, &mut variation::Stream::new(1)?, None)
}

pub(crate) fn run_seeded(
    c: &Circuit,
    args: &[String],
    budget: &mut Budget<'_>,
    stream: &mut variation::Stream,
    listing: Option<mixed::Listing<'_>>,
) -> Result<Plot, String> {
    integrate_with_listing(c, args, budget, stream, None, listing, sparse::Order::new())
}

/// A shooting segment restarts the same charge equations at a supplied
/// nodal state. Only accepted points are available to the period solver.
pub(crate) fn integrate(
    c: &Circuit,
    args: &[String],
    budget: &mut Budget<'_>,
    stream: &mut variation::Stream,
    segment: Option<&mut crate::pss::Segment>,
) -> Result<Plot, String> {
    integrate_with_listing(c, args, budget, stream, segment, None, None)
}

fn check_attempts(attempts: usize, budget: &mut Budget<'_>) -> Result<(), String> {
    if budget.limits.exceeds(attempts, MAX_ATTEMPTS) {
        return Err(budget.resource(attempts, "Transient analysis exceeded the time step limit"));
    }
    Ok(())
}

fn integrate_with_listing(
    c: &Circuit,
    args: &[String],
    budget: &mut Budget<'_>,
    stream: &mut variation::Stream,
    mut segment: Option<&mut crate::pss::Segment>,
    mut listing: Option<mixed::Listing<'_>>,
    mut sparse_order: Option<sparse::Order<f64>>,
) -> Result<Plot, String> {
    let mut card = Card::parse(args, c.limits)?;
    if let Some(s) = &segment {
        card.origin = s.origin;
    }
    let set = Settings::new(c)?;
    for d in c
        .devices
        .iter()
        .filter(|d| is_source(d) && d.source.has_waveform())
    {
        d.source
            .check(card.tstep, card.tstop)
            .map_err(|e| format!("{}: {e}", d.name))?;
    }
    budget.tick(1)?;
    let size = c.size();
    let work = if size >= sparse::CROSSOVER {
        size
    } else {
        size.saturating_pow(2)
    }
    .saturating_add(c.devices.len());
    let delmin = 1e-11 * card.max_step;
    let min_break = 10. * delmin;
    let want_devices =
        c.options.contains_key("savecurrents") || c.save.iter().any(|s| s.starts_with('@'));
    // For independent voltage sources, linear passives and unheated
    // partial-depletion SOI, accepting a point does not change static
    // branch currents. Reuse the full load taken at the converged x.
    let keep_sparse = sparse::selected(c)
        && !c.mixed.active()
        && c.dynamic.is_empty()
        && c.devices.iter().any(semi::soi_pd)
        && c.devices.iter().all(|d| {
            d.analog.is_none()
                && match d.name.as_bytes()[0] {
                    b'v' => d.branch.is_some() && !d.params.contains_key("z0"),
                    b'c' | b'r' => d.branch.is_none(),
                    _ => semi::soi_pd(d) && d.internal > 0,
                }
        });
    let mut accepted_load = None;
    let numerical_transport = c.devices.iter().any(crate::cider::carrier_control);
    let mut w = c.clone();
    // The first step after a uic start is bounded by tstep, as ngspice does.
    let mut extra: Vec<f64> = if card.uic {
        vec![card.tstep]
    } else {
        Vec::new()
    };

    set_sources(&mut w, 0., &card)?;
    let mut events = crate::mixed::Events::new(&w);
    let x0 = if let Some(init) = segment.as_ref().and_then(|s| s.init.as_ref()) {
        init.clone()
    } else if w.mixed.active() {
        events.start(&mut w, budget, |w, b| {
            if card.uic {
                uic_start(w)
            } else {
                dc_start(w, b)
            }
        })?
    } else if card.uic {
        uic_start(&w)?
    } else {
        dc_start(&w, budget)?
    };
    if let Some(log) = &mut listing {
        log.record(0., &w.mixed)?;
    }
    if x0.len() != size {
        return Err("Operating point has the wrong dimension".into());
    }
    finite(&x0, "operating point")?;
    // Transmission lines switch from their DC through connection to the delay history.
    let mut lines = line::Lines::new(&w);
    lines.start(&mut w, &x0, card.uic)?;
    // Lossy lines keep the accepted waveforms at their ports for the convolutions.
    let mut max_step = card.max_step;
    let mut olines = lossy::Tran::new(&w, &x0, card.uic, set.reltol, set.abstol)?;

    if card.uic {
        for d in &mut w.devices {
            if !d.name.starts_with(['d', 'q', 'j', 'z', 'm']) || d.cider.is_some() {
                continue;
            }
            d.initial = semi::limit::initial(d, &x0, c.temp, tnom(c));
            let given = d.params.keys().find(|k| k.starts_with("ic"));
            if let (None, Some(k)) = (&d.initial, given) {
                return Err(format!("{}: `{k}` is not supported with uic", d.name));
            }
        }
    }
    // Initial charge: the state charges, with the explicit capacitor `ic`
    // replacing the node difference under uic.
    crate::analog::delay::prepare(&mut w, card.tstep, card.tstop)?;
    crate::analog::accept(&mut w, &x0)?;
    semi::accept_meyer(&mut w, &x0)?;
    // A shooting restart carries the accepted excess-phase history with
    // its nodal state. Only a restart that supplies none starts at the bias.
    let phase_seed = segment
        .as_deref()
        .filter(|s| !s.init_phase.is_empty())
        .map(|s| s.init_phase.as_slice());
    let phased = semi::phase::initialize(&mut w, &x0, phase_seed)?;
    let (mut q0, mut terminal_q0) = system::transient_charges(&w, &x0)?;
    let mut dq0 = if want_devices {
        device_charges(&w, &x0)?
    } else {
        Vec::new()
    };
    if card.uic {
        let first = system::first_capacitor(&w, terminal_q0.len());
        for (slot, (k, d)) in system::capacitors(&w).enumerate() {
            if let Some(&ic) = d.params.get("ic") {
                let volts = ic - (x0[d.nodes[0]] - x0[d.nodes[1]]);
                let shift = d.value * volts;
                q0[d.nodes[0]] += shift;
                q0[d.nodes[1]] -= shift;
                terminal_q0[first + slot] += passive::single_capacitance(&w, d) * volts;
                if want_devices {
                    dq0[k] += shift;
                }
            }
        }
    }
    q0[0] = 0.;
    if card.uic {
        switch::begin(&mut w, &x0)?;
    } else {
        switch::accept(&mut w, &x0)?;
    }
    let mut follow = operating::Follow::new(&w, &x0)?;
    let tested0 = follow.as_ref().map_or_else(Vec::new, |f| f.charges());
    w.devices.iter_mut().for_each(|d| d.initial = None);
    // Repeated steps of a linear circuit share their factors.
    let mut linear = if follow.is_none() {
        linear::Linear::new(&w, &x0, budget)?
    } else {
        None
    };
    let mut tested = Integrator::new(set.method, tested0);
    let mut rows = Integrator::new(set.method, q0);
    let mut terminals = Integrator::new(set.method, terminal_q0);
    let mut devs = Integrator::new(set.method, dq0);

    let mut plot = Plot {
        name: "Transient Analysis".into(),
        axis: "s".into(),
        ..Default::default()
    };
    let mut x = x0;
    let mut plan = ReadPlan::default();
    timed!("transient");
    let mut autostop = crate::measure::Autostop::new(c);
    let mut t = 0.;
    if !card.uic && card.tstart <= 0. {
        count!("initial");
        timed!("output");

        if let Some(s) = &mut segment {
            s.accept(&x, &semi::phase::snapshot(&w, &phased), budget)?;
        }
        plan.record(&w, &mut plot, 0., &x, || currents(&w, &x))?;
        budget.output(plot.traces.len() + 1)?;
        if autostop.ready(&plot, budget)? {
            return Ok(plot);
        }
    }

    let mut random = source::random::Events::new(&mut w, stream, card.tstop, min_break, budget)?;
    let mut delta = (card.tstop / 100.).min(card.tstep) / 10.;
    let mut save_delta = card.tstop / 50.;
    let mut delta_old = [card.max_step; 7];
    let mut order = 1_usize;
    let mut first = true;
    let mut at_break = true;
    let mut requests = Requests::default();
    let mut brk = requests.next(&w, 0., &card, &extra, min_break);
    // The corner that the present point stands on.
    let mut last_brk = 0.;
    let mut attempts = 0_usize;

    let mut corners = crate::analog::Corners::new(&w);
    while t < card.tstop && !same(t, card.tstop) {
        let (pulse, oscillator) = corners.next(&w, t + min_break, card.tstop, &x);
        brk = brk.min(pulse).min(w.mixed.bridge_corner(t + min_break));
        // Choose the step (dctran.c, label `resume`).
        delta = delta.min(max_step);
        order = order.min(set.max_order);
        // Restart at a tenth of the saved step after a breakpoint.
        if at_break {
            order = 1;
            delta = delta.min(0.1 * save_delta.min(brk - last_brk));
            if first {
                delta /= 10.;
            }
        }
        if t + delta > brk {
            save_delta = delta;
            delta = brk - t;
        } else if !same(t + delta, card.tstop) && t + 1.9 * delta > brk {
            // ngspice 47 equalizes the two steps leading into a corner.
            // Distributed lines need these same knots for delayed waves
            // and the charge derivative at restart.
            save_delta = delta;
            delta = (brk - t) / 2.;
        }
        if first {
            if let Some(l) = &olines {
                delta = delta.min(l.first_step(&w));
            }
        }
        // Oscillator edges are temporary. Unlike permanent pulse
        // corners they reset the order without shrinking the next step.
        if t + delta >= oscillator {
            save_delta = delta;
            delta = oscillator - t;
        }
        let event = events.breakpoint(&w, t + delta + min_break, budget)?;
        // eprint must retain digital-only transitions even between analog
        // samples. Otherwise preserve the analog solver's time grid.
        let event = if listing.is_some() {
            let due = events.pending();
            if due > t && due <= t + delta && event.is_none_or(|e| due < e.0) {
                Some((due, false))
            } else {
                event
            }
        } else {
            event
        };
        if let Some((due, permanent)) = event {
            if due <= t + delta && permanent {
                brk = brk.min(due);
            }
            if t + delta > due {
                save_delta = delta;
            }
            delta = due - t;
        }
        delta_old.copy_within(0..6, 1);
        delta_old[0] = delta;

        let mut last_error = String::new();
        let step = loop {
            count!("attempts");
            count!(if delta < 1e-12 {
                "dt_lt_ps"
            } else if delta < 1e-9 {
                "dt_lt_ns"
            } else if delta < 1e-6 {
                "dt_lt_us"
            } else {
                "dt_ge_us"
            });
            // Settling and PSS shots restart their own clocks.
            budget.context.progress.time = segment.is_none().then_some(t);
            budget.context.progress.stop_time = segment.is_none().then_some(card.tstop);
            budget.phase(crate::Phase::Transient)?;
            attempts += 1;
            check_attempts(attempts, budget)?;
            budget.tick(work)?;
            let previous_delta = delta;
            // The clock is a running sum, as in ngspice. A lossy line dates its
            // history by the truncated clock, so its last bits matter.
            let t_new = t + delta;
            if t_new <= t {
                return Err(
                    budget.numerical(format!("Transient time step underflow at t = {t:e} s"))
                );
            }
            delta_old[0] = delta;
            semi::phase::trial(&mut w, &phased, delta);
            let ag = coefficients(set.method, order, set.xmu, delta, &delta_old)?;
            set_sources(&mut w, t_new, &card)?;
            crate::analog::step(&mut w, &ag, order, set.method == Method::Trapezoidal);
            crate::dynamic::predict(&mut w, &x)?;
            if !first {
                lines.predict(&mut w, t_new);
            }
            if let Some(l) = &mut olines {
                l.predict(&mut w, t_new, delta, budget)?;
                max_step = max_step.min(l.ceiling(&w, delta));
            }
            events.trial_drive(&mut w, t_new, budget)?;
            let hist = rows.history(&ag, order);
            let mut retry = (delta / 8., 1);
            let tested_hist = tested.history(&ag, order);
            let fast = match &mut linear {
                Some(l) => l.step(&w, &x, ag[0], &hist, budget)?,
                None => None,
            };
            if fast.is_none() {
                // Factors that failed once would cost every later step twice.
                linear = None;
            }
            let solved = if let Some(xn) = fast {
                Ok(xn)
            } else if let Some(f) = &mut follow {
                let phase = if first {
                    semi::limit::Phase::Resume
                } else {
                    semi::limit::Phase::Predict(delta / delta_old[1])
                };
                f.step(
                    &w,
                    (phase, delta / delta_old[2]),
                    ag[0],
                    (&hist, tested_hist.clone()),
                    budget,
                    sparse_order.as_mut(),
                )
            } else {
                system::transient_newton(
                    &w,
                    &x,
                    ag[0],
                    &hist,
                    budget,
                    accepted_load.as_mut(),
                    sparse_order.as_mut(),
                )
            };
            match solved.and_then(|xn| {
                if numerical_transport {
                    crate::cider::check_carriers(&w, &xn)?;
                }
                Ok(xn)
            }) {
                Ok(xn) => {
                    finite(&xn, "solution")?;
                    if let Some(step) = events.clock_retry(&w, &xn, t, t_new, min_break)? {
                        t = t_new - delta;
                        budget.context.progress.rejected += 1;
                        count!("clock_retry");
                        #[cfg(feature = "profile")]
                        crate::profile::step(t_new, delta, order, "clock_retry")?;
                        delta = step;
                        order = 1;
                        continue;
                    }
                    let crossing = if follow.is_some() || linear.is_some() {
                        None
                    } else {
                        switch::crossing(&w, &x, &xn)?
                    };
                    if let Some(fraction) = crossing {
                        let resolution = (card.tstep * 1e-7).max(2. * delmin).max(2. * min_break);
                        // Bracket the jump with accepted samples on both sides.
                        // A lone post-crossing point makes the viewer interpolate
                        // a ramp over the entire preceding integration interval.
                        let before = delta * fraction;
                        if before > 2. * resolution {
                            t = t_new - delta;
                            budget.context.progress.rejected += 1;
                            count!("switch_retry");
                            #[cfg(feature = "profile")]
                            crate::profile::step(t_new, delta, order, "switch_retry")?;
                            delta = before - resolution;
                            order = 1;
                            continue;
                        }
                        if delta - before > 2. * resolution {
                            t = t_new - delta;
                            budget.context.progress.rejected += 1;
                            count!("switch_retry");
                            #[cfg(feature = "profile")]
                            crate::profile::step(t_new, delta, order, "switch_retry")?;
                            delta = before + resolution;
                            order = 1;
                            continue;
                        }
                    }
                    let (trial, qn, terminal_q) = if let Some(l) = &linear {
                        let (qn, terminal_q) = l.charges(&w, &xn)?;
                        (None, qn, terminal_q)
                    } else {
                        let (mut y, terminal_q) = system::transient_response(&w, &xn, keep_sparse)?;
                        if keep_sparse {
                            let qn = y.q.clone();
                            (Some(y), qn, terminal_q)
                        } else {
                            (None, std::mem::take(&mut y.q), terminal_q)
                        }
                    };
                    let terminal_i =
                        Integrator::derivative(ag[0], &terminal_q, &terminals.history(&ag, order));
                    finite(&terminal_i, "terminal charge derivative")?;
                    let qdot = Integrator::derivative(ag[0], &qn, &hist);
                    finite(&qdot, "charge derivative")?;
                    // ngspice does not estimate the error of the first point.
                    let mut next = first.then_some((delta, order));
                    let mut limit = delta;
                    if !first {
                        let bound = lines.limit(&w, &xn, t_new, &delta_old);
                        let bound = olines
                            .as_ref()
                            .map_or(bound, |l| bound.min(l.limit(&w, &xn, t_new)));
                        let bound = match &follow {
                            Some(f) => bound.min(switch::limit(&w, f.switches(), &x, &xn, delta)?),
                            None => bound,
                        };
                        let analog = if linear.is_some() {
                            Vec::new()
                        } else {
                            crate::analog::trial(&w, &xn)?
                        };
                        let lte = |o: usize| {
                            let carrier = if numerical_transport {
                                crate::cider::carrier_limit(
                                    &w,
                                    o,
                                    set.method == Method::Trapezoidal,
                                    &delta_old,
                                    &qn,
                                    &rows.q,
                                )
                            } else {
                                f64::INFINITY
                            };
                            truncation(
                                &set,
                                o,
                                delta,
                                &delta_old,
                                &terminal_q,
                                &terminals.q,
                                &terminal_i,
                                &terminals.qdot,
                            )
                            .min(carrier)
                            .min(analog_limit(&set, o, &delta_old, &analog))
                            .min(bound)
                        };
                        limit = (2. * delta).min(lte(order));
                        if limit > 0.9 * delta {
                            let mut next_order = order;
                            if order == 1 && set.max_order > 1 {
                                limit = (2. * delta).min(lte(2));
                                next_order = if limit <= 1.05 * delta { 1 } else { 2 };
                            }
                            next = Some((limit, next_order));
                        }
                    }
                    if let Some((next_delta, next_order)) = next {
                        break Step {
                            load: trial,
                            terminal_q,
                            terminal_i,
                            t: t_new,
                            x: xn,
                            q: qn,
                            qdot,
                            ag,
                            tested: tested_hist,
                            used_order: order,
                            next_delta,
                            next_order,
                        };
                    }
                    budget.context.progress.rejected += 1;
                    count!("lte_retry");
                    #[cfg(feature = "profile")]
                    crate::profile::step(t_new, delta, order, "lte_retry")?;
                    retry = (limit, order);
                }
                Err(e) => {
                    budget.poll()?;
                    budget.tick(1)?;
                    budget.context.progress.rejected += 1;
                    if let Some(o) = &mut sparse_order {
                        o.clear();
                    }
                    if let Some(f) = &mut follow {
                        f.rewind(&w, &x);
                    }
                    count!("newton_retry");
                    #[cfg(feature = "profile")]
                    crate::profile::step(t_new, delta, order, "newton_retry")?;
                    last_error = e;
                }
            }
            t = t_new - delta;
            (delta, order) = retry;
            if !delta.is_finite() {
                return Err(budget.numerical("Transient step became non-finite".into()));
            }
            if delta <= delmin {
                if previous_delta > delmin {
                    delta = delmin;
                } else {
                    let detail = if last_error.is_empty() {
                        String::new()
                    } else {
                        format!(": {last_error}")
                    };
                    return Err(budget.numerical(format!(
                        "Transient timestep too small at t = {t:e} s{detail}"
                    )));
                }
            }
        };

        budget.context.progress.accepted += 1;
        budget.context.progress.time = segment.is_none().then_some(step.t);
        count!("accepted");
        #[cfg(feature = "profile")]
        crate::profile::step(step.t, delta, step.used_order, "accepted")?;
        if step.next_order != step.used_order {
            count!("order_change");
        }
        // Displacement currents of capacitors and junctions for recording.
        let mut displacement = Vec::new();
        if want_devices {
            let dq = device_charges(&w, &step.x)?;
            let dh = devs.history(&step.ag, step.used_order);
            displacement = Integrator::derivative(step.ag[0], &dq, &dh);
            finite(&displacement, "device charge derivative")?;
            devs.accept(dq, displacement.clone());
        }
        corners.predict(&w, &x, min_break);
        if linear.is_none() {
            crate::analog::accept(&mut w, &step.x)?;
            semi::accept_meyer(&mut w, &step.x)?;
        }
        if let Some(f) = &mut follow {
            f.accept(&w, &step.x);
            for (d, state) in w.devices.iter_mut().zip(f.switches()) {
                d.switch = state;
            }
            let charges = f.charges();
            let currents = Integrator::derivative(step.ag[0], &charges, &step.tested);
            tested.accept(charges, currents);
        }
        terminals.accept(step.terminal_q, step.terminal_i);
        rows.accept(step.q, step.qdot);
        crate::dynamic::accept(&mut w);
        events.accept(&mut w, &step.x, step.t, budget)?;
        if let Some(log) = &mut listing {
            log.record(step.t, &w.mixed)?;
        }
        accepted_load = step.load;
        x = step.x;
        if follow.is_none() && linear.is_none() {
            switch::accept(&mut w, &x)?;
        }
        t = step.t;
        delta = step.next_delta;
        order = if (t - oscillator).abs() <= min_break || event.is_some_and(|(due, _)| same(t, due))
        {
            1
        } else {
            step.next_order
        };
        at_break = same(t, brk) || (t < brk && brk - t <= delmin);
        if at_break {
            last_brk = brk;
        }
        first = false;
        let mut forced = false;
        if let Some(l) = &mut olines {
            // A change of slope at a port is felt at the far end one delay later.
            forced = l.accept(&w, &x, t, &mut extra);
        }
        if t >= brk - min_break {
            random.accept(&mut w, t, stream)?;
        }
        if forced || requests.skipped || t >= brk - min_break {
            brk = requests.next(&w, t, &card, &extra, min_break);
        }
        if lines.accept(&w, &x, t, &delta_old, min_break, &mut extra) {
            brk = requests.next(&w, t, &card, &extra, min_break);
        }
        let kept = t >= card.tstart;
        if kept {
            timed!("output");
            plan.record(&w, &mut plot, t, &x, || {
                let mut currents = if let Some(y) = accepted_load.as_mut() {
                    std::mem::take(&mut y.currents)
                } else if let Some(l) = &linear {
                    l.currents(&w, &x)
                } else {
                    currents(&w, &x)?
                };
                for (slot, v) in currents.iter_mut().zip(&displacement) {
                    *slot += v;
                }
                Ok(currents)
            })?;
            budget.output(plot.traces.len() + 1)?;
        }
        // The currents above use the trial step. A restart point stores the
        // history this step leaves behind, not the one it started from.
        semi::phase::accept(&mut w, &phased, &x)?;
        if kept {
            if let Some(s) = &mut segment {
                s.accept(&x, &semi::phase::snapshot(&w, &phased), budget)?;
            }
            if autostop.ready(&plot, budget)? {
                break;
            }
        }
        if linear.is_none() {
            semi::accept_soi(&mut w, &x);
        }
    }
    random.finish(stream);
    if plot.x.is_empty() {
        return Err("Transient analysis produced no samples".into());
    }
    Ok(plot)
}

/// Whether two times differ only by rounding: `AlmostEqualUlps`.
fn same(a: f64, b: f64) -> bool {
    a.to_bits().abs_diff(b.to_bits()) <= 100
}

struct Step {
    load: Option<system::Load>,
    terminal_q: Vec<f64>,
    terminal_i: Vec<f64>,
    t: f64,
    x: Vec<f64>,
    q: Vec<f64>,
    qdot: Vec<f64>,
    ag: [f64; 7],
    /// History of the charges behind the tested device currents.
    tested: Vec<f64>,
    used_order: usize,
    next_delta: f64,
    next_order: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;

    #[test]
    fn step_count_ceiling_applies_only_when_bounded() {
        let args = ["1n", "1", "0", "1n"].map(String::from);
        assert!(Card::parse(&args, crate::Limits::Bounded).is_err());
        Card::parse(&args, crate::Limits::Unbounded).unwrap();
        let backwards = ["1n", "1", "2"].map(String::from);
        assert!(Card::parse(&backwards, crate::Limits::Unbounded).is_err());
    }

    #[test]
    fn attempt_ceiling_applies_only_when_bounded() {
        let flag = AtomicBool::new(false);
        let mut b = crate::budget_with(&flag, crate::Limits::Unbounded);
        check_attempts(MAX_ATTEMPTS + 1, &mut b).unwrap();
    }

    #[test]
    fn attempt_limit_stops_the_run() {
        let flag = AtomicBool::new(false);
        let mut b = new_budget(&flag);
        b.context.running = true;
        check_attempts(MAX_ATTEMPTS, &mut b).unwrap();
        check_attempts(MAX_ATTEMPTS + 1, &mut b).unwrap_err();
        assert!(matches!(b.context.fatal, Some(Stop::Resource { .. })));
    }

    /// Same construction as `crate::run`; the only place tests depend on
    /// the fields of `Budget`.
    fn budget(cancel: &AtomicBool) -> Budget<'_> {
        Budget {
            context: Default::default(),
            cancel,
            start: Instant::now(),
            limits: Limits::Bounded,
            work: 8_000_000_000,
            left: 8_000_000,
            notes: Vec::new(),
        }
    }

    #[test]
    fn soi_independent_charge_history_and_sparse_restarts() {
        let deck="SOI history\nvg g 0 0\nvd d 0 0\nm1 d g 0 0 mm w=4u l=0.5u\n.model mm nmos(level=57)\n.options pivtol=1e-13\n.tran 10p 1n\n.end";
        let cancel = AtomicBool::new(false);
        let mut b = budget(&cancel);
        let mut c = parse::parse(
            &expand::expand(deck, &mut b, None).unwrap(),
            crate::Limits::Bounded,
        )
        .unwrap();
        c.allocate_internal_nodes().unwrap();
        assert_eq!(Settings::new(&c).unwrap().reltol, 1e-3);
        c.options.insert("reltol".into(), 1e-7);
        assert_eq!(Settings::new(&c).unwrap().reltol, 1e-7);
        let x = vec![0.; c.size()];
        let (mut y, q) = system::transient_response(&c, &x, true).unwrap();
        assert_eq!(q.len(), 4);
        for (value, alpha) in [(0.01, 1e10), (0.002, 5e10)] {
            c.devices.iter_mut().find(|d| d.name == "vg").unwrap().value = value;
            let hist: Vec<_> = y.q.iter().map(|x| -x * alpha).collect();
            let fresh = newton(&c, &x, alpha, &hist, &mut b).unwrap();
            let cached =
                system::transient_newton(&c, &x, alpha, &hist, &mut b, Some(&mut y), None).unwrap();
            assert_eq!(fresh, cached);
        }
    }

    #[test]
    fn transport_restart_matches_ngspice_47_on_both_polarities() {
        for (kind, sign) in [("npn", 1.), ("pnp", -1.)] {
            let deck = format!("Transport\nvc c 0 {}\nvb b 0 pulse({} {} 1n 500p 300p 3n 8n)\nq1 c b 0 q\n.model q {kind}(is=1e-15 bf=100 tf=1n ptf=90)\n.tran 25p 6n 0 25p\n.end", 2.*sign, 0.6*sign, 0.7*sign);
            let (plots, _) = crate::run(&deck, &AtomicBool::new(false)).unwrap();
            let p = &plots[0];
            let k = p.x.iter().position(|t| *t > 4.500001e-9).unwrap();
            assert!((p.x[k] - 4.5025e-9).abs() < 1e-18);
            for (name, expected) in [("i(vb)", 0.00718568451914), ("i(vc)", -0.00052093686078)] {
                let value = p.traces.iter().find(|t| t.name == name).unwrap().values[k];
                assert!(
                    (value - sign * expected).abs() < 1e-10,
                    "{kind} {name}: {value}"
                );
            }
        }
    }

    #[test]
    fn seeded_excess_phase_history_continues_a_transient() {
        use crate::pss::Segment;
        // The collector current is the base current delayed by a filter with
        // td = 60 deg * 10 us. Nothing else in this circuit has memory.
        let deck = "phase restart\nvcc vcc 0 5\nvin b 0 sin(0.7 0.02 10k)\nrc vcc c 1k\nq1 c b 0 q\n.model q npn(is=1e-15 bf=100 tf=10u ptf=60)\n.save v(c)\n.tran 1u 200u\n.end";
        let cancel = AtomicBool::new(false);
        let mut b = budget(&cancel);
        let mut c = parse::parse(
            &expand::expand(deck, &mut b, None).unwrap(),
            crate::Limits::Bounded,
        )
        .unwrap();
        c.allocate_internal_nodes().unwrap();
        let mut stream = variation::Stream::new(1).unwrap();
        let mut shoot = |stop: &str, start: Option<(f64, crate::pss::Orbit)>| {
            let mut segment = match start {
                Some((origin, orbit)) => Segment::seeded(origin, orbit),
                None => Segment::default(),
            };
            let plot = integrate(
                &c,
                &args(&format!("1u {stop} 0 1u")),
                &mut b,
                &mut stream,
                Some(&mut segment),
            )
            .unwrap();
            (plot, segment)
        };
        let gap = |p: &Plot, q: &Plot| {
            assert_eq!(p.x.len(), q.x.len());
            trace(p, "v(c)")
                .iter()
                .zip(trace(q, "v(c)"))
                .map(|(a, b)| (a - b).abs())
                .fold(0., f64::max)
        };
        let at = |p: &Plot, t: f64| {
            let v = trace(p, "v(c)");
            let i = p.x.partition_point(|&x| x < t).clamp(1, p.x.len() - 1);
            let f = (t - p.x[i - 1]) / (p.x[i] - p.x[i - 1]);
            v[i - 1] + f * (v[i] - v[i - 1])
        };

        // A start that supplies the history the DC start would have made is the same run.
        let (base, segment) = shoot("50u", None);
        let (same, _) = shoot("50u", Some((0., segment.point(0))));
        assert!(gap(&base, &same) < 1e-12, "{}", gap(&base, &same));

        // Restart after one drive period, in the middle of the filter memory.
        let (whole, _) = shoot("200u", None);
        let (_, first) = shoot("100u", None);
        let end = first.last();
        assert_eq!(end.phase.len(), 1);
        let (again, _) = shoot("100u", Some((100e-6, end.clone())));
        for dt in [2e-6, 5e-6, 10e-6, 20e-6] {
            let (left, right) = (at(&whole, 100e-6 + dt), at(&again, dt));
            assert!((left - right).abs() < 0.04, "{dt}: {left} {right}");
        }
        // Dropping the filter state to the bias, as a reset does, is far outside that band.
        let mut bent = end;
        bent.phase[0].previous *= 1.5;
        bent.phase[0].older = bent.phase[0].previous;
        let (moved, _) = shoot("100u", Some((100e-6, bent)));
        assert!((at(&whole, 102e-6) - at(&moved, 2e-6)).abs() > 0.08);
    }

    struct Builder {
        c: Circuit,
    }

    impl Builder {
        fn new(nodes: &[&str]) -> Self {
            let mut names = vec!["0".to_string()];
            names.extend(nodes.iter().map(|n| n.to_string()));
            Self {
                c: Circuit {
                    nodes: names,
                    temp: 27.,
                    ..Default::default()
                },
            }
        }
        fn node(&self, n: &str) -> usize {
            self.c.node(n).unwrap()
        }
        fn add(&mut self, name: &str, nodes: &[&str], value: f64, branch: bool) -> &mut Device {
            let nodes = nodes.iter().map(|n| self.node(n)).collect();
            let branch = branch.then(|| self.c.size());
            self.c.devices.push(Device {
                name: name.into(),
                nodes,
                value,
                branch,
                ..Default::default()
            });
            self.c.devices.last_mut().unwrap()
        }
        fn r(&mut self, name: &str, a: &str, b: &str, v: f64) -> &mut Self {
            self.add(name, &[a, b], v, false);
            self
        }
        fn c(&mut self, name: &str, a: &str, b: &str, v: f64) -> &mut Device {
            self.add(name, &[a, b], v, false)
        }
        fn l(&mut self, name: &str, a: &str, b: &str, v: f64) -> &mut Device {
            self.add(name, &[a, b], v, true)
        }
        fn v(&mut self, name: &str, a: &str, spec: &str) -> &mut Self {
            let source = source::Source::parse(spec).unwrap();
            let d = self.add(name, &[a, "0"], source.dc, true);
            d.source = source;
            self
        }
        fn opt(&mut self, k: &str, v: f64) -> &mut Self {
            self.c.options.insert(k.into(), v);
            self
        }
    }

    fn args(a: &str) -> Vec<String> {
        a.split_whitespace().map(str::to_string).collect()
    }

    fn tran(c: &Circuit, a: &str) -> Result<Plot, String> {
        let cancel = AtomicBool::new(false);
        run(c, &args(a), &mut budget(&cancel))
    }

    fn trace<'a>(p: &'a Plot, name: &str) -> &'a [f64] {
        &p.traces
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing {name}"))
            .values
    }

    fn at(p: &Plot, name: &str, t: f64) -> f64 {
        let v = trace(p, name);
        let i = p.x.partition_point(|&x| x < t).clamp(1, p.x.len() - 1);
        v[i - 1] + (t - p.x[i - 1]) * (v[i] - v[i - 1]) / (p.x[i] - p.x[i - 1])
    }

    fn rc(source: &str) -> Circuit {
        let mut b = Builder::new(&["in", "out"]);
        b.v("vstep", "in", source)
            .r("r1", "in", "out", 1e3)
            .c("c1", "out", "0", 1e-6);
        b.c
    }

    /// Exact response of a 1 k / 1 uF low-pass to a unit ramp of rise `tr`
    /// starting at `td`, held afterwards.
    fn ramp_rc(t: f64, td: f64, tr: f64) -> f64 {
        let tau = 1e-3;
        let s = t - td;
        if s <= 0. {
            0.
        } else if s < tr {
            s / tr - tau / tr * (1. - (-s / tau).exp())
        } else {
            1. - tau / tr * ((-(s - tr) / tau).exp() - (-s / tau).exp())
        }
    }

    #[test]
    fn rc_step_with_delay_is_accurate_and_not_tabulated() {
        let p = tran(&rc("pulse(0 1 1m 1n 1n 20m 40m)"), "10u 6m 0 10u").unwrap();
        assert_eq!(p.name, "Transient Analysis");
        assert_eq!(p.axis, "s");
        assert_eq!(p.x[0], 0.);
        assert_eq!(*p.x.last().unwrap(), 6e-3);
        let v = trace(&p, "v(out)");
        let mut worst = 0_f64;
        for (&t, &y) in p.x.iter().zip(v) {
            worst = worst.max((y - ramp_rc(t, 1e-3, 1e-9)).abs());
        }
        assert!(worst < 3e-5, "worst error {worst:e}");
        // Linear interpolation between stored points must also be accurate.
        for k in 0..590 {
            let t = 1.0e-3 + 8.3e-6 * k as f64;
            let e = (at(&p, "v(out)", t) - ramp_rc(t, 1e-3, 1e-9)).abs();
            assert!(e < 3e-5, "interpolation error {e:e} at {t:e}");
        }
        assert!(p.x.windows(2).all(|w| w[1] > w[0]));
        assert!(p.x.windows(2).all(|w| w[1] - w[0] <= 10e-6 * (1. + 1e-9)));
        assert!(p.x.contains(&1e-3), "the pulse corner must be a sample");
        assert!(p.x.contains(&(1e-3 + 1e-9)));
        assert!(p.x.len() > 600 && p.x.len() < 800, "{} points", p.x.len());
        assert!(v[..p.x.partition_point(|&t| t <= 1e-3)]
            .iter()
            .all(|&y| y == 0.));
        // KCL through the source: its current is -(1 - v)/R.
        for (&t, &i) in p.x.iter().zip(trace(&p, "i(vstep)")) {
            let expect =
                -(ramp_rc(t, 1e-3, 1e-9) * 0. + source_level(t) - ramp_rc(t, 1e-3, 1e-9)) / 1e3;
            assert!((i - expect).abs() < 3e-8, "i(vstep)={i:e} at {t:e}");
        }
    }

    fn source_level(t: f64) -> f64 {
        if t <= 1e-3 {
            0.
        } else if t < 1e-3 + 1e-9 {
            (t - 1e-3) / 1e-9
        } else {
            1.
        }
    }

    #[test]
    fn gear_and_trapezoid_agree_with_the_exact_response() {
        for method in [1., 2.] {
            let mut c = rc("pulse(0 1 1m 1n 1n 20m 40m)");
            c.options.insert("method".into(), method);
            let p = tran(&c, "10u 6m 0 10u").unwrap();
            let worst =
                p.x.iter()
                    .zip(trace(&p, "v(out)"))
                    .map(|(&t, &y)| (y - ramp_rc(t, 1e-3, 1e-9)).abs())
                    .fold(0., f64::max);
            assert!(worst < 3e-5, "method {method}: {worst:e}");
        }
    }

    #[test]
    fn tighter_tolerance_gives_a_smaller_error() {
        let run_with = |reltol: f64| {
            let mut c = rc("pulse(0 1 1m 1u 1u 20m 40m)");
            c.options.insert("reltol".into(), reltol);
            let p = tran(&c, "100u 6m 0 500u").unwrap();
            let worst =
                p.x.iter()
                    .zip(trace(&p, "v(out)"))
                    .map(|(&t, &y)| (y - ramp_rc(t, 1e-3, 1e-6)).abs())
                    .fold(0., f64::max);
            (worst, p.x.len())
        };
        let (loose, few) = run_with(1e-2);
        let (tight, many) = run_with(1e-7);
        assert!(
            tight < loose / 10. && tight < 1e-4,
            "{tight:e} vs {loose:e}"
        );
        assert!(many > 2 * few, "{many} points vs {few}");
    }

    #[test]
    fn capacitor_current_is_recorded_per_device() {
        let mut c = rc("pulse(0 1 1m 1n 1n 20m 40m)");
        c.save = vec!["all".into(), "@c1[i]".into(), "@c1[p]".into()];
        let p = tran(&c, "10u 6m 0 10u").unwrap();
        let (i, w) = (trace(&p, "@c1[i]"), trace(&p, "@c1[p]"));
        let v = trace(&p, "v(out)");
        for k in 0..p.x.len() {
            let t = p.x[k];
            if !(1.001e-3..).contains(&t) {
                continue;
            }
            // Away from the edge the loop is in step, i = (1 - v) / R.
            let expect = (1. - v[k]) / 1e3;
            assert!(
                (i[k] - expect).abs() < 2e-7,
                "i={:e} want {expect:e} at {t:e}",
                i[k]
            );
            assert!((w[k] - v[k] * i[k]).abs() < 1e-12);
        }
        assert_eq!(i[0], 0., "no displacement current at the DC start");
    }

    #[test]
    fn rl_step_current_and_inductor_flux_history() {
        let mut b = Builder::new(&["in", "out"]);
        b.v("v1", "in", "pulse(0 5 0.2m 50u 80u 0.6m 1.5m)");
        b.l("l1", "in", "out", 10e-3);
        b.r("r1", "out", "0", 100.);
        let p = tran(&b.c, "5u 3.5m 0 5u").unwrap();
        // Rise 0.2 ms .. 0.25 ms, plateau, fall 0.85 ms .. 0.93 ms.
        let tau = 1e-4;
        let ramp = |s: f64, tr: f64| s / tr - tau / tr * (1. - (-s / tau).exp());
        let ex = |t: f64| {
            let (td, tr) = (0.2e-3, 50e-6);
            if t < td {
                0.
            } else if t < td + tr {
                5. * ramp(t - td, tr)
            } else if t < 0.85e-3 {
                5. * (1. - tau / tr * ((-(t - td - tr) / tau).exp() - (-(t - td) / tau).exp()))
            } else {
                f64::NAN
            }
        };
        for t in [0.1e-3, 0.225e-3, 0.3e-3, 0.8e-3] {
            let want = ex(t);
            let got = at(&p, "v(out)", t);
            assert!((got - want).abs() < 2e-3, "{got} vs {want} at {t:e}");
        }
        // Inductor branch current equals v(out)/R at all times.
        for (k, &t) in p.x.iter().enumerate() {
            let i = trace(&p, "i(l1)")[k];
            assert!((i - trace(&p, "v(out)")[k] / 100.).abs() < 1e-6, "t={t:e}");
        }
    }

    #[test]
    fn uic_discharges_from_the_capacitor_initial_voltage() {
        let mut b = Builder::new(&["out"]);
        b.r("r1", "out", "0", 1e3);
        b.c("c1", "out", "0", 1e-6).params.insert("ic".into(), 2.);
        let p = tran(&b.c, "10u 5m uic").unwrap();
        assert!(p.x[0] > 0., "ngspice does not store t = 0 under uic");
        for (&t, &y) in p.x.iter().zip(trace(&p, "v(out)")) {
            let e = (y - 2. * (-t / 1e-3_f64).exp()).abs();
            assert!(e < 2e-4, "{e:e} at {t:e}");
        }
    }

    #[test]
    fn uic_inductor_current_and_node_ic() {
        // Series RL loop: i(t) = i0 exp(-t R / L).
        let mut b = Builder::new(&["a"]);
        b.l("l1", "a", "0", 1e-3).params.insert("ic".into(), 0.5);
        b.r("r1", "a", "0", 10.);
        let p = tran(&b.c, "1u 1m uic").unwrap();
        for (&t, &i) in p.x.iter().zip(trace(&p, "i(l1)")) {
            let want = 0.5 * (-t * 10. / 1e-3_f64).exp();
            assert!((i - want).abs() < 2e-4, "{i} vs {want} at {t:e}");
        }
        // .ic node voltage becomes the initial capacitor voltage.
        let mut b = Builder::new(&["out"]);
        b.r("r1", "out", "0", 1e3);
        b.c("c1", "out", "0", 1e-6);
        b.c.ic.insert("out".into(), 3.);
        let p = tran(&b.c, "10u 4m uic").unwrap();
        let e = (at(&p, "v(out)", 2e-3) - 3. * (-2.0_f64).exp()).abs();
        assert!(e < 3e-4, "{e:e}");
    }

    #[test]
    fn ic_without_uic_is_forced_only_during_the_dc_start() {
        let mut c = rc("dc 5");
        c.ic.insert("out".into(), 0.);
        let p = tran(&c, "10u 5m").unwrap();
        assert!(trace(&p, "v(out)")[0].abs() < 1e-9);
        for (&t, &y) in p.x.iter().zip(trace(&p, "v(out)")) {
            let e = (y - 5. * (1. - (-t / 1e-3_f64).exp())).abs();
            assert!(e < 5e-4, "{e:e} at {t:e}");
        }
        // Without .ic the capacitor starts charged.
        let p = tran(&rc("dc 5"), "10u 1m").unwrap();
        assert!(trace(&p, "v(out)").iter().all(|v| (v - 5.).abs() < 1e-6));
    }

    #[test]
    fn lc_ring_keeps_its_amplitude_with_trapezoid_and_loses_it_with_gear() {
        let build = |method: Option<f64>| {
            let mut b = Builder::new(&["n"]);
            b.l("l1", "n", "0", 1e-3);
            b.c("c1", "n", "0", 1e-6).params.insert("ic".into(), 1.);
            if let Some(m) = method {
                b.opt("method", m);
            }
            b.c
        };
        let w = 1. / (1e-3_f64 * 1e-6).sqrt();
        let period = std::f64::consts::TAU / w;
        let stop = format!("{} {} 0 {}", period / 200., 10. * period, period / 200.);
        let trap = tran(&build(None), &format!("{stop} uic")).unwrap();
        let gear = tran(&build(Some(1.)), &format!("{stop} uic")).unwrap();
        let amp = |p: &Plot| {
            let from = p.x.partition_point(|&t| t < 9. * period);
            trace(p, "v(n)")[from..]
                .iter()
                .fold(0_f64, |a, v| a.max(v.abs()))
        };
        assert!(amp(&trap) > 0.98 && amp(&trap) < 1.02, "{}", amp(&trap));
        assert!(amp(&gear) < amp(&trap), "{} !< {}", amp(&gear), amp(&trap));
        let t = 3.3 * period;
        let e = (at(&trap, "v(n)", t) - (w * t).cos()).abs();
        assert!(e < 0.005, "phase error {e}");
    }

    #[test]
    fn sine_source_reaches_the_analytic_steady_state() {
        let mut b = Builder::new(&["in", "out"]);
        b.v("v1", "in", "sin(1 2 1k 0.5m 0 0)");
        b.r("r1", "in", "out", 1e3);
        b.c("c1", "out", "0", 100e-9);
        let p = tran(&b.c, "5u 4m 0 5u").unwrap();
        let (r, c, f, td) = (1e3, 100e-9, 1e3, 0.5e-3);
        let (tau, w) = (r * c, std::f64::consts::TAU * f);
        let h = 1. / (1. + (w * tau).powi(2)).sqrt();
        let phi = -(w * tau).atan();
        let out = |t: f64| {
            if t <= td {
                1.
            } else {
                let s = t - td;
                1. + 2. * h * (w * s + phi).sin() - 2. * h * phi.sin() * (-s / tau).exp()
            }
        };
        for t in [0.25e-3, 0.6e-3, 1.0e-3, 2.125e-3, 3.9e-3] {
            let e = (at(&p, "v(out)", t) - out(t)).abs();
            assert!(e < 1e-3, "{e:e} at {t:e}");
        }
        // Like ngspice, whose sine asks for no breakpoint at its delay.
        assert!(!p.x.contains(&td), "sine delay is not a breakpoint");
    }

    #[test]
    fn piecewise_linear_corners_are_hit() {
        let mut c = rc("pwl(0 0 1m 0 1.5m 5 3m 5 3.5m 2 6m 2)");
        c.save = vec!["all".into()];
        let p = tran(&c, "10u 6m 0 100u").unwrap();
        for corner in [1e-3, 1.5e-3, 3e-3, 3.5e-3, 6e-3] {
            // The clock is a running sum, as in ngspice, so a corner is met to
            // within the rounding of that sum.
            assert!(
                p.x.iter().any(|&t| same(t, corner)),
                "no sample at {corner:e}"
            );
        }
        assert!(p.x.windows(2).all(|w| w[1] - w[0] <= 100e-6 * (1. + 1e-9)));
        assert!((at(&p, "v(in)", 1.25e-3) - 2.5).abs() < 1e-9);
    }

    #[test]
    fn resistive_circuit_follows_the_source_exactly_and_uses_long_steps() {
        let mut b = Builder::new(&["in", "out"]);
        b.v("v1", "in", "pulse(0 1 1m 1u 1u 1m 3m)");
        b.r("r1", "in", "out", 1e3).r("r2", "out", "0", 1e3);
        let p = tran(&b.c, "10u 6m 0 100u").unwrap();
        for (&t, &y) in p.x.iter().zip(trace(&p, "v(out)")) {
            let want = 0.5
                * source::Source::parse("pulse(0 1 1m 1u 1u 1m 3m)")
                    .unwrap()
                    .at(t, 10e-6, 6e-3);
            assert!((y - want).abs() < 1e-9, "{y} vs {want} at {t:e}");
        }
        assert!(p.x.len() < 400, "{} points", p.x.len());
    }

    #[test]
    fn start_time_hides_earlier_samples_and_max_step_is_honoured() {
        let p = tran(&rc("pulse(0 1 1m 1n 1n 20m 40m)"), "10u 6m 2m 50u").unwrap();
        assert!(p.x[0] >= 2e-3 && p.x[0] < 2e-3 + 50e-6);
        assert!(p.x.windows(2).all(|w| w[1] - w[0] <= 50e-6 * (1. + 1e-9)));
        let e = (at(&p, "v(out)", 4e-3) - ramp_rc(4e-3, 1e-3, 1e-9)).abs();
        assert!(e < 3e-5);
    }

    #[test]
    fn meyer_and_load_capacitor_limit_the_step_independently() {
        // ngspice 47, default tolerances and trapezoidal integration.
        let plots = crate::run(
            "mos inv
VDD vdd 0 5
Vin in 0 PULSE(0 5 1n 0.5n 0.5n 5n 12n)
M1 out in 0 0 mm W=20u L=1u
RL vdd out 5k
CL out 0 100f
.model mm NMOS(LEVEL=1 KP=50u VTO=0.8
+ GAMMA=0.4 PHI=0.65 LAMBDA=0.03 CBD=5f CBS=5f CGSO=0.3n CGDO=0.3n
+ CGBO=0.1n RSH=10 CJ=1e-4 MJ=0.5 CJSW=1e-10 MJSW=0.33 PB=0.8 JS=1e-8 TOX=20n)
.tran 0.1n 30n
.end",
            &AtomicBool::new(false),
        )
        .unwrap()
        .0;
        let plot = &plots[0];
        assert!((at(plot, "i(vin)", 1.00388087e-9) + 461.315e-6).abs() < 1e-6);
        assert!((at(plot, "v(out)", 1.60854881e-9) - 0.253548).abs() < 1e-3);
        assert!((at(plot, "i(vin)", 25.5e-9) + 582.1137e-6).abs() < 1e-6);
    }

    #[test]
    fn mos_junction_charge_enters_kcl_without_gate_truncation() {
        // ngspice 47, default tolerances and trapezoidal integration.
        let plots = crate::run(
            "mos geom
VDD vdd 0 5
Vin in 0 PULSE(0 5 1n 0.5n 0.5n 5n 12n)
M1 out in 0 0 mm W=20u L=1u AD=40p AS=40p PD=24u PS=24u
RL vdd out 5k
.model mm NMOS(LEVEL=1 KP=50u VTO=0.8 CJ=1e-4 CJSW=1e-10 PB=0.8 MJ=0.5)
.tran 0.1n 20n
.end",
            &AtomicBool::new(false),
        )
        .unwrap()
        .0;
        let plot = &plots[0];
        assert!((at(plot, "v(out)", 6.85e-9) - 2.99674).abs() < 1e-3);
        assert!((at(plot, "v(out)", 6.925e-9) - 5.05777).abs() < 1e-3);
    }

    #[test]
    fn vdmos_charge_loop_resolves_body_diode_recovery() {
        // ngspice 47. The falling drain ramp transfers charge between
        // the nonlinear Cgd and body diode over only a few picoseconds.
        let plots = crate::run(
            "VDMOS switching charge
.options reltol=1e-6 abstol=1e-14 vntol=1e-9
vd d 0 pwl(0 0 20n 0 22n 8 40n 8 42n 0 50n 0)
vg g 0 pwl(0 0 10n 0 12n 8 30n 8 32n 0 50n 0)
vs s 0 0
m1 d g s mm
.model mm vdmos(vto=3 kp=.25 lambda=.01 theta=.05 ksubthres=.1 rd=.05 rs=.02 rg=1
+ cgdmax=1n cgdmin=100p a=.5 cgs=1.5n cjo=500p m=.5 vj=.8 fc=.5 is=1p rb=.01 tt=50n)
.tran 50p 50n
.end",
            &AtomicBool::new(false),
        )
        .unwrap()
        .0;
        let plot = &plots[0];
        for (t, id, is) in [
            (3.014254488867e-8, -2.876639318, 2.272547677),
            (4.000142393100e-8, 0.442797342, -0.489756193),
            (4.000289379526e-8, 0.665132195, -0.710566714),
        ] {
            assert!((at(plot, "i(vd)", t) - id).abs() < 1e-4);
            assert!((at(plot, "i(vs)", t) - is).abs() < 1e-4);
        }
    }

    #[test]
    fn diode_rectifier_converges_with_charge_storage() {
        let mut b = Builder::new(&["in", "out"]);
        b.v("v1", "in", "sin(0 5 1k)");
        let d = b.add("d1", &["in", "out"], 0., false);
        d.model = Model {
            kind: "d".into(),
            params: [("is".to_string(), 1e-14), ("n".to_string(), 1.)]
                .into_iter()
                .collect(),
        };
        b.r("r1", "out", "0", 10e3);
        b.c("c1", "out", "0", 10e-6);
        b.c.save = vec!["all".into(), "@d1[i]".into(), "@c1[i]".into()];
        let p = tran(&b.c, "10u 5m").unwrap();
        let v = trace(&p, "v(out)");
        let peak = v.iter().cloned().fold(f64::MIN, f64::max);
        assert!(peak > 3.5 && peak < 5.0, "peak {peak}");
        assert!(v.iter().all(|&y| y > -1e-3));
        // Between peaks the capacitor discharges through R only.
        let (t1, t2) = (3.0e-3, 3.2e-3);
        let (a, z) = (at(&p, "v(out)", t1), at(&p, "v(out)", t2));
        assert!(z < a && z > a * (-0.2e-3 / 0.1_f64).exp() * 0.95, "{a} {z}");
    }

    #[test]
    fn invalid_cards_and_options_are_refused() {
        let c = rc("pulse(0 1 1m 1n 1n 20m 40m)");
        for bad in [
            "",
            "10u",
            "0 1m",
            "-1u 1m",
            "10u 0",
            "10u -1m",
            "10u 1m 1m",
            "10u 1m 2m",
            "10u 1m -1u",
            "10u 1m 0 -1u",
            "10u 1m 0 1u 1u",
            "10u uic 1m",
            "10u 1m bogus",
            "1p 1",
            "10u 1m 0 1p",
        ] {
            assert!(tran(&c, bad).is_err(), "accepted {bad:?}");
        }
        for (name, value) in [
            ("method", 3.),
            ("method", 0.),
            ("maxord", 7.),
            ("maxord", 0.),
            ("maxord", 1.5),
            ("reltol", 0.),
            ("abstol", -1.),
            ("trtol", f64::NAN),
            ("xmu", 1.),
        ] {
            let mut c = c.clone();
            c.options.insert(name.into(), value);
            assert!(tran(&c, "10u 1m").is_err(), "accepted {name}={value}");
        }
        let mut c2 = c.clone();
        c2.ic.insert("missing".into(), 1.);
        assert!(tran(&c2, "10u 1m").is_err());
        let mut c2 = c.clone();
        c2.ic.insert("0".into(), 1.);
        assert!(tran(&c2, "10u 1m").is_err());
        assert!(tran(&c2, "10u 1m uic").is_err());
    }

    #[test]
    fn a_node_without_a_dc_path_starts_from_its_charge() {
        let mut b = Builder::new(&["a"]);
        b.add("i1", &["a", "0"], 1e-3, false).source = source::Source::parse("1m").unwrap();
        b.c("c1", "a", "0", 1e-6);
        // 10 us at 1 mA in 1 uF come before the start, as in ngspice 47.
        let p = tran(&b.c, "10u 1m").unwrap();
        assert!((trace(&p, "v(a)")[0] + 10e-3).abs() < 1e-8);
        assert!((trace(&p, "v(a)").last().unwrap() + 1.01).abs() < 1e-6);
    }

    #[test]
    fn cancellation_and_output_limits_are_enforced() {
        let c = rc("pulse(0 1 1m 1n 1n 20m 40m)");
        let cancel = AtomicBool::new(true);
        let e = run(&c, &args("10u 6m"), &mut budget(&cancel)).unwrap_err();
        assert!(e.contains("cancelled"), "{e}");
        let cancel = AtomicBool::new(false);
        let mut b = budget(&cancel);
        b.left = 200;
        assert!(run(&c, &args("10u 6m"), &mut b)
            .unwrap_err()
            .contains("million"));
        let mut b = budget(&cancel);
        b.work = 5_000;
        assert!(run(&c, &args("10u 6m"), &mut b)
            .unwrap_err()
            .contains("work limit"));
    }

    #[test]
    fn integration_coefficients_differentiate_polynomials_exactly() {
        let old = [1.0, 0.7, 1.3, 0.4, 2.0, 0.9, 1.1];
        for order in 1..=6_usize {
            let h = old[0];
            let ag = coefficients(Method::Gear, order, 0.5, h, &old).unwrap();
            let mut t = [0.; 8];
            for i in 1..=order {
                t[i] = t[i - 1] - old[i - 1];
            }
            for degree in 0..=order {
                let sum: f64 = (0..=order).map(|i| ag[i] * t[i].powi(degree as i32)).sum();
                // d/dt t^k at t = 0 is zero except for k = 1.
                let want = if degree == 1 { 1. } else { 0. };
                assert!(
                    (sum - want).abs() < 1e-9 / h.powi(1),
                    "order {order} deg {degree}: {sum}"
                );
            }
        }
        let ag = coefficients(Method::Gear, 2, 0.5, 1., &[1.; 7]).unwrap();
        assert!(
            (ag[0] - 1.5).abs() < 1e-12
                && (ag[1] + 2.).abs() < 1e-12
                && (ag[2] - 0.5).abs() < 1e-12
        );
        let ag = coefficients(Method::Trapezoidal, 2, 0.5, 0.25, &[0.25; 7]).unwrap();
        assert!((ag[0] - 8.).abs() < 1e-12 && (ag[1] - 1.).abs() < 1e-12);
        assert!(coefficients(Method::Trapezoidal, 3, 0.5, 1., &[1.; 7]).is_err());
    }

    #[test]
    fn truncation_error_scales_with_curvature_and_ignores_empty_rows() {
        let s = Settings::new(&Builder::new(&["a"]).c).unwrap();
        let h = 1e-6;
        let old = [h; 7];
        // Cubic charge a t^3: the third divided difference is a.
        let limit = |a: f64| {
            let q = |k: f64| a * (k * h).powi(3);
            let hist = vec![
                vec![0., q(3.)],
                vec![0., q(2.)],
                vec![0., q(1.)],
                vec![0., 0.],
            ];
            truncation(&s, 2, h, &old, &[0., q(4.)], &hist, &[0., 1.], &[0., 1.])
        };
        let (slow, fast) = (limit(1e9), limit(4e9));
        assert!(slow.is_finite() && fast.is_finite());
        assert!((slow / fast - 2.).abs() < 1e-9, "{slow:e} / {fast:e}");
        let none = truncation(
            &s,
            1,
            h,
            &old,
            &[0.; 2],
            &vec![vec![0.; 2]; 4],
            &[0.; 2],
            &[0.; 2],
        );
        assert!(none.is_infinite());
    }
}
