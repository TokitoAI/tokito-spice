use super::*;
use matrix::Z;
mod ac_solver;

pub(crate) fn output(c: &Circuit, spec: &str) -> Result<(usize, usize), String> {
    let inner = spec
        .strip_suffix(')')
        .ok_or("Expected v(node), v(a,b) or i(branch)")?;
    if let Some(s) = inner.strip_prefix("v(") {
        let (a, b) = s.split_once(',').unwrap_or((s, "0"));
        return Ok((c.node(a.trim())?, c.node(b.trim())?));
    }
    if let Some(s) = inner.strip_prefix("i(") {
        if let Some(branch) = line::port_branch(c, s) {
            return Ok((branch, 0));
        }
        return Ok((c.device(s)?.branch.ok_or("Not a branch current")?, 0));
    }
    Err(format!("Invalid output {spec}"))
}
pub(crate) fn drive(d: &Device, rhs: &mut [f64], a: f64) {
    if let Some(i) = d.branch {
        rhs[i] += a
    } else {
        if d.nodes[0] != 0 {
            rhs[d.nodes[0]] -= a;
        }
        if d.nodes[1] != 0 {
            rhs[d.nodes[1]] += a;
        }
    }
}
#[cfg(test)]
pub(crate) fn ac_matrix(l: &Linear, f: f64) -> Vec<Vec<Z>> {
    let w = std::f64::consts::TAU * f;
    let mut m: Vec<Vec<Z>> =
        l.g.iter()
            .zip(&l.c)
            .map(|(g, c)| g.iter().zip(c).map(|(&a, &b)| Z::new(a, w * b)).collect())
            .collect();
    line::ac_fixup(|i, j, v| m[i][j] += v, &l.lines, w);
    semi::hfet::ac_fixup(|i, j, v| m[i][j] += v, &l.hfet, f);
    analog::ac_fixup(|i, j, v| m[i][j] += v, &l.xfer, f);
    lossy::ac_fixup(|i, j, v| m[i][j] += v, &l.lossy, w);
    coupled::ac_fixup(|i, j, v| m[i][j] += v, &l.coupled, w);
    m
}
pub(crate) fn try_ac_matrix(
    l: &Linear,
    f: f64,
    budget: &mut Budget<'_>,
) -> Result<Vec<Vec<Z>>, String> {
    let n = l.g.len();
    let cells = n.checked_mul(n).ok_or_else(|| {
        budget.resource(
            usize::MAX,
            &format!("AC matrix dimension {n} overflows size calculations"),
        )
    })?;
    let w = std::f64::consts::TAU * f;
    let mut m = Vec::new();
    m.try_reserve_exact(n)
        .map_err(|_| budget.resource(cells, &format!("Not enough memory for {n}x{n} AC matrix")))?;
    for (g, c) in l.g.iter().zip(&l.c) {
        budget.poll()?;
        let mut row = Vec::new();
        row.try_reserve_exact(g.len()).map_err(|_| {
            budget.resource(cells, &format!("Not enough memory for {n}x{n} AC matrix"))
        })?;
        row.extend(g.iter().zip(c).map(|(&a, &b)| Z::new(a, w * b)));
        m.push(row);
    }
    line::ac_fixup(|i, j, v| m[i][j] += v, &l.lines, w);
    semi::hfet::ac_fixup(|i, j, v| m[i][j] += v, &l.hfet, f);
    analog::ac_fixup(|i, j, v| m[i][j] += v, &l.xfer, f);
    lossy::ac_fixup(|i, j, v| m[i][j] += v, &l.lossy, w);
    coupled::ac_fixup(|i, j, v| m[i][j] += v, &l.coupled, w);
    Ok(m)
}
pub(crate) fn ac_rhs(c: &Circuit) -> Vec<Z> {
    let mut rhs = vec![Z::default(); c.size()];
    for d in &c.devices {
        if d.name.starts_with(['v', 'i']) {
            let (re, im) = d.source.ac_parts();
            let z = Z::new(re, im);
            if let Some(i) = d.branch {
                rhs[i] += z
            } else {
                rhs[d.nodes[0]] -= z;
                rhs[d.nodes[1]] += z
            }
        }
    }
    // Row zero constrains the reference potential, not its KCL.
    rhs[0] = Z::default();
    rhs
}
pub(crate) fn frequency_grid(args: &[String], limits: Limits) -> Result<Vec<f64>, String> {
    frequencies(args, false, limits)
}
fn frequencies(args: &[String], allow_linear_dc: bool, limits: Limits) -> Result<Vec<f64>, String> {
    let [mode, n, a, b] = args else {
        return Err("Expected lin/dec/oct points start stop".into());
    };
    let n = n.parse::<usize>().map_err(|_| "Invalid frequency count")?;
    let (a, b) = (number(a)?, number(b)?);
    if n == 0
        || limits.exceeds(n, 1_000_000)
        || a < 0.
        || (a == 0. && !(allow_linear_dc && mode == "lin"))
        || b < a
    {
        return Err("Invalid frequency sweep range".into());
    }
    if mode == "lin" {
        return grid(n, |i| a + (b - a) * (i as f64 / (n - 1).max(1) as f64));
    }
    let base = match mode.as_str() {
        "dec" => 10_f64,
        "oct" => 2.,
        _ => return Err("Use lin, oct or dec".into()),
    };
    let span = (b / a).ln();
    let steps = (span / base.ln() * n as f64 + 1e-10).floor();
    if !steps.is_finite() || limits.exceeds_f64(steps, 999999.) {
        return Err("Too many frequency points".into());
    }
    let delta = if base == 10. && b >= 10. * a {
        span / steps
    } else {
        base.ln() / n as f64
    };
    grid(steps as usize + 1, |i| a * (delta * i as f64).exp())
}
/// `n` frequencies of `f`, refusing a size the allocator cannot supply instead of aborting.
fn grid(n: usize, f: impl FnMut(usize) -> f64) -> Result<Vec<f64>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| format!("Not enough memory for {n} frequency points"))?;
    out.extend((0..n).map(f));
    Ok(out)
}
pub(super) fn signals(c: &Circuit) -> Vec<String> {
    let mut names = Vec::new();
    if c.save.is_empty() || c.save.iter().any(|s| s == "all") {
        names.extend(c.mixed.currents.keys().map(|n| format!("i({n})")));
        names.extend(c.mixed.dnodes.iter().map(|n| format!("v({n})")));
        names.extend(
            c.nodes
                .iter()
                .skip(1)
                .filter(|n| !n.is_empty())
                .map(|n| format!("v({n})")),
        );
        for d in &c.devices {
            let ports = coupled::port_currents(d).len();
            names.extend((1..=ports).map(|k| format!("i({}#i{k})", d.name)));
        }
        for d in c
            .devices
            .iter()
            .filter(|d| d.branch.is_some() && (!c.mixed.active() || !d.name.contains('#')))
        {
            if line::is_line(d) {
                names.push(format!("i({}#i1)", d.name));
                names.push(format!("i({}#i2)", d.name));
            } else {
                names.push(format!("i({})", d.name));
            }
        }
    }
    if c.options.contains_key("savecurrents") {
        for d in &c.devices {
            if d.branch.is_none() && !d.name.starts_with(['k', 'o']) && !d.txl && d.bundle.is_none()
            {
                names.push(format!("i({})", d.name));
            }
        }
    }
    for s in &c.save {
        if s != "all" && !names.contains(s) {
            names.push(s.clone())
        }
    }
    names
}
fn mos_values<'a>(
    c: &Circuit,
    state: &[f64],
    points: &'a mut std::collections::BTreeMap<usize, semi::MosPoint>,
    i: usize,
) -> Result<&'a semi::MosPoint, String> {
    let d = &c.devices[i];
    use std::collections::btree_map::Entry;
    Ok(match points.entry(i) {
        Entry::Occupied(slot) => slot.into_mut(),
        Entry::Vacant(slot) => {
            let v: Vec<_> = d.nodes.iter().map(|&j| state[j]).collect();
            slot.insert(semi::mos_point(
                d,
                &v,
                c.temp,
                *c.options.get("tnom").unwrap_or(&27.),
            )?)
        }
    })
}
fn debug_voltage(
    c: &Circuit,
    name: &str,
    state: &[f64],
    points: &mut std::collections::BTreeMap<usize, semi::MosPoint>,
) -> Result<f64, String> {
    if let Some((id, key)) = name.rsplit_once('#') {
        if let Some(i) = c.devices.iter().position(|d| d.name == id) {
            if semi::MosPoint::debug_fields(&c.devices[i]).contains(&key) {
                let point = mos_values(c, state, points, i)?;
                return point
                    .diagnostics
                    .get(key)
                    .copied()
                    .ok_or_else(|| format!("Missing diagnostic {name}"));
            }
        }
    }
    let node = c.node(name)?;
    let (reference, scale) = c.readback(node);
    Ok((state[node] - state[reference]) * scale)
}
fn device_value(
    c: &Circuit,
    i: usize,
    name: &str,
    state: &[f64],
    values: &[f64],
    points: &mut std::collections::BTreeMap<usize, semi::MosPoint>,
) -> Result<(f64, &'static str), String> {
    let (id, field) = name[1..]
        .split_once('[')
        .ok_or("Invalid saved device field")?;
    let d = &c.devices[i];
    if d.nodes.is_empty() {
        return Err(format!("No terminals for {id}"));
    }
    match field {
        "i]" => Ok((values[i], "A")),
        "p]" if d.nodes.len() >= 2 => {
            if let Some(mesh) = &d.cider {
                return Ok((mesh.power(d, state, values[i]), "W"));
            }
            if d.name.starts_with(['d', 'j', 'm', 'q', 'z']) {
                let v: Vec<_> = d.nodes.iter().map(|&j| state[j]).collect();
                let r = semi::evaluate(d, &v, c.temp, *c.options.get("tnom").unwrap_or(&27.))?;
                return Ok((
                    v.iter()
                        .zip(r.currents)
                        .take(d.nodes.len() - d.internal)
                        .map(|(v, i)| v * i)
                        .sum(),
                    "W",
                ));
            }
            Ok(((state[d.nodes[0]] - state[d.nodes[1]]) * values[i], "W"))
        }
        _ if d.name.starts_with('m') => {
            let point = mos_values(c, state, points, i)?;
            point
                .get(field.trim_end_matches(']'))
                .ok_or_else(|| format!("Unsupported saved quantity {name}"))
        }
        _ => match field
            .strip_suffix(']')
            .and_then(|f| passive::query(c, d, f))
        {
            Some(v) => Ok((v, "")),
            None => Err(format!("Unsupported saved quantity {name}")),
        },
    }
}
#[derive(Clone, Copy)]
struct Node {
    index: usize,
    reference: usize,
    scale: f64,
}
impl Node {
    fn new(c: &Circuit, index: usize) -> Self {
        let (reference, scale) = c.readback(index);
        Self {
            index,
            reference,
            scale,
        }
    }
    fn value(self, state: &[f64]) -> f64 {
        (state[self.index] - state[self.reference]) * self.scale
    }
}

enum Read {
    Difference(Node, Node),
    Logic,
    Debug(String, String),
    Current(usize),
    Field(usize),
}

/// Bind only when the first sample is kept. Rebinding a temperature sweep
/// invalidates the indices, even when the visible signal list stays the same.
#[derive(Default)]
pub(super) struct ReadPlan {
    reads: Vec<Read>,
    currents: bool,
}

impl ReadPlan {
    fn bind(&mut self, c: &Circuit, p: &mut Plot) -> Result<(), String> {
        let mut devices = std::collections::HashMap::new();
        for (i, d) in c.devices.iter().enumerate() {
            devices.entry(d.name.as_str()).or_insert(i);
        }
        let mut nodes = std::collections::HashMap::new();
        for (i, n) in c.nodes.iter().enumerate().filter(|(_, n)| !n.is_empty()) {
            nodes.entry(n.as_str()).or_insert(i);
        }
        let node = |name: &str| {
            nodes
                .get(name)
                .copied()
                .map(|i| Node::new(c, i))
                .ok_or_else(|| format!("Unknown node {name}"))
        };
        for trace in &p.traces {
            let name = trace.name.as_str();
            let read = if c.mixed.trace(name).is_some() {
                Read::Logic
            } else if let Some(spec) = name.strip_prefix('@') {
                let (id, field) = spec.split_once('[').ok_or("Invalid saved device field")?;
                let i = *devices
                    .get(id)
                    .ok_or_else(|| format!("Unknown device {id}"))?;
                self.currents |= matches!(field, "i]" | "p]");
                Read::Field(i)
            } else if let Some(pair) = name.strip_prefix("v(").and_then(|s| s.strip_suffix(')')) {
                let (a, b) = pair.split_once(',').unwrap_or((pair, "0"));
                let diagnostic = |name: &str| {
                    name.trim().rsplit_once('#').is_some_and(|(id, key)| {
                        devices.get(id).is_some_and(|&i| {
                            semi::MosPoint::debug_fields(&c.devices[i]).contains(&key)
                        })
                    })
                };
                if diagnostic(a) || diagnostic(b) {
                    Read::Debug(a.trim().into(), b.trim().into())
                } else {
                    Read::Difference(node(a.trim())?, node(b.trim())?)
                }
            } else if let Some(id) = name.strip_prefix("i(").and_then(|s| s.strip_suffix(')')) {
                if let Some(i) = line::port_branch(c, id) {
                    Read::Difference(Node::new(c, i), Node::new(c, 0))
                } else {
                    self.currents = true;
                    let i = c
                        .mixed
                        .currents
                        .get(id)
                        .copied()
                        .or_else(|| {
                            devices
                                .get(id)
                                .copied()
                                .filter(|&i| !c.devices[i].nodes.is_empty())
                        })
                        .ok_or_else(|| format!("Unknown current {name}"))?;
                    Read::Current(i)
                }
            } else {
                return Err(format!("Invalid output {name}"));
            };
            self.reads.push(read);
        }
        Ok(())
    }

    pub(super) fn record(
        &mut self,
        c: &Circuit,
        p: &mut Plot,
        x: f64,
        state: &[f64],
        load: impl FnOnce() -> Result<Vec<f64>, String>,
    ) -> Result<(), String> {
        timed!("record");
        if p.x.is_empty() {
            let mut names = signals(c);
            if c.save.is_empty() || c.save.iter().any(|s| s == "all") {
                for d in &c.devices {
                    for field in semi::MosPoint::debug_fields(d) {
                        let name = format!("v({}#{field})", d.name);
                        if !names.contains(&name) {
                            names.push(name);
                        }
                    }
                }
            }
            for name in names {
                p.traces.push(Trace {
                    name,
                    ..Default::default()
                })
            }
        }
        if self.reads.is_empty() {
            self.bind(c, p)?;
        }
        let values = if self.currents {
            load()?
        } else {
            count!("skipped_currents");
            Vec::new()
        };
        p.x.push(x);
        let mut points = std::collections::BTreeMap::new();
        for (t, read) in p.traces.iter_mut().zip(&self.reads) {
            let (value, unit) = match read {
                Read::Logic => (
                    c.mixed.trace(&t.name).ok_or("Missing logic signal")?,
                    "logic",
                ),
                Read::Field(i) => device_value(c, *i, &t.name, state, &values, &mut points)?,
                Read::Debug(a, b) => (
                    debug_voltage(c, a, state, &mut points)?
                        - debug_voltage(c, b, state, &mut points)?,
                    "V",
                ),
                Read::Current(i) => (values[*i], "A"),
                Read::Difference(a, b) => (
                    a.value(state) - b.value(state),
                    if t.name.starts_with('v') { "V" } else { "A" },
                ),
            };
            if t.unit.is_empty() {
                t.unit = unit.into();
            }
            t.values.push(value);
        }
        Ok(())
    }
}
#[derive(Default)]
struct DcContinuation {
    order: Option<sparse::Order<f64>>,
    sweep: Option<system::DcSweep>,
}

fn sample(
    continuation: &mut DcContinuation,
    plan: &mut ReadPlan,
    c: &Circuit,
    p: &mut Plot,
    x: f64,
    previous: Option<&[f64]>,
    b: &mut Budget<'_>,
) -> Result<Vec<f64>, String> {
    // A sweep follows the solution branch from its preceding accepted point.
    // Restore the complete DC convergence procedure if continuation fails.
    let state = if let Some(seed) = previous {
        system::dc_sweep_continuation(
            c,
            seed,
            b,
            continuation.order.as_mut(),
            continuation.sweep.as_mut(),
        )
        .or_else(|_| {
            b.tick(1)?;
            solve(c, b)
        })?
    } else if let Some(state) = continuation
        .sweep
        .as_mut()
        .map(|fast| fast.zero_bias(c, b))
        .transpose()?
        .flatten()
    {
        state
    } else {
        solve(c, b)?
    };
    plan.record(c, p, x, &state, || currents(c, &state))?;
    b.output(p.traces.len() + 1)?;
    Ok(state)
}
pub(crate) fn operating(
    c: &Circuit,
    b: &mut Budget<'_>,
    report: &mut String,
) -> Result<Plot, String> {
    let mut p = Plot {
        name: "Operating Point".into(),
        axis: "Operating point".into(),
        ..Default::default()
    };
    if c.mixed.active() {
        let mut w = c.clone();
        let mut events = mixed::Events::new(&w);
        let x = events.start(&mut w, b, solve)?;
        ReadPlan::default().record(&w, &mut p, 0., &x, || currents(&w, &x))?;
        b.output(p.traces.len() + 1)?;
    } else {
        let state = sample(
            &mut DcContinuation::default(),
            &mut ReadPlan::default(),
            c,
            &mut p,
            0.,
            None,
            b,
        )?;
        semi::vdmos::Soa::default().check(c, &state, report)?;
    }
    Ok(p)
}
/// Whether an expression reads `hertz`. ngspice then solves the operating point
/// again at each frequency of a small-signal analysis.
pub(crate) fn follows_frequency(c: &Circuit) -> bool {
    let inputs = c.dynamic.iter().map(|s| s.input());
    c.devices
        .iter()
        .chain(inputs)
        .filter_map(|d| d.behave.as_ref())
        .any(|b| b.reads_frequency())
}

/// Runs a small-signal analysis over a grid, one frequency at a time where the
/// operating point follows the frequency.
pub(crate) fn over_frequencies(
    c: &Circuit,
    grid: Vec<f64>,
    mut run: impl FnMut(&Circuit, Vec<f64>) -> Result<Plot, String>,
) -> Result<Plot, String> {
    if !follows_frequency(c) {
        return run(c, grid);
    }
    let mut c = c.clone();
    let mut whole: Option<Plot> = None;
    for f in grid {
        c.frequency = f;
        let point = run(&c, vec![f])?;
        let Some(p) = &mut whole else {
            whole = Some(point);
            continue;
        };
        p.x.extend(point.x);
        // A matrix that does not exist at one frequency is left out.
        p.traces.retain_mut(|t| {
            let same = point.traces.iter().find(|n| n.name == t.name);
            same.map(|n| t.values.extend(&n.values)).is_some()
        });
    }
    whole.ok_or("Empty frequency grid".into())
}

pub(crate) fn ac(c: &Circuit, args: &[String], b: &mut Budget<'_>) -> Result<Plot, String> {
    let grid = frequencies(args, true, c.limits)?;
    b.context.progress.total = Some(grid.len() as u128);
    over_frequencies(c, grid, |c, grid| ac_grid(c, grid, b))
}

// Short grids keep the ordinary elimination to avoid ordering overhead.
const MIN_REUSABLE_AC_POINTS: usize = 5;

fn reusable_ac(
    c: &Circuit,
    points: usize,
    stamps: Option<&sparse::Stamps>,
    b: &mut Budget<'_>,
) -> Result<Option<ac_solver::Solver>, String> {
    if points < MIN_REUSABLE_AC_POINTS || b.limits.bounded() || c.mixed.active() {
        return Ok(None);
    }
    match stamps.and_then(sparse::Stamps::reusable_ac_rows) {
        Some(rows) => ac_solver::Solver::build(rows, b),
        None => Ok(None),
    }
}

fn ac_grid(c: &Circuit, grid: Vec<f64>, b: &mut Budget<'_>) -> Result<Plot, String> {
    timed!("ac");
    let bias = solve(c, b)?;
    let sparse = if sparse::selected(c) {
        let stamps = sparse_ac(c, &bias)?;
        if stamps.ac_needs_wide_stamps(b)? {
            Some(sparse::with_ac_stamp_tails(|| sparse_ac(c, &bias))?)
        } else {
            Some(stamps)
        }
    } else {
        None
    };
    let mut fast = reusable_ac(c, grid.len(), sparse.as_ref(), b)?;
    let l = sparse
        .is_none()
        .then(|| linearize_ac(c, &bias))
        .transpose()?;
    let rhs = ac_rhs(c);
    let mut p = Plot {
        name: "AC Analysis".into(),
        axis: "Hz".into(),
        ..Default::default()
    };
    let mut indices = Vec::new();
    for name in signals(c) {
        indices.push(probe::Probe::build(c, &bias, &name)?);
        let unit = if name.starts_with('v') { "V" } else { "A" };
        for (s, u) in [(name.clone(), unit), (format!("phase({name})"), "deg")] {
            p.traces.push(Trace {
                name: s,
                unit: u.into(),
                values: Vec::new(),
            })
        }
    }
    b.output((1 + p.traces.len()).saturating_mul(grid.len()))?;
    // Frequency-dependent bias splits even a long sweep into one-point grids.
    let mut order = if grid.len() > 1 {
        sparse::Order::new()
    } else {
        None
    };
    for f in grid {
        b.context.progress.frequency = Some(f);
        b.phase(Phase::Sweep)?;
        let fast_state = match &mut fast {
            Some(solver) => solver.solve(std::f64::consts::TAU * f, &rhs, b)?,
            None => None,
        };
        let ordinary_state;
        let state = match fast_state {
            Some(x) => x,
            None => {
                fast = None;
                ordinary_state = if let Some(stamps) = &sparse {
                    stamps.ac_ordered(f, rhs.clone(), b, order.as_mut())
                } else {
                    b.tick(c.size().saturating_pow(3))?;
                    let linear = l.as_ref().ok_or("Missing AC Jacobian")?;
                    try_ac_matrix(linear, f, b).and_then(|y| matrix::complex_in(&y, &rhs, b))
                }
                .map_err(|e| b.numerical(e))?;
                &ordinary_state
            }
        };
        b.context.progress.done += 1;
        p.x.push(f);
        for (tr, probe) in p.traces.chunks_exact_mut(2).zip(&indices) {
            let z = probe.evaluate(state, f);
            tr[0].values.push(z.abs());
            tr[1].values.push(z.arg().to_degrees());
        }
    }
    Ok(p)
}

struct Sweep<'a> {
    name: &'a str,
    start: f64,
    step: f64,
    stop: f64,
    count: Option<usize>,
    unit: &'static str,
}
impl<'a> Sweep<'a> {
    /// ngspice adds `step` to the previous value instead of recomputing
    /// `start + i * step`, and accumulates a temperature in kelvin.
    fn origin(name: &str) -> f64 {
        if name == "temp" {
            273.15
        } else {
            0.
        }
    }
    // Accumulate exactly as ngspice does, including temperature in kelvin.
    // Desktop sweeps stream their points, so a huge stop value cannot delay
    // checking the first source or notifying the cancellation observer.
    fn points(&self) -> impl Iterator<Item = Result<f64, String>> + '_ {
        let origin = Self::origin(self.name);
        let mut value = self.start + origin;
        std::iter::from_fn(move || {
            let current = value;
            if (current - origin - self.stop) * self.step.signum() > f64::EPSILON * 1e3 {
                return None;
            }
            value += self.step;
            Some(if value == current {
                Err("DC sweep step does not advance".into())
            } else {
                Ok(current - origin)
            })
        })
    }
    fn parse(args: &'a [String], ceiling: usize, budget: &mut Budget<'_>) -> Result<Self, String> {
        let [name, a, b, s] = args else {
            return Err("Expected sweep source start stop step".into());
        };
        let (start, stop, step) = (number(a)?, number(b)?, number(s)?);
        let max = if budget.limits.bounded() {
            ceiling
        } else {
            usize::MAX
        };
        let invalid = "Invalid DC sweep step or too many points";
        if !(0.0..max as f64).contains(&((stop - start) / step)) {
            return Err(invalid.into());
        }
        let unit = match name.as_bytes().first() {
            Some(b'v') => "V",
            Some(b'i') => "A",
            Some(b'r') => "Ohms",
            _ if name == "temp" => "Celsius",
            _ => return Err(format!("Cannot sweep {name}")),
        };
        let mut sweep = Self {
            name,
            start,
            stop,
            step,
            count: None,
            unit,
        };
        if budget.limits.bounded() {
            let mut n = 0;
            for point in sweep.points() {
                point?;
                if n == max {
                    return Err(invalid.into());
                }
                n += 1;
            }
            sweep.count = Some(n);
        }
        Ok(sweep)
    }
    fn set(
        &self,
        c: &mut Circuit,
        v: f64,
        b: &mut Budget<'_>,
        binding: TemperatureBinding<'_>,
    ) -> Result<f64, String> {
        if self.name == "temp" {
            if v <= -273.15 {
                return Err("Invalid sweep temperature".into());
            }
            if let Some((template, initial)) = binding {
                let mut rng = initial.clone();
                let (lines, _) = template.bind(b, Some(&mut rng), Some(v))?;
                let mut point = parse::at_temperature(&lines, v, c.limits)?;
                point.allocate_internal_nodes()?;
                crate::analog::resolve(&mut point)?;
                behavior::resolve(&mut point)?;
                // Measurement preparation may have added probes to .save.
                point.save.clone_from(&c.save);
                if point.nodes != c.nodes
                    || point.devices.len() != c.devices.len()
                    || point.analyses != c.analyses
                {
                    return Err(format!(
                        "temperature {v} C changes the circuit topology or analyses"
                    ));
                }
                for (before, after) in c.devices.iter().zip(&mut point.devices) {
                    if before.name != after.name
                        || before.nodes != after.nodes
                        || before.branch != after.branch
                    {
                        return Err(format!(
                            "temperature {v} C changes the topology of {}",
                            before.name
                        ));
                    }
                    after.switch = before.switch;
                }
                *c = point;
            } else {
                c.temp = v;
                passive::refresh(c)?;
            }
        } else {
            let (temp, tnom) = (c.temp, c.options.get("tnom").copied().unwrap_or(27.));
            let d = c
                .devices
                .iter_mut()
                .find(|d| d.name == self.name)
                .ok_or_else(|| format!("Unknown sweep source {}", self.name))?;
            passive::set_nominal(d, v, temp, tnom)?;
        }
        Ok(v)
    }
}
type TemperatureBinding<'a> = Option<(&'a expand::Template, &'a variation::Stream)>;
pub(crate) fn dc(
    c: &Circuit,
    args: &[String],
    b: &mut Budget<'_>,
    binding: TemperatureBinding<'_>,
    report: &mut String,
) -> Result<Vec<Plot>, String> {
    let mut soa = semi::vdmos::Soa::default();
    if !matches!(args.len(), 4 | 8) {
        return Err("Expected one or two DC sweeps".into());
    }
    let inner = Sweep::parse(&args[..4], 1_000_000, b)?;
    let outer = (args.len() == 8)
        .then(|| Sweep::parse(&args[4..], 256, b))
        .transpose()?;
    if outer.as_ref().is_some_and(|o| o.name == inner.name) {
        return Err("Choose distinct DC sweep sources".into());
    }
    let mut c = c.clone();
    let mut plots = Vec::new();
    // A short transient in place of an operating point leaves `gmin` from every
    // node to ground for the points after it, as in ngspice.
    let mut leaky = false;
    b.context.progress.total = inner
        .count
        .map(|n| n as u128 * outer.as_ref().and_then(|o| o.count).unwrap_or(1) as u128);
    let settings = outer
        .iter()
        .flat_map(|o| o.points().map(Some))
        .chain(outer.is_none().then_some(None));
    for setting in settings {
        let mut p = Plot {
            name: "DC transfer characteristic".into(),
            axis: inner.unit.into(),
            ..Default::default()
        };
        let setting = setting.transpose()?;
        if let (Some(o), Some(v)) = (&outer, setting) {
            o.set(&mut c, v, b, binding)?;
        }
        let sweep = matches!(inner.name.as_bytes().first(), Some(b'v' | b'i'))
            .then(|| system::DcSweep::new(&c, b))
            .transpose()?
            .flatten();
        let mut previous = None;
        let order = if !b.limits.bounded() && inner.name != "temp" && sparse::selected(&c) {
            sparse::Order::new()
        } else {
            None
        };
        let mut continuation = DcContinuation { order, sweep };
        let mut plan = ReadPlan::default();
        let mut count = 0;
        for point in inner.points() {
            count += 1;
            b.phase(Phase::Sweep)?;
            let v = inner.set(&mut c, point?, b, binding)?;
            // Rebinding an inner temperature sweep rebuilt the source cards.
            if inner.name == "temp" && binding.is_some() {
                if let (Some(o), Some(value)) = (&outer, setting) {
                    o.set(&mut c, value, b, binding)?;
                }
            }
            if leaky && !c.options.contains_key("rshunt") {
                let gmin = c.options.get("gmin").copied().unwrap_or(1e-12);
                c.options.insert("rshunt".into(), gmin.recip());
            }
            let notes = b.notes.len();
            if inner.name == "temp" && binding.is_some() {
                plan = ReadPlan::default();
            }
            let state = sample(
                &mut continuation,
                &mut plan,
                &c,
                &mut p,
                v,
                previous.as_deref(),
                b,
            )?;
            leaky |= b.notes.len() > notes;
            soa.check(&c, &state, report)?;
            switch::accept(&mut c, &state)?;
            crate::analog::accept_hysteresis(&mut c, &state);
            semi::accept_soi(&mut c, &state);
            previous = Some(state);
            b.context.progress.done += 1;
        }
        if let (Some(o), Some(v)) = (&outer, setting) {
            b.output(count)?;
            p.name.push_str(&format!(" · {}={v}", o.name));
            p.traces.push(Trace {
                name: format!("sweep({})", o.name),
                unit: o.unit.into(),
                values: vec![v; count],
            })
        }
        plots.push(p)
    }
    Ok(plots)
}

#[cfg(test)]
mod read_tests {
    use super::*;

    #[test]
    fn voltage_plan_never_loads_currents_and_keeps_readback_order() {
        let mut c = Circuit {
            nodes: vec!["0".into(), "a".into(), "b".into()],
            save: vec!["v(a,b)".into(), "v(b)".into()],
            ..Default::default()
        };
        c.readbacks.insert(1, (2, -0.5));
        let mut plan = ReadPlan::default();
        let mut plot = Plot::default();
        for i in 1..=2 {
            plan.record(&c, &mut plot, i as f64, &[0., 4., i as f64], || {
                Err("unexpected current extraction".into())
            })
            .unwrap();
        }
        assert_eq!(plot.traces[0].values, [-2.5, -3.]);
        assert_eq!(plot.traces[1].values, [1., 2.]);
        assert_eq!(plot.traces[0].unit, "V");
    }

    #[test]
    fn hash_named_nodes_bind_as_voltage_differences() {
        let mut c = Circuit {
            nodes: vec!["0".into(), "m1#body".into(), "m1#source".into()],
            save: vec!["v(m1#body,m1#source)".into(), "v(m1#source)".into()],
            ..Default::default()
        };
        c.readbacks.insert(1, (2, -0.5));
        let mut plan = ReadPlan::default();
        let mut plot = Plot::default();
        plan.record(&c, &mut plot, 0., &[0., 4., 1.], || {
            Err("unexpected current extraction".into())
        })
        .unwrap();
        assert!(plan
            .reads
            .iter()
            .all(|read| matches!(read, Read::Difference(..))));
        assert_eq!(plot.traces[0].values, [-2.5]);
        assert_eq!(plot.traces[1].values, [1.]);
    }

    #[test]
    fn saved_voltage_bits_match_full_displacement_current_path() {
        let deck = "rc\nv1 a 0 pulse(0 1 0 1n 1n 5u 10u)\nr1 a b 100\nc1 b 0 10p\n.tran 10n 1u\n";
        let sim = |save: &str| {
            run(
                &format!("{deck}.save {save}\n.end"),
                &AtomicBool::new(false),
            )
            .unwrap()
            .0
            .remove(0)
        };
        let only = sim("v(b)");
        let full = sim("v(b) @c1[i] @r1[p] i(v1)");
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&only.x), bits(&full.x));
        assert_eq!(bits(&only.traces[0].values), bits(&full.traces[0].values));
        for (save, index) in [("@c1[i]", 1), ("@r1[p]", 2)] {
            let single = sim(save);
            assert_eq!(single.traces.len(), 1);
            assert_eq!(
                bits(&single.traces[0].values),
                bits(&full.traces[index].values)
            );
            assert!(single.traces[0].values.iter().any(|v| *v != 0.));
        }
        assert_eq!(full.traces[1].unit, "A");
        assert_eq!(full.traces[2].unit, "W");
        assert!(full.traces[1].values.iter().any(|i| i.abs() > 1e-6));
    }
}
