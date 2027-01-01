//! Modified nodal equations F(x) + dQ(x)/dt = 0. Branch currents enter
//! the first terminal. Inductor rows use negative flux for this orientation.
use super::*;
mod dc;
mod resistive;
pub(super) use dc::DcSweep;
type Pair = (Vec<f64>, Vec<f64>);
pub(crate) struct Load {
    pub(crate) sparse: Option<sparse::Stamps>,
    pub(crate) f: Vec<f64>,
    pub(crate) q: Vec<f64>,
    pub(crate) currents: Vec<f64>,
    pub(crate) jac: Option<Linear>,
}
impl Load {
    pub(crate) fn stamp(&mut self, i: usize, j: usize, g: f64, c: f64) {
        if i != 0 && j != 0 {
            if let Some(m) = &mut self.sparse {
                m.stamp(i, j, g, c);
            }
            if let Some(l) = &mut self.jac {
                l.g[i][j] += g;
                l.c[i][j] += c;
            }
        }
    }
    pub(super) fn add(&mut self, x: &[f64], i: usize, j: usize, g: f64) {
        if g != 0. && i != 0 && j != 0 {
            self.f[i] += g * x[j];
            self.stamp(i, j, g, 0.);
        }
    }
    fn pair(&mut self, p: usize, n: usize, j: usize, g: f64, c: f64) {
        self.stamp(p, j, g, c);
        self.stamp(n, j, -g, -c)
    }
}
fn expression<'a>(c: &Circuit, d: &'a Device) -> Result<(&'a asrc::Behave, asrc::At), String> {
    let at = asrc::At {
        time: c.time,
        frequency: c.frequency,
        temperature: c.temp,
        gmin: c.options.get("gmin").copied().unwrap_or(1e-12),
    };
    let behave = d.behave.as_deref().ok_or("Unresolved expression")?;
    Ok((behave, at))
}
pub(super) fn behavior(c: &Circuit, d: &Device, x: &[f64]) -> Result<f64, String> {
    let (behave, at) = expression(c, d)?;
    behave.value(at, x)
}
/// The value of an expression, and its derivatives.
pub(super) fn gradients(
    c: &Circuit,
    d: &Device,
    x: &[f64],
    stamp: impl FnMut(usize, f64),
) -> Result<f64, String> {
    let (behave, at) = expression(c, d)?;
    behave.slopes(at, x, stamp)
}
fn load(c: &Circuit, x: &[f64], jac: bool, sparse: bool, ac: bool) -> Result<Load, String> {
    load_with_terminals(c, x, jac, sparse.then(|| stamps(c)), ac, None, None)
}

/// Linear capacitors, in the order of their entries in the charge states.
pub(super) fn capacitors(c: &Circuit) -> impl Iterator<Item = (usize, &Device)> {
    let linear = |d: &Device| d.name.starts_with('c') && d.analog.is_none();
    c.devices.iter().enumerate().filter(move |(_, d)| linear(d))
}

/// Where the capacitors start in the charge states. Winding fluxes and
/// integrals follow them.
pub(super) fn first_capacitor(c: &Circuit, states: usize) -> usize {
    let windings = c.devices.iter().filter(|d| d.name.starts_with('l'));
    states - dynamic::integrals(c).count() - windings.count() - capacitors(c).count()
}

/// Node charges, and the charge and flux states that limit the step.
pub(super) fn transient_charges(c: &Circuit, x: &[f64]) -> Result<(Vec<f64>, Vec<f64>), String> {
    let (y, terminal) = transient_response(c, x, false)?;
    Ok((y.q, terminal))
}

pub(super) fn transient_response(
    c: &Circuit,
    x: &[f64],
    keep_sparse: bool,
) -> Result<(Load, Vec<f64>), String> {
    // Index zero is reserved to match the reference row in truncation().
    let mut charges = vec![0.];
    let y = load_with_terminals(
        c,
        x,
        keep_sparse,
        keep_sparse.then(|| stamps(c)),
        false,
        Some(&mut charges),
        None,
    )?;
    Ok((y, charges))
}
/// Load for an iteration of ngspice, with semiconductors expanded at their
/// limited voltages instead of the voltages of the nodes.
pub(super) fn load_limited(
    c: &Circuit,
    x: &[f64],
    sparse: Option<sparse::Stamps>,
    limits: &mut semi::limit::Limits,
) -> Result<Load, String> {
    load_with_terminals(c, x, true, sparse, false, None, Some(limits))
}

pub(super) fn stamps(c: &Circuit) -> sparse::Stamps {
    sparse::Stamps::new(c.size(), sparse::Pivot::from_circuit(c), c.limits)
}

fn load_with_terminals(
    c: &Circuit,
    x: &[f64],
    jac: bool,
    sparse: Option<sparse::Stamps>,
    ac: bool,
    mut terminals: Option<&mut Vec<f64>>,
    mut limits: Option<&mut semi::limit::Limits>,
) -> Result<Load, String> {
    timed!("stamp");
    let size = c.size();
    let mut y = Load {
        f: vec![0.; size],
        q: vec![0.; size],
        currents: Vec::with_capacity(c.devices.len()),
        jac: if jac && sparse.is_none() {
            Some(Linear {
                g: matrix::alloc_square(size, 0., "dense Jacobian")?,
                c: matrix::alloc_square(size, 0., "dense capacitance Jacobian")?,
                lines: Vec::new(),
                lossy: Vec::new(),
                coupled: Vec::new(),
                hfet: Vec::new(),
                xfer: Vec::new(),
            })
        } else {
            None
        },
        sparse,
    };
    let tnom = c.options.get("tnom").copied().unwrap_or(27.);
    for (index, d) in c.devices.iter().enumerate() {
        let k = d.name.as_bytes()[0];
        let v = d.value;
        if k == b'k' {
            let (l1, l2) = d
                .control
                .split_once(' ')
                .ok_or("Missing coupled inductor")?;
            let (a, b) = (c.device(l1)?, c.device(l2)?);
            let (i, j) = (
                a.branch.ok_or("Invalid winding")?,
                b.branch.ok_or("Invalid winding")?,
            );
            let m = v
                * passive::raw_inductance(a).abs().sqrt()
                * passive::raw_inductance(b).abs().sqrt();
            for (p, n) in [(i, j), (j, i)] {
                y.q[p] -= m * x[n];
                y.stamp(p, n, 0., -m)
            }
            y.currents.push(0.);
            continue;
        }
        if let Some(block) = &d.analog {
            block.load(c, d, x, &mut y, ac)?;
            continue;
        }
        if k == b't' {
            line::load(d, x, &mut y)?;
            continue;
        }
        let gmin = || c.options.get("gmin").copied().unwrap_or(1e-12);
        if let Some(bundle) = &d.bundle {
            bundle.load(&d.nodes, x, &mut y, gmin());
            y.currents.push(x[coupled::port_currents(d)[0]]);
            if let Some(l) = &mut y.jac {
                l.coupled.push(bundle.ac(&d.nodes));
            } else if let Some(l) = &mut y.sparse {
                l.coupled.push(bundle.ac(&d.nodes));
            }
            continue;
        }
        if d.lossy.is_line() {
            // Terminals p1 n1 p2 n2, then the two port current unknowns.
            let t = &d.nodes;
            if d.txl {
                coupled::port_gmin(&mut y, x, [t[0], t[2]], gmin());
            }
            // TXL has no loss in a small signal analysis.
            let local = ac && d.txl;
            let (rows, rhs) = if local {
                d.lossy.txl_rows()
            } else {
                d.lossy.rows()
            };
            for (port, row) in rows.iter().enumerate() {
                let eq = t[4 + port];
                for (k, &g) in row.iter().enumerate() {
                    y.f[eq] += g * x[t[k]];
                    y.stamp(eq, t[k], g, 0.);
                }
                y.f[eq] -= rhs[port];
                let (p, n) = (t[2 * port], t[2 * port + 1]);
                y.pair(p, n, eq, 1., 0.);
                y.f[p] += x[eq];
                y.f[n] -= x[eq];
            }
            y.currents.push(x[t[4]]);
            if local {
                continue;
            }
            if let (Some(l), Some(a)) = (&mut y.jac, d.lossy.ac(t)) {
                l.lossy.push(a);
            } else if let (Some(l), Some(a)) = (&mut y.sparse, d.lossy.ac(t)) {
                l.lossy.push(a);
            }
            continue;
        }
        let t = &d.nodes;
        let (p, n) = (t[0], t[1]);
        let dv = x[p] - x[n];
        let control = || {
            c.device(&d.control)?
                .branch
                .ok_or_else(|| format!("{} requires a branch current", d.name))
        };
        if let Some(mesh) = &d.cider {
            let (current, charge) = mesh.load(d, x, c.temp, tnom, &mut y)?;
            y.currents.push(current);
            if let Some(q) = terminals.as_mut().filter(|_| !cider::carrier_control(d)) {
                q.extend([charge, -charge]);
            }
            continue;
        }
        if matches!(k, b'd' | b'q' | b'm' | b'j' | b'z') {
            let local = d.local(x);
            if let Some(limits) = &mut limits {
                let (currents, charges) =
                    semi::limit::stamp(d, index, &local, (c.temp, tnom), limits, &mut y)?;
                y.currents.push(currents[0]);
                for (i, &node) in t.iter().enumerate() {
                    y.f[node] += currents[i];
                    y.q[node] += charges[i];
                }
                continue;
            }
            if ac && k == b'q' {
                semi::phase::stamp(d, &local, c.temp, tnom, &mut y)?;
            }
            let reverse = if !ac && terminals.is_none() && k == b'd' {
                stamp_deep_reverse_diode(d, &local, c.temp, tnom, &mut y)?
            } else {
                None
            };
            let r = if let Some(response) = reverse {
                response
            } else if d.internal > 0 {
                semi::stamp_private(d, &local, c.temp, tnom, ac, &mut y)?
            } else if jac {
                let lin = if ac {
                    semi::linearize_ac(d, &local, c.temp, tnom)?
                } else {
                    semi::linearize(d, &local, c.temp, tnom)?
                };
                for (i, &row) in t.iter().enumerate() {
                    for (j, &col) in t.iter().enumerate() {
                        y.stamp(row, col, lin.g[i][j], lin.c[i][j]);
                    }
                }
                lin.response
            } else {
                semi::evaluate(d, &local, c.temp, tnom)?
            };
            if let Some(q) = terminals.as_mut() {
                q.extend_from_slice(&r.track);
            }
            y.currents.push(r.currents[0]);
            for (i, &node) in t.iter().enumerate() {
                y.f[node] += r.currents[i];
                y.q[node] += r.charges[i];
            }
            continue;
        }
        let expression = match k {
            b'b' if jac => gradients(c, d, x, |j, g| {
                if let Some(i) = d.branch {
                    y.stamp(i, j, -g, 0.)
                } else {
                    y.pair(p, n, j, g, 0.)
                }
            })?,
            b'b' => behavior(c, d, x)?,
            _ => 0.,
        };
        let current = if let Some(i) = d.branch {
            y.pair(p, n, i, 1., 0.);
            y.stamp(i, p, 1., 0.);
            y.stamp(i, n, -1., 0.);
            let drop = match k {
                b'v' => {
                    if let Some(&z) = d.params.get("z0") {
                        y.stamp(i, i, -z, 0.);
                        v + z * x[i]
                    } else {
                        v
                    }
                }
                b'l' => {
                    y.q[i] -= v * x[i];
                    y.stamp(i, i, 0., -v);
                    0.
                }
                b'e' => {
                    y.stamp(i, t[2], -v, 0.);
                    y.stamp(i, t[3], v, 0.);
                    v * (x[t[2]] - x[t[3]])
                }
                b'h' => {
                    let j = control()?;
                    y.stamp(i, j, -v, 0.);
                    v * x[j]
                }
                b'b' => expression,
                _ => return Err(format!("Unsupported branch {}", d.name)),
            };
            y.f[i] += dv - drop;
            x[i]
        } else {
            match k {
                b'r' | b's' | b'w' => {
                    let r = if let (b's' | b'w', Some(limits)) = (k, limits.as_deref_mut()) {
                        let on = limits.held[index].conducts(c, d, x, limits.phase)?;
                        switched(d, on)?
                    } else if let (true, Some(g)) = (ac, passive::ac_conductance(c, d)) {
                        g.recip()
                    } else {
                        resistance(c, d, x)?
                    };
                    y.pair(p, n, p, 1. / r, 0.);
                    y.pair(p, n, n, -1. / r, 0.);
                    dv / r
                }
                b'c' => {
                    y.pair(p, n, p, 0., v);
                    y.pair(p, n, n, 0., -v);
                    y.q[p] += v * dv;
                    y.q[n] -= v * dv;
                    0.
                }
                b'i' => v,
                b'g' => {
                    y.pair(p, n, t[2], v, 0.);
                    y.pair(p, n, t[3], -v, 0.);
                    v * (x[t[2]] - x[t[3]])
                }
                b'f' => {
                    let j = control()?;
                    y.pair(p, n, j, v, 0.);
                    v * x[j]
                }
                b'b' => expression,
                _ => return Err(format!("Unsupported device {}", d.name)),
            }
        };
        y.f[p] += current;
        y.f[n] -= current;
        y.currents.push(current);
    }
    dynamic::load(c, x, &mut y, jac, ac)?;
    // Explicit global shunts participate in the physical equations for every
    // analysis. Temporary Newton regularization is handled separately.
    if c.options.contains_key("rshunt") || c.options.contains_key("cshunt") {
        let g = c.options.get("rshunt").map_or(0., |r| r.recip());
        let cap = c.options.get("cshunt").copied().unwrap_or_default();
        // Deck shunts are inserted before device setup. Applying them to
        // state equations changes the model transfer function.
        for (i, &v) in x.iter().take(c.external_nodes).enumerate().skip(1) {
            y.f[i] += g * v;
            y.q[i] += cap * v;
            y.stamp(i, i, g, cap);
            if let Some(q) = terminals.as_mut().filter(|_| cap != 0.) {
                q.push(cap * v);
            }
        }
    }
    if ac && jac {
        semi::fet::mesa_ac(c, x, &mut y)?;
    }
    c.mixed.load(c, x, limits, &mut y)?;
    y.f[0] = x[0];
    y.q[0] = 0.;
    if let Some(l) = &mut y.jac {
        l.g[0][0] = 1.
    }
    if y.f.iter().chain(&y.q).any(|v| !v.is_finite()) {
        return Err("Non-finite device response".into());
    }
    if let Some(q) = terminals {
        q.extend(
            capacitors(c)
                .map(|(_, d)| passive::single_capacitance(c, d) * (x[d.nodes[0]] - x[d.nodes[1]])),
        );
        // A winding's flux includes its couplings, so it is complete only
        // after every device has been loaded.
        let windings = c.devices.iter().filter(|d| d.name.starts_with('l'));
        q.extend(windings.filter_map(|d| Some(y.q[d.branch?])));
        q.extend(dynamic::integrals(c).map(|row| y.q[row]));
    }
    Ok(y)
}
pub(crate) fn system(c: &Circuit, x: &[f64]) -> Result<Pair, String> {
    let y = load(c, x, false, false, false)?;
    Ok((y.f, y.q))
}
pub(crate) fn currents(c: &Circuit, x: &[f64]) -> Result<Vec<f64>, String> {
    timed!("currents");
    Ok(load(c, x, false, false, false)?.currents)
}
pub(super) fn sparse_linearize(c: &Circuit, x: &[f64]) -> Result<sparse::Stamps, String> {
    load(c, x, true, true, false)?
        .sparse
        .ok_or("Missing sparse Jacobian".into())
}
pub(crate) fn linearize(c: &Circuit, x: &[f64]) -> Result<Linear, String> {
    load(c, x, true, false, false)?
        .jac
        .ok_or("Missing Jacobian".into())
}
/// Small-signal matrix of the AC analyses: resistors with `ac=` use it.
pub(crate) fn linearize_ac(c: &Circuit, x: &[f64]) -> Result<Linear, String> {
    load(c, x, true, false, true)?
        .jac
        .ok_or("Missing AC Jacobian".into())
}
pub(super) fn sparse_ac(c: &Circuit, x: &[f64]) -> Result<sparse::Stamps, String> {
    load(c, x, true, true, true)?
        .sparse
        .ok_or("Missing sparse AC Jacobian".into())
}

/// Solve F + alpha Q + history = 0. Check both the update and the
/// equation residual so a limited step cannot count as convergence.
pub(crate) fn newton(
    c: &Circuit,
    initial: &[f64],
    alpha: f64,
    history: &[f64],
    budget: &mut Budget<'_>,
) -> Result<Vec<f64>, String> {
    iterate(
        c,
        initial,
        alpha,
        history,
        0.,
        if alpha == 0. { "itl1" } else { "itl4" },
        budget,
    )
}

// A floating film only touches its own transistor. Eliminate those
// independent scalar rows before sparse factorization. An ideal grounded
// voltage source fixes its pin, so its large KCL row is needed only to
// recover the source current. Check the complete uncondensed residual and
// fall back to the ordinary pivoting solve on a poor local pivot.
fn soi_delta(
    c: &Circuit,
    rows: &[std::collections::BTreeMap<usize, f64>],
    rhs: &[f64],
    budget: &mut Budget<'_>,
    fill: &mut crate::sparse::Fill,
) -> Result<Option<Vec<f64>>, String> {
    use std::collections::BTreeMap;
    #[derive(Clone, Copy)]
    enum Column {
        Keep(usize),
        Fixed,
        Body,
        Current,
    }
    let mut columns = vec![Column::Keep(0); rows.len()];
    let mut x = vec![0.; rows.len()];
    let mut known = Vec::new();
    let mut count = 0;
    for d in &c.devices {
        match d.name.as_bytes()[0] {
            b'm' if d.internal == 1 && semi::soi_pd(d) => {
                let pin = d.nodes[d.nodes.len() - 1];
                if rows[pin].len() > d.nodes.len() || !rows[pin].contains_key(&pin) {
                    return Ok(None);
                }
                columns[pin] = Column::Body;
                count += 1;
            }
            b'v' if d.branch.is_some() => {
                let branch = d.branch.unwrap();
                if rows[branch].len() == 1 {
                    let (&pin, &slope) = rows[branch].first_key_value().unwrap();
                    if pin == branch
                        || pin == 0
                        || !matches!(columns[pin], Column::Keep(_))
                        || !rows[pin].contains_key(&branch)
                    {
                        return Ok(None);
                    }
                    columns[branch] = Column::Current;
                    columns[pin] = Column::Fixed;
                    x[pin] = rhs[branch] / slope;
                    known.push((pin, branch));
                }
            }
            b'c' | b'r' => (),
            _ => return Ok(None),
        }
    }
    if count == 0 {
        return Ok(None);
    }
    let mut size = 0;
    for column in &mut columns {
        if let Column::Keep(k) = column {
            *k = size;
            size += 1;
        }
    }
    let mut reduced = Vec::with_capacity(size);
    let mut target = Vec::with_capacity(size);
    let mut entries = 0;
    for (i, row) in rows.iter().enumerate() {
        if !matches!(columns[i], Column::Keep(_)) {
            continue;
        }
        let mut r = BTreeMap::<usize, f64>::new();
        let mut b = rhs[i];
        let mut work = row.len() + 1;
        for (&j, &value) in row {
            match columns[j] {
                Column::Keep(k) => *r.entry(k).or_default() += value,
                Column::Fixed => b -= value * x[j],
                Column::Current => return Ok(None),
                Column::Body => {
                    let ratio = value / rows[j][&j];
                    work += rows[j].len();
                    b -= ratio * rhs[j];
                    for (&l, &v) in &rows[j] {
                        if l == j {
                            continue;
                        }
                        match columns[l] {
                            Column::Keep(k) => *r.entry(k).or_default() -= ratio * v,
                            Column::Fixed => b += ratio * v * x[l],
                            _ => return Ok(None),
                        }
                    }
                }
            }
        }
        budget.tick(work)?;
        r.retain(|_, v| *v != 0.);
        entries += r.len();
        if budget.limits.exceeds(entries, sparse::MAX_ENTRIES)
            || !b.is_finite()
            || r.values().any(|v| !v.is_finite())
        {
            return Ok(None);
        }
        reduced.push(r);
        target.push(b);
    }
    let Ok(solved) = fill.attempt(reduced, target, budget, None) else {
        budget.tick(0)?;
        return Ok(None);
    };
    for (i, column) in columns.iter().enumerate() {
        if let Column::Keep(k) = column {
            x[i] = solved[*k];
        }
    }
    let recover = |row: usize, pin: usize, x: &mut [f64]| {
        let mut b = rhs[row];
        for (&j, &v) in &rows[row] {
            if j != pin {
                b -= v * x[j];
            }
        }
        x[pin] = b / rows[row][&pin];
    };
    budget.tick(rows.iter().map(|r| r.len()).sum())?;
    for (i, column) in columns.iter().enumerate() {
        if matches!(column, Column::Body) {
            recover(i, i, &mut x);
        }
    }
    for (row, pin) in known {
        recover(row, pin, &mut x);
    }
    Ok(sparse::verify(rows, rhs, &x).is_ok().then_some(x))
}

// A floating SOI film is a private semiconductor state. In a transient
// Newton update limit its junction voltage against the active source,
// including a source/drain reversal. The channel and back gate are
// insulated, and use the separate 3 V limit of B3SOIPDlimit. Do not
// slow every circuit unknown to the junction's step size.
fn limit_film(d: &Device, x: &[f64], delta: &mut [f64]) -> Option<(f64, bool)> {
    if d.internal != 1 || d.nodes.len() != 5 || semi::soi_pins(d) != Some([4, 1, 0]) {
        return None;
    }
    let [dr, _, so, _, film]: [usize; 5] = d.nodes.as_slice().try_into().ok()?;
    let source = |a: f64, b: f64| {
        if d.model.kind == "pmos" {
            a.max(b)
        } else {
            a.min(b)
        }
    };
    let old = source(x[dr], x[so]);
    let new = source(x[dr] + delta[dr], x[so] + delta[so]);
    let shift = new - old;
    let limited = (delta[film] - shift).abs() > 0.2;
    if limited {
        delta[film] = delta[film].clamp(shift - 0.2, shift + 0.2);
    }
    let largest = d.nodes[..4]
        .iter()
        .map(|&j| delta[j].abs())
        .fold(0., f64::max);
    Some((if largest > 3. { 3. / largest } else { 1. }, limited))
}

// Breakdown and tunneling can grow exponentially in reverse bias.
fn diode_dc_junction(d: &Device) -> Option<(usize, usize)> {
    if d.model.params.keys().any(|key| {
        matches!(
            key.as_str(),
            "bv" | "vb" | "vrb" | "var" | "jtun" | "jtunsw"
        )
    }) {
        return None;
    }
    match (d.nodes.as_slice(), d.internal) {
        ([p, q], 0) | ([_, q, p], 1) => Some((*p, *q)),
        _ => None,
    }
}

// A reverse-biased diode without breakdown or tunneling can need a large
// voltage change to carry current through gmin. Limit entry into forward
// bias and changes within it. The optional series contact is linear.
fn diode_dc_damping((p, q): (usize, usize), x: &[f64], delta: &[f64]) -> f64 {
    let v = x[p] - x[q];
    let dv = delta[p] - delta[q];
    if dv > 0. {
        ((0.25 - v.min(0.)) / dv).min(1.)
    } else if v > 0. && dv < -0.25 {
        -0.25 / dv
    } else {
        1.
    }
}

// Evaluate a reverse junction beyond the ordinary semiconductor voltage
// guard through the existing unrestricted load at the actual node bias.
fn stamp_deep_reverse_diode(
    d: &Device,
    v: &[f64],
    temp: f64,
    tnom: f64,
    y: &mut Load,
) -> Result<Option<semi::Response>, String> {
    if !v.iter().any(|v| v.abs() > 1e6) || !v.iter().all(|v| v.is_finite()) {
        return Ok(None);
    }
    let junction = match v {
        [anode, cathode] | [_, cathode, anode] => anode - cathode,
        _ => return Ok(None),
    };
    if !junction.is_finite() || junction > 0. || diode_dc_junction(d).is_none() {
        return Ok(None);
    }
    let mut limits = semi::limit::Limits {
        phase: semi::limit::Phase::Resume,
        held: vec![semi::limit::Held::default()],
        hfet_ratio: 0.,
        tolerance: (0., 0.),
        rate: 0.,
        history: vec![],
        inputs: vec![],
    };
    let (currents, charges) = semi::limit::stamp(d, 0, v, (temp, tnom), &mut limits, y)?;
    Ok(Some(semi::Response {
        currents,
        track: vec![-charges[1]],
        charges,
        noise: vec![],
        flicker: vec![],
    }))
}

// A temporary conductance to ground can regularize a poorly conditioned
// initial guess. Apply it only to node equations, never branch constraints.
pub(super) fn iterate(
    c: &Circuit,
    initial: &[f64],
    alpha: f64,
    history: &[f64],
    shunt: f64,
    limit: &str,
    budget: &mut Budget<'_>,
) -> Result<Vec<f64>, String> {
    iterate_with_load(c, initial, alpha, history, shunt, limit, budget, None, None)
}

pub(super) fn dc_sweep_continuation(
    c: &Circuit,
    seed: &[f64],
    budget: &mut Budget<'_>,
    order: Option<&mut sparse::Order<f64>>,
    fast: Option<&mut DcSweep>,
) -> Result<Vec<f64>, String> {
    if let Some(fast) = fast {
        if let Some(state) = fast.solve(c, seed, budget)? {
            return Ok(state);
        }
    }
    dc_continuation(c, seed, budget, order)
}

// A DC sweep can reuse the same sparse order between accepted points.
// Keep the continuation tolerance and fallback distinct from transient solves.
pub(super) fn dc_continuation(
    c: &Circuit,
    seed: &[f64],
    budget: &mut Budget<'_>,
    order: Option<&mut sparse::Order<f64>>,
) -> Result<Vec<f64>, String> {
    iterate_with_load(
        c,
        seed,
        0.,
        &vec![0.; c.size()],
        0.,
        "itl2",
        budget,
        None,
        order,
    )
}

// The initial Newton iterate is exactly the last accepted solution. The
// sparse pencil separates G and C, so retries with different timesteps
// need only recombine them. Only voltage source rows depend on time in
// this circuit subset. Rebuild them directly to avoid cancellation.
pub(super) fn transient_newton(
    c: &Circuit,
    initial: &[f64],
    alpha: f64,
    history: &[f64],
    budget: &mut Budget<'_>,
    mut previous: Option<&mut Load>,
    order: Option<&mut sparse::Order<f64>>,
) -> Result<Vec<f64>, String> {
    let limit = if previous.is_none() && alpha == 0. {
        "itl1"
    } else {
        "itl4"
    };
    if let Some(y) = &mut previous {
        for d in &c.devices {
            if let Some(i) = d.branch {
                y.f[i] = initial[d.nodes[0]] - initial[d.nodes[1]] - d.value;
            }
        }
    }
    iterate_with_load(
        c, initial, alpha, history, 0., limit, budget, previous, order,
    )
}

struct NewtonLimits {
    rel: f64,
    abs: f64,
    volt: f64,
    iterations: usize,
}

impl NewtonLimits {
    fn new(c: &Circuit, limit: &str) -> Self {
        let option = |name, default| c.options.get(name).copied().unwrap_or(default);
        Self {
            rel: option("reltol", 1e-8),
            abs: option("abstol", 1e-12),
            volt: option("vntol", 1e-9),
            // ngspice NIiter floors ITL1, ITL2 and ITL4 independently.
            iterations: option(limit, 100.).clamp(100., 1000.) as usize,
        }
    }

    fn residual(&self, i: usize, nodes: usize, value: f64, scale: f64) -> bool {
        value.abs() <= (if i < nodes { self.abs } else { self.volt }) + self.rel * scale
    }

    fn update(&self, i: usize, nodes: usize, x: f64, delta: f64) -> bool {
        delta.abs() <= self.rel * x.abs() + if i < nodes { self.volt } else { self.abs }
    }
}

#[allow(clippy::too_many_arguments)]
fn iterate_with_load(
    c: &Circuit,
    initial: &[f64],
    alpha: f64,
    history: &[f64],
    shunt: f64,
    limit: &str,
    budget: &mut Budget<'_>,
    mut previous: Option<&mut Load>,
    mut order: Option<&mut sparse::Order<f64>>,
) -> Result<Vec<f64>, String> {
    if initial.len() != c.size() || history.len() != c.size() || !alpha.is_finite() {
        return Err("Invalid integration state".into());
    }
    let mut x = initial.to_vec();
    let size = c.size();
    let tol = NewtonLimits::new(c, limit);
    let iterations = tol.iterations;
    let large = sparse::selected(c);
    // Device reductions and shunts need mutable combined rows.
    let stream_stamps = large
        && shunt == 0.
        && !budget.limits.bounded()
        && order.is_some()
        && !c
            .devices
            .iter()
            .any(|d| d.cider.is_some() || semi::soi_pd(d));
    for _ in 0..iterations {
        let work = if large { size } else { size.saturating_pow(3) };
        count!("newton");
        budget.iteration(work + c.devices.len())?;
        let mut fresh;
        let y = if let Some(previous) = previous.take() {
            previous
        } else {
            fresh = load(c, &x, true, large, false)?;
            &mut fresh
        };
        let direct = y.sparse.as_ref().filter(|_| stream_stamps);
        let mut rows = if direct.is_some() {
            None
        } else {
            y.sparse
                .as_ref()
                .map(|m| m.newton_rows(alpha, budget))
                .transpose()?
        };
        let mut rhs = Vec::with_capacity(size);
        let mut residual_ok = true;
        for i in 0..size {
            let mut r = y.f[i] + alpha * y.q[i] + history[i];
            if i > 0 && i < c.nodes.len() && shunt != 0. {
                if let Some(g) = &mut y.jac {
                    g.g[i][i] += shunt;
                }
                if let Some(g) = &mut rows {
                    *g[i].entry(i).or_default() += shunt;
                }
                r += shunt * x[i];
            }
            rhs.push(-r);
            let mut scale = history[i].abs();
            if let Some(l) = &mut y.jac {
                for (j, coeff) in l.g[i].iter_mut().enumerate() {
                    *coeff += alpha * l.c[i][j];
                    scale += (*coeff * x[j]).abs();
                }
            } else if let Some(m) = direct {
                scale = m.newton_scale(i, alpha, &x, scale);
            } else if let Some(g) = &rows {
                for (&j, &coeff) in &g[i] {
                    scale += (coeff * x[j]).abs();
                }
            }
            residual_ok &= tol.residual(i, c.nodes.len(), r, scale);
        }
        #[cfg(feature = "profile")]
        crate::profile::residual(&rhs);
        let mut delta = if let Some(m) = direct {
            match m.replay(|g, c| g + alpha * c, &rhs, budget, order.as_deref_mut())? {
                Some(x) => x,
                None => sparse::Fill::new(c.limits).finish(
                    m.newton_rows(alpha, budget)?,
                    rhs,
                    budget,
                    sparse::Pivot::from_circuit(c),
                    order.as_deref_mut(),
                )?,
            }
        } else if let Some(g) = rows {
            let pivot = sparse::Pivot::from_circuit(c);
            let mut fill = sparse::Fill::new(c.limits);
            if let Some(v) = if pivot.is_none() && c.devices.iter().any(semi::soi_pd) {
                soi_delta(c, &g, &rhs, budget, &mut fill)?
            } else if pivot.is_none() {
                cider::planar_delta(c, &g, &rhs, budget, &mut fill)?
            } else {
                None
            } {
                if let Some(o) = &mut order {
                    o.clear();
                }
                v
            } else {
                fill.finish(g, rhs, budget, pivot, order.as_deref_mut())?
            }
        } else {
            let jac = y.jac.take().ok_or("Missing Jacobian")?;
            matrix::real_in(&jac.g, &rhs, budget)?
        };
        let update_ok = delta
            .iter()
            .enumerate()
            .all(|(i, &v)| tol.update(i, c.nodes.len(), x[i], v));
        if residual_ok && update_ok && alpha != 0. {
            let analog_rel = c.options.get("reltol").copied().unwrap_or(1e-3);
            residual_ok = analog::converged(c, &x, &delta, analog_rel, tol.abs);
        }
        // Limit changes across nonlinear junctions, not the common mode.
        let mut factor = c.mixed.damping(c.time, &x, &delta);
        for d in &c.devices {
            if let Some(a) = &d.analog {
                factor = factor.min(a.damping(&x, &delta));
            }
            if matches!(d.name.as_bytes()[0], b'd' | b'q' | b'j' | b'z' | b'm') {
                if let Some(mesh) = &d.cider {
                    factor = factor.min(mesh.damping(d, &x, &delta));
                    continue;
                }
                if alpha != 0. {
                    if let Some((limit, clipped)) = limit_film(d, &x, &mut delta) {
                        factor = factor.min(limit);
                        residual_ok &= !clipped && limit == 1.;
                        continue;
                    }
                }
                if alpha == 0. && d.name.starts_with('d') {
                    if let Some(junction) = diode_dc_junction(d) {
                        factor = factor.min(diode_dc_damping(junction, &x, &delta));
                        continue;
                    }
                }
                let heated = semi::vdmos::heated(d);
                let vbic_temp = d.name.starts_with('q')
                    && matches!(d.model.params.get("level"), Some(4. | 9.))
                    && d.nodes.len() - d.internal == 5;
                for (local, &node) in d.nodes.iter().enumerate().skip(1) {
                    if (heated && (3..7).contains(&local)) || (vbic_temp && local == 4) {
                        // Limit thermal steps independently of electrical bias.
                        // The VDMOS ambient source and branch are linear.
                        if local <= 4 && delta[node].abs() > 10. {
                            factor = factor.min(10. / delta[node].abs());
                        }
                        continue;
                    }
                    let dv = (delta[d.nodes[0]] - delta[node]).abs();
                    if dv > 0.25 {
                        factor = factor.min(0.25 / dv)
                    }
                }
            }
        }
        for (v, dv) in x.iter_mut().zip(delta) {
            *v += factor * dv;
            if !v.is_finite() {
                return Err("Non-finite Newton update".into());
            }
        }
        if residual_ok && update_ok {
            return Ok(x);
        }
    }
    Err(format!(
        "Newton iteration did not converge after {iterations} iterations"
    ))
}
/// The operating point. When no method finds one, the end of a short transient
/// takes its place, as in ngspice.
pub(crate) fn solve(c: &Circuit, budget: &mut Budget<'_>) -> Result<Vec<f64>, String> {
    located(c, budget, BiasMode::Fast).map_err(|e| budget.numerical(e))
}

/// Sensitivity differentiates device residuals at this point, where even a
/// roundoff-sized voltage drop from the resistive fast path affects a partial.
pub(crate) fn sensitivity_bias(c: &Circuit, budget: &mut Budget<'_>) -> Result<Vec<f64>, String> {
    located(c, budget, BiasMode::General).map_err(|e| budget.numerical(e))
}

/// The operating point that a transient starts from, with the errors that
/// ngspice leaves in it.
pub(super) fn starting_point(c: &Circuit, budget: &mut Budget<'_>) -> Result<Vec<f64>, String> {
    located(c, budget, BiasMode::Transient).map_err(|e| budget.numerical(e))
}

enum BiasMode {
    Fast,
    General,
    Transient,
}

fn located(c: &Circuit, budget: &mut Budget<'_>, mode: BiasMode) -> Result<Vec<f64>, String> {
    budget.phase(crate::Phase::Bias)?;
    timed!("bias");
    if matches!(mode, BiasMode::Fast) {
        if let Some(x) = resistive::solve(c, budget)? {
            return Ok(x);
        }
    }
    let zero = vec![0.; c.size()];
    let mut start = zero.clone();
    match operating::search(c, budget)? {
        operating::Found::Point(x) if matches!(mode, BiasMode::Transient) => return Ok(x),
        operating::Found::Point(x) => {
            if let Ok(x) = newton(c, &x, 0., &zero, budget) {
                return Ok(x);
            }
        }
        operating::Found::Nothing(x) => start = x,
        operating::Found::Uncovered => {}
    }
    budget.tick(1)?;
    continued(c, budget).or_else(|e| {
        budget.tick(1)?;
        let settled = operating::settle(c, start, budget);
        // An exhausted budget is the reason to report, not the first failure.
        budget.tick(1)?;
        let x = settled.map_err(|_| e)?;
        // Without the last bits of settling, where the result is stationary.
        let close = |(a, b): (&f64, &f64)| (a - b).abs() <= 1e-3 * a.abs().max(b.abs()) + 1e-6;
        let exact = newton(c, &x, 0., &zero, budget);
        budget.poll()?;
        Ok(match exact {
            Ok(exact) if exact.iter().zip(&x).all(close) => exact,
            _ => x,
        })
    })
}

/// Newton iteration with this solver's own continuation.
fn continued(c: &Circuit, budget: &mut Budget<'_>) -> Result<Vec<f64>, String> {
    let zero = vec![0.; c.size()];
    let mut x = zero.clone();
    for (name, &v) in &c.nodeset {
        x[c.node(name)?] = v;
    }
    match newton(c, &x, 0., &zero, budget) {
        Ok(x) => return Ok(x),
        Err(e)
            if !c.devices.iter().any(|d| {
                matches!(
                    d.name.as_bytes()[0],
                    b'd' | b'q' | b'j' | b'z' | b'm' | b'b' | b's' | b'w' | b'a'
                )
            }) =>
        {
            return Err(e)
        }
        Err(_) => {}
    }
    budget.tick(1)?;
    // A behavioural expression may have no derivative at the zero guess
    // (for example ln(v(in))). Retry from known ideal source voltages
    // without extending the expression domain or changing the circuit.
    if c.devices.iter().any(|d| d.name.starts_with('b')) {
        let mut guess = x.clone();
        for d in &c.devices {
            if d.name.starts_with('v') && !d.params.contains_key("z0") {
                match d.nodes[..] {
                    [p, 0] => guess[p] = d.value,
                    [0, n] => guess[n] = -d.value,
                    _ => {}
                }
            }
        }
        if guess != x {
            if let Ok(point) = newton(c, &guess, 0., &zero, budget) {
                return Ok(point);
            }
            budget.tick(1)?;
        }
    }
    // Descend by decades, reusing each converged bias. Never publish the
    // perturbed result, even on the last step of a nearly floating network.
    // A decade step can cross an entire nonlinear transition in a
    // feedback loop. Retry from the last accepted point at an intermediate
    // log conductance, then grow the step after each successful solve.
    for start in [1e-3_f64, 1.] {
        let Ok(mut trial) = iterate(c, &x, 0., &zero, start, "itl1", budget) else {
            budget.tick(1)?;
            continue;
        };
        let mut g = start;
        let mut decades = 1_f64;
        for _ in 0..128 {
            let shunt = if g <= 1e-12 {
                0.
            } else {
                g * 10f64.powf(-decades)
            };
            match iterate(c, &trial, 0., &zero, shunt, "itl1", budget) {
                Ok(next) if shunt == 0. => return Ok(next),
                Ok(next) => {
                    trial = next;
                    g = shunt;
                    decades = (1.5 * decades).min(1.);
                }
                Err(_) => {
                    budget.tick(1)?;
                    if shunt == 0. || decades < 1e-4 {
                        break;
                    }
                    decades *= 0.5;
                }
            }
        }
    }
    // Continuation never returns a scaled solution. The last solve uses
    // the original supply levels and unmodified equations.
    let mut ramp = c.clone();
    let mut level = 0_f64;
    let mut step = 0.05_f64;
    while level < 1. {
        let next = (level + step).min(1.);
        for (d, orig) in ramp.devices.iter_mut().zip(&c.devices) {
            if d.name.starts_with(['v', 'i']) {
                d.value = orig.value * next
            }
        }
        match newton(&ramp, &x, 0., &zero, budget) {
            Ok(state) => {
                x = state;
                level = next;
                step *= 1.6
            }
            Err(_) if step > 1e-6 => {
                budget.tick(1)?;
                step *= 0.5;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(x)
}
pub(super) fn resistance(c: &Circuit, d: &Device, x: &[f64]) -> Result<f64, String> {
    if d.name.starts_with('r') {
        if d.value == 0. {
            return Err(format!("Invalid resistance on {}", d.name));
        }
        Ok(d.value)
    } else {
        switched(d, switch::state(c, d, x)?.conducting())
    }
}

/// Resistance of a switch.
fn switched(d: &Device, on: bool) -> Result<f64, String> {
    let (name, default) = if on { ("ron", 1.) } else { ("roff", 1e12) };
    positive(d, d.model.params.get(name).copied().unwrap_or(default))
}

fn positive(d: &Device, r: f64) -> Result<f64, String> {
    if r <= 0. {
        return Err(format!("Invalid resistance on {}", d.name));
    }
    Ok(r)
}

#[cfg(test)]
mod soi_tests {
    use super::*;
    #[test]
    fn failed_film_reduction_allows_full_solve() {
        let deck = "SOI\nm1 d g 0 0 mm w=4u l=0.5u\nr1 b 0 1k\nr2 s 0 1k\n.model mm nmos(level=57)\n.op\n.end";
        let flag = AtomicBool::new(false);
        let mut b = new_budget(&flag);
        b.context.running = true;
        let mut c = parse::parse(
            &expand::expand(deck, &mut b, None).unwrap(),
            crate::Limits::Bounded,
        )
        .unwrap();
        c.allocate_internal_nodes().unwrap();
        let (mut rows, mut rhs) = sparse::tests::fill_case();
        rows.push(sparse::Row::from([(5, 1.)]));
        rhs.push(0.);
        let mut fill = sparse::Fill::limited(9);
        assert!(soi_delta(&c, &rows, &rhs, &mut b, &mut fill)
            .unwrap()
            .is_none());
        assert!(fill.overflowed());
        b.poll().unwrap();
    }

    #[test]
    fn exhausted_settle_polish_cannot_return_the_settled_state() {
        let deck = "floating\ni1 a 0 1m\nc1 a 0 1u\n.op\n.end";
        let flag = AtomicBool::new(false);
        let mut b = new_budget(&flag);
        let c = parse::parse(
            &expand::expand(deck, &mut b, None).unwrap(),
            crate::Limits::Bounded,
        )
        .unwrap();
        let before = b.work;
        located(&c, &mut b, BiasMode::Fast).unwrap();
        assert!(!b.notes.is_empty());
        assert_eq!(b.context.progress.time, None);
        // The last work charge belongs to the optional Newton polish.
        let mut limited = new_budget(&flag);
        limited.context.running = true;
        limited.work = before - b.work - 1;
        assert_eq!(
            located(&c, &mut limited, BiasMode::Fast).unwrap_err(),
            WORK_LIMIT
        );
        assert!(!limited.notes.is_empty());
    }

    #[test]
    fn private_film_limiting_follows_the_active_source_only() {
        let cancel = AtomicBool::new(false);
        let mut budget = new_budget(&cancel);
        for (kind, sign) in [("nmos", 1.), ("pmos", -1.)] {
            let deck =
                format!("SOI\nm1 d g 0 0 mm w=4u l=0.5u\n.model mm {kind}(level=57)\n.op\n.end");
            let mut c = parse::parse(
                &expand::expand(&deck, &mut budget, None).unwrap(),
                crate::Limits::Bounded,
            )
            .unwrap();
            c.allocate_internal_nodes().unwrap();
            let d = &c.devices[0];
            let [dr, gate, _, _, film]: [usize; 5] = d.nodes.as_slice().try_into().unwrap();
            let mut x = vec![0.; c.size()];
            x[dr] = 0.15 * sign;
            let mut delta = vec![0.; c.size()];
            delta[gate] = sign;
            delta[dr] = -0.55 * sign;
            delta[film] = 0.35 * sign;
            assert_eq!(limit_film(d, &x, &mut delta), Some((1., true)));
            assert_eq!(delta[gate], sign);
            assert!((delta[film] + sign * 0.2).abs() < 1e-15);
            delta[film] = -0.4 * sign;
            delta[gate] = 6. * sign;
            assert_eq!(limit_film(d, &x, &mut delta), Some((0.5, false)));
        }
    }

    #[test]
    fn sparse_film_elimination_recovers_supply_currents_and_body_nodes() {
        let deck = "SOI pair\nvs dd 0 2\nvg g 0 0.5\nr out 0 10k\nmp out g dd 0 pp w=10u l=0.5u\nmn out g 0 0 nn w=4u l=0.5u\n.model nn nmos(level=57)\n.model pp pmos(level=57)\n.op\n.end";
        let cancel = AtomicBool::new(false);
        let mut budget = new_budget(&cancel);
        let mut c = parse::parse(
            &expand::expand(deck, &mut budget, None).unwrap(),
            crate::Limits::Bounded,
        )
        .unwrap();
        c.allocate_internal_nodes().unwrap();
        let mut x = vec![0.; c.size()];
        x[c.node("g").unwrap()] = 0.5;
        x[c.node("dd").unwrap()] = 2.;
        // Start the p-channel film at its source potential.
        let p = c.devices.iter().find(|d| d.name == "mp").unwrap();
        x[*p.nodes.last().unwrap()] = 2.;
        for output in [0.05, 1., 1.95] {
            x[c.node("out").unwrap()] = output;
            let pencil = sparse_linearize(&c, &x).unwrap();
            for alpha in [0., 1e11, 1e14] {
                let rows = pencil.transient(alpha).unwrap();
                let target: Vec<_> = (0..x.len()).map(|i| 1e-6 * i as f64).collect();
                let rhs: Vec<_> = rows
                    .iter()
                    .map(|r| r.iter().map(|(j, v)| target[*j] * v).sum())
                    .collect();
                let actual = soi_delta(
                    &c,
                    &rows,
                    &rhs,
                    &mut budget,
                    &mut sparse::Fill::new(Limits::Bounded),
                )
                .unwrap()
                .unwrap();
                sparse::verify(&rows, &rhs, &actual).unwrap();
                for (&a, &b) in actual.iter().zip(&target) {
                    assert!((a - b).abs() < 1e-11, "{a} vs {b}");
                }
            }
        }
    }
}
