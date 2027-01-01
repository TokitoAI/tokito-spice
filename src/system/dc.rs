//! Repeated DC Newton solves for passive nodal networks with fixed topology.
use super::*;

const MAX_BAND: usize = 16;
// Keep time between cancellation polls bounded even for a very large
// number of parallel devices on the same few nodes.
const POLL_INTERVAL: usize = 256;

pub(crate) struct DcSweep {
    resistors: Vec<(usize, usize, f64)>,
    currents: Vec<(usize, usize, usize)>,
    voltages: Vec<(usize, usize, usize, f64)>,
    diodes: Vec<Junction>,
    local: Load,
    rows: Vec<Vec<(usize, usize)>>,
    base: Vec<f64>,
    g: Vec<f64>,
    residual: Vec<f64>,
    charge: Vec<f64>,
    delta: Vec<f64>,
    band: Band,
    iteration_work: usize,
    prediction: Option<Prediction>,
    failed: bool,
}

// Each plan sees successive points of one uniformly spaced source sweep.
// The extrapolation is only a starting guess. The ordinary tolerance checks
// still decide whether Newton accepts the resulting point.
struct Prediction {
    last: Vec<f64>,
    older: Vec<f64>,
    steps: usize,
}

impl Prediction {
    fn guess(&self, seed: &[f64]) -> Option<Vec<f64>> {
        if self.steps == 0 {
            return None;
        }
        let second_order = self.steps >= 2;
        Some(
            seed.iter()
                .zip(&self.last)
                .zip(&self.older)
                .map(|((&v, &last), &older)| {
                    let curvature = if second_order { last - older } else { 0. };
                    v + last + curvature
                })
                .collect(),
        )
    }

    fn accept(&mut self, seed: &[f64], result: &[f64]) {
        std::mem::swap(&mut self.last, &mut self.older);
        for (d, (&before, &after)) in self.last.iter_mut().zip(seed.iter().zip(result)) {
            *d = after - before;
        }
        self.steps = (self.steps + 1).min(2);
    }
}

struct Junction {
    device: Device,
    nodes: [usize; 3],
    ends: (usize, usize),
    slots: [Option<usize>; 4],
    forward: Option<ForwardJunction>,
    dc_junction: Option<(usize, usize)>,
}

// For a Shockley junction, one reverse-asymptote load gives its saturation
// current and its slope at zero gives I_s / (n V_T). Recover those invariant
// coefficients through the model evaluator so temperature, area and
// multiplicity have the same preprocessing as the ordinary DC load.
struct ForwardJunction {
    sat: f64,
    thermal: f64,
    gmin: f64,
}

impl ForwardJunction {
    fn new(device: &Device, temp: f64, tnom: f64, local: &mut Load) -> Option<Self> {
        // Other cards can add charge, injection, tunneling, recombination,
        // a sidewall junction or breakdown. Leave those to the full evaluator.
        if !device.model.params.keys().all(|key| {
            matches!(
                key.as_str(),
                "level"
                    | "is"
                    | "js"
                    | "n"
                    | "rs"
                    | "trs"
                    | "trs1"
                    | "trs2"
                    | "tnom"
                    | "tref"
                    | "tlev"
                    | "eg"
                    | "gap1"
                    | "gap2"
                    | "xti"
                    | "area"
                    | "pj"
                    | "kf"
                    | "af"
            )
        }) {
            return None;
        }
        let mut bare = device.clone();
        bare.gmin = 0.;
        let mut evaluate = |v: f64| {
            // The series contact and the junction anode have the same voltage.
            let n = bare.nodes.len();
            clear_local(local);
            let r = semi::stamp_private(&bare, &[v, 0., v][..n], temp, tnom, false, local).ok()?;
            Some((-r.currents[1], local.jac.as_ref()?.g[2][2]))
        };
        let (reverse, _) = evaluate(-1e6)?;
        let sat = -reverse;
        let (_, slope) = evaluate(0.)?;
        let thermal = sat / slope;
        // At this ratio the reverse cubic is below floating-point resolution.
        // A hotter or unusually high-emission junction can still use the full
        // model without relying on the asymptote probe.
        if !(sat.is_normal()
            && slope.is_normal()
            && sat > 0.
            && slope > 0.
            && thermal > 0.
            && thermal <= 1.)
        {
            return None;
        }
        // Validate the recovered equation at a forward bias away from zero.
        let (i, g) = evaluate(thermal)?;
        let expected_i = sat * (std::f64::consts::E - 1.);
        let expected_g = std::f64::consts::E * slope;
        let agrees = |value: f64, expected: f64| {
            value.is_finite()
                && expected.is_finite()
                && (value - expected).abs() <= 32. * f64::EPSILON * expected
        };
        (agrees(i, expected_i) && agrees(g, expected_g)).then_some(Self {
            sat,
            thermal,
            gmin: device.gmin.max(0.),
        })
    }

    fn eval(&self, v: &[f64; 3]) -> Option<(f64, f64)> {
        let normalized = (v[2] - v[1]) / self.thermal;
        if !(0. ..=64.).contains(&normalized) || v.iter().any(|v| v.abs() > 1e6) {
            return None;
        }
        let e = normalized.exp();
        let current = self.sat * (e - 1.) + (v[2] - v[1]) * self.gmin;
        let slope = self.sat * (e / self.thermal) + self.gmin;
        (current.is_finite() && slope.is_finite()).then_some((current, slope))
    }
}

fn terminals(p: usize, n: usize) -> [(usize, usize, f64); 4] {
    [(p, p, 1.), (p, n, -1.), (n, p, -1.), (n, n, 1.)]
}

fn add_pair(values: &mut [f64], p: usize, n: usize, value: f64) {
    values[p] += value;
    values[n] -= value;
}

impl DcSweep {
    pub(crate) fn new(c: &Circuit, budget: &mut Budget<'_>) -> Result<Option<Self>, String> {
        if budget.limits.bounded()
            || c.limits.bounded()
            || c.size() > sparse::MAX_SIZE
            || c.mixed.active()
            || !c.dynamic.is_empty()
            || shunted(c)
            || sparse::Pivot::from_circuit(c).is_some()
        {
            return Ok(None);
        }

        let size = c.size();
        let n = c.nodes.len();
        let temp = c.temp;
        let tnom = c.options.get("tnom").copied().unwrap_or(27.);
        let mut local = Load {
            sparse: None,
            f: vec![],
            q: vec![],
            currents: vec![],
            jac: Some(Linear {
                g: vec![vec![0.; 4]; 4],
                c: vec![vec![0.; 4]; 4],
                lines: vec![],
                lossy: vec![],
                coupled: vec![],
                hfet: vec![],
                xfer: vec![],
            }),
        };
        let mut resistors = Vec::new();
        let mut currents = Vec::new();
        let mut voltages = Vec::new();
        let mut diodes = Vec::new();
        let mut fixed = vec![false; size];
        fixed[0] = true;
        for (idx, d) in c.devices.iter().enumerate() {
            if idx % POLL_INTERVAL == 0 {
                budget.poll()?;
            }
            if d.analog.is_some() || d.cider.is_some() || d.initial.is_some() {
                return Ok(None);
            }
            let Some(&[p, q]) = d.nodes.first_chunk::<2>() else {
                return Ok(None);
            };
            match d.name.as_bytes()[0] {
                b'r' if d.value > 0. && d.value.recip().is_finite() => {
                    if p != q {
                        resistors.push((p, q, d.value.recip()));
                    }
                }
                b'i' => currents.push((idx, p, q)),
                b'v' if !d.params.contains_key("z0") && (p == 0) != (q == 0) => {
                    let Some(branch) = d.branch else {
                        return Ok(None);
                    };
                    let (node, sign) = if q == 0 { (p, 1.) } else { (q, -1.) };
                    if fixed[node] {
                        return Ok(None);
                    }
                    fixed[node] = true;
                    fixed[branch] = true;
                    voltages.push((idx, node, branch, sign));
                }
                b'd' if matches!((d.nodes.len(), d.internal), (2, 0) | (3, 1)) => {
                    // The classical evaluator owns the diode equations. Give it
                    // a small local Jacobian with non-grounded, distinct pins.
                    let mut device = d.clone();
                    device.nodes = (1..=d.nodes.len()).collect();
                    clear_local(&mut local);
                    if semi::stamp_private(
                        &device,
                        &[0.; 3][..d.nodes.len()],
                        temp,
                        tnom,
                        false,
                        &mut local,
                    )
                    .is_err()
                    {
                        return Ok(None);
                    }
                    let ap = if d.internal == 1 {
                        let ap = d.nodes[2];
                        let g = local.jac.as_ref().unwrap().g[1][1];
                        if !g.is_finite() || g <= 0. {
                            return Ok(None);
                        }
                        resistors.push((p, ap, g));
                        ap
                    } else {
                        p
                    };
                    let forward = c
                        .options
                        .get("reltol")
                        .is_none_or(|&rel| rel >= 1e-12)
                        .then(|| ForwardJunction::new(&device, temp, tnom, &mut local))
                        .flatten();
                    diodes.push(Junction {
                        device,
                        nodes: [p, q, ap],
                        ends: (ap, q),
                        slots: [None; 4],
                        forward,
                        dc_junction: diode_dc_junction(d),
                    });
                }
                _ => return Ok(None),
            }
        }

        let mut pattern = vec![sparse::Row::new(); size];
        pattern[0].insert(0, 1.);
        for chunk in resistors.chunks(POLL_INTERVAL) {
            budget.poll()?;
            for &(p, q, g) in chunk {
                for (i, j, sign) in terminals(p, q) {
                    if i != 0 && j != 0 {
                        *pattern[i].entry(j).or_default() += sign * g;
                    }
                }
            }
        }
        for &(_, node, branch, sign) in &voltages {
            pattern[node].insert(branch, sign);
            pattern[branch].insert(node, sign);
        }
        for chunk in diodes.chunks(POLL_INTERVAL) {
            budget.poll()?;
            for Junction { ends: (p, q), .. } in chunk {
                for (i, j, _) in terminals(*p, *q) {
                    if i != 0 && j != 0 {
                        pattern[i].entry(j).or_default();
                    }
                }
            }
        }
        let Some(band) = Band::new(&pattern, &fixed, n) else {
            return Ok(None);
        };
        let mut base = Vec::new();
        let rows: Vec<Vec<_>> = pattern
            .iter()
            .map(|row| {
                row.iter()
                    .map(|(&col, &g)| {
                        let k = base.len();
                        base.push(g);
                        (col, k)
                    })
                    .collect()
            })
            .collect();
        for (idx, diode) in diodes.iter_mut().enumerate() {
            if idx % POLL_INTERVAL == 0 {
                budget.poll()?;
            }
            diode.slots = terminals(diode.ends.0, diode.ends.1).map(|(i, j, _)| {
                if i == 0 || j == 0 {
                    return None;
                }
                rows[i]
                    .binary_search_by_key(&j, |&(col, _)| col)
                    .ok()
                    .map(|k| rows[i][k].1)
            });
        }
        let work = if sparse::selected(c) {
            size
        } else {
            size.saturating_pow(3)
        };
        // Simple diode laws and positive resistors are monotone, so a
        // different guess cannot change the solution branch.
        let prediction = diodes
            .iter()
            .all(|d| d.forward.is_some())
            .then(|| Prediction {
                last: vec![0.; size],
                older: vec![0.; size],
                steps: 0,
            });
        budget.poll()?;
        Ok(Some(Self {
            resistors,
            currents,
            voltages,
            diodes,
            local,
            rows,
            g: base.clone(),
            base,
            residual: vec![0.; size],
            charge: vec![0.; size],
            delta: vec![0.; size],
            band,
            iteration_work: work + c.devices.len(),
            prediction,
            failed: false,
        }))
    }

    pub(crate) fn zero_bias(
        &mut self,
        c: &Circuit,
        budget: &mut Budget<'_>,
    ) -> Result<Option<Vec<f64>>, String> {
        if !c.ic.is_empty()
            || !c.nodeset.is_empty()
            || self.diodes.iter().any(|d| d.forward.is_none())
            || self
                .voltages
                .iter()
                .any(|&(i, ..)| c.devices[i].value != 0.)
            || self
                .currents
                .iter()
                .any(|&(i, ..)| c.devices[i].value != 0.)
        {
            return Ok(None);
        }
        budget.phase(Phase::Bias)?;
        timed!("bias");
        // A passive circuit with zero excitation can accept the origin only
        // after both Newton convergence checks and the full linear check.
        let result = self.solve_with_limit(c, &vec![0.; self.rows.len()], "itl1", budget)?;
        self.failed = result.is_none();
        Ok(result)
    }

    pub(super) fn solve(
        &mut self,
        c: &Circuit,
        seed: &[f64],
        budget: &mut Budget<'_>,
    ) -> Result<Option<Vec<f64>>, String> {
        if self.failed || shunted(c) {
            return Ok(None);
        }
        let guess = self.prediction.as_ref().and_then(|p| p.guess(seed));
        let mut result = None;
        if let Some(guess) = guess {
            result = self.solve_with_limit(c, &guess, "itl2", budget)?;
        }
        if result.is_none() {
            result = self.solve_with_limit(c, seed, "itl2", budget)?;
        }
        if let (Some(prediction), Some(x)) = (&mut self.prediction, &result) {
            prediction.accept(seed, x);
        }
        self.failed = result.is_none();
        Ok(result)
    }

    fn solve_with_limit(
        &mut self,
        c: &Circuit,
        seed: &[f64],
        limit: &str,
        budget: &mut Budget<'_>,
    ) -> Result<Option<Vec<f64>>, String> {
        if self.failed || shunted(c) {
            return Ok(None);
        }
        let mut x = seed.to_vec();
        let tol = NewtonLimits::new(c, limit);
        let n = c.nodes.len();
        let tnom = c.options.get("tnom").copied().unwrap_or(27.);
        for _ in 0..tol.iterations {
            count!("newton");
            budget.iteration(self.iteration_work)?;
            {
                timed!("stamp");
                if !self.load(c, &x, tnom, budget)? {
                    break;
                }
            }
            #[cfg(feature = "profile")]
            crate::profile::residual(&self.residual.iter().map(|v| -v).collect::<Vec<_>>());
            let residual_at = |i: usize| {
                let scale: f64 = self.rows[i]
                    .iter()
                    .map(|&(j, k)| (self.g[k] * x[j]).abs())
                    .sum();
                tol.residual(i, n, self.residual[i], scale)
            };
            let residual_ok = self
                .voltages
                .iter()
                .all(|&(_, _, branch, _)| residual_at(branch))
                && (0..n).all(residual_at);
            if !self.correction(n) {
                break;
            }
            let update_ok = x
                .iter()
                .zip(&self.delta)
                .enumerate()
                .all(|(i, (&v, &dv))| tol.update(i, n, v, dv));
            let mut factor: f64 = 1.;
            for d in &self.diodes {
                if let Some(junction) = d.dc_junction {
                    factor = factor.min(diode_dc_damping(junction, &x, &self.delta));
                    continue;
                }
                for &node in &d.nodes[1..d.device.nodes.len()] {
                    let dv = (self.delta[d.nodes[0]] - self.delta[node]).abs();
                    if dv > 0.25 {
                        factor = factor.min(0.25 / dv);
                    }
                }
            }
            for (v, &dv) in x.iter_mut().zip(&self.delta) {
                *v += factor * dv;
            }
            if x.iter().any(|v| !v.is_finite()) {
                break;
            }
            if residual_ok && update_ok {
                budget.poll()?;
                return Ok(Some(x));
            }
        }
        budget.poll()?;
        Ok(None)
    }

    fn load(
        &mut self,
        c: &Circuit,
        x: &[f64],
        tnom: f64,
        budget: &mut Budget<'_>,
    ) -> Result<bool, String> {
        self.residual.fill(0.);
        self.charge.fill(0.);
        self.g.copy_from_slice(&self.base);
        for chunk in self.resistors.chunks(POLL_INTERVAL) {
            budget.poll()?;
            for &(p, q, g) in chunk {
                add_pair(&mut self.residual, p, q, g * (x[p] - x[q]));
            }
        }
        for chunk in self.currents.chunks(POLL_INTERVAL) {
            budget.poll()?;
            for &(idx, p, q) in chunk {
                add_pair(&mut self.residual, p, q, c.devices[idx].value);
            }
        }
        for &(idx, node, branch, sign) in &self.voltages {
            self.residual[node] += sign * x[branch];
            self.residual[branch] = sign * (x[node] - x[0]) - c.devices[idx].value;
        }
        for (idx, d) in self.diodes.iter().enumerate() {
            if idx % POLL_INTERVAL == 0 {
                budget.poll()?;
            }
            let v = d.nodes.map(|i| x[i]);
            let (current, charge, g) =
                if let Some((i, g)) = d.forward.as_ref().and_then(|law| law.eval(&v)) {
                    (i, 0., g)
                } else {
                    clear_local(&mut self.local);
                    let v = &v[..d.device.nodes.len()];
                    let Ok(reverse) =
                        stamp_deep_reverse_diode(&d.device, v, c.temp, tnom, &mut self.local)
                    else {
                        return Ok(false);
                    };
                    let response = if let Some(response) = reverse {
                        response
                    } else {
                        let Ok(r) =
                            semi::stamp_private(&d.device, v, c.temp, tnom, false, &mut self.local)
                        else {
                            return Ok(false);
                        };
                        r
                    };
                    (
                        -response.currents[1],
                        -response.charges[1],
                        self.local.jac.as_ref().unwrap().g[2][2],
                    )
                };
            let (p, q) = d.ends;
            if p == q {
                continue;
            }
            add_pair(&mut self.residual, p, q, current);
            add_pair(&mut self.charge, p, q, charge);
            if !g.is_finite() || g < 0. {
                return Ok(false);
            }
            for (slot, sign) in d.slots.iter().zip([1., -1., -1., 1.]) {
                if let Some(slot) = *slot {
                    self.g[slot] += sign * g;
                }
            }
        }
        self.residual[0] = x[0];
        self.charge[0] = 0.;
        Ok(self
            .residual
            .iter()
            .chain(&self.charge)
            .all(|v| v.is_finite()))
    }

    fn correction(&mut self, n: usize) -> bool {
        self.delta[0] = -self.residual[0];
        for &(_, node, branch, sign) in &self.voltages {
            self.delta[node] = -self.residual[branch] * sign;
        }
        let band = &mut self.band;
        band.a.fill(0.);
        for (row, &i) in band.free.iter().enumerate() {
            let mut rhs = -self.residual[i];
            for &(j, k) in &self.rows[i] {
                let col = band.order[j];
                if col == usize::MAX {
                    rhs -= self.g[k] * self.delta[j];
                } else if col <= row {
                    band.a[row * band.stride + (row - col)] = self.g[k];
                }
            }
            band.rhs[row] = rhs;
        }
        if !band.solve() {
            return false;
        }
        for (&i, &v) in band.free.iter().zip(&band.rhs) {
            self.delta[i] = v;
        }
        // With the constrained voltages known, each source current follows
        // from the KCL row at that source's non-ground pin.
        for &(_, node, branch, sign) in &self.voltages {
            let mut rhs = -self.residual[node];
            for &(j, k) in &self.rows[node] {
                if j < n {
                    rhs -= self.g[k] * self.delta[j];
                }
            }
            self.delta[branch] = rhs * sign;
        }
        self.rows.iter().enumerate().all(|(i, row)| {
            let mut error = self.residual[i];
            let mut scale = error.abs();
            for &(j, k) in row {
                let term = self.g[k] * self.delta[j];
                error += term;
                scale += term.abs();
            }
            error.is_finite() && scale.is_finite() && error.abs() <= 1e-10 * scale
        })
    }
}

fn clear_local(load: &mut Load) {
    let l = load.jac.as_mut().unwrap();
    l.g.iter_mut().chain(&mut l.c).for_each(|row| row.fill(0.));
}

fn shunted(c: &Circuit) -> bool {
    c.options.contains_key("rshunt") || c.options.contains_key("cshunt")
}

struct Band {
    free: Vec<usize>,
    order: Vec<usize>,
    stride: usize,
    a: Vec<f64>,
    rhs: Vec<f64>,
    inverse_row_sums: Vec<f64>,
}

impl Band {
    fn new(pattern: &[sparse::Row<f64>], fixed: &[bool], n: usize) -> Option<Self> {
        let mut free = Vec::new();
        let mut order = vec![usize::MAX; fixed.len()];
        // Breadth-first numbering keeps the band narrow when device or node
        // declaration order scatters adjacent nodes. Each component is local.
        let mut degree: Vec<_> = (1..n)
            .filter(|&i| !fixed[i])
            .map(|i| (pattern[i].keys().filter(|&&j| !fixed[j]).count(), i))
            .collect();
        degree.sort_unstable();
        let mut head = 0;
        for (_, root) in degree {
            if order[root] != usize::MAX {
                continue;
            }
            order[root] = free.len();
            free.push(root);
            while head < free.len() {
                let i = free[head];
                head += 1;
                for &j in pattern[i].keys() {
                    if !fixed[j] && order[j] == usize::MAX {
                        order[j] = free.len();
                        free.push(j);
                    }
                }
            }
        }
        let mut width = 0;
        for &i in &free {
            for &j in pattern[i].keys() {
                if !fixed[j] {
                    width = width.max(order[i].abs_diff(order[j]));
                }
            }
        }
        if width > MAX_BAND {
            return None;
        }
        let stride = width + 1;
        let len = free.len();
        Some(Self {
            free,
            order,
            stride,
            a: vec![0.; len * stride],
            rhs: vec![0.; len],
            inverse_row_sums: vec![0.; len],
        })
    }

    // In-place band LDLᵀ. The reduced Jacobian is a symmetric conductance
    // matrix. Small or invalid pivots return to the general ordering solver.
    fn solve(&mut self) -> bool {
        let n = self.rhs.len();
        let w = self.stride - 1;
        let a = &mut self.a;
        let rhs = &mut self.rhs;
        let sums = &mut self.inverse_row_sums;
        for i in 0..n {
            let row = i * self.stride;
            let original = a[row];
            sums[i] = original;
            for j in i.saturating_sub(w)..i {
                let slot = row + i - j;
                let other = j * self.stride;
                let mut value = a[slot];
                for k in i.saturating_sub(w)..j {
                    value -= a[row + i - k] * a[k * self.stride] * a[other + j - k];
                }
                let l = value / a[other];
                a[slot] = l;
                a[row] -= l * value;
                rhs[i] -= l * rhs[j];
                sums[i] -= l * sums[j];
            }
            if !a[row].is_finite() || a[row] <= (1e-10 * original).max(0.) {
                return false;
            }
        }
        for i in (0..n).rev() {
            let row = i * self.stride;
            rhs[i] /= a[row];
            sums[i] /= a[row];
            for j in i + 1..n.min(i + w + 1) {
                let l = a[j * self.stride + j - i];
                rhs[i] -= l * rhs[j];
                sums[i] -= l * sums[j];
            }
        }
        // With D = diag(A), D⁻¹A has row sums of magnitudes at most
        // two. Its inverse A⁻¹D has nonnegative entries, so solving
        // A s = diag(A) gives the inverse's infinity norm from max(s).
        let limit = 1. / (2. * n as f64 * f64::EPSILON);
        sums.iter().all(|&s| (0. ..=limit).contains(&s))
    }
}

#[cfg(test)]
mod tests {
    use super::Band;

    #[test]
    fn band_solve_uses_each_previous_pivot_for_fill() {
        let mut band = Band {
            free: vec![0, 1, 2],
            order: vec![0, 1, 2],
            stride: 3,
            a: vec![4., 0., 0., 5., -1., 0., 6., -1., -2.],
            rhs: vec![3., -10., 15.],
            inverse_row_sums: vec![0.; 3],
        };
        assert!(band.solve());
        for (actual, expected) in band.rhs.into_iter().zip([2., -1., 3.]) {
            assert!((actual - expected).abs() < 1e-12);
        }
    }
}
