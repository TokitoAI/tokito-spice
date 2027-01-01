//! Direct bias solve after eliminating grounded ideal voltage sources.
//! Positive resistors give a symmetric positive-definite nodal matrix when
//! each connected component of the free nodes has a path to a fixed voltage.

use super::*;

// Wider bands can cost more than sparse elimination. These cutoffs select
// the algorithm; circuits outside them still go through the usual solver.
const MAX_BANDWIDTH: usize = 128;
const CHUNK: usize = 256;
// Reject pivots that lose eight or more digits to diagonal cancellation.
const MIN_PIVOT_RATIO: f64 = 1e-8;
const ROUND_OFF: f64 = 64. * f64::EPSILON;

pub(super) fn solve(c: &Circuit, budget: &mut Budget<'_>) -> Result<Option<Vec<f64>>, String> {
    if sparse::Pivot::from_circuit(c).is_some()
        || !c.nodeset.is_empty()
        || !c.readbacks.is_empty()
        || !c.dynamic.is_empty()
        || c.mixed.active()
    {
        return Ok(None);
    }

    let shunt = match c.options.get("rshunt") {
        None => None,
        Some(&r) if r > 0. && r.is_finite() && r.recip().is_finite() => Some(r),
        Some(_) => return Ok(None),
    };
    let nodes = c.nodes.len();
    let mut fixed = vec![None; nodes];
    fixed[0] = Some(0.);
    let mut sources = Vec::new();
    let mut resistors = Vec::new();
    let mut currents = Vec::new();
    for chunk in c.devices.chunks(CHUNK) {
        budget.tick(chunk.len())?;
        for d in chunk {
            let [p, n] = d.nodes[..] else {
                return Ok(None);
            };
            if d.analog.is_some() || !d.value.is_finite() {
                return Ok(None);
            }
            match d.name.as_bytes()[0] {
                b'r' if d.value > 0. && d.value.recip().is_finite() => {
                    if p != n {
                        resistors.push((p, n, d.value));
                    }
                }
                b'i' => {
                    if p != n {
                        currents.push((p, n, d.value));
                    }
                }
                b'c' if d.value >= 0. => {}
                b'v' if (p == 0) != (n == 0) && !d.params.contains_key("z0") => {
                    let sign = if n == 0 { 1. } else { -1. };
                    let node = p.max(n);
                    if fixed[node].replace(sign * d.value).is_some() {
                        return Ok(None);
                    }
                    let Some(branch) = d.branch else {
                        return Ok(None);
                    };
                    sources.push((node, branch, sign));
                }
                _ => return Ok(None),
            }
        }
    }
    if let Some(r) = shunt {
        for start in (1..c.external_nodes).step_by(CHUNK) {
            let end = (start + CHUNK).min(c.external_nodes);
            budget.tick(end - start)?;
            resistors.extend((start..end).map(|i| (i, 0, r)));
        }
    }

    let mut free = vec![None; nodes];
    let mut parents = vec![0; nodes];
    let mut count = 0usize;
    for i in 1..nodes {
        if (i - 1).is_multiple_of(CHUNK) {
            budget.tick((nodes - i).min(CHUNK))?;
        }
        if fixed[i].is_none() {
            parents[i] = i;
            free[i] = Some(count);
            count += 1;
        }
    }
    let mut width = 0;
    for chunk in resistors.chunks(CHUNK) {
        budget.tick(chunk.len())?;
        for &(p, n, _) in chunk {
            if let (Some(p), Some(n)) = (free[p], free[n]) {
                width = width.max(p.abs_diff(n));
                if width > MAX_BANDWIDTH {
                    return Ok(None);
                }
            }
            let p = root(&mut parents, p);
            let n = root(&mut parents, n);
            parents[p.max(n)] = p.min(n);
        }
    }
    for i in 1..nodes {
        if (i - 1).is_multiple_of(CHUNK) {
            budget.tick((nodes - i).min(CHUNK))?;
        }
        if root(&mut parents, i) != 0 {
            return Ok(None);
        }
    }

    let stride = width + 1;
    let entries = count.saturating_mul(stride);
    if entries > sparse::MAX_ENTRIES {
        return Ok(None);
    }
    timed!("resistive");
    budget.iteration(entries + nodes)?;
    let mut band = vec![0.; entries];
    let mut rhs = vec![0.; count];
    for chunk in resistors.chunks(CHUNK) {
        budget.tick(chunk.len())?;
        for &(p, n, r) in chunk {
            let g = r.recip();
            if let (Some(p), Some(n)) = (free[p], free[n]) {
                band[p.max(n) * stride + p.abs_diff(n)] -= g;
            }
            for (i, j) in [(p, n), (n, p)] {
                if let Some(i) = free[i] {
                    band[i * stride] += g;
                    if let Some(v) = fixed[j] {
                        rhs[i] += g * v;
                    }
                }
            }
        }
    }
    for chunk in currents.chunks(CHUNK) {
        budget.tick(chunk.len())?;
        for &(p, n, i) in chunk {
            if let Some(p) = free[p] {
                rhs[p] -= i;
            }
            if let Some(n) = free[n] {
                rhs[n] += i;
            }
        }
    }
    if !cholesky(&mut band, count, stride, budget)? {
        return Ok(None);
    }
    solve_factor(&band, &mut rhs, stride, budget)?;

    let mut x = vec![0.; nodes + sources.len()];
    for i in 1..nodes {
        if (i - 1).is_multiple_of(CHUNK) {
            budget.tick((nodes - i).min(CHUNK))?;
        }
        x[i] = free[i].map_or_else(|| fixed[i].unwrap_or_default(), |j| rhs[j]);
    }

    // Re-evaluate the original device equations. Scale each KCL residual by
    // the absolute terms before subtraction, including the fixed voltages.
    let mut residual = vec![0.; nodes];
    let mut scale = vec![0.; nodes];
    for chunk in resistors.chunks(CHUNK) {
        budget.tick(chunk.len())?;
        for &(p, n, r) in chunk {
            let i = (x[p] - x[n]) / r;
            let s = (x[p].abs() + x[n].abs()) / r;
            residual[p] += i;
            residual[n] -= i;
            scale[p] += s;
            scale[n] += s;
        }
    }
    for chunk in currents.chunks(CHUNK) {
        budget.tick(chunk.len())?;
        for &(p, n, i) in chunk {
            residual[p] += i;
            residual[n] -= i;
            scale[p] += i.abs();
            scale[n] += i.abs();
        }
    }

    let tol = NewtonLimits::new(c, "itl1");
    for i in 1..nodes {
        if (i - 1).is_multiple_of(CHUNK) {
            budget.tick((nodes - i).min(CHUNK))?;
        }
        if !x[i].is_finite() || !residual[i].is_finite() || !scale[i].is_finite() {
            return Ok(None);
        }
        if let Some(j) = free[i] {
            if residual[i].abs() > ROUND_OFF * scale[i]
                || !tol.residual(i, nodes, residual[i], scale[i])
            {
                return Ok(None);
            }
            rhs[j] = -residual[i];
        }
    }

    // A small KCL residual can still produce a large voltage update.
    solve_factor(&band, &mut rhs, stride, budget)?;
    for (i, &j) in free.iter().enumerate().skip(1) {
        if (i - 1).is_multiple_of(CHUNK) {
            budget.tick((nodes - i).min(CHUNK))?;
        }
        if let Some(j) = j {
            if !rhs[j].is_finite() || !tol.update(i, nodes, x[i], rhs[j]) {
                return Ok(None);
            }
        }
    }
    if !sources.is_empty() {
        // Fixed node voltages have zero correction. Accumulate the resulting
        // change in KCL at source nodes to check their branch current updates.
        for chunk in sources.chunks(CHUNK) {
            budget.tick(chunk.len())?;
            for &(node, branch, sign) in chunk {
                x[branch] = -sign * residual[node];
                scale[node] = 0.;
            }
        }
        for chunk in resistors.chunks(CHUNK) {
            budget.tick(chunk.len())?;
            for &(p, n, r) in chunk {
                match (free[p], free[n]) {
                    (None, Some(n)) if p != 0 => scale[p] += rhs[n] / r,
                    (Some(p), None) if n != 0 => scale[n] += rhs[p] / r,
                    _ => {}
                }
            }
        }
        for chunk in sources.chunks(CHUNK) {
            budget.tick(chunk.len())?;
            for &(node, branch, _) in chunk {
                if !scale[node].is_finite() || !tol.update(branch, nodes, x[branch], scale[node]) {
                    return Ok(None);
                }
            }
        }
    }
    budget.poll()?;
    Ok(Some(x))
}

// Path halving. Union by minimum index keeps ground as the representative
// of every anchored component.
fn root(parents: &mut [usize], mut node: usize) -> usize {
    while parents[node] != node {
        parents[node] = parents[parents[node]];
        node = parents[node];
    }
    node
}

// Row i stores L(i,i), L(i,i-1), ... in contiguous memory.
fn cholesky(
    band: &mut [f64],
    count: usize,
    stride: usize,
    budget: &mut Budget<'_>,
) -> Result<bool, String> {
    let width = stride - 1;
    for i in 0..count {
        let len = width.min(i);
        if i.is_multiple_of(32) {
            let rows = (count - i).min(32);
            budget.tick(rows * (stride * stride / 2 + stride))?;
        }
        let (previous, rest) = band.split_at_mut(i * stride);
        let row = &mut rest[..=len];
        for gap in (1..=len).rev() {
            let j = i - gap;
            let other = &previous[j * stride..][..stride];
            let product: f64 = row[gap + 1..]
                .iter()
                .zip(&other[1..])
                .map(|(a, b)| a * b)
                .sum();
            row[gap] = (row[gap] - product) / other[0];
        }
        let norm: f64 = row[1..].iter().map(|v| v * v).sum();
        let diag = row[0] - norm;
        if !diag.is_finite() || diag <= MIN_PIVOT_RATIO * row[0] {
            return Ok(false);
        }
        row[0] = diag.sqrt();
    }
    Ok(true)
}

fn solve_factor(
    band: &[f64],
    rhs: &mut [f64],
    stride: usize,
    budget: &mut Budget<'_>,
) -> Result<(), String> {
    let width = stride - 1;
    for start in (0..rhs.len()).step_by(CHUNK) {
        let end = (start + CHUNK).min(rhs.len());
        budget.tick((end - start) * stride)?;
        for i in start..end {
            let row = &band[i * stride..][..=width.min(i)];
            let product: f64 = row[1..]
                .iter()
                .zip(rhs[..i].iter().rev())
                .map(|(a, b)| a * b)
                .sum();
            rhs[i] = (rhs[i] - product) / row[0];
        }
    }
    for start in (0..rhs.len()).step_by(CHUNK).rev() {
        let end = (start + CHUNK).min(rhs.len());
        budget.tick((end - start) * stride)?;
        for i in (start..end).rev() {
            let row = &band[i * stride..][..=width.min(i)];
            rhs[i] /= row[0];
            for (gap, &coefficient) in row.iter().enumerate().skip(1) {
                rhs[i - gap] -= coefficient * rhs[i];
            }
        }
    }
    Ok(())
}
