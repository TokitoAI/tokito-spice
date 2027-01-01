//! Reusable sparse-banded AC solver for ordinary linear networks.
//!
//! The circuit's linearized small-signal matrix is `G + jωC`. Its sparsity is
//! fixed across a frequency sweep, so the undirected graph is ordered once
//! (reverse Cuthill-McKee) and the coefficients are kept in a compact band.
//! Each frequency refills the band from the original `(g, c)` entries and
//! performs scaled partial-pivot LU with complex arithmetic. The solution is
//! checked against the unscaled original equations; any structure, pivot,
//! singularity or accuracy failure returns `None` so the caller can use the
//! ordinary solver. Cancellation and resource errors from the budget are
//! returned immediately and never treated as a fallback.

use super::*;
use crate::matrix::Z;

const MAX_NODES: usize = 1024;
const MAX_BAND_WIDTH: usize = 129;
const MAX_FACTOR_WORK: usize = 2_000_000;

/// Local complex type with always-inlined operations for the inner loops.
#[derive(Clone, Copy, Default)]
struct C {
    re: f64,
    im: f64,
}

impl C {
    const ZERO: Self = Self { re: 0., im: 0. };

    #[inline(always)]
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline(always)]
    fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    #[inline(always)]
    fn abs1(self) -> f64 {
        self.re.abs() + self.im.abs()
    }

    #[inline(always)]
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }

    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }

    #[inline(always)]
    fn scale(self, k: f64) -> Self {
        Self::new(self.re * k, self.im * k)
    }
}

/// Smith division by a pivot shared by elimination and back substitution.
#[derive(Clone, Copy, Default)]
struct PivotDivisor {
    ratio: f64,
    denominator: f64,
    reciprocal: f64,
    real_dominant: bool,
}

impl PivotDivisor {
    #[inline(always)]
    fn new(pivot: C) -> Self {
        let real_dominant = pivot.re.abs() >= pivot.im.abs();
        let (major, minor) = if real_dominant {
            (pivot.re, pivot.im)
        } else {
            (pivot.im, pivot.re)
        };
        let ratio = minor / major;
        let denominator = major + minor * ratio;
        Self {
            ratio,
            denominator,
            reciprocal: 1. / denominator,
            real_dominant,
        }
    }

    #[inline(always)]
    fn divide(self, numerator: C) -> C {
        let (a, b) = (numerator.re, numerator.im);
        let r = self.ratio;
        let value = if self.real_dominant {
            C::new(a + b * r, b - a * r)
        } else {
            C::new(a * r + b, b * r - a)
        };
        // A subnormal reciprocal loses precision, and zero times an infinite
        // reciprocal would produce NaN. Preserve direct division in both cases.
        if self.reciprocal.is_normal() {
            value.scale(self.reciprocal)
        } else {
            C::new(value.re / self.denominator, value.im / self.denominator)
        }
    }
}

struct Entry {
    col: usize,
    g: f64,
    c: f64,
    slot: usize,
}

pub(super) struct Solver {
    n: usize,
    /// New order -> original unknown index.
    perm: Vec<usize>,
    row_start: Vec<usize>,
    entries: Vec<Entry>,
    kl: usize,
    ku: usize,
    ld: usize,
    data: Vec<C>,
    divisors: Vec<PivotDivisor>,
    reach: Vec<usize>,
    base_reach: Vec<usize>,
    y: Vec<C>,
    x: Vec<C>,
    aval: Vec<C>,
    out: Vec<Z>,
    xmag: Vec<f64>,
}

fn workspace<T>(size: usize, budget: &mut Budget<'_>) -> Result<Vec<T>, String> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(size)
        .map_err(|_| budget.resource(size, "Not enough memory for reusable AC solver"))?;
    Ok(values)
}

fn filled<T: Clone>(size: usize, value: T, budget: &mut Budget<'_>) -> Result<Vec<T>, String> {
    let mut values = workspace(size, budget)?;
    values.resize(size, value);
    Ok(values)
}

impl Solver {
    /// Extract and order the fixed sparsity pattern of the AC stamps.
    pub(super) fn build(
        rows: &[sparse::Row<(f64, f64)>],
        budget: &mut Budget<'_>,
    ) -> Result<Option<Self>, String> {
        budget.poll()?;
        let n = rows.len();
        if n == 0 || n > MAX_NODES {
            return Ok(None);
        }
        let mut degrees = filled(n, 0, budget)?;
        let mut entries_total = 0;
        for (i, row) in rows.iter().enumerate() {
            budget.poll()?;
            for (&j, &(g, c)) in row {
                if g == 0. && c == 0. {
                    continue;
                }
                if !g.is_finite() || !c.is_finite() {
                    return Ok(None);
                }
                entries_total += 1;
                if i != j {
                    degrees[i] += 1;
                    degrees[j] += 1;
                }
            }
        }
        if entries_total == 0 {
            return Ok(None);
        }

        let mut adjacency = workspace(n, budget)?;
        for degree in degrees {
            adjacency.push(workspace(degree, budget)?);
        }
        for (i, row) in rows.iter().enumerate() {
            budget.poll()?;
            for (&j, &(g, c)) in row {
                if i != j && (g != 0. || c != 0.) {
                    adjacency[i].push(j);
                    adjacency[j].push(i);
                }
            }
        }
        for list in &mut adjacency {
            budget.poll()?;
            list.sort_unstable();
            list.dedup();
        }
        let perm = reverse_cuthill_mckee(&adjacency, budget)?;
        let mut old_to_new = filled(n, 0, budget)?;
        for (new, &old) in perm.iter().enumerate() {
            old_to_new[old] = new;
        }

        let mut row_start = workspace(n + 1, budget)?;
        let mut entries = workspace(entries_total, budget)?;
        let mut base_reach = workspace(n, budget)?;
        let mut kl = 0;
        let mut ku = 0;
        for (i, &old_i) in perm.iter().enumerate() {
            budget.poll()?;
            let start = entries.len();
            row_start.push(start);
            let mut last = i;
            for (&old_j, &(g, c)) in &rows[old_i] {
                if g == 0. && c == 0. {
                    continue;
                }
                let col = old_to_new[old_j];
                kl = kl.max(i.saturating_sub(col));
                ku = ku.max(col.saturating_sub(i));
                last = last.max(col);
                entries.push(Entry { col, g, c, slot: 0 });
            }
            if start == entries.len() {
                return Ok(None);
            }
            entries[start..].sort_unstable_by_key(|e| e.col);
            base_reach.push(last);
        }
        row_start.push(entries.len());

        // All dimensions are bounded by MAX_NODES.
        let ld = 2 * kl + ku + 1;
        if ld > MAX_BAND_WIDTH || n * (kl + 1) * (kl + ku + 1) > MAX_FACTOR_WORK {
            return Ok(None);
        }
        let tridiagonal = kl == 1 && ku == 1;
        for (i, range) in row_start.windows(2).enumerate() {
            budget.poll()?;
            for entry in &mut entries[range[0]..range[1]] {
                entry.slot = if tridiagonal {
                    i * ld + 1 + entry.col - i
                } else {
                    entry.col * ld + kl + ku + i - entry.col
                };
            }
        }
        let solver = Self {
            n,
            perm,
            row_start,
            entries,
            kl,
            ku,
            ld,
            data: filled(n * ld, C::ZERO, budget)?,
            divisors: filled(n, PivotDivisor::default(), budget)?,
            reach: filled(n, 0, budget)?,
            base_reach,
            y: filled(n, C::ZERO, budget)?,
            x: filled(n, C::ZERO, budget)?,
            aval: filled(entries_total, C::ZERO, budget)?,
            out: filled(n, Z::ZERO, budget)?,
            xmag: filled(n, 0., budget)?,
        };
        budget.poll()?;
        Ok(Some(solver))
    }

    /// Solve `(G + jωC) x = rhs`. `Err` is reserved for budget cancellation
    /// or resource stops. A numerical or structural failure returns `None`.
    pub(super) fn solve(
        &mut self,
        omega: f64,
        rhs: &[Z],
        budget: &mut Budget<'_>,
    ) -> Result<Option<&[Z]>, String> {
        if self.kl == 1 && self.ku == 1 {
            self.solve_band::<true>(omega, rhs, budget)
        } else {
            self.solve_band::<false>(omega, rhs, budget)
        }
    }

    fn solve_band<const NARROW: bool>(
        &mut self,
        omega: f64,
        rhs: &[Z],
        budget: &mut Budget<'_>,
    ) -> Result<Option<&[Z]>, String> {
        let n = self.n;
        if rhs.len() != n || !omega.is_finite() {
            return Ok(None);
        }
        budget.poll()?;
        let Self {
            perm,
            row_start,
            entries,
            kl,
            ku,
            ld,
            data,
            divisors,
            reach,
            base_reach,
            y,
            x,
            aval,
            out,
            xmag,
            ..
        } = self;
        let (kl, ku, ld) = (*kl, *ku, *ld);
        data.fill(C::ZERO);
        if !NARROW {
            reach.copy_from_slice(base_reach);
        }
        // Load the frequency-dependent matrix, equilibrating each row by its
        // largest coefficient so pivot choices do not depend on physical units.
        for (i, &old_i) in perm.iter().enumerate() {
            if i % 64 == 0 {
                budget.poll()?;
            }
            let start = row_start[i];
            let end = row_start[i + 1];
            let mut scale = 0.0_f64;
            let row = &entries[start..end];
            let values = &mut aval[start..end];
            for (entry, value) in row.iter().zip(values.iter_mut()) {
                let v = C::new(entry.g, omega * entry.c);
                let mag = v.abs1();
                if !mag.is_finite() {
                    return Ok(None);
                }
                *value = v;
                scale = scale.max(mag);
            }
            if scale == 0. {
                return Ok(None);
            }
            let inv = 1. / scale;
            let r = rhs[old_i];
            let yi = C::new(r.re, r.im).scale(inv);
            if !yi.is_finite() {
                return Ok(None);
            }
            y[i] = yi;
            for (entry, &value) in row.iter().zip(values.iter()) {
                data[entry.slot] = value.scale(inv);
            }
        }
        if NARROW {
            if !factor_tridiagonal(data.as_chunks_mut::<4>().0, y, divisors, budget)? {
                return Ok(None);
            }
        } else {
            // Apply each pivot and elimination multiplier to the right-hand side
            // in order, while the corresponding column is still in use.
            let min_pivot = n as f64 * f64::EPSILON;
            for j in 0..n {
                if j & 63 == 0 {
                    budget.poll()?;
                }
                let below = kl.min(n - 1 - j);
                let diagonal = j * ld + kl + ku;
                let mut p = j;
                let mut best = 0.0_f64;
                for (offset, value) in data[diagonal..=diagonal + below].iter().enumerate() {
                    let mag = value.abs1();
                    if !mag.is_finite() {
                        return Ok(None);
                    }
                    if mag > best {
                        best = mag;
                        p = j + offset;
                    }
                }
                // A tiny pivot after equilibration can hide a nearly singular
                // system even when its computed solution has a small residual.
                if best <= min_pivot {
                    return Ok(None);
                }
                if p != j {
                    let maxc = reach[j].max(reach[p]);
                    if maxc > j + kl + ku || maxc >= n {
                        return Ok(None);
                    }
                    for c in j..=maxc {
                        let ij = kl + ku + j - c;
                        let ip = kl + ku + p - c;
                        data.swap(c * ld + ij, c * ld + ip);
                    }
                    reach.swap(j, p);
                    y.swap(j, p);
                }
                let pivot = data[diagonal];
                if (pivot.re == 0. && pivot.im == 0.) || !pivot.is_finite() {
                    return Ok(None);
                }
                let divisor = PivotDivisor::new(pivot);
                divisors[j] = divisor;
                let reach_j = reach[j];
                if reach_j < j {
                    return Ok(None);
                }
                let value = y[j];
                let propagate = value.re != 0. || value.im != 0.;
                let below_reach = &mut reach[j + 1..][..below];
                let below_y = &mut y[j + 1..][..below];
                for (offset, (reach_i, yi)) in below_reach.iter_mut().zip(below_y).enumerate() {
                    let entry = data[diagonal + 1 + offset];
                    if entry.re == 0. && entry.im == 0. {
                        continue;
                    }
                    let factor = divisor.divide(entry);
                    if !factor.is_finite() {
                        return Ok(None);
                    }
                    if factor.re == 0. && factor.im == 0. {
                        continue;
                    }
                    if propagate {
                        *yi = yi.sub(factor.mul(value));
                    }
                    if reach_j > j {
                        let i = j + 1 + offset;
                        *reach_i = (*reach_i).max(reach_j);
                        for c in j + 1..=reach_j {
                            let u = data[c * ld + kl + ku + j - c];
                            if u.re == 0. && u.im == 0. {
                                continue;
                            }
                            let target = c * ld + kl + ku + i - c;
                            let v = data[target].sub(factor.mul(u));
                            if !v.is_finite() {
                                return Ok(None);
                            }
                            data[target] = v;
                        }
                    }
                }
            }
        }
        // Back-substitute against the upper triangle.
        let mut norm = 0.0_f64;
        for j in (0..n).rev() {
            let mut tail = y[j];
            if NARROW {
                let row = &data.as_chunks::<4>().0[j];
                for (&u, &value) in row[2..].iter().zip(&x[j + 1..]) {
                    if u.re != 0. || u.im != 0. {
                        tail = tail.sub(u.mul(value));
                    }
                }
            } else {
                let end = reach[j].min(n - 1);
                for (c, &value) in x.iter().enumerate().take(end + 1).skip(j + 1) {
                    let u = data[c * ld + kl + ku + j - c];
                    if u.re != 0. || u.im != 0. {
                        tail = tail.sub(u.mul(value));
                    }
                }
            }
            if !tail.is_finite() {
                return Ok(None);
            }
            let value = divisors[j].divide(tail);
            let magnitude = value.abs1();
            if !magnitude.is_finite() {
                return Ok(None);
            }
            x[j] = value;
            xmag[j] = magnitude;
            norm = norm.max(magnitude);
        }
        // Residual check against the unscaled original system, with the same
        // backward-error shape as the ordinary sparse solver.
        for (i, &old_i) in perm.iter().enumerate() {
            if i & 255 == 0 {
                budget.poll()?;
            }
            let r = rhs[old_i];
            let mut error = C::new(r.re, r.im);
            let mut scale = error.abs1();
            let mut sum = 0.0_f64;
            let start = row_start[i];
            let end = row_start[i + 1];
            let len = end - start;
            for (entry, &a) in entries[start..end].iter().zip(&aval[start..end]) {
                let col = entry.col;
                error = error.sub(a.mul(x[col]));
                let am = a.abs1();
                scale += am * xmag[col];
                sum += am;
            }
            let floor = (len + 1) as f64 * f64::EPSILON * sum * norm;
            if !residual_acceptable(error, floor, scale) {
                return Ok(None);
            }
        }
        budget.poll()?;
        for (new, &old) in perm.iter().enumerate() {
            let v = x[new];
            out[old] = Z::new(v.re, v.im);
        }
        Ok(Some(out))
    }
}

/// Adjacent row pivots need at most two upper diagonals in a tridiagonal
/// system. Store each row as (lower, diagonal, upper, pivot fill).
fn factor_tridiagonal(
    mut rows: &mut [[C; 4]],
    mut rhs: &mut [C],
    divisors: &mut [PivotDivisor],
    budget: &mut Budget<'_>,
) -> Result<bool, String> {
    let min_pivot = rows.len() as f64 * f64::EPSILON;
    for (j, divisor) in divisors.iter_mut().enumerate() {
        if j & 63 == 0 {
            budget.poll()?;
        }
        let [row, rest @ ..] = rows else {
            return Ok(false);
        };
        let [value, remaining @ ..] = rhs else {
            return Ok(false);
        };
        let diagonal = row[1].abs1();
        let lower = rest.first().map_or(0., |next| next[0].abs1());
        if !diagonal.is_finite() || !lower.is_finite() || diagonal.max(lower) <= min_pivot {
            return Ok(false);
        }
        if let (Some(next), Some(next_value)) = (rest.first_mut(), remaining.first_mut()) {
            if lower > diagonal {
                std::mem::swap(&mut row[1], &mut next[0]);
                std::mem::swap(&mut row[2], &mut next[1]);
                std::mem::swap(&mut row[3], &mut next[2]);
                std::mem::swap(value, next_value);
            }
            *divisor = PivotDivisor::new(row[1]);
            if next[0].re != 0. || next[0].im != 0. {
                let factor = divisor.divide(next[0]);
                if !factor.is_finite() {
                    return Ok(false);
                }
                *next_value = next_value.sub(factor.mul(*value));
                next[1] = next[1].sub(factor.mul(row[2]));
                if lower > diagonal {
                    next[2] = next[2].sub(factor.mul(row[3]));
                }
                if !next[1].is_finite() || !next[2].is_finite() {
                    return Ok(false);
                }
            }
        } else {
            *divisor = PivotDivisor::new(row[1]);
        }
        rows = rest;
        rhs = remaining;
    }
    Ok(true)
}

fn residual_acceptable(error: C, floor: f64, scale: f64) -> bool {
    if !floor.is_finite() || !scale.is_finite() {
        return false;
    }
    let tolerance = floor + 1e-10 * scale;
    // The sum of absolute components bounds the Euclidean norm. Keep hypot
    // for borderline cases and when the bound overflows.
    let bound = error.abs1();
    if bound.is_finite() && bound <= tolerance * 0.5 {
        return true;
    }
    let magnitude = error.re.hypot(error.im);
    magnitude.is_finite() && magnitude <= tolerance
}

/// Reverse Cuthill-McKee ordering of the undirected sparsity graph.
fn reverse_cuthill_mckee(
    adjacency: &[Vec<usize>],
    budget: &mut Budget<'_>,
) -> Result<Vec<usize>, String> {
    let n = adjacency.len();
    let mut perm = workspace(n, budget)?;
    let mut order = workspace(n, budget)?;
    let mut queue = workspace(n, budget)?;
    let mut distance = filled(n, usize::MAX, budget)?;
    let mut visited = filled(n, false, budget)?;
    let mut starts = workspace(n, budget)?;
    starts.extend(0..n);
    let by_degree = |&v: &usize| (adjacency[v].len(), v);
    starts.sort_unstable_by_key(by_degree);
    for mut start in starts {
        budget.poll()?;
        if visited[start] {
            continue;
        }
        // Two BFS sweeps find a better pseudo-peripheral start.
        for _ in 0..2 {
            queue.clear();
            queue.push(start);
            distance[start] = 0;
            let mut farthest = start;
            let mut head = 0;
            while head < queue.len() {
                budget.poll()?;
                let v = queue[head];
                head += 1;
                if distance[v] > distance[farthest]
                    || (distance[v] == distance[farthest] && by_degree(&v) < by_degree(&farthest))
                {
                    farthest = v;
                }
                for &u in &adjacency[v] {
                    if distance[u] == usize::MAX {
                        distance[u] = distance[v] + 1;
                        queue.push(u);
                    }
                }
            }
            for &v in &queue {
                distance[v] = usize::MAX;
            }
            if farthest == start {
                break;
            }
            start = farthest;
        }

        order.clear();
        order.push(start);
        visited[start] = true;
        let mut head = 0;
        while head < order.len() {
            budget.poll()?;
            let v = order[head];
            head += 1;
            let first = order.len();
            for &u in &adjacency[v] {
                if !visited[u] {
                    visited[u] = true;
                    order.push(u);
                }
            }
            order[first..].sort_unstable_by_key(by_degree);
        }
        perm.extend(order.iter().rev().copied());
    }
    Ok(perm)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_an_inaccurate_tiny_residual() {
        let error = C::new(3e-200, 4e-200);
        assert!(!residual_acceptable(error, 0., 1e-200));
        assert!(residual_acceptable(error, 0., 1e-189));
    }

    #[test]
    fn checks_borderline_and_overflowing_residual_bounds() {
        assert!(residual_acceptable(C::new(3., 4.), 5., 0.));
        assert!(!residual_acceptable(C::new(3., 4.), 4.9, 0.));
        assert!(residual_acceptable(C::new(1e308, 1e308), 1.5e308, 0.));
        assert!(!residual_acceptable(C::new(f64::INFINITY, 0.), 1., 0.));
    }

    #[test]
    fn divides_with_a_subnormal_pivot_reciprocal() {
        for pivot in [C::new(1e308, 1e307), C::new(1e307, 1e308)] {
            let divisor = PivotDivisor::new(pivot);
            assert!(divisor.reciprocal.is_subnormal());
            let result = divisor.divide(pivot);
            assert_eq!(result.re, 1.);
            assert_eq!(result.im, 0.);
        }
    }

    #[test]
    fn rejects_a_tiny_scaled_pivot_that_the_sparse_solver_can_handle() {
        let flag = AtomicBool::new(false);
        let mut budget = budget_with(&flag, Limits::Unbounded);
        let mut stamps = sparse::Stamps::new(3, None, budget.limits);
        stamps.stamp(1, 1, 1., 0.);
        stamps.stamp(1, 2, 1., 0.);
        stamps.stamp(2, 1, 1., 0.);
        stamps.stamp(2, 2, 1. + f64::EPSILON, 0.);
        let rows = stamps.reusable_ac_rows().unwrap();
        let mut solver = Solver::build(rows, &mut budget).unwrap().unwrap();
        let rhs = [Z::ZERO, Z::ONE, Z::ONE];
        assert!(solver.solve(1., &rhs, &mut budget).unwrap().is_none());
        let ordinary = stamps.ac(1., rhs.to_vec(), &mut budget).unwrap();
        assert!(ordinary.iter().all(|value| value.is_finite()));
        assert_eq!(ordinary[1] + ordinary[2], Z::ONE);
    }

    #[test]
    fn eliminates_a_complex_rhs_across_row_pivots() {
        let flag = AtomicBool::new(false);
        let mut budget = budget_with(&flag, Limits::Unbounded);
        // Either ordering of this path pivots on the first column and
        // creates upper fill with a nonzero elimination multiplier.
        let rows = [
            sparse::Row::from([(0, (0.25, 0.)), (1, (2., 0.))]),
            sparse::Row::from([(0, (1., 0.)), (1, (4., 1.)), (2, (-1., 0.))]),
            sparse::Row::from([(1, (2., 0.)), (2, (4., 0.)), (3, (1., 1.))]),
            sparse::Row::from([(2, (3., 0.)), (3, (0.25, 0.))]),
        ];
        let rhs = [
            Z::new(4.25, 0.25),
            Z::new(6., 3.),
            Z::new(21., 3.),
            Z::new(10., -0.25),
        ];
        let expected = [
            Z::new(1., 1.),
            Z::new(2., 0.),
            Z::new(3., 0.),
            Z::new(4., -1.),
        ];
        let mut solver = Solver::build(&rows, &mut budget).unwrap().unwrap();
        assert_eq!((solver.kl, solver.ku), (1, 1));
        let actual = solver.solve(1., &rhs, &mut budget).unwrap().unwrap();
        for (got, want) in actual.iter().zip(expected) {
            assert!((got.re - want.re).abs() <= 1e-12);
            assert!((got.im - want.im).abs() <= 1e-12);
        }
    }

    #[test]
    fn observes_cancellation_in_setup_and_solve() {
        let flag = AtomicBool::new(false);
        let mut budget = budget_with(&flag, Limits::Unbounded);
        let rows = [sparse::Row::from([(0, (1., 0.))])];
        let mut solver = Solver::build(&rows, &mut budget).unwrap().unwrap();
        flag.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(matches!(
            Solver::build(&rows, &mut budget),
            Err(ref e) if e == "Simulation cancelled."
        ));
        assert_eq!(
            solver.solve(1., &[Z::ONE], &mut budget).unwrap_err(),
            "Simulation cancelled."
        );
    }

    #[test]
    fn selects_only_long_plain_unbounded_sparse_sweeps() {
        let flag = AtomicBool::new(false);
        let mut ladder = String::from("RC ladder\nV1 s 0 AC 1\n");
        for i in 0..sparse::CROSSOVER {
            let prev = if i == 0 {
                "s".to_owned()
            } else {
                format!("n{}", i - 1)
            };
            ladder.push_str(&format!("R{i} {prev} n{i} 1k\nC{i} n{i} 0 1u\n"));
        }
        for (deck, limits, points, expected) in [
            (
                "Small RC
V1 s 0 AC 1\nR1 s o 1k\nC1 o 0 1u\n"
                    .to_owned(),
                Limits::Unbounded,
                11,
                false,
            ),
            (ladder.clone(), Limits::Unbounded, 11, true),
            (ladder.clone(), Limits::Bounded, 11, false),
            (ladder.clone(), Limits::Unbounded, 4, false),
            (
                format!("{ladder}.options pivrel=1e-3\n"),
                Limits::Unbounded,
                11,
                false,
            ),
            (
                format!("{ladder}T1 s 0 t 0 z0=50 td=1n\nRload t 0 50\n"),
                Limits::Unbounded,
                11,
                false,
            ),
        ] {
            let mut budget = budget_with(&flag, limits);
            let netlist = format!("{deck}.ac lin {points} 1 11\n.end");
            let cards = expand::expand(&netlist, &mut budget, None).unwrap();
            let mut circuit = parse::parse(&cards, limits).unwrap();
            circuit.allocate_internal_nodes().unwrap();
            let stamps = sparse::selected(&circuit)
                .then(|| sparse_ac(&circuit, &vec![0.; circuit.size()]).unwrap());
            let mut fast = reusable_ac(&circuit, points, stamps.as_ref(), &mut budget).unwrap();
            assert_eq!(fast.is_some(), expected, "{deck}");
            if let Some(solver) = &mut fast {
                let rhs = ac_rhs(&circuit);
                assert!(solver
                    .solve(std::f64::consts::TAU, &rhs, &mut budget)
                    .unwrap()
                    .is_some());
            }
        }
    }
}
