#![allow(clippy::needless_range_loop)] // Dense matrix and polynomial indices.
//! Pole-zero analysis (`.pz n1 n2 n3 n4 cur|vol pol|zer|pz`).
//!
//! The small-signal network is `(G + sC) x = b u` with the independent
//! sources zeroed: voltage sources keep their branch constraint (a short),
//! current sources vanish. The transfer function from the input to the
//! output difference `c' x` is
//!
//! ```text
//!   H(s) = c' (G+sC)^-1 b = N(s) / D(s),
//!   D(s) = det(G+sC),   N(s) = -det([[G+sC, b], [c', 0]]).
//! ```
//!
//! CIDER meshes are eliminated at each trial frequency in [mesh]. Their
//! terminal determinants are rational and use a bounded root search.
//! For ordinary lumped networks both determinants are polynomials in `s`.
//! For each of them this module
//!
//! 1. equilibrates the pencil with powers of two and picks a frequency scale
//!    `rho` so that `s = rho z` balances the coefficients,
//! 2. evaluates the determinant by pivoted LU in mantissa/exponent form
//!    (no overflow for 500 unknowns) at points of a circle `|z| = 1` and
//!    recovers the real coefficients by a discrete Fourier transform,
//! 3. finds the roots with Aberth-Ehrlich iterations started from the Newton
//!    polygon (so roots spread over many decades converge),
//! 4. polishes simple roots on the determinant itself with Newton steps
//!    `ds = 1 / tr((G+sC)^-1 C)`, so the coefficient conditioning does not
//!    limit accuracy,
//! 5. verifies the whole root set: `det(s_v) / prod(s_v - r_i)` must be the
//!    same constant at scattered test points, otherwise the analysis fails.
//!
//! A poles-only request returns the natural modes of the circuit, even when
//! the input is clamped. For transfer functions, poles and zeros that coincide within 1e-6 (relative) are cancelled, since
//! they are not part of the transfer function. Roots closer than 1e-4
//! (relative) cannot be separated in double precision and are reported as one
//! repeated root. The input is an ideal voltage between nodes 1 and 2 (`vol`,
//! using an existing independent source across those nodes, else an ideal
//! source added for the analysis) or an ideal current into node 1 (`cur`).
//! Roots are returned as signed real and imaginary parts in 1/s.

use super::*;
use matrix::Z;
mod mesh;

/// Largest polynomial degree (number of reactive states) handled under
/// [`Limits::Bounded`].
const MAX_DEGREE: usize = 128;
/// Coefficients below this fraction of the largest are rounding noise.
const TRIM: f64 = 1e-13;
/// Relative distance below which roots count as one repeated root.
const MERGE: f64 = 1e-4;
/// Relative distance below which a pole and a zero cancel.
const CANCEL: f64 = 1e-6;
/// Relative tolerance of the determinant/product consistency check.
const VERIFY: f64 = 1e-5;
/// Pivot size (matrix equilibrated to entries near 1) treated as zero.
const SINGULAR: f64 = 1e-11;

fn one() -> Z {
    Z::new(1.0, 0.0)
}
fn zero() -> Z {
    Z::new(0.0, 0.0)
}
fn cabs1(z: Z) -> f64 {
    z.re.abs() + z.im.abs()
}
fn pow2(e: i64) -> f64 {
    2f64.powi(e.clamp(-1000, 1000) as i32)
}
fn scale(z: Z, mut e: i64) -> Z {
    let mut z = z;
    while e != 0 {
        let step = e.clamp(-500, 500);
        z = Z::new(z.re * pow2(step), z.im * pow2(step));
        e -= step;
        if (z.re == 0.0 && z.im == 0.0) || !z.is_finite() {
            break;
        }
    }
    z
}

/// `m * 2^e` with `|m|` in `[1, 2)` (or zero), immune to overflow.
#[derive(Clone, Copy, Debug)]
struct Big {
    m: Z,
    e: i64,
}
impl Big {
    fn new(m: Z, e: i64) -> Self {
        let a = m.abs();
        if a == 0.0 {
            return Big { m: zero(), e: 0 };
        }
        if !a.is_finite() {
            return Big { m, e };
        }
        let k = a.log2().floor() as i64;
        match e.checked_add(k) {
            Some(exp) => Big {
                m: scale(m, -k),
                e: exp,
            },
            None => Big {
                m: Z::new(f64::NAN, f64::NAN),
                e: 0,
            },
        }
    }
    fn is_zero(&self) -> bool {
        self.m.re == 0.0 && self.m.im == 0.0
    }
    fn finite(&self) -> bool {
        self.m.re.is_finite() && self.m.im.is_finite()
    }
    fn mul(self, z: Z) -> Self {
        Big::new(self.m * z, self.e)
    }
    fn conj(self) -> Self {
        Big {
            m: self.m.conj(),
            e: self.e,
        }
    }
}

/// In-place LU with partial pivoting (rows permuted).
struct Lu {
    a: Vec<Vec<Z>>,
    perm: Vec<usize>,
    det: Big,
    /// Smallest pivot magnitude met (the matrix is equilibrated, entries ~1).
    min_pivot: f64,
}

fn factor(mut a: Vec<Vec<Z>>, budget: &mut Budget<'_>) -> Result<Lu, String> {
    let n = a.len();
    let mut perm: Vec<usize> = (0..n).collect();
    let mut det = Big::new(one(), 0);
    let mut min_pivot = f64::INFINITY;
    for k in 0..n {
        budget.poll()?;
        let mut p = k;
        let mut best = cabs1(a[k][k]);
        for (i, row) in a.iter().enumerate().skip(k + 1) {
            let v = cabs1(row[k]);
            if v > best {
                best = v;
                p = i;
            }
        }
        min_pivot = min_pivot.min(best);
        if best <= 0.0 || !best.is_finite() {
            det = Big::new(zero(), 0);
            min_pivot = 0.0;
            break;
        }
        if p != k {
            a.swap(p, k);
            perm.swap(p, k);
            det.m = Z::new(-det.m.re, -det.m.im);
        }
        let piv = a[k][k];
        det = det.mul(piv);
        let tail: Vec<Z> = a[k][k + 1..].to_vec();
        for row in a.iter_mut().skip(k + 1) {
            let l = row[k] / piv;
            row[k] = l;
            if l.re == 0.0 && l.im == 0.0 {
                continue;
            }
            for (x, &u) in row[k + 1..].iter_mut().zip(&tail) {
                *x -= l * u;
            }
        }
    }
    Ok(Lu {
        a,
        perm,
        det,
        min_pivot,
    })
}

impl Lu {
    fn solve(&self, b: &[Z], budget: &mut Budget<'_>) -> Result<Vec<Z>, String> {
        let n = self.a.len();
        let mut y: Vec<Z> = self.perm.iter().map(|&p| b[p]).collect();
        for j in 0..n {
            if j % 64 == 0 {
                budget.poll()?;
            }
            let yj = y[j];
            if yj.re == 0.0 && yj.im == 0.0 {
                continue;
            }
            for i in j + 1..n {
                let l = self.a[i][j];
                if l.re != 0.0 || l.im != 0.0 {
                    y[i] -= l * yj;
                }
            }
        }
        for j in (0..n).rev() {
            if j % 64 == 0 {
                budget.poll()?;
            }
            let yj = y[j];
            if yj.re == 0.0 && yj.im == 0.0 {
                continue;
            }
            let xj = yj / self.a[j][j];
            y[j] = xj;
            for i in 0..j {
                let u = self.a[i][j];
                if u.re != 0.0 || u.im != 0.0 {
                    y[i] -= u * xj;
                }
            }
        }
        Ok(y)
    }
    /// `d ln det / ds = tr(M^-1 C)`.
    fn log_derivative(&self, c: &[Vec<f64>], budget: &mut Budget<'_>) -> Result<Z, String> {
        let n = self.a.len();
        let mut t = zero();
        for j in 0..n {
            budget.poll()?;
            if (0..n).all(|i| c[i][j] == 0.0) {
                continue;
            }
            let col: Vec<Z> = (0..n).map(|i| Z::new(c[i][j], 0.0)).collect();
            t += self.solve(&col, budget)?[j];
        }
        Ok(t)
    }
}

/// Row-by-row copy that reports allocation failure and honours cancellation.
fn copy_rows(src: &[Vec<f64>], budget: &mut Budget<'_>) -> Result<Vec<Vec<f64>>, String> {
    let n = src.len();
    let cells = n.saturating_mul(n);
    let mut out = Vec::new();
    out.try_reserve_exact(n).map_err(|_| {
        budget.resource(
            cells,
            &format!("Not enough memory for {n}x{n} pole-zero matrix"),
        )
    })?;
    for row in src {
        budget.poll()?;
        let mut copy = Vec::new();
        copy.try_reserve_exact(row.len()).map_err(|_| {
            budget.resource(
                cells,
                &format!("Not enough memory for {n}x{n} pole-zero matrix"),
            )
        })?;
        copy.extend_from_slice(row);
        out.push(copy);
    }
    Ok(out)
}

/// `G + sC` with node 0 removed.
struct Pencil {
    g: Vec<Vec<f64>>,
    c: Vec<Vec<f64>>,
}
impl Pencil {
    fn dim(&self) -> usize {
        self.g.len()
    }
    fn try_clone(&self, budget: &mut Budget<'_>) -> Result<Pencil, String> {
        Ok(Pencil {
            g: copy_rows(&self.g, budget)?,
            c: copy_rows(&self.c, budget)?,
        })
    }
    fn at(&self, s: Z, budget: &mut Budget<'_>) -> Result<Vec<Vec<Z>>, String> {
        let n = self.dim();
        let cells = n
            .checked_mul(n)
            .ok_or_else(|| budget.resource(usize::MAX, "Pole-zero matrix size overflow"))?;
        let mut out = Vec::new();
        out.try_reserve_exact(n).map_err(|_| {
            budget.resource(
                cells,
                &format!("Not enough memory for {n}x{n} pole-zero matrix"),
            )
        })?;
        for (g, c) in self.g.iter().zip(&self.c) {
            budget.poll()?;
            let mut row = Vec::new();
            row.try_reserve_exact(n).map_err(|_| {
                budget.resource(
                    cells,
                    &format!("Not enough memory for {n}x{n} pole-zero matrix"),
                )
            })?;
            row.extend(
                g.iter()
                    .zip(c)
                    .map(|(&g, &c)| Z::new(g + s.re * c, s.im * c)),
            );
            out.push(row);
        }
        Ok(out)
    }
    /// Scale rows then columns by powers of two so that entries are near 1.
    fn equilibrate(&mut self, rho: f64, budget: &mut Budget<'_>) -> Result<(), String> {
        let n = self.dim();
        let mag = |p: &Pencil, i: usize, j: usize| p.g[i][j].abs() + rho * p.c[i][j].abs();
        let factor = |m: f64| {
            if m > 0.0 && m.is_finite() {
                pow2(-(m.log2().round() as i64))
            } else {
                1.0
            }
        };
        for pass in 0..2 {
            for k in 0..n {
                budget.poll()?;
                let m = (0..n)
                    .map(|j| {
                        if pass == 0 {
                            mag(self, k, j)
                        } else {
                            mag(self, j, k)
                        }
                    })
                    .fold(0.0, f64::max);
                let f = factor(m);
                for j in 0..n {
                    let (i, jj) = if pass == 0 { (k, j) } else { (j, k) };
                    self.g[i][jj] *= f;
                    self.c[i][jj] *= f;
                }
            }
        }
        Ok(())
    }
    fn sample(&self, s: Z, budget: &mut Budget<'_>) -> Result<(Big, f64), String> {
        let lu = factor(self.at(s, budget)?, budget)?;
        if !lu.det.finite() || lu.det.m.re.is_nan() || lu.det.m.im.is_nan() {
            return Err("Non-finite determinant in pole-zero analysis".into());
        }
        Ok((lu.det, lu.min_pivot))
    }
}

fn cube(n: usize) -> usize {
    n.saturating_pow(3).max(1)
}

/// Real coefficients `b_j = a_j rho^j` (scaled by a common power of two) of
/// the determinant polynomial, trimmed to `[0, dmax]`. `None` when the
/// determinant vanishes identically.
fn extract(
    p: &Pencil,
    rho: f64,
    dmax: usize,
    detect_singular: bool,
    auxiliary: bool,
    budget: &mut Budget<'_>,
) -> Result<Option<Coef>, String> {
    let k = dmax
        .checked_add(3)
        .ok_or_else(|| budget.resource(usize::MAX, "Pole-zero polynomial degree overflow"))?;
    let half = k / 2;
    let mut samples = matrix::alloc_vec(k, Big::new(zero(), 0), "pole-zero samples")
        .map_err(|e| budget.resource(k, &e))?;
    let mut vanishing = true;
    let tau = std::f64::consts::TAU;
    for idx in 0..=half {
        budget.tick(cube(p.dim()))?;
        let a = tau * idx as f64 / k as f64;
        let s = Z::new(rho * a.cos(), rho * a.sin());
        let (d, min_pivot) = p.sample(s, budget)?;
        // Pivots at rounding level in every sample: the determinant is
        // identically zero (floating node, source loop, unreachable output).
        if min_pivot > SINGULAR {
            vanishing = false;
        }
        samples[idx] = d;
    }
    if vanishing && detect_singular {
        return Ok(None);
    }
    for idx in half + 1..k {
        samples[idx] = samples[k - idx].conj();
    }
    let top = samples
        .iter()
        .filter(|d| !d.is_zero())
        .map(|d| d.e)
        .max()
        .unwrap_or(0);
    let vals: Vec<Z> = samples
        .iter()
        .map(|d| scale(d.m, d.e.saturating_sub(top)))
        .collect();
    let table: Vec<(f64, f64)> = (0..k)
        .map(|i| {
            let a = tau * i as f64 / k as f64;
            (a.cos(), a.sin())
        })
        .collect();
    let mut b =
        matrix::alloc_vec(k, 0.0, "pole-zero polynomial").map_err(|e| budget.resource(k, &e))?;
    for (j, bj) in b.iter_mut().enumerate() {
        budget.poll()?;
        let mut acc = 0.0;
        let mut pos = 0usize;
        for v in &vals {
            let (c, s) = table[pos];
            // v * exp(-i 2 pi i j / k), real part
            acc += v.re * c + v.im * s;
            pos += j;
            if pos >= k {
                pos -= k;
            }
        }
        *bj = acc / k as f64;
    }
    if b.iter().any(|v| !v.is_finite()) {
        return Err("Pole-zero determinant polynomial is not finite".into());
    }
    let bmax = b.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if bmax <= 0.0 || !bmax.is_finite() {
        return Ok(None);
    }
    if b[dmax + 1..].iter().any(|v| v.abs() > 1e-9 * bmax) {
        // Far from the balanced radius a zero at the origin can bury
        // the entire numerator in roundoff. Discard this circle, keeping
        // the mandatory central extraction and final root validation.
        if auxiliary {
            return Ok(None);
        }
        return Err(
            "Determinant degree exceeds the number of reactive unknowns; pole-zero analysis cannot continue"
                .into(),
        );
    }
    // Modes above the maximum polynomial degree must vanish. Their
    // measured leakage estimates the numerical noise of *this* circle.
    // This matters at extreme radii, where the DC term or leading term
    // can otherwise become a spurious pole many decades out of band.
    let leakage = b[dmax + 1..].iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    b.truncate(dmax + 1);
    for value in &mut b {
        if value.abs() <= 8.0 * leakage {
            *value = 0.;
        }
    }
    Ok(Some(Coef::new(rho, top, b)))
}

/// Coefficients of one circle: `a_j = b_j 2^exp / rho^j`.
struct Coef {
    rho: f64,
    exp: i64,
    b: Vec<f64>,
    /// Largest `|b_j|`, read once so [`merge`] does not rescan per coefficient.
    peak: f64,
}
impl Coef {
    fn new(rho: f64, exp: i64, b: Vec<f64>) -> Self {
        let peak = b.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        Coef { rho, exp, b, peak }
    }
}

/// Best-resolved estimate of every coefficient, as `ln|a_j|` and sign
/// (`0` when it is below rounding level on every circle).
fn merge(all: &[Coef], budget: &mut Budget<'_>) -> Result<(Vec<f64>, Vec<f64>), String> {
    let n = all[0].b.len();
    let mut ln = matrix::alloc_vec(n, f64::NEG_INFINITY, "pole-zero coefficients")
        .map_err(|e| budget.resource(n, &e))?;
    let mut sign = matrix::alloc_vec(n, 0.0, "pole-zero coefficient signs")
        .map_err(|e| budget.resource(n, &e))?;
    for j in 0..n {
        budget.poll()?;
        let mut best = TRIM;
        for c in all {
            let snr = c.b[j].abs() / c.peak;
            if snr > best {
                best = snr;
                ln[j] = c.b[j].abs().ln() + c.exp as f64 * std::f64::consts::LN_2
                    - j as f64 * c.rho.ln();
                sign[j] = c.b[j].signum();
            }
        }
    }
    Ok((ln, sign))
}

/// Value and derivative ratio `q / q'` of `sum b_j z^j`, safe for any `|z|`.
fn newton_ratio(b: &[f64], z: Z) -> Option<Z> {
    let n = b.len() - 1;
    if z.abs() <= 1.0 {
        let mut p = zero();
        let mut dp = zero();
        for &c in b.iter().rev() {
            dp = dp * z + p;
            p = p * z + Z::new(c, 0.0);
        }
        if dp.re == 0.0 && dp.im == 0.0 {
            return None;
        }
        Some(p / dp)
    } else {
        let u = one() / z;
        let mut q = zero();
        let mut dq = zero();
        for &c in b.iter() {
            dq = dq * u + q;
            q = q * u + Z::new(c, 0.0);
        }
        let den = Z::new(n as f64, 0.0) * q - u * dq;
        if den.re == 0.0 && den.im == 0.0 {
            return None;
        }
        Some(z * q / den)
    }
}

/// Initial approximations from the upper convex hull of `(j, ln|b_j|)`.
fn initial(b: &[f64]) -> Vec<Z> {
    let n = b.len() - 1;
    let pts: Vec<(f64, f64)> = b
        .iter()
        .enumerate()
        .filter(|(_, v)| **v != 0.0)
        .map(|(j, v)| (j as f64, v.abs().ln()))
        .collect();
    let mut hull: Vec<(f64, f64)> = Vec::new();
    for &p in &pts {
        while hull.len() >= 2 {
            let (a, c) = (hull[hull.len() - 2], hull[hull.len() - 1]);
            let cross = (c.0 - a.0) * (p.1 - a.1) - (c.1 - a.1) * (p.0 - a.0);
            if cross >= 0.0 {
                hull.pop();
            } else {
                break;
            }
        }
        hull.push(p);
    }
    let mut out = Vec::with_capacity(n);
    for w in hull.windows(2) {
        let (i1, y1) = w[0];
        let (i2, y2) = w[1];
        let count = (i2 - i1) as usize;
        let radius = ((y1 - y2) / (i2 - i1)).exp();
        for k in 0..count {
            let a = std::f64::consts::TAU * (k as f64 / count as f64 + i1 / n as f64) + 0.7;
            out.push(Z::new(radius * a.cos(), radius * a.sin()));
        }
    }
    out
}

fn aberth(b: &[f64], budget: &mut Budget<'_>) -> Result<Vec<Z>, String> {
    let n = b.len() - 1;
    let mut z = initial(b);
    if z.len() != n {
        return Err("Pole-zero root finder could not start".into());
    }
    let mut worst = f64::INFINITY;
    for _ in 0..400 {
        budget.poll()?;
        worst = 0.0;
        for i in 0..n {
            if i % 64 == 0 {
                budget.poll()?;
            }
            let Some(w) = newton_ratio(b, z[i]) else {
                z[i] = z[i] + Z::new(1e-8 * (1.0 + z[i].abs()), 1e-8);
                worst = f64::INFINITY;
                continue;
            };
            let mut s = zero();
            for (j, &zj) in z.iter().enumerate() {
                if j != i {
                    let d = z[i] - zj;
                    if d.re == 0.0 && d.im == 0.0 {
                        continue;
                    }
                    s += one() / d;
                }
            }
            let delta = w / (one() - w * s);
            if !delta.re.is_finite() || !delta.im.is_finite() {
                return Err("Pole-zero root finder diverged".into());
            }
            z[i] -= delta;
            worst = f64::max(worst, delta.abs() / z[i].abs().max(1e-300));
        }
        if worst < 1e-15 {
            return Ok(z);
        }
    }
    // Coefficient noise limits the attainable accuracy; these are only seeds.
    // The determinant refinement and the final verification decide whether
    // the roots are good enough.
    let _ = worst;
    Ok(z)
}

/// Aberth-Ehrlich sweeps on the determinant itself. `w = 1 / tr(M^-1 C)` is
/// `det / det'`, and the repulsion term uses every other root (including
/// fixed repeated and zero roots), so seeds from the coefficient polynomial
/// converge to distinct roots of the true function even when the
/// coefficients themselves are badly conditioned.
fn refine(
    p: &Pencil,
    roots: &mut [Z],
    fixed: &[bool],
    budget: &mut Budget<'_>,
) -> Result<(), String> {
    let mut previous = f64::INFINITY;
    let mut stalled = 0;
    for sweep in 0..60 {
        let mut worst = 0.0_f64;
        for i in 0..roots.len() {
            if fixed[i] {
                continue;
            }
            budget.tick(2 * cube(p.dim()))?;
            let lu = factor(p.at(roots[i], budget)?, budget)?;
            if lu.det.is_zero() {
                continue;
            }
            let t = lu.log_derivative(&p.c, budget)?;
            if !t.re.is_finite() || !t.im.is_finite() || (t.re == 0.0 && t.im == 0.0) {
                continue;
            }
            let w = one() / t;
            let mut sum = zero();
            for (j, &rj) in roots.iter().enumerate() {
                if j != i {
                    let d = roots[i] - rj;
                    if d.re != 0.0 || d.im != 0.0 {
                        sum += one() / d;
                    }
                }
            }
            let den = one() - w * sum;
            let delta = w / den;
            if !delta.re.is_finite() || !delta.im.is_finite() {
                continue;
            }
            roots[i] -= delta;
            worst = worst.max(delta.abs() / roots[i].abs().max(1e-300));
        }
        if worst < 1e-13 {
            break;
        }
        // Rounding in the determinant limits the attainable accuracy.
        stalled = if worst > 0.5 * previous && worst < 1e-8 && sweep >= 4 {
            stalled + 1
        } else {
            0
        };
        if stalled >= 2 {
            break;
        }
        previous = worst;
    }
    Ok(())
}

/// Single-linkage clusters of roots closer than [`MERGE`].
fn cluster(roots: &[Z], budget: &mut Budget<'_>) -> Result<Vec<Vec<usize>>, String> {
    let n = roots.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    for i in 0..n {
        budget.poll()?;
        for j in i + 1..n {
            let d = (roots[i] - roots[j]).abs();
            if d <= MERGE * roots[i].abs().max(roots[j].abs()) {
                let (a, b) = (find(&mut parent, i), find(&mut parent, j));
                parent[a] = b;
            }
        }
    }
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut slot = vec![usize::MAX; n];
    for i in 0..n {
        let r = find(&mut parent, i);
        if slot[r] == usize::MAX {
            slot[r] = groups.len();
            groups.push(Vec::new());
        }
        groups[slot[r]].push(i);
    }
    Ok(groups)
}

/// Make roots exactly conjugate-symmetric and sort by modulus.
fn tidy(mut roots: Vec<Z>) -> Result<Vec<Z>, String> {
    for r in roots.iter_mut() {
        if r.im.abs() <= 1e-9 * r.abs() {
            r.im = 0.0;
        }
    }
    let (upper, mut lower): (Vec<Z>, Vec<Z>) = (
        roots.iter().copied().filter(|r| r.im > 0.0).collect(),
        roots.iter().copied().filter(|r| r.im < 0.0).collect(),
    );
    if upper.len() != lower.len() {
        return Err("Pole-zero roots are not in conjugate pairs".into());
    }
    let mut out: Vec<Z> = roots.iter().copied().filter(|r| r.im == 0.0).collect();
    for u in upper {
        let (k, _) = lower
            .iter()
            .enumerate()
            .map(|(k, l)| (k, (u - l.conj()).abs()))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .ok_or("Pole-zero roots are not in conjugate pairs")?;
        let l = lower.swap_remove(k);
        let re = 0.5 * (u.re + l.re);
        let im = 0.5 * (u.im - l.im);
        out.push(Z::new(re, im));
        out.push(Z::new(re, -im));
    }
    out.sort_by(|a, b| a.abs().total_cmp(&b.abs()).then(b.im.total_cmp(&a.im)));
    Ok(out)
}

fn product(roots: &[Z], s: Z) -> Big {
    let mut p = Big::new(one(), 0);
    for &r in roots {
        p = p.mul(s - r);
    }
    p
}

/// Whether to add finer radii after the decade-cubed search: only for weakly
/// resolved coefficients of unbounded analyses beyond [`MAX_DEGREE`], so bounded
/// runs keep their original work profile.
fn wants_fine_radii(limits: Limits, weak: bool, dmax: usize) -> bool {
    weak && !limits.bounded() && dmax > MAX_DEGREE
}

/// All roots (in `s`) of `det(G + sC)`, or `None` if it vanishes identically.
fn find_roots(
    base: &Pencil,
    rho0: f64,
    dmax: usize,
    detect_singular: bool,
    budget: &mut Budget<'_>,
) -> Result<Option<Vec<Z>>, String> {
    let mut p = base.try_clone(budget)?;
    p.equilibrate(rho0, budget)?;
    let Some(first) = extract(&p, rho0, dmax, detect_singular, false, budget)? else {
        if detect_singular {
            return Ok(None);
        }
        return Err("Pole-zero determinant polynomial is not finite".into());
    };
    // Coefficients far below the largest cannot be read from one circle. If
    // any look unresolved, sample circles a few decades either side as well
    // and keep, per coefficient, the circle where it is best resolved.
    let bmax = first.b.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let weak = first.b.iter().any(|v| v.abs() <= 1e-8 * bmax);
    let mut all = vec![first];
    if weak {
        for k in [-3, -2, -1, 1, 2] {
            let r = rho0 * 1e3f64.powi(k);
            if let Some(c) = extract(&p, r, dmax, false, true, budget)? {
                all.push(c);
            }
        }
    }
    let (mut ln, mut sign) = merge(&all, budget)?;
    // Past the bounded degree ceiling the binomial envelope C(d, j) spans more
    // than double precision even when all roots sit near rho0, so decade-cubed
    // steps (1e±3) can jump past intermediate coefficients. Fill any interior
    // gaps with finer intermediate radii. Bounded runs never reach this.
    if wants_fine_radii(budget.limits, weak, dmax) {
        let has_gap = |sign: &[f64]| {
            let Some(lo) = sign.iter().position(|v| *v != 0.0) else {
                return false;
            };
            let hi = sign.iter().rposition(|v| *v != 0.0).unwrap_or(lo);
            sign[lo..=hi].contains(&0.0)
        };
        if has_gap(&sign) {
            for exp in [-1.0_f64, 1.0, -2.0, 2.0, -4.0, 4.0, -5.0, 5.0, -0.5, 0.5] {
                let r = rho0 * 10f64.powf(exp);
                if let Some(c) = extract(&p, r, dmax, false, true, budget)? {
                    all.push(c);
                    (ln, sign) = merge(&all, budget)?;
                    if !has_gap(&sign) {
                        break;
                    }
                }
            }
        }
    }
    let lo = sign
        .iter()
        .position(|v| *v != 0.0)
        .ok_or("Determinant polynomial is numerically zero")?;
    let hi = sign.iter().rposition(|v| *v != 0.0).unwrap_or(lo);
    let rho = if hi > lo {
        ((ln[lo] - ln[hi]) / (hi - lo) as f64).exp()
    } else {
        rho0
    };
    if !rho.is_finite() || rho <= 0.0 {
        return Err("Pole-zero frequency scale is not finite".into());
    }
    let mut z: Vec<Z> = vec![zero(); lo];
    if hi > lo {
        let shift = (lo..=hi)
            .filter(|&j| sign[j] != 0.0)
            .map(|j| ln[j] + j as f64 * rho.ln())
            .fold(f64::NEG_INFINITY, f64::max);
        if !shift.is_finite() {
            return Err("Pole-zero determinant polynomial is not finite".into());
        }
        let core: Vec<f64> = (lo..=hi)
            .map(|j| {
                if sign[j] == 0.0 {
                    0.0
                } else {
                    sign[j] * (ln[j] + j as f64 * rho.ln() - shift).exp()
                }
            })
            .collect();
        if core.first() == Some(&0.0) || core.last() == Some(&0.0) {
            return Err(format!(
                "Pole-zero polynomial coefficient dynamic range exceeds double precision at degree {}",
                hi - lo
            ));
        }
        let found = aberth(&core, budget)?;
        let groups = cluster(&found, budget)?;
        let mut roots: Vec<Z> = z.clone();
        let mut fixed: Vec<bool> = vec![true; lo];
        for g in &groups {
            if g.len() == 1 {
                roots.push(found[g[0]] * Z::new(rho, 0.0));
                fixed.push(false);
            } else {
                let mut mean = zero();
                for &i in g {
                    mean += found[i];
                }
                let mean = mean * Z::new(1.0 / g.len() as f64, 0.0);
                let spread = g
                    .iter()
                    .map(|&i| (found[i] - mean).abs())
                    .fold(0.0, f64::max);
                let mut mean = mean * Z::new(rho, 0.0);
                if mean.im.abs() <= (spread * rho).max(1e-9 * mean.abs()) {
                    mean.im = 0.0;
                }
                for _ in 0..g.len() {
                    roots.push(mean);
                    fixed.push(true);
                }
            }
        }
        refine(&p, &mut roots, &fixed, budget)?;
        let free: Vec<usize> = (0..roots.len()).filter(|&i| !fixed[i]).collect();
        for (a, &i) in free.iter().enumerate() {
            budget.poll()?;
            for &j in &free[a + 1..] {
                if (roots[i] - roots[j]).abs() <= 1e-9 * roots[i].abs().max(roots[j].abs()) {
                    return Err("Two pole-zero roots collapsed onto one during refinement".into());
                }
            }
        }
        z = roots;
    }
    let z = tidy(z)?;
    verify(&p, &z, rho, budget)?;
    Ok(Some(z))
}

/// `det(s_v) / prod(s_v - r_i)` must be one constant at scattered points,
/// including points one root-distance away from roots spread over the range.
fn verify(p: &Pencil, roots: &[Z], rho: f64, budget: &mut Budget<'_>) -> Result<(), String> {
    let mut points: Vec<Z> = Vec::new();
    for (r, a) in [(0.3, 0.9), (3.0, 2.3), (1.0, 5.0)] {
        points.push(Z::new(rho * r * f64::cos(a), rho * r * f64::sin(a)));
    }
    let mut by_size: Vec<Z> = roots.iter().copied().filter(|r| r.abs() > 0.0).collect();
    by_size.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
    let picks = by_size.len().min(8);
    for k in 0..picks {
        let r = by_size[if picks > 1 {
            k * (by_size.len() - 1) / (picks - 1)
        } else {
            0
        }];
        let (sn, cs) = (0.8f64).sin_cos();
        points.push(r * Z::new(1.7 * cs, 1.7 * sn));
    }
    let mut reference: Option<(Z, i64)> = None;
    for s in points {
        budget.tick(cube(p.dim()))?;
        let (d, _) = p.sample(s, budget)?;
        let q = product(roots, s);
        if d.is_zero() || !d.finite() || q.is_zero() || !q.finite() {
            return Err("Pole-zero verification hit a singular point".into());
        }
        let ratio = d.m / q.m;
        let e =
            d.e.checked_sub(q.e)
                .ok_or("Pole-zero verification exponent overflow")?;
        match reference {
            None => reference = Some((ratio, e)),
            Some((r0, e0)) => {
                let diff = e
                    .checked_sub(e0)
                    .ok_or("Pole-zero verification exponent overflow")?;
                let rel = (scale(ratio, diff) - r0).abs() / r0.abs();
                if rel > VERIFY || !rel.is_finite() {
                    return Err(format!(
                        "Pole-zero roots failed verification against the determinant (mismatch {rel:.1e})"
                    ));
                }
            }
        }
    }
    Ok(())
}

struct Problem {
    denominator: Pencil,
    numerator: Pencil,
    dmax: usize,
    input: Vec<f64>,
    output: Vec<f64>,
}

type Equation = std::collections::BTreeMap<usize, (f64, f64)>;

// A homogeneous, purely algebraic equation can be solved for one
// unobserved variable at every complex frequency. Substitute it into G
// and C together. This changes both determinants by the same constant
// factor and preserves all roots, including uncontrollable modes.
fn condense(
    rows: &mut [Equation],
    b: &[f64],
    out: &[f64],
    budget: &mut Budget<'_>,
) -> Result<Vec<usize>, String> {
    let n = rows.len();
    let mut kept = vec![true; n];
    let mut order: Vec<_> = (0..n)
        .filter(|&i| b[i] == 0. && rows[i].values().all(|&(_, c)| c == 0.))
        .collect();
    order.sort_by_key(|&i| rows[i].len());
    let mut entries: usize = rows.iter().map(Equation::len).sum();
    for i in order {
        let row = &rows[i];
        let peak = row.values().map(|a| a.0.abs()).fold(0., f64::max);
        let Some((&j, &(pivot, _))) = row
            .iter()
            .filter(|&(&k, _)| out[k] == 0.)
            .max_by(|a, b| a.1 .0.abs().total_cmp(&b.1 .0.abs()))
        else {
            continue;
        };
        if pivot == 0. || pivot.abs() < 1e-6 * peak {
            continue;
        }
        let row = std::mem::take(&mut rows[i]);
        entries -= row.len();
        kept[j] = false;
        budget.tick(n)?;
        for target in &mut *rows {
            let Some((g, c)) = target.remove(&j) else {
                continue;
            };
            entries -= 1;
            budget.tick(row.len())?;
            for (&k, &(value, _)) in &row {
                if k == j || value == 0. {
                    continue;
                }
                let ratio = value / pivot;
                let entry = target.entry(k).or_insert_with(|| {
                    entries += 1;
                    (0., 0.)
                });
                entry.0 -= g * ratio;
                entry.1 -= c * ratio;
                if !entry.0.is_finite() || !entry.1.is_finite() {
                    return Err("Non-finite pole-zero elimination".into());
                }
                if budget.limits.exceeds(entries, sparse::MAX_ENTRIES) {
                    return Err(budget.resource(entries, "Pole-zero fill limit exceeded"));
                }
            }
        }
    }
    Ok((0..n).filter(|&i| kept[i]).collect())
}

struct System {
    rows: Vec<Equation>,
    b: Vec<f64>,
    out: Vec<f64>,
}
#[test]
fn pole_zero_fill_is_resource() {
    let flag = AtomicBool::new(false);
    let mut budget = new_budget(&flag);
    budget.context.running = true;
    // Eliminating the first equation fills the other rows.
    let n = 710;
    let mut rows = vec![Equation::from([(0, (1., 0.))]); n];
    rows[0] = (0..n).map(|j| (j, (1., 0.))).collect();
    rows[0].insert(0, (2., 0.));
    let mut b = vec![1.; n];
    b[0] = 0.;
    assert_eq!(
        condense(&mut rows, &b, &vec![0.; n], &mut budget).unwrap_err(),
        "Pole-zero fill limit exceeded"
    );
    assert!(matches!(budget.context.fatal, Some(Stop::Resource { .. })));
}

fn assemble(
    c: &Circuit,
    lin: sparse::Stamps,
    (ip, im, op, om): (usize, usize, usize, usize),
    voltage: bool,
    budget: &mut Budget<'_>,
) -> Result<System, String> {
    let mut rows = lin.into_pencil(budget)?;
    let m0 = rows.len();
    let mut branch = None;
    let mut extra = 0;
    if voltage {
        for d in &c.devices {
            if d.name.starts_with('v') && d.nodes.len() >= 2 {
                let (p, n) = (d.nodes[0], d.nodes[1]);
                if (p == ip && n == im) || (p == im && n == ip) {
                    branch = d.branch;
                    break;
                }
            }
        }
        if branch.is_none() {
            extra = 1;
        }
    }
    let m = m0
        .checked_add(extra)
        .ok_or_else(|| budget.resource(usize::MAX, "Pole-zero system size overflow"))?;
    rows.resize_with(m, Equation::new);
    // VSRCpzLoad opens AC excitations. Keep the incidence column for
    // current probes, but enforce zero current instead of zero voltage.
    // A source chosen as the voltage test port still supplies the drive.
    for d in &c.devices {
        if d.name.starts_with('v') && d.source.ac_given && d.branch != branch {
            let row = d.branch.ok_or("Invalid AC branch")?;
            rows[row].clear();
            rows[row].insert(row, (1., 0.));
        }
    }
    let mut b = vec![0.0; m];
    let put = |v: &mut Vec<f64>, node: usize, x: f64| {
        if node != 0 {
            v[node] += x;
        }
    };
    if voltage {
        match branch {
            Some(i) if i != 0 => b[i] = 1.0,
            Some(_) => return Err("Invalid source branch".into()),
            None => {
                b[m0] = 1.0;
                for (node, sign) in [(ip, 1.0), (im, -1.0)] {
                    if node != 0 {
                        rows[m0].insert(node, (sign, 0.));
                        rows[node].insert(m0, (sign, 0.));
                    }
                }
            }
        }
    } else {
        put(&mut b, ip, 1.0);
        put(&mut b, im, -1.0);
    }
    let mut out = vec![0.0; m];
    put(&mut out, op, 1.0);
    put(&mut out, om, -1.0);
    if b.iter().all(|v| *v == 0.0) || out.iter().all(|v| *v == 0.0) {
        return Err("The input or output nodes are all ground".into());
    }
    // Ground is an identity row in the sparse stamps.
    rows[0].clear();
    Ok(System { rows, b, out })
}

fn build(system: System, budget: &mut Budget<'_>) -> Result<Problem, String> {
    let System { mut rows, b, out } = system;
    let m = rows.len();
    let cols = if m > sparse::CROSSOVER {
        condense(&mut rows, &b, &out, budget)?
            .into_iter()
            .filter(|&j| j != 0)
            .collect::<Vec<_>>()
    } else {
        (1..m).collect()
    };
    let m = cols.len();
    if budget.limits.exceeds(m, matrix::MAX_DIM) {
        return Err(budget.resource(
            m,
            &format!(
                "Pole-zero system has {m} unknowns after algebraic elimination (limit {})",
                matrix::MAX_DIM
            ),
        ));
    }
    let m1 = m
        .checked_add(1)
        .ok_or_else(|| budget.resource(usize::MAX, "Pole-zero system size overflow"))?;
    let cells = m1
        .checked_mul(m1)
        .ok_or_else(|| budget.resource(usize::MAX, "Pole-zero system size overflow"))?;
    let mut g = Vec::new();
    let mut cm = Vec::new();
    let mut input = Vec::new();
    for v in [&mut g, &mut cm] {
        v.try_reserve_exact(m).map_err(|_| {
            budget.resource(
                cells,
                &format!("Not enough memory for {m}x{m} pole-zero matrix"),
            )
        })?;
    }
    input
        .try_reserve_exact(m)
        .map_err(|_| budget.resource(m, "Not enough memory for pole-zero input vector"))?;
    for (i, row) in rows.iter().enumerate().filter(|(_, r)| !r.is_empty()) {
        budget.poll()?;
        let mut gr = Vec::new();
        let mut cr = Vec::new();
        for v in [&mut gr, &mut cr] {
            v.try_reserve_exact(m).map_err(|_| {
                budget.resource(
                    cells,
                    &format!("Not enough memory for {m}x{m} pole-zero matrix"),
                )
            })?;
        }
        for j in &cols {
            let (gv, cv) = row.get(j).copied().unwrap_or_default();
            gr.push(gv);
            cr.push(cv);
        }
        g.push(gr);
        cm.push(cr);
        input.push(b[i]);
    }
    if g.len() != m || m == 0 {
        return Err("Singular pole-zero circuit matrix".into());
    }
    let out: Vec<_> = cols.iter().map(|&j| out[j]).collect();
    let b = input;
    if g.iter().chain(&cm).flatten().any(|v| !v.is_finite()) {
        return Err("Non-finite small-signal matrix".into());
    }
    let mut gb = matrix::alloc_square(m1, 0.0, "pole-zero numerator matrix")
        .map_err(|e| budget.resource(cells, &e))?;
    let mut cb = matrix::alloc_square(m1, 0.0, "pole-zero numerator capacitance matrix")
        .map_err(|e| budget.resource(cells, &e))?;
    for i in 0..m {
        budget.poll()?;
        gb[i][..m].copy_from_slice(&g[i]);
        cb[i][..m].copy_from_slice(&cm[i]);
        gb[i][m] = b[i];
        gb[m][i] = out[i];
    }
    let dmax = cm
        .iter()
        .filter(|r| r.iter().any(|v| *v != 0.0))
        .count()
        .min((0..m).filter(|&j| cm.iter().any(|r| r[j] != 0.0)).count());
    if budget.limits.exceeds(dmax, MAX_DEGREE) {
        return Err(budget.resource(
            dmax,
            &format!(
                "Pole-zero analysis supports at most {MAX_DEGREE} reactive unknowns, found {dmax}"
            ),
        ));
    }
    Ok(Problem {
        denominator: Pencil { g, c: cm },
        numerator: Pencil { g: gb, c: cb },
        dmax,
        input: b,
        output: out,
    })
}

/// True when `c' (G+sC)^-1 b` vanishes (to rounding) at every test point, i.e.
/// the output never responds to the input. The comparison is against the
/// size of the individual terms, so a legitimately tiny gain is not mistaken
/// for zero.
fn response_vanishes(p: &Problem, rho: f64, budget: &mut Budget<'_>) -> Result<bool, String> {
    let n = p.denominator.dim();
    let b: Vec<Z> = p.input.iter().map(|&v| Z::new(v, 0.0)).collect();
    for (r, a) in [(1.0, 0.9), (0.2, 2.3), (5.0, 4.0), (1.0, 0.0)] {
        budget.tick(2 * cube(n))?;
        let s = Z::new(rho * r * f64::cos(a), rho * r * f64::sin(a));
        let lu = factor(p.denominator.at(s, budget)?, budget)?;
        if lu.det.is_zero() {
            continue;
        }
        let x = lu.solve(&b, budget)?;
        let (mut h, mut mag) = (zero(), 0.0);
        for (&c, xi) in p.output.iter().zip(&x) {
            let t = Z::new(c, 0.0) * *xi;
            h += t;
            mag += t.abs();
        }
        if !mag.is_finite() {
            return Err("Non-finite transfer function sample".into());
        }
        if mag > 0.0 && h.abs() > 1e-9 * mag {
            return Ok(false);
        }
    }
    Ok(true)
}

fn cancel(poles: &mut Vec<Z>, zeros: &mut Vec<Z>, budget: &mut Budget<'_>) -> Result<(), String> {
    let mut i = 0;
    while i < zeros.len() {
        budget.poll()?;
        let z = zeros[i];
        let hit = poles
            .iter()
            .enumerate()
            .map(|(k, p)| (k, (*p - z).abs(), p.abs().max(z.abs())))
            .filter(|(_, d, m)| *d <= CANCEL * *m)
            .min_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((k, _, _)) = hit {
            poles.remove(k);
            zeros.remove(i);
        } else {
            i += 1;
        }
    }
    Ok(())
}

pub(crate) fn run(
    c: &Circuit,
    args: &[String],
    budget: &mut Budget<'_>,
    report: &mut String,
) -> Result<Plot, String> {
    let [n1, n2, n3, n4, kind, which] = args else {
        return Err("Expected `<n1> <n2> <n3> <n4> cur|vol pol|zer|pz`".into());
    };
    let voltage = match kind.as_str() {
        "vol" => true,
        "cur" => false,
        _ => {
            return Err(format!(
                "Pole-zero input type must be cur or vol, got {kind}"
            ))
        }
    };
    let (want_poles, want_zeros) = match which.as_str() {
        "pol" => (true, false),
        "zer" => (false, true),
        "pz" => (true, true),
        _ => {
            return Err(format!(
                "Pole-zero mode must be pol, zer or pz, got {which}"
            ))
        }
    };
    let nodes = (c.node(n1)?, c.node(n2)?, c.node(n3)?, c.node(n4)?);
    let (ip, im, op, om) = nodes;
    if ip == im {
        return Err("Pole-zero input is shorted".into());
    }
    if op == om {
        return Err("Pole-zero output is shorted".into());
    }
    if voltage && ip == op && im == om {
        return Err("Pole-zero transfer function is unity".into());
    }
    if voltage && ip == om && im == op {
        return Err("Pole-zero transfer function is -1".into());
    }
    budget.tick(1)?;
    let bias = solve(c, budget)?;
    budget.phase(crate::Phase::Analysis)?;
    let lin = system::sparse_ac(c, &bias)?;
    let system = assemble(c, lin, nodes, voltage, budget)?;
    let (poles, zeros) = if c.devices.iter().any(|d| d.cider.is_some()) {
        mesh::search(c, system, want_poles, want_zeros, budget, report)?
    } else {
        polynomial(build(system, budget)?, want_zeros, budget)?
    };
    plot(poles, zeros, want_poles, want_zeros, budget)
}
fn polynomial(
    problem: Problem,
    want_zeros: bool,
    budget: &mut Budget<'_>,
) -> Result<(Vec<Z>, Vec<Z>), String> {
    let norm = |m: &Vec<Vec<f64>>| {
        let peak = m.iter().flatten().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        if peak == 0.0 || !peak.is_finite() {
            peak
        } else {
            peak * m
                .iter()
                .flatten()
                .map(|v| (v / peak).powi(2))
                .sum::<f64>()
                .sqrt()
        }
    };
    let rho = {
        let (g, cc) = (norm(&problem.denominator.g), norm(&problem.denominator.c));
        if cc > 0.0 && g > 0.0 && cc.is_finite() && g.is_finite() {
            let ratio = g / cc;
            if ratio.is_finite() && ratio > 0.0 {
                ratio
            } else {
                1.0
            }
        } else {
            1.0
        }
    };
    let Some(mut poles) = find_roots(&problem.denominator, rho, problem.dmax, true, budget)? else {
        return Err(
            "The circuit matrix is singular for every frequency (floating node, source loop or inconsistent constraint)"
                .into(),
        );
    };
    let zeros = if want_zeros {
        if response_vanishes(&problem, rho, budget)? {
            return Err(
            "The transfer function is identically zero: the output does not respond to the input"
                .into(),
        );
        }
        let Some(mut zeros) = find_roots(&problem.numerator, rho, problem.dmax, false, budget)?
        else {
            return Err("The numerator polynomial of the transfer function vanished".into());
        };
        cancel(&mut poles, &mut zeros, budget)?;
        zeros
    } else {
        Vec::new()
    };
    Ok((poles, zeros))
}
fn plot(
    poles: Vec<Z>,
    zeros: Vec<Z>,
    want_poles: bool,
    want_zeros: bool,
    budget: &mut Budget<'_>,
) -> Result<Plot, String> {
    let mut plot = Plot {
        name: "Pole-Zero Analysis".into(),
        axis: "Pole-zero".into(),
        x: vec![0.0],
        traces: Vec::new(),
    };
    let mut add = |name: String, unit: &str, v: f64| {
        plot.traces.push(Trace {
            name,
            unit: unit.into(),
            values: vec![v],
        })
    };
    let mut total = 0usize;
    if want_poles {
        total = total.saturating_add(1usize.saturating_add(poles.len().saturating_mul(2)));
    }
    if want_zeros {
        total = total.saturating_add(1usize.saturating_add(zeros.len().saturating_mul(2)));
    }
    budget.output(total.saturating_add(1))?;
    for (label, list, wanted) in [("pole", &poles, want_poles), ("zero", &zeros, want_zeros)] {
        if !wanted {
            continue;
        }
        add(format!("count({label}s)"), "", list.len() as f64);
        for (i, r) in list.iter().enumerate() {
            add(format!("real({label}({}))", i + 1), "1/s", r.re);
            add(format!("imag({label}({}))", i + 1), "1/s", r.im);
        }
    }
    Ok(plot)
}

#[cfg(test)]
mod root_search_tests {
    use super::*;

    fn pencil(n: usize) -> Pencil {
        let m = |scale: f64| -> Vec<Vec<f64>> {
            (0..n)
                .map(|i| (0..n).map(|j| scale * (i * n + j) as f64).collect())
                .collect()
        };
        Pencil {
            g: m(1.0),
            c: m(0.5),
        }
    }

    #[test]
    fn pencil_copy_matches_source() {
        let flag = AtomicBool::new(false);
        let mut budget = new_budget(&flag);
        let p = pencil(5);
        let q = p.try_clone(&mut budget).unwrap();
        assert_eq!(q.g, p.g);
        assert_eq!(q.c, p.c);
    }

    #[test]
    fn pencil_copy_stops_when_cancelled() {
        let flag = AtomicBool::new(true);
        let mut budget = new_budget(&flag);
        assert!(pencil(5).try_clone(&mut budget).is_err());
    }

    #[test]
    fn find_roots_stops_when_cancelled_before_copying() {
        let flag = AtomicBool::new(true);
        let mut budget = new_budget(&flag);
        assert!(find_roots(&pencil(4), 1.0, 4, true, &mut budget).is_err());
    }

    #[test]
    fn merge_keeps_the_best_resolved_circle_per_coefficient() {
        let flag = AtomicBool::new(false);
        let mut budget = new_budget(&flag);
        // Coefficient 1 is below TRIM on the first circle and only resolved
        // on the second; 0 and 2 are best resolved on the first.
        let all = [
            Coef::new(1.0, 0, vec![1.0, 1e-14, 0.5]),
            Coef::new(10.0, 3, vec![1e-3, 1.0, 2e-3]),
        ];
        let (ln, sign) = merge(&all, &mut budget).unwrap();
        assert_eq!(sign, vec![1.0, 1.0, 1.0]);
        assert!(ln[0].abs() < 1e-12);
        let want1 = 3.0 * std::f64::consts::LN_2 - 10f64.ln();
        assert!((ln[1] - want1).abs() < 1e-12);
        assert!((ln[2] - 0.5f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn merge_marks_unresolved_coefficients() {
        let flag = AtomicBool::new(false);
        let mut budget = new_budget(&flag);
        let all = [Coef::new(1.0, 0, vec![1.0, 1e-15])];
        let (ln, sign) = merge(&all, &mut budget).unwrap();
        assert_eq!(sign[1], 0.0);
        assert_eq!(ln[1], f64::NEG_INFINITY);
    }

    #[test]
    fn merge_stops_when_cancelled() {
        let flag = AtomicBool::new(true);
        let mut budget = new_budget(&flag);
        let all = [Coef::new(1.0, 0, vec![1.0, 0.5])];
        assert!(merge(&all, &mut budget).is_err());
    }

    #[test]
    fn cancel_removes_matching_pairs_only() {
        let flag = AtomicBool::new(false);
        let mut budget = new_budget(&flag);
        let mut poles = vec![Z::new(-1.0, 0.0), Z::new(-5.0, 2.0), Z::new(-9.0, 0.0)];
        let mut zeros = vec![Z::new(-1.0 - 1e-8, 0.0), Z::new(-3.0, 0.0)];
        cancel(&mut poles, &mut zeros, &mut budget).unwrap();
        assert_eq!(poles.len(), 2);
        assert_eq!(zeros.len(), 1);
        assert_eq!(zeros[0].re, -3.0);
        assert!(poles.iter().all(|p| p.re != -1.0));
    }

    #[test]
    fn cancel_stops_when_cancelled() {
        let flag = AtomicBool::new(true);
        let mut budget = new_budget(&flag);
        let mut poles = vec![Z::new(-1.0, 0.0)];
        let mut zeros = vec![Z::new(-1.0, 0.0)];
        assert!(cancel(&mut poles, &mut zeros, &mut budget).is_err());
    }

    #[test]
    fn fine_radii_only_for_unbounded_beyond_legacy_degree() {
        for dmax in [0, 64, 65, MAX_DEGREE] {
            assert!(!wants_fine_radii(Limits::Bounded, true, dmax));
            assert!(!wants_fine_radii(Limits::Unbounded, true, dmax));
        }
        for dmax in [MAX_DEGREE + 1, 4 * MAX_DEGREE] {
            assert!(!wants_fine_radii(Limits::Bounded, true, dmax));
            assert!(wants_fine_radii(Limits::Unbounded, true, dmax));
            assert!(!wants_fine_radii(Limits::Unbounded, false, dmax));
        }
    }
}
