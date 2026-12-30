//! Dense linear algebra for the circuit solvers: complex numbers and scaled
//! LU factorisation with singularity detection and accuracy checks.
//!
//! The algorithms follow the behaviour of ngspice's sparse package
//! (`spOrderAndFactor`, `RealRowColElimination`, `ComplexRowColElimination`,
//! `MatrixIsSingular`, `spRoundoff`/`spCondition`): Gaussian elimination with
//! a magnitude pivot search (complex magnitudes use the 1-norm `|re|+|im|`),
//! a pivot that must be non-zero and large against the rest of its column,
//! and an error when no acceptable pivot exists.  The sparse ordering
//! heuristics (Markowitz products, diagonal preference) only exist there to
//! limit fill-in and are not reproduced: matrices here are dense, bounded by
//! [`MAX_DIM`] under [`Limits::Bounded`] and lifted under
//! [`Limits::Unbounded`], and full column pivoting is more stable than a
//! diagonal preference with a relative threshold of 1e-3.
//!
//! On top of that the factorisation
//!   * equilibrates rows and columns with exact powers of two so that the
//!     pivot test is independent of the physical units of every equation
//!     (conductances of 1e-12 next to unit branch equations),
//!   * rejects matrices that are singular to working precision, using the
//!     pivot sizes and a Hager/Higham estimate of the 1-norm condition number,
//!   * refines every solution against the unscaled matrix and refuses
//!     answers whose componentwise backward error stays above a bound.
//!
//! Ground handling is the caller's: the system handed to [`real`] or
//! [`complex`] is the full matrix including node 0.  [`pin_ground`] applies
//! the documented convention (row 0 becomes the identity row, right hand side
//! zero) when a caller wants it done for them.

use crate::sparse::Row;
use crate::{Budget, Limits};
use std::fmt::Debug;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// Largest accepted matrix dimension under [`Limits::Bounded`] (solver
/// dimension including ground).
pub(crate) const MAX_DIM: usize = 512;

/// Allocate a `len`-element vector fallibly instead of aborting on OOM.
pub(crate) fn alloc_vec<T: Clone>(len: usize, value: T, what: &str) -> Result<Vec<T>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| format!("not enough memory for {what}"))?;
    out.resize(len, value);
    Ok(out)
}

/// Allocate an `n x n` dense matrix fallibly, checking `n * n` for overflow.
pub(crate) fn alloc_square<T: Clone>(
    n: usize,
    value: T,
    what: &str,
) -> Result<Vec<Vec<T>>, String> {
    let _ = n
        .checked_mul(n)
        .ok_or_else(|| format!("matrix dimension {n} overflows size calculations for {what}"))?;
    let mut rows = Vec::new();
    rows.try_reserve_exact(n)
        .map_err(|_| format!("not enough memory for {n}x{n} {what}"))?;
    for _ in 0..n {
        let mut row = Vec::new();
        row.try_reserve_exact(n)
            .map_err(|_| format!("not enough memory for {n}x{n} {what}"))?;
        row.resize(n, value.clone());
        rows.push(row);
    }
    Ok(rows)
}

#[derive(Debug)]
enum SolveErr {
    /// Non-recoverable failure (cancellation, policy limit, allocation/size
    /// overflow, or invalid input/options). Never retried.
    Fatal(String),
    /// Numerical failure (singularity, ill-conditioning, overflow, or residual
    /// accuracy). Eligible for rescaling or reduction retries.
    Numerical(String),
}

impl SolveErr {
    fn into_string(self) -> String {
        match self {
            Self::Fatal(s) | Self::Numerical(s) => s,
        }
    }
}

fn poll_budget(budget: &mut Option<&mut Budget<'_>>) -> Result<(), SolveErr> {
    if let Some(b) = budget.as_deref_mut() {
        b.poll().map_err(SolveErr::Fatal)?;
    }
    Ok(())
}

fn resource_fatal(
    budget: &mut Option<&mut Budget<'_>>,
    requested: usize,
    detail: String,
) -> SolveErr {
    if let Some(b) = budget.as_deref_mut() {
        SolveErr::Fatal(b.resource(requested, &detail))
    } else {
        SolveErr::Fatal(detail)
    }
}

const EPS: f64 = f64::EPSILON;
const MAX_REFINE: usize = 5;
const MAX_ESTIMATE_ITERATIONS: usize = 5;

// ---------------------------------------------------------------------------
// Complex numbers
// ---------------------------------------------------------------------------

/// A complex number in Cartesian form.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub(crate) struct Z {
    pub re: f64,
    pub im: f64,
}

impl Z {
    pub(crate) const ZERO: Z = Z { re: 0.0, im: 0.0 };
    pub(crate) const ONE: Z = Z { re: 1.0, im: 0.0 };
    #[cfg(test)]
    pub(crate) const I: Z = Z { re: 0.0, im: 1.0 };

    pub(crate) const fn new(re: f64, im: f64) -> Self {
        Z { re, im }
    }

    /// Modulus, computed without intermediate overflow.
    pub(crate) fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    /// Argument in radians, in `(-pi, pi]`.
    pub(crate) fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }

    pub(crate) fn conj(self) -> Self {
        Z::new(self.re, -self.im)
    }

    /// `mag * exp(j * radians)`.
    pub(crate) fn from_polar(mag: f64, radians: f64) -> Self {
        Z::new(mag * radians.cos(), mag * radians.sin())
    }

    /// Squared modulus; may overflow where [`Z::abs`] would not.
    pub(crate) fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[cfg(test)]
    pub(crate) fn recip(self) -> Self {
        Z::ONE / self
    }

    pub(crate) fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
}

impl From<f64> for Z {
    fn from(re: f64) -> Self {
        Z::new(re, 0.0)
    }
}

impl Add for Z {
    type Output = Z;
    fn add(self, o: Z) -> Z {
        Z::new(self.re + o.re, self.im + o.im)
    }
}

impl Sub for Z {
    type Output = Z;
    fn sub(self, o: Z) -> Z {
        Z::new(self.re - o.re, self.im - o.im)
    }
}

impl Mul for Z {
    type Output = Z;
    fn mul(self, o: Z) -> Z {
        Z::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}

/// Division with Smith's scaling, so that `|z|^2` of the divisor is never
/// formed.  Division by exactly zero follows IEEE semantics per component
/// (infinities or NaN); the solvers never divide by an unchecked pivot.
impl Div for Z {
    type Output = Z;
    fn div(self, o: Z) -> Z {
        let (a, b, c, d) = (self.re, self.im, o.re, o.im);
        if c == 0.0 && d == 0.0 {
            return Z::new(a / c, b / c);
        }
        if c.abs() >= d.abs() {
            let r = d / c;
            let den = c + d * r;
            Z::new((a + b * r) / den, (b - a * r) / den)
        } else {
            let r = c / d;
            let den = c * r + d;
            Z::new((a * r + b) / den, (b * r - a) / den)
        }
    }
}

impl Neg for Z {
    type Output = Z;
    fn neg(self) -> Z {
        Z::new(-self.re, -self.im)
    }
}

impl AddAssign for Z {
    fn add_assign(&mut self, o: Z) {
        self.re += o.re;
        self.im += o.im;
    }
}

impl SubAssign for Z {
    fn sub_assign(&mut self, o: Z) {
        self.re -= o.re;
        self.im -= o.im;
    }
}

impl MulAssign for Z {
    fn mul_assign(&mut self, o: Z) {
        *self = *self * o;
    }
}

impl DivAssign for Z {
    fn div_assign(&mut self, o: Z) {
        *self = *self / o;
    }
}

impl Mul<f64> for Z {
    type Output = Z;
    fn mul(self, k: f64) -> Z {
        Z::new(self.re * k, self.im * k)
    }
}

impl Mul<Z> for f64 {
    type Output = Z;
    fn mul(self, z: Z) -> Z {
        Z::new(self * z.re, self * z.im)
    }
}

impl Div<f64> for Z {
    type Output = Z;
    fn div(self, k: f64) -> Z {
        Z::new(self.re / k, self.im / k)
    }
}

// ---------------------------------------------------------------------------
// Scalar abstraction shared by the real and complex factorisations
// ---------------------------------------------------------------------------

/// Operations the factorisation needs from `f64` and [`Z`].
pub(crate) trait Scalar:
    Copy
    + Debug
    + Default
    + PartialEq
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
{
    fn zero() -> Self;
    /// Cheap magnitude used for pivot selection (`|re|+|im|`, as ngspice's
    /// `CMPLX_1_NORM`).
    fn abs1(self) -> f64;
    /// True modulus, used for norms.
    fn modulus(self) -> f64;
    fn conj(self) -> Self;
    fn is_finite(self) -> bool;
    fn scale(self, k: f64) -> Self;
    /// `self / |self|`, or one for zero.
    fn unit(self) -> Self;
    fn real_part(self) -> f64;
    fn from_real(x: f64) -> Self;
}

impl Scalar for f64 {
    fn zero() -> Self {
        0.0
    }
    fn abs1(self) -> f64 {
        self.abs()
    }
    fn modulus(self) -> f64 {
        self.abs()
    }
    fn conj(self) -> Self {
        self
    }
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
    fn scale(self, k: f64) -> Self {
        self * k
    }
    fn unit(self) -> Self {
        if self < 0.0 {
            -1.0
        } else {
            1.0
        }
    }
    fn real_part(self) -> f64 {
        self
    }
    fn from_real(x: f64) -> Self {
        x
    }
}

impl Scalar for Z {
    fn zero() -> Self {
        Z::ZERO
    }
    fn abs1(self) -> f64 {
        self.re.abs() + self.im.abs()
    }
    fn modulus(self) -> f64 {
        self.abs()
    }
    fn conj(self) -> Self {
        Z::conj(self)
    }
    fn is_finite(self) -> bool {
        Z::is_finite(self)
    }
    fn scale(self, k: f64) -> Self {
        self * k
    }
    fn unit(self) -> Self {
        let m = self.abs();
        if m == 0.0 {
            Z::ONE
        } else {
            self / m
        }
    }
    fn real_part(self) -> f64 {
        self.re
    }
    fn from_real(x: f64) -> Self {
        Z::new(x, 0.0)
    }
}

// ---------------------------------------------------------------------------
// Options and report
// ---------------------------------------------------------------------------

/// Thresholds of the singularity and accuracy checks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Options {
    /// Smallest accepted reciprocal condition number of the equilibrated
    /// matrix.  `None` selects
    /// `n * EPSILON` (no digit of the answer can be trusted below that).
    /// `Some(0.0)` accepts anything that is not exactly singular.
    pub min_rcond: Option<f64>,
    /// Largest accepted componentwise relative backward error
    /// `max_i |r_i| / (|A||x| + |b|)_i` after iterative refinement.
    pub max_backward_error: f64,
    /// Policy ceiling for the matrix dimension.
    pub limits: Limits,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            min_rcond: None,
            max_backward_error: 1e-10,
            limits: Limits::Bounded,
        }
    }
}

/// Quality figures of one solve.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Report {
    /// Reciprocal 1-norm condition estimate of the equilibrated matrix.
    pub rcond: f64,
    /// Componentwise backward error of the returned solution.
    pub backward_error: f64,
    /// Heuristic bound `max(backward_error, EPSILON) / rcond` on the relative
    /// error of the solution.
    pub forward_error: f64,
    /// Element growth of the factorisation (largest `|U|` over largest `|A|`
    /// of the equilibrated matrix).
    pub growth: f64,
    /// Number of refinement corrections applied.
    pub refinements: usize,
}

// ---------------------------------------------------------------------------
// LU factorisation
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Normal,
    Transpose,
    Hermitian,
}

/// Which system a refined solve addresses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Op {
    /// `A x = b`.
    Normal,
    /// `A^T x = b` (plain transpose, no conjugation); used by adjoint
    /// analyses.
    Transpose,
}

/// Equilibrated LU factorisation `P R A C = L U` with the unscaled matrix
/// kept for residual evaluation.
#[derive(Clone, Debug)]
pub(crate) struct Lu<T: Scalar> {
    n: usize,
    a: Vec<T>,
    lu: Vec<T>,
    // First and last nonzero per row and column after pivoting and fill.
    row_span: Vec<(usize, usize)>,
    col_span: Vec<(usize, usize)>,
    perm: Vec<usize>,
    rs: Vec<f64>,
    cs: Vec<f64>,
    rcond: f64,
    growth: f64,
    opts: Options,
}

/// Real factorisation.
#[cfg(test)]
pub(crate) type RealLu = Lu<f64>;
/// Complex factorisation.
#[cfg(test)]
pub(crate) type ComplexLu = Lu<Z>;

/// Exact power of two close to `x` from below, for `x > 0` (clamped so the
/// result stays a normal number).
fn pow2_floor(x: f64) -> f64 {
    let e = x.log2().floor();
    let e = if e.is_nan() {
        0.0
    } else {
        e.clamp(-1020.0, 1020.0)
    };
    f64::from_bits(((e as i64 + 1023) as u64) << 52)
}

impl<T: Scalar> Lu<T> {
    /// Factors `a` with the default [`Options`].
    #[cfg(test)]
    pub(crate) fn factor(a: &[Vec<T>]) -> Result<Self, String> {
        Self::factor_with(a, Options::default())
    }

    /// Factors `a` using the policy and cancellation state of `budget`.
    pub(crate) fn factor_in(a: &[Vec<T>], budget: &mut Budget<'_>) -> Result<Self, String> {
        let opts = Options {
            limits: budget.limits,
            ..Options::default()
        };
        Self::factor_inner(a, opts, Some(budget)).map_err(SolveErr::into_string)
    }

    #[cfg(test)]
    pub(crate) fn factor_with(a: &[Vec<T>], opts: Options) -> Result<Self, String> {
        Self::factor_inner(a, opts, None).map_err(SolveErr::into_string)
    }

    fn factor_inner(
        a: &[Vec<T>],
        opts: Options,
        mut budget: Option<&mut Budget<'_>>,
    ) -> Result<Self, SolveErr> {
        timed!("dense_factor");
        poll_budget(&mut budget)?;
        let n = a.len();
        if opts.limits.exceeds(n, MAX_DIM) {
            return Err(resource_fatal(
                &mut budget,
                n,
                format!("matrix dimension {n} exceeds the limit of {MAX_DIM}"),
            ));
        }
        for (i, row) in a.iter().enumerate() {
            if row.len() != n {
                return Err(SolveErr::Fatal(format!(
                    "matrix is not square: row {i} has {} entries, expected {n}",
                    row.len()
                )));
            }
        }
        let cells = n.checked_mul(n).ok_or_else(|| {
            resource_fatal(
                &mut budget,
                usize::MAX,
                format!("matrix dimension {n} overflows size calculations"),
            )
        })?;
        let mut flat = Vec::new();
        flat.try_reserve_exact(cells).map_err(|_| {
            resource_fatal(
                &mut budget,
                cells,
                format!("not enough memory for {n}x{n} matrix"),
            )
        })?;
        for (i, row) in a.iter().enumerate() {
            poll_budget(&mut budget)?;
            for (j, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    return Err(SolveErr::Fatal(format!(
                        "matrix entry ({i}, {j}) is not finite"
                    )));
                }
                flat.push(v);
            }
        }
        let min_rcond = match opts.min_rcond {
            Some(m) if m.is_nan() || m < 0.0 => {
                return Err(SolveErr::Fatal(
                    "invalid minimum reciprocal condition number".to_string(),
                ))
            }
            Some(m) => m,
            None => (n.max(1) as f64) * EPS,
        };
        if opts.max_backward_error <= 0.0 || !opts.max_backward_error.is_finite() {
            return Err(SolveErr::Fatal("invalid backward error bound".to_string()));
        }

        // Scaling rows first can make independent equations look parallel when
        // an unknown has very large coefficients everywhere, for example a
        // charge in coulombs. Scaling its column first tells them apart.
        match Self::eliminate(&flat, n, false, min_rcond, opts, &mut budget) {
            Ok(lu) => Ok(lu),
            Err(SolveErr::Fatal(e)) => Err(SolveErr::Fatal(e)),
            Err(SolveErr::Numerical(first)) => {
                match Self::eliminate(&flat, n, true, min_rcond, opts, &mut budget) {
                    Ok(lu) => Ok(lu),
                    Err(SolveErr::Fatal(e)) => Err(SolveErr::Fatal(e)),
                    Err(SolveErr::Numerical(_)) => Err(SolveErr::Numerical(first)),
                }
            }
        }
    }

    /// Power of two scales of the rows and columns, one side after the other.
    fn equilibrate(
        flat: &[T],
        n: usize,
        columns_first: bool,
        budget: &mut Option<&mut Budget<'_>>,
    ) -> Result<(Vec<f64>, Vec<f64>), SolveErr> {
        let mut rs =
            alloc_vec(n, 1.0, "equilibration scales").map_err(|e| resource_fatal(budget, n, e))?;
        let mut cs =
            alloc_vec(n, 1.0, "equilibration scales").map_err(|e| resource_fatal(budget, n, e))?;
        for columns in [columns_first, !columns_first] {
            let mut largest = alloc_vec(n, 0.0_f64, "equilibration norms")
                .map_err(|e| resource_fatal(budget, n, e))?;
            for i in 0..n {
                poll_budget(budget)?;
                for j in 0..n {
                    let k = if columns { j } else { i };
                    let v = flat[i * n + j].abs1();
                    largest[k] = largest[k].max(if columns { v * rs[i] } else { v * cs[j] });
                }
            }
            for (k, &m) in largest.iter().enumerate() {
                if m == 0.0 {
                    return Err(SolveErr::Numerical(if columns {
                        format!("singular matrix: unknown {k} appears in no equation")
                    } else {
                        format!("singular matrix: equation {k} has no nonzero coefficient")
                    }));
                }
                let scale = 1.0 / pow2_floor(m);
                if columns {
                    cs[k] = scale;
                } else {
                    rs[k] = scale;
                }
            }
        }
        Ok((rs, cs))
    }

    fn eliminate(
        flat: &[T],
        n: usize,
        columns_first: bool,
        min_rcond: f64,
        opts: Options,
        budget: &mut Option<&mut Budget<'_>>,
    ) -> Result<Self, SolveErr> {
        let (rs, cs) = Self::equilibrate(flat, n, columns_first, budget)?;
        let cells = flat.len();
        let mut lu = alloc_vec(cells, T::zero(), "LU factor matrix")
            .map_err(|e| resource_fatal(budget, cells, e))?;
        let mut anorm: f64 = 0.0;
        for j in 0..n {
            poll_budget(budget)?;
            let mut col = 0.0;
            for i in 0..n {
                let v = flat[i * n + j].scale(rs[i]).scale(cs[j]);
                if !v.is_finite() {
                    return Err(SolveErr::Numerical("factorisation overflowed".to_string()));
                }
                lu[i * n + j] = v;
                col += v.modulus();
            }
            anorm = anorm.max(col);
        }

        // Elimination with row pivoting on the equilibrated matrix.  Because
        // every column was scaled to a maximum near one, choosing the largest
        // entry of the column is scaled pivoting on the original equations.
        let mut perm: Vec<usize> = (0..n).collect();
        for k in 0..n {
            poll_budget(budget)?;
            let mut p = k;
            let mut best = lu[k * n + k].abs1();
            for i in k + 1..n {
                let m = lu[i * n + k].abs1();
                if m > best {
                    best = m;
                    p = i;
                }
            }
            if best <= 0.0 || !best.is_finite() {
                return Err(SolveErr::Numerical(format!(
                    "singular matrix: unknown {k} is not determined \
                     (largest remaining pivot {best:.3e} after scaling, equation {})",
                    perm[p]
                )));
            }
            if p != k {
                for j in 0..n {
                    lu.swap(k * n + j, p * n + j);
                }
                perm.swap(k, p);
            }
            let (top, bottom) = lu.split_at_mut((k + 1) * n);
            let pivot_row = &top[k * n..];
            let pivot = pivot_row[k];
            for row in bottom.chunks_mut(n) {
                let l = row[k] / pivot;
                row[k] = l;
                if l == T::zero() {
                    continue;
                }
                for j in k + 1..n {
                    row[j] -= l * pivot_row[j];
                }
            }
        }
        let mut row_span: Vec<_> = (0..n).map(|i| (i, i)).collect();
        let mut col_span = row_span.clone();
        let mut growth: f64 = 0.0;
        for i in 0..n {
            poll_budget(budget)?;
            for j in 0..n {
                let v = lu[i * n + j];
                if !v.is_finite() {
                    return Err(SolveErr::Numerical("factorisation overflowed".to_string()));
                }
                if v != T::zero() {
                    row_span[i].0 = row_span[i].0.min(j);
                    row_span[i].1 = row_span[i].1.max(j);
                    col_span[j].0 = col_span[j].0.min(i);
                    col_span[j].1 = col_span[j].1.max(i);
                }
                if j >= i {
                    growth = growth.max(v.abs1());
                }
            }
        }
        let mut a = Vec::new();
        a.try_reserve_exact(cells).map_err(|_| {
            resource_fatal(
                budget,
                cells,
                format!("not enough memory for {n}x{n} matrix"),
            )
        })?;
        a.extend_from_slice(flat);
        let mut f = Lu {
            n,
            a,
            lu,
            row_span,
            col_span,
            perm,
            rs,
            cs,
            rcond: 0.0,
            growth,
            opts,
        };
        let inv = f.inverse_norm1(budget)?;
        let rcond = if n == 0 {
            1.0
        } else if inv.is_finite() && inv > 0.0 && anorm > 0.0 {
            1.0 / (anorm * inv)
        } else {
            0.0
        };
        f.rcond = rcond;
        if rcond < min_rcond || rcond <= 0.0 || !rcond.is_finite() {
            return Err(SolveErr::Numerical(format!(
                "singular matrix: reciprocal condition estimate {rcond:.3e} is below {min_rcond:.3e}"
            )));
        }
        Ok(f)
    }

    #[cfg(test)]
    pub(crate) fn dim(&self) -> usize {
        self.n
    }

    /// Reciprocal condition estimate of the equilibrated matrix.
    #[cfg(test)]
    pub(crate) fn rcond(&self) -> f64 {
        self.rcond
    }

    /// Solves `A x = b` with refinement and accuracy checks.
    #[cfg(test)]
    pub(crate) fn solve(&self, b: &[T]) -> Result<(Vec<T>, Report), String> {
        self.solve_op_inner(b, Op::Normal, None)
            .map_err(SolveErr::into_string)
    }

    /// Solves `A x = b` with cancellation checks from `budget`.
    pub(crate) fn solve_in(
        &self,
        b: &[T],
        budget: &mut Budget<'_>,
    ) -> Result<(Vec<T>, Report), String> {
        self.solve_op_inner(b, Op::Normal, Some(budget))
            .map_err(SolveErr::into_string)
    }

    /// Solves `A^T x = b` with refinement and accuracy checks.
    #[cfg(test)]
    pub(crate) fn solve_transpose(&self, b: &[T]) -> Result<(Vec<T>, Report), String> {
        self.solve_op_inner(b, Op::Transpose, None)
            .map_err(SolveErr::into_string)
    }

    /// Solves `A^T x = b` with cancellation checks from `budget`.
    pub(crate) fn solve_transpose_in(
        &self,
        b: &[T],
        budget: &mut Budget<'_>,
    ) -> Result<(Vec<T>, Report), String> {
        self.solve_op_inner(b, Op::Transpose, Some(budget))
            .map_err(SolveErr::into_string)
    }

    #[cfg(test)]
    pub(crate) fn solve_op(&self, b: &[T], op: Op) -> Result<(Vec<T>, Report), String> {
        self.solve_op_inner(b, op, None)
            .map_err(SolveErr::into_string)
    }

    fn solve_op_inner(
        &self,
        b: &[T],
        op: Op,
        mut budget: Option<&mut Budget<'_>>,
    ) -> Result<(Vec<T>, Report), SolveErr> {
        timed!("solve");
        poll_budget(&mut budget)?;
        let n = self.n;
        if b.len() != n {
            return Err(SolveErr::Fatal(format!(
                "right-hand side has {} entries, expected {n}",
                b.len()
            )));
        }
        for (i, v) in b.iter().enumerate() {
            if !v.is_finite() {
                return Err(SolveErr::Fatal(format!(
                    "right-hand side entry {i} is not finite"
                )));
            }
        }
        let mode = match op {
            Op::Normal => Mode::Normal,
            Op::Transpose => Mode::Transpose,
        };
        // A row with a single coefficient fixes its unknown exactly. Roundoff
        // in back substitution otherwise leaves a tiny nonzero voltage on
        // a grounded source, giving unit componentwise backward error.
        let mut fixed = Vec::new();
        for (i, &rhs) in b.iter().enumerate() {
            poll_budget(&mut budget)?;
            let mut entries = (0..n).filter_map(|j| {
                let a = match op {
                    Op::Normal => self.a[i * n + j],
                    Op::Transpose => self.a[j * n + i],
                };
                (a != T::zero()).then_some((j, a))
            });
            if let Some((j, a)) = entries.next() {
                if entries.next().is_none() {
                    fixed.push((j, rhs / a));
                }
            }
        }
        let constrain = |mut x: Vec<T>| {
            for &(j, v) in &fixed {
                x[j] = v;
            }
            x
        };
        let mut x = constrain(self.solve_once(b, mode, &mut budget)?);
        let (mut r, mut berr) = self.residual_inner(b, &x, op, &mut budget)?;
        let mut refinements = 0;
        let mut last = 3.0;
        while berr > EPS && 2.0 * berr <= last && refinements < MAX_REFINE {
            poll_budget(&mut budget)?;
            let dx = self.solve_once(&r, mode, &mut budget)?;
            let trial = constrain(x.iter().zip(&dx).map(|(&a, &d)| a + d).collect());
            let (r2, b2) = self.residual_inner(b, &trial, op, &mut budget)?;
            if b2 >= berr || !b2.is_finite() {
                break;
            }
            last = berr;
            x = trial;
            r = r2;
            berr = b2;
            refinements += 1;
        }
        if x.iter().any(|v| !v.is_finite()) || !berr.is_finite() {
            return Err(SolveErr::Numerical(
                "solution is not finite (overflow in substitution)".to_string(),
            ));
        }
        if berr > self.opts.max_backward_error {
            return Err(SolveErr::Numerical(format!(
                "accuracy check failed: backward error {berr:.3e} exceeds {:.3e} \
                 (reciprocal condition estimate {:.3e})",
                self.opts.max_backward_error, self.rcond
            )));
        }
        let report = Report {
            rcond: self.rcond,
            backward_error: berr,
            forward_error: berr.max(EPS) / self.rcond,
            growth: self.growth,
            refinements,
        };
        Ok((x, report))
    }

    /// Residual `b - op(A) x` and componentwise backward error.
    ///
    /// The componentwise measure `|r_i| / (|A||x| + |b|)_i` alone is unfit
    /// for rows whose terms nearly vanish: a decaying solution (a long
    /// ladder, a stiff gmin step) leaves far rows at 1e-60 next to rows at
    /// unity, and rounding in the substitution is bounded by the norm of the
    /// whole system, not by those tiny terms, so such a row reports a backward
    /// error of one for an answer that is as accurate as the arithmetic
    /// permits.  Each residual is therefore first reduced by a rounding floor
    /// `(n + 1) * EPS * ||row||_1 * ||x||_inf`, evaluated on the equilibrated
    /// system so it does not depend on units.  Residuals above the floor
    /// (real accuracy loss) are still compared with the componentwise
    /// denominator in full.
    #[cfg(test)]
    fn residual(&self, b: &[T], x: &[T], op: Op) -> (Vec<T>, f64) {
        self.residual_inner(b, x, op, &mut None).unwrap()
    }

    fn residual_inner(
        &self,
        b: &[T],
        x: &[T],
        op: Op,
        budget: &mut Option<&mut Budget<'_>>,
    ) -> Result<(Vec<T>, f64), SolveErr> {
        let n = self.n;
        let mut r = Vec::new();
        r.try_reserve_exact(n)
            .map_err(|_| resource_fatal(budget, n, "not enough memory for residual".to_string()))?;
        let mut berr: f64 = 0.0;
        let safmin = f64::MIN_POSITIVE;
        let safe1 = (n as f64 + 1.0) * safmin;
        let safe2 = safe1 / EPS;
        // Scale factors of the unknowns of the equilibrated system
        // `A' = R A C` for this operator: `x = C x'` (`A^T`: `x = R x'`).
        let xs = match op {
            Op::Normal => &self.cs,
            Op::Transpose => &self.rs,
        };
        let xnorm = x
            .iter()
            .zip(xs)
            .map(|(v, &s)| v.abs1() / s)
            .fold(0.0, f64::max);
        let unit = (n as f64 + 1.0) * EPS * xnorm;
        for (i, &value) in b.iter().enumerate() {
            poll_budget(budget)?;
            let mut acc = value;
            let mut den = value.abs1();
            let mut row = 0.0;
            for (j, &xj) in x.iter().enumerate() {
                let aij = match op {
                    Op::Normal => self.a[i * n + j],
                    Op::Transpose => self.a[j * n + i],
                };
                acc -= aij * xj;
                den += aij.abs1() * xj.abs1();
                row += aij.abs1() * xs[j];
            }
            // `row` is the equilibrated row 1-norm expressed in the units of
            // equation `i`, so the floor needs no further scaling.
            let floor = unit * row;
            let num = (acc.abs1() - floor).max(0.0);
            let ratio = if !acc.abs1().is_finite() || !den.is_finite() || !floor.is_finite() {
                f64::INFINITY
            } else if num == 0.0 {
                0.0
            } else if den > safe2 {
                num / den
            } else {
                (num + safe1) / (den + safe1)
            };
            berr = berr.max(ratio);
            r.push(acc);
        }
        Ok((r, berr))
    }

    /// One substitution for the original (unscaled) system.
    fn solve_once(
        &self,
        b: &[T],
        mode: Mode,
        budget: &mut Option<&mut Budget<'_>>,
    ) -> Result<Vec<T>, SolveErr> {
        let n = self.n;
        match mode {
            Mode::Normal => {
                let mut v: Vec<T> = (0..n).map(|i| b[i].scale(self.rs[i])).collect();
                self.solve_scaled(&mut v, Mode::Normal, budget)?;
                Ok((0..n).map(|j| v[j].scale(self.cs[j])).collect())
            }
            _ => {
                let mut v: Vec<T> = (0..n).map(|j| b[j].scale(self.cs[j])).collect();
                self.solve_scaled(&mut v, mode, budget)?;
                Ok((0..n).map(|i| v[i].scale(self.rs[i])).collect())
            }
        }
    }

    /// Solves with the equilibrated matrix `A' = R A C` in place.
    fn solve_scaled(
        &self,
        v: &mut [T],
        mode: Mode,
        budget: &mut Option<&mut Budget<'_>>,
    ) -> Result<(), SolveErr> {
        timed!("triangular");
        let n = self.n;
        let lu = &self.lu;
        match mode {
            Mode::Normal => {
                let c = v.to_vec();
                for i in 0..n {
                    v[i] = c[self.perm[i]];
                }
                for i in 0..n {
                    poll_budget(budget)?;
                    let mut s = v[i];
                    for k in self.row_span[i].0..i {
                        s -= lu[i * n + k] * v[k];
                    }
                    v[i] = s;
                }
                for i in (0..n).rev() {
                    poll_budget(budget)?;
                    let mut s = v[i];
                    for k in i + 1..=self.row_span[i].1 {
                        s -= lu[i * n + k] * v[k];
                    }
                    v[i] = s / lu[i * n + i];
                }
            }
            Mode::Transpose | Mode::Hermitian => {
                let h = mode == Mode::Hermitian;
                let e = |x: T| if h { x.conj() } else { x };
                // U^T w = c
                for i in 0..n {
                    poll_budget(budget)?;
                    let mut s = v[i];
                    for k in self.col_span[i].0..i {
                        s -= e(lu[k * n + i]) * v[k];
                    }
                    v[i] = s / e(lu[i * n + i]);
                }
                // L^T t = w
                for i in (0..n).rev() {
                    poll_budget(budget)?;
                    let mut s = v[i];
                    for k in i + 1..=self.col_span[i].1 {
                        s -= e(lu[k * n + i]) * v[k];
                    }
                    v[i] = s;
                }
                let t = v.to_vec();
                for i in 0..n {
                    v[self.perm[i]] = t[i];
                }
            }
        }
        Ok(())
    }

    /// Hager/Higham estimate of `||A'^-1||_1`.
    fn inverse_norm1(&self, budget: &mut Option<&mut Budget<'_>>) -> Result<f64, SolveErr> {
        let n = self.n;
        if n == 0 {
            return Ok(0.0);
        }
        let mut x = vec![T::from_real(1.0 / n as f64); n];
        let mut est: f64 = 0.0;
        let mut previous = usize::MAX;
        for iter in 0..MAX_ESTIMATE_ITERATIONS {
            poll_budget(budget)?;
            let mut y = x.clone();
            self.solve_scaled(&mut y, Mode::Normal, budget)?;
            let norm: f64 = y.iter().map(|v| v.modulus()).sum();
            if !norm.is_finite() {
                return Ok(f64::INFINITY);
            }
            if iter > 0 && norm <= est {
                break;
            }
            est = norm;
            let mut z: Vec<T> = y.iter().map(|v| v.unit()).collect();
            self.solve_scaled(&mut z, Mode::Hermitian, budget)?;
            let (mut j, mut zmax) = (0, -1.0);
            for (i, v) in z.iter().enumerate() {
                let m = v.modulus();
                if m > zmax {
                    zmax = m;
                    j = i;
                }
            }
            let zx: f64 = z
                .iter()
                .zip(&x)
                .map(|(&zi, &xi)| (zi.conj() * xi).real_part())
                .sum();
            if (iter > 0 && zmax <= zx) || j == previous {
                break;
            }
            previous = j;
            x = vec![T::zero(); n];
            x[j] = T::from_real(1.0);
        }
        if n > 1 {
            poll_budget(budget)?;
            let mut alt: Vec<T> = (0..n)
                .map(|i| {
                    let s = if i % 2 == 0 { 1.0 } else { -1.0 };
                    T::from_real(s * (1.0 + i as f64 / (n as f64 - 1.0)))
                })
                .collect();
            self.solve_scaled(&mut alt, Mode::Normal, budget)?;
            let norm: f64 = alt.iter().map(|v| v.modulus()).sum();
            let temp = 2.0 * norm / (3.0 * n as f64);
            if temp.is_finite() && temp > est {
                est = temp;
            }
        }
        Ok(est)
    }
}

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

fn solve_dense<T: Scalar>(
    a: &[Vec<T>],
    b: &[T],
    opts: Options,
    mut budget: Option<&mut Budget<'_>>,
) -> Result<(Vec<T>, Report), SolveErr> {
    if b.len() != a.len() {
        return Err(SolveErr::Fatal(format!(
            "right-hand side has {} entries, expected {}",
            b.len(),
            a.len()
        )));
    }
    let lu = Lu::factor_inner(a, opts, budget.as_deref_mut())?;
    lu.solve_op_inner(b, Op::Normal, budget)
}

/// Solves the real system `a x = b` under [`Limits::Bounded`].
pub(crate) fn real(a: Vec<Vec<f64>>, b: Vec<f64>) -> Result<Vec<f64>, String> {
    solve_or_reduce(&a, &b, Limits::Bounded, None)
}

/// Solves the real system `a x = b` under `budget.limits` with cancellation.
pub(crate) fn real_in(
    a: &[Vec<f64>],
    b: &[f64],
    budget: &mut Budget<'_>,
) -> Result<Vec<f64>, String> {
    solve_or_reduce(a, b, budget.limits, Some(budget))
}

/// Solves the complex system `a x = b` under [`Limits::Bounded`].
pub(crate) fn complex(a: Vec<Vec<Z>>, b: Vec<Z>) -> Result<Vec<Z>, String> {
    solve_or_reduce(&a, &b, Limits::Bounded, None)
}

/// Solves the complex system `a x = b` under `budget.limits` with cancellation.
pub(crate) fn complex_in(a: &[Vec<Z>], b: &[Z], budget: &mut Budget<'_>) -> Result<Vec<Z>, String> {
    solve_or_reduce(a, b, budget.limits, Some(budget))
}

/// Solves `a x = b` after geometric scaling. A unit inductor next to a
/// capacitor of some picofarads puts 1e9 and 1e-10 in rows that share
/// unknowns, which scaling by the largest entries does not even out.
fn solve_balanced<T: Scalar>(
    a: &[Vec<T>],
    b: &[T],
    opts: Options,
    mut budget: Option<&mut Budget<'_>>,
) -> Result<Vec<T>, SolveErr> {
    let n = a.len();
    let (mut r, mut c) = (
        alloc_vec(n, 1., "balancing scales").map_err(|e| resource_fatal(&mut budget, n, e))?,
        alloc_vec(n, 1., "balancing scales").map_err(|e| resource_fatal(&mut budget, n, e))?,
    );
    let middle = |sizes: &mut dyn Iterator<Item = f64>| {
        let (low, high) = sizes
            .filter(|v| *v > 0.)
            .fold((f64::INFINITY, 0_f64), |(l, h), v| (l.min(v), h.max(v)));
        let scale = pow2_floor(1. / (low.sqrt() * high.sqrt()));
        if scale.is_normal() {
            scale
        } else {
            1.
        }
    };
    for _ in 0..8 {
        for i in 0..n {
            poll_budget(&mut budget)?;
            r[i] = middle(&mut (0..n).map(|j| a[i][j].modulus() * c[j]));
        }
        for j in 0..n {
            poll_budget(&mut budget)?;
            c[j] = middle(&mut (0..n).map(|i| a[i][j].modulus() * r[i]));
        }
    }
    let cells = n.checked_mul(n).ok_or_else(|| {
        resource_fatal(
            &mut budget,
            usize::MAX,
            format!("matrix dimension {n} overflows size calculations"),
        )
    })?;
    let mut scaled = Vec::new();
    scaled.try_reserve_exact(n).map_err(|_| {
        resource_fatal(
            &mut budget,
            cells,
            format!("not enough memory for {n}x{n} balanced matrix"),
        )
    })?;
    for (row, &ri) in a.iter().zip(&r) {
        poll_budget(&mut budget)?;
        let mut dst = Vec::new();
        dst.try_reserve_exact(n).map_err(|_| {
            resource_fatal(
                &mut budget,
                cells,
                format!("not enough memory for {n}x{n} balanced matrix"),
            )
        })?;
        for (&v, &cj) in row.iter().zip(&c) {
            let s = v.scale(ri * cj);
            if !s.is_finite() {
                return Err(SolveErr::Numerical(
                    "balanced scaling overflowed".to_string(),
                ));
            }
            dst.push(s);
        }
        scaled.push(dst);
    }
    let rhs: Vec<T> = b.iter().zip(&r).map(|(&v, &ri)| v.scale(ri)).collect();
    if rhs.iter().any(|v| !v.is_finite()) {
        return Err(SolveErr::Numerical(
            "balanced right-hand side overflowed".to_string(),
        ));
    }
    let (x, _) = solve_dense(&scaled, &rhs, opts, budget)?;
    Ok(x.into_iter().zip(&c).map(|(v, &cj)| v.scale(cj)).collect())
}

/// A slope of 1e64, as `1/v(a)` has at `v(a) = 0`, makes a system look
/// singular even where a source fixes `v(a)`. When the whole system fails
/// with either scaling, this solves what the fixed unknowns leave.
fn solve_or_reduce<T: Scalar>(
    a: &[Vec<T>],
    b: &[T],
    limits: Limits,
    mut budget: Option<&mut Budget<'_>>,
) -> Result<Vec<T>, String> {
    let opts = Options {
        limits,
        ..Options::default()
    };
    match solve_dense(a, b, opts, budget.as_deref_mut()) {
        Ok((x, _)) => Ok(x),
        Err(SolveErr::Fatal(error)) => Err(error),
        Err(SolveErr::Numerical(error)) => {
            poll_budget(&mut budget).map_err(SolveErr::into_string)?;
            let valid = |row: &Vec<T>| row.len() == b.len() && row.iter().all(|v| v.is_finite());
            if a.len() != b.len() || !a.iter().all(valid) {
                return Err(error);
            }
            match solve_balanced(a, b, opts, budget.as_deref_mut()) {
                Ok(x) if x.iter().all(|v| v.is_finite()) => return Ok(x),
                Err(SolveErr::Fatal(e)) => return Err(e),
                _ => {}
            }
            poll_budget(&mut budget).map_err(SolveErr::into_string)?;
            let mut rows: Vec<Row<T>> = Vec::new();
            rows.try_reserve_exact(a.len()).map_err(|_| {
                resource_fatal(
                    &mut budget,
                    a.len(),
                    "not enough memory for reduced matrix".to_string(),
                )
                .into_string()
            })?;
            for row in a {
                poll_budget(&mut budget).map_err(SolveErr::into_string)?;
                let entries = row.iter().copied().enumerate();
                rows.push(entries.filter(|(_, v)| *v != T::zero()).collect());
            }
            let mut fatal = None;
            let solved = crate::sparse::reduced(&rows, b, |rows, rhs| {
                let n = rows.len();
                let mut dense = match alloc_square(n, T::zero(), "reduced matrix") {
                    Ok(m) => m,
                    Err(e) => {
                        let msg = resource_fatal(&mut budget, n.saturating_mul(n), e).into_string();
                        fatal = Some(msg.clone());
                        return Err(msg);
                    }
                };
                for (dst, row) in dense.iter_mut().zip(rows) {
                    if let Err(e) = poll_budget(&mut budget) {
                        let msg = e.into_string();
                        fatal = Some(msg.clone());
                        return Err(msg);
                    }
                    for (j, v) in row {
                        dst[j] = v;
                    }
                }
                match solve_dense(&dense, &rhs, opts, budget.as_deref_mut()) {
                    Ok((x, _)) => Ok(x),
                    Err(SolveErr::Fatal(e)) => {
                        fatal = Some(e.clone());
                        Err(e)
                    }
                    Err(SolveErr::Numerical(e)) => Err(e),
                }
            });
            if let Some(e) = fatal {
                return Err(e);
            }
            poll_budget(&mut budget).map_err(SolveErr::into_string)?;
            solved
                .filter(|x| x.iter().all(|v| v.is_finite()))
                .ok_or(error)
        }
    }
}

/// Real solve with explicit thresholds and quality figures.
#[cfg(test)]
pub(crate) fn real_report(
    a: &[Vec<f64>],
    b: &[f64],
    opts: Options,
) -> Result<(Vec<f64>, Report), String> {
    solve_dense(a, b, opts, None).map_err(SolveErr::into_string)
}

/// Complex solve with explicit thresholds and quality figures.
#[cfg(test)]
pub(crate) fn complex_report(
    a: &[Vec<Z>],
    b: &[Z],
    opts: Options,
) -> Result<(Vec<Z>, Report), String> {
    solve_dense(a, b, opts, None).map_err(SolveErr::into_string)
}

/// Applies the ground convention: row 0 becomes the identity row and the
/// right hand side entry zero, so that `x[0] = 0` is retained as an unknown.
#[cfg(test)]
pub(crate) fn pin_ground<T: Scalar>(a: &mut [Vec<T>], b: &mut [T]) -> Result<(), String> {
    if a.is_empty() || b.is_empty() {
        return Err("cannot pin ground in an empty system".to_string());
    }
    let row = &mut a[0];
    for v in row.iter_mut() {
        *v = T::zero();
    }
    row[0] = T::from_real(1.0);
    b[0] = T::zero();
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
    }

    fn zclose(a: Z, b: Z, tol: f64) -> bool {
        (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs()))
    }

    /// Deterministic generator for reproducible pseudo random matrices.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
        }
    }

    fn matvec(a: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
        a.iter()
            .map(|r| r.iter().zip(x).map(|(p, q)| p * q).sum())
            .collect()
    }

    fn zmatvec(a: &[Vec<Z>], x: &[Z]) -> Vec<Z> {
        a.iter()
            .map(|r| {
                let mut s = Z::ZERO;
                for (p, q) in r.iter().zip(x) {
                    s += *p * *q;
                }
                s
            })
            .collect()
    }

    // ----- complex arithmetic ------------------------------------------

    #[test]
    fn z_basic_ops() {
        let a = Z::new(3.0, 4.0);
        let b = Z::new(1.0, -2.0);
        assert_eq!(a + b, Z::new(4.0, 2.0));
        assert_eq!(a - b, Z::new(2.0, 6.0));
        assert_eq!(a * b, Z::new(11.0, -2.0));
        assert_eq!(-a, Z::new(-3.0, -4.0));
        assert_eq!(a.conj(), Z::new(3.0, -4.0));
        assert_eq!(a.abs(), 5.0);
        assert_eq!(Z::from(2.5), Z::new(2.5, 0.0));
        let mut c = a;
        c += b;
        c -= Z::new(1.0, 1.0);
        assert_eq!(c, Z::new(3.0, 1.0));
        assert_eq!(Z::default(), Z::ZERO);
        assert_eq!(a * 2.0, Z::new(6.0, 8.0));
        assert_eq!(2.0 * a, Z::new(6.0, 8.0));
        assert_eq!(a / 2.0, Z::new(1.5, 2.0));
    }

    #[test]
    fn z_division_matches_multiplication() {
        let a = Z::new(3.0, 4.0);
        let b = Z::new(1.0, -2.0);
        let q = a / b;
        assert!(zclose(q * b, a, 1e-15));
        assert!(zclose(q, Z::new(-1.0, 2.0), 1e-15));
        // both branches of the algorithm
        let q2 = Z::new(1.0, 2.0) / Z::new(0.5, 4.0);
        assert!(zclose(q2 * Z::new(0.5, 4.0), Z::new(1.0, 2.0), 1e-15));
        assert!(zclose(Z::new(2.0, 0.0).recip(), Z::new(0.5, 0.0), 0.0));
        assert!(zclose(Z::I.recip(), Z::new(0.0, -1.0), 1e-16));
    }

    #[test]
    fn z_division_survives_extreme_magnitudes() {
        let big = Z::new(1e300, 1e300);
        assert!(zclose(big / big, Z::ONE, 1e-15));
        let tiny = Z::new(1e-300, -1e-300);
        assert!(zclose(tiny / tiny, Z::ONE, 1e-15));
        let q = Z::new(1.0, 1.0) / big;
        assert!(q.is_finite() && q.re > 0.0);
        assert!(zclose(q * 1e300, Z::ONE, 1e-14));
        // modulus without overflow
        assert!(close(big.abs(), 1e300 * 2f64.sqrt(), 1e-14));
        assert!(Z::new(3e200, 4e200).abs().is_finite());
    }

    #[test]
    fn z_division_by_zero_is_ieee() {
        let q = Z::new(1.0, 0.0) / Z::ZERO;
        assert!(q.re.is_infinite());
        let n = Z::ZERO / Z::ZERO;
        assert!(n.re.is_nan());
    }

    #[test]
    fn z_polar_and_arg() {
        let z = Z::from_polar(2.0, std::f64::consts::FRAC_PI_2);
        assert!(close(z.re, 0.0, 1e-15) && close(z.im, 2.0, 1e-15));
        assert!(close(Z::new(-1.0, 0.0).arg(), std::f64::consts::PI, 0.0));
        assert!(close(
            Z::new(0.0, -1.0).arg(),
            -std::f64::consts::FRAC_PI_2,
            1e-15
        ));
        assert!(close(
            Z::new(1.0, 1.0).arg(),
            std::f64::consts::FRAC_PI_4,
            1e-15
        ));
        assert!(close(Z::new(3.0, 4.0).norm_sqr(), 25.0, 0.0));
        assert_eq!(Z::ZERO.arg(), 0.0);
        assert!(!Z::new(f64::NAN, 0.0).is_finite());
    }

    // ----- real systems ------------------------------------------------

    #[test]
    fn real_empty_and_scalar() {
        assert_eq!(real(vec![], vec![]).unwrap(), Vec::<f64>::new());
        let x = real(vec![vec![4.0]], vec![2.0]).unwrap();
        assert_eq!(x, vec![0.5]);
    }

    #[test]
    fn real_two_by_two_analytic() {
        // 2x + y = 5 ; x - y = 1  ->  x = 2, y = 1
        let x = real(vec![vec![2.0, 1.0], vec![1.0, -1.0]], vec![5.0, 1.0]).unwrap();
        assert!(close(x[0], 2.0, 1e-14) && close(x[1], 1.0, 1e-14));
    }

    #[test]
    fn pivot_fill_is_included_in_both_triangular_directions() {
        let a = vec![
            vec![0., 2., 0., 0.],
            vec![4., 0., 0., 1.],
            vec![1., 0., 2., 0.],
            vec![0., 1., 0., 4.],
        ];
        let lu = RealLu::factor(&a).unwrap();
        let expected = vec![1., 2., 3., 4.];
        assert_eq!(lu.solve(&[4., 8., 7., 18.]).unwrap().0, expected);
        assert_eq!(lu.solve_transpose(&[11., 6., 6., 18.]).unwrap().0, expected);
    }

    #[test]
    fn real_requires_pivoting() {
        let x = real(vec![vec![0.0, 1.0], vec![1.0, 0.0]], vec![3.0, 7.0]).unwrap();
        assert_eq!(x, vec![7.0, 3.0]);
        // tiny leading pivot would destroy an unpivoted elimination
        let eps = 1e-20;
        let x = real(vec![vec![eps, 1.0], vec![1.0, 1.0]], vec![1.0, 2.0]).unwrap();
        assert!(close(x[0], 1.0, 1e-12) && close(x[1], 1.0, 1e-12));
    }

    #[test]
    fn real_mna_voltage_divider_with_ground_row() {
        // unknowns: [v0 (ground), v1, v2, i_src]; 10 V source, 1k + 3k
        let g1 = 1e-3;
        let g2 = 1.0 / 3e3;
        let mut a = vec![
            vec![0.0, 0.0, 0.0, 0.0],
            vec![0.0, g1, -g1, 1.0],
            vec![0.0, -g1, g1 + g2, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
        ];
        let mut b = vec![0.0, 0.0, 0.0, 10.0];
        pin_ground(&mut a, &mut b).unwrap();
        let x = real(a, b).unwrap();
        assert_eq!(x[0], 0.0);
        assert!(close(x[1], 10.0, 1e-13));
        assert!(close(x[2], 7.5, 1e-12));
        assert!(close(x[3], -2.5e-3, 1e-12));
    }

    #[test]
    fn real_resistor_ladder_matches_recurrence() {
        // n-node ladder, series R1 = 1k, shunt R2 = 2k, 1 V drive at node 1.
        let n = 60;
        let (r1, r2) = (1e3, 2e3);
        let mut a = vec![vec![0.0; n]; n];
        let mut b = vec![0.0; n];
        for i in 0..n {
            a[i][i] += 1.0 / r2;
            if i + 1 < n {
                a[i][i] += 1.0 / r1;
                a[i][i + 1] -= 1.0 / r1;
                a[i + 1][i] -= 1.0 / r1;
                a[i + 1][i + 1] += 1.0 / r1;
            }
        }
        a[0][0] += 1.0 / r1; // source resistor from a 1 V source to node 0
        b[0] = 1.0 / r1;
        let (x, rep) = real_report(&a, &b, Options::default()).unwrap();
        // verify KCL residual
        let ax = matvec(&a, &x);
        for i in 0..n {
            assert!((ax[i] - b[i]).abs() < 1e-12 * 1e-3 + 1e-18);
        }
        // Work backwards from the finite, open end. The infinite ladder's
        // geometric ratio is inaccurate near the final shunt.
        let mut downstream = r2;
        for i in (0..n - 1).rev() {
            let ratio = downstream / (r1 + downstream);
            assert!(close(x[i + 1] / x[i], ratio, 1e-12), "ratio at {i}");
            downstream = 1.0 / (1.0 / r2 + 1.0 / (r1 + downstream));
        }
        assert!(rep.backward_error < 1e-14);
        assert!(rep.rcond > 1e-8 && rep.rcond <= 1.0);
    }

    #[test]
    fn real_badly_scaled_rows_do_not_confuse_pivoting() {
        // Row two is the first equation scaled by 1e-14: an unscaled
        // threshold would call the system singular.
        let s = 1e-14;
        let a = vec![vec![s * 3.0, s * 1.0], vec![1.0, 2.0]];
        let b = vec![s * 5.0, 4.0];
        // 3x + y = 5 ; x + 2y = 4  ->  x = 1.2, y = 1.4
        let x = real(a, b).unwrap();
        assert!(close(x[0], 1.2, 1e-13) && close(x[1], 1.4, 1e-13));
    }

    #[test]
    fn real_extreme_dynamic_range_is_solved() {
        let x = real(
            vec![vec![1e-200, 0.0], vec![0.0, 1e200]],
            vec![2e-200, 3e200],
        )
        .unwrap();
        assert!(close(x[0], 2.0, 1e-15) && close(x[1], 3.0, 1e-15));
        let x = real(vec![vec![2e-300]], vec![1e-300]).unwrap();
        assert!(close(x[0], 0.5, 1e-15));
        let x = real(vec![vec![4e300]], vec![2e300]).unwrap();
        assert!(close(x[0], 0.5, 1e-15));
    }

    #[test]
    fn real_zero_rhs_gives_zero() {
        let x = real(vec![vec![1.0, 2.0], vec![3.0, 5.0]], vec![0.0, 0.0]).unwrap();
        assert_eq!(x, vec![0.0, 0.0]);
    }

    #[test]
    fn real_random_matches_known_solution() {
        let mut g = Lcg(12345);
        for &n in &[3usize, 7, 20, 64] {
            let a: Vec<Vec<f64>> = (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| g.next() + if i == j { 3.0 } else { 0.0 })
                        .collect()
                })
                .collect();
            let xs: Vec<f64> = (0..n).map(|_| g.next() * 10.0).collect();
            let b = matvec(&a, &xs);
            let (x, rep) = real_report(&a, &b, Options::default()).unwrap();
            for i in 0..n {
                assert!(close(x[i], xs[i], 1e-10), "n={n} i={i}");
            }
            assert!(rep.backward_error < 1e-14, "{rep:?}");
            assert!(rep.growth >= 0.5 && rep.growth < 1e3);
        }
    }

    #[test]
    fn real_hilbert_reports_poor_conditioning() {
        let n = 8;
        let a: Vec<Vec<f64>> = (0..n)
            .map(|i| (0..n).map(|j| 1.0 / (i + j + 1) as f64).collect())
            .collect();
        let xs = vec![1.0; n];
        let b = matvec(&a, &xs);
        let (x, rep) = real_report(&a, &b, Options::default()).unwrap();
        // cond_1(H8) is about 3.4e10
        assert!(rep.rcond < 1e-9 && rep.rcond > 1e-12, "{rep:?}");
        assert!(rep.forward_error > 1e-7);
        for v in &x {
            assert!((v - 1.0).abs() < 1e-4);
        }
        // Hilbert 14 is singular to working precision
        let n = 14;
        let a: Vec<Vec<f64>> = (0..n)
            .map(|i| (0..n).map(|j| 1.0 / (i + j + 1) as f64).collect())
            .collect();
        let err = real(a, vec![1.0; n]).unwrap_err();
        assert!(err.contains("singular"), "{err}");
    }

    #[test]
    fn condition_estimate_tracks_exact_condition_number() {
        let mut g = Lcg(99);
        for &n in &[2usize, 4, 9, 15] {
            let a: Vec<Vec<f64>> = (0..n).map(|_| (0..n).map(|_| g.next()).collect()).collect();
            let lu = RealLu::factor_with(
                &a,
                Options {
                    min_rcond: Some(0.0),
                    ..Options::default()
                },
            )
            .unwrap();
            // exact ||A'^-1||_1 * ||A'||_1 via explicit inverse of the
            // equilibrated matrix
            let mut inv_norm: f64 = 0.0;
            let mut a_norm: f64 = 0.0;
            for j in 0..n {
                let mut col = vec![0.0; n];
                col[j] = 1.0;
                // columns of A'^-1 = C^-1 A^-1 R^-1
                let e: Vec<f64> = (0..n).map(|i| col[i] / lu.rs[i]).collect();
                let (xj, _) = lu.solve_op(&e, Op::Normal).unwrap();
                let s: f64 = (0..n).map(|i| (xj[i] / lu.cs[i]).abs()).sum();
                inv_norm = inv_norm.max(s);
                let sc: f64 = (0..n).map(|i| (a[i][j] * lu.rs[i] * lu.cs[j]).abs()).sum();
                a_norm = a_norm.max(sc);
            }
            let exact = 1.0 / (inv_norm * a_norm);
            let est = lu.rcond();
            // the estimator never overestimates ||A^-1||, so rcond_est >= exact
            assert!(est >= exact * (1.0 - 1e-8), "n={n} est={est} exact={exact}");
            assert!(est <= exact * 10.0, "n={n} est={est} exact={exact}");
        }
    }

    #[test]
    fn transpose_solve_matches_transposed_matrix() {
        let mut g = Lcg(7);
        let n = 12;
        let a: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| g.next() + if i == j { 2.0 } else { 0.0 })
                    .collect()
            })
            .collect();
        let at: Vec<Vec<f64>> = (0..n).map(|i| (0..n).map(|j| a[j][i]).collect()).collect();
        let b: Vec<f64> = (0..n).map(|_| g.next()).collect();
        let lu = RealLu::factor(&a).unwrap();
        let (x1, _) = lu.solve_transpose(&b).unwrap();
        let x2 = real(at, b.clone()).unwrap();
        for i in 0..n {
            assert!(close(x1[i], x2[i], 1e-11));
        }
        // factor once, solve several right-hand sides
        let (y, _) = lu.solve(&b).unwrap();
        let ay = matvec(&a, &y);
        for i in 0..n {
            assert!(close(ay[i], b[i], 1e-12));
        }
        assert_eq!(lu.dim(), n);
    }

    // ----- singular and invalid real systems ---------------------------

    #[test]
    fn real_zero_matrix_zero_row_and_column() {
        let e = real(vec![vec![0.0]], vec![1.0]).unwrap_err();
        assert!(e.contains("singular") && e.contains("equation 0"), "{e}");
        let e = real(vec![vec![1.0, 2.0], vec![0.0, 0.0]], vec![1.0, 1.0]).unwrap_err();
        assert!(e.contains("equation 1"), "{e}");
        let e = real(vec![vec![1.0, 0.0], vec![2.0, 0.0]], vec![1.0, 1.0]).unwrap_err();
        assert!(e.contains("unknown 1"), "{e}");
    }

    #[test]
    fn real_identical_and_proportional_rows_are_singular() {
        let e = real(vec![vec![1.0, 1.0], vec![1.0, 1.0]], vec![1.0, 2.0]).unwrap_err();
        assert!(e.contains("singular"), "{e}");
        // proportional with a factor that is inexact in binary
        let e = real(vec![vec![0.1, 0.2], vec![0.3, 0.6]], vec![1.0, 3.0]).unwrap_err();
        assert!(e.contains("singular"), "{e}");
        let e = real(
            vec![
                vec![0.7, 0.1, 0.3],
                vec![0.2, 0.9, 0.5],
                vec![0.9, 1.0, 0.8],
            ],
            vec![1.0; 3],
        )
        .unwrap_err();
        assert!(e.contains("singular"), "{e}");
    }

    #[test]
    fn real_consistent_but_singular_system_is_still_refused() {
        // infinitely many solutions must not return one of them silently
        let e = real(vec![vec![1.0, 1.0], vec![2.0, 2.0]], vec![1.0, 2.0]).unwrap_err();
        assert!(e.contains("singular"), "{e}");
    }

    #[test]
    fn real_dependent_row_sum_with_roundoff_is_singular() {
        let mut g = Lcg(5);
        let n = 6;
        let mut a: Vec<Vec<f64>> = (0..n).map(|_| (0..n).map(|_| g.next()).collect()).collect();
        // last row is an exact real combination computed in floating point
        a[n - 1] = (0..n)
            .map(|j| 0.3 * a[0][j] + 0.7 * a[1][j] - 1.1 * a[2][j])
            .collect();
        let e = real(a, vec![1.0; n]).unwrap_err();
        assert!(e.contains("singular"), "{e}");
    }

    #[test]
    fn mna_topology_failures_are_singular() {
        // two ideal voltage sources in parallel (nodes 1, ground), branch
        // currents i1, i2 -> unknowns [v0 v1 i1 i2]
        let mut a = vec![
            vec![0.0, 0.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
        ];
        let mut b = vec![0.0, 0.0, 5.0, 5.0];
        pin_ground(&mut a, &mut b).unwrap();
        let e = real(a, b).unwrap_err();
        assert!(e.contains("singular"), "{e}");

        // node attached only to a current source: its KCL row is zero
        let a = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0e-3, 0.0],
            vec![0.0, 0.0, 0.0],
        ];
        let e = real(a, vec![0.0, 1e-3, 1e-3]).unwrap_err();
        assert!(e.contains("equation 2"), "{e}");

        // inductor loop with a voltage source: v = L di/dt rows collapse in DC
        let a = vec![
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
        ];
        assert!(real(a, vec![0.0, 0.0, 1.0, 0.0]).is_err());
    }

    #[test]
    fn real_tiny_conductance_node_is_not_called_singular() {
        // A node tied to ground through gmin only is poorly determined but not
        // singular: equilibration keeps the verdict independent of units.
        let gmin = 1e-12;
        let a = vec![vec![1.0, 0.0], vec![-gmin, gmin]];
        let x = real(a, vec![0.0, 1e-9]).unwrap();
        assert!(close(x[1], 1e3, 1e-9));
    }

    #[test]
    fn real_invalid_inputs() {
        assert!(real(vec![vec![1.0, 2.0]], vec![1.0])
            .unwrap_err()
            .contains("not square"));
        assert!(real(vec![vec![1.0]], vec![1.0, 2.0])
            .unwrap_err()
            .contains("right-hand side"));
        assert!(real(vec![vec![f64::NAN]], vec![1.0])
            .unwrap_err()
            .contains("not finite"));
        assert!(real(vec![vec![f64::INFINITY]], vec![1.0])
            .unwrap_err()
            .contains("not finite"));
        assert!(real(vec![vec![1.0]], vec![f64::NAN])
            .unwrap_err()
            .contains("not finite"));
        assert!(real(vec![vec![1.0]], vec![f64::NEG_INFINITY])
            .unwrap_err()
            .contains("not finite"));
        let rag = vec![vec![1.0, 0.0], vec![0.0]];
        assert!(real(rag, vec![1.0, 1.0])
            .unwrap_err()
            .contains("not square"));
    }

    #[test]
    fn solution_overflow_is_reported() {
        // exactly solvable in scaled arithmetic but the answer exceeds f64
        let e = real(vec![vec![1e-300]], vec![1e300]).unwrap_err();
        assert!(e.contains("not finite") || e.contains("overflow"), "{e}");
    }

    #[test]
    fn dimension_limit_is_enforced() {
        let n = MAX_DIM + 1;
        let a = vec![vec![0.0; n]; n];
        let e = real(a, vec![0.0; n]).unwrap_err();
        assert!(e.contains("exceeds the limit"), "{e}");
        let c = vec![vec![Z::ZERO; n]; n];
        let e = complex(c, vec![Z::ZERO; n]).unwrap_err();
        assert!(e.contains("exceeds the limit"), "{e}");
    }

    #[test]
    fn maximum_dimension_is_accepted() {
        let n = MAX_DIM;
        let mut a = vec![vec![0.0; n]; n];
        let mut b = vec![0.0; n];
        for i in 0..n {
            a[i][i] = 3.0;
            if i > 0 {
                a[i][i - 1] = -1.0;
            }
            if i + 1 < n {
                a[i][i + 1] = -1.0;
            }
            b[i] = 1.0;
        }
        let (x, rep) = real_report(&a, &b, Options::default()).unwrap();
        let ax = matvec(&a, &x);
        for value in ax {
            assert!((value - 1.0).abs() < 1e-12);
        }
        assert!(rep.rcond > 0.01);
    }

    #[test]
    fn options_control_thresholds() {
        let a = vec![vec![1.0, 1.0], vec![1.0, 1.0 + 1e-13]];
        let b = vec![1.0, 2.0];
        // default: rcond ~ 1e-13 which is above 2*eps -> accepted, flagged by report
        let (_, rep) = real_report(&a, &b, Options::default()).unwrap();
        assert!(rep.rcond < 1e-12 && rep.forward_error > 1e-5, "{rep:?}");
        // a stricter policy refuses the same matrix
        let strict = Options {
            min_rcond: Some(1e-9),
            ..Options::default()
        };
        assert!(real_report(&a, &b, strict)
            .unwrap_err()
            .contains("reciprocal condition"));
        // invalid policies
        let bad = Options {
            min_rcond: Some(f64::NAN),
            ..Options::default()
        };
        assert!(real_report(&a, &b, bad).is_err());
        let bad = Options {
            max_backward_error: 0.0,
            ..Options::default()
        };
        assert!(real_report(&a, &b, bad).is_err());
    }

    #[test]
    fn an_unknown_in_tiny_units_does_not_look_singular() {
        // Scaled by rows, the first two equations agree to 1e-20.
        let a = [
            vec![1e-2, 0.0, 1e18],
            vec![0.0, 1e-2, 1e18],
            vec![1.0, 1.0, 0.0],
        ];
        let b = [1.0 + 1e-2, 1.0 + 2e-2, 3.0];
        let (x, _) = real_report(&a, &b, Options::default()).unwrap();
        for (got, want) in x.iter().zip([1.0, 2.0, 1e-18]) {
            assert!((got / want - 1.0).abs() < 1e-9, "{got} is not {want}");
        }
    }

    #[test]
    fn exact_singular_is_refused_even_when_policy_is_off() {
        let off = Options {
            min_rcond: Some(0.0),
            ..Options::default()
        };
        let e = real_report(&[vec![1.0, 1.0], vec![1.0, 1.0]], &[1.0, 1.0], off).unwrap_err();
        assert!(e.contains("singular"), "{e}");
    }

    #[test]
    fn pin_ground_sets_identity_row() {
        let mut a = vec![vec![5.0, 6.0], vec![7.0, 8.0]];
        let mut b = vec![9.0, 1.0];
        pin_ground(&mut a, &mut b).unwrap();
        assert_eq!(a[0], vec![1.0, 0.0]);
        assert_eq!(b, vec![0.0, 1.0]);
        let mut e: Vec<Vec<f64>> = vec![];
        assert!(pin_ground(&mut e, &mut []).is_err());
    }

    // ----- complex systems ---------------------------------------------

    #[test]
    fn complex_two_by_two_known_solution() {
        let a = vec![
            vec![Z::new(1.0, 1.0), Z::new(2.0, 0.0)],
            vec![Z::new(0.0, -1.0), Z::new(3.0, 2.0)],
        ];
        let xs = vec![Z::new(1.0, -1.0), Z::new(0.5, 2.0)];
        let b = zmatvec(&a, &xs);
        let x = complex(a, b).unwrap();
        assert!(zclose(x[0], xs[0], 1e-13) && zclose(x[1], xs[1], 1e-13));
    }

    #[test]
    fn complex_ac_rc_divider_matches_formula() {
        // 1 V ac source, R = 1k from node 1 to 2, C = 1u from 2 to ground.
        // unknowns [v0, v1, v2, i]
        for &f in &[1.0, 159.15494309189535, 1e3, 1e6, 1e9] {
            let w = 2.0 * std::f64::consts::PI * f;
            let g = Z::from(1e-3);
            let yc = Z::new(0.0, w * 1e-6);
            let mut a = vec![
                vec![Z::ZERO; 4],
                vec![Z::ZERO, g, -g, Z::ONE],
                vec![Z::ZERO, -g, g + yc, Z::ZERO],
                vec![Z::ZERO, Z::ONE, Z::ZERO, Z::ZERO],
            ];
            let mut b = vec![Z::ZERO, Z::ZERO, Z::ZERO, Z::ONE];
            pin_ground(&mut a, &mut b).unwrap();
            let x = complex(a, b).unwrap();
            let expect = Z::ONE / (Z::ONE + Z::new(0.0, w * 1e3 * 1e-6));
            assert!(
                zclose(x[2], expect, 1e-12),
                "f={f}: {:?} vs {:?}",
                x[2],
                expect
            );
        }
    }

    #[test]
    fn complex_requires_pivoting_and_matches_real_embedding() {
        let mut g = Lcg(2024);
        for &n in &[4usize, 10, 25] {
            let a: Vec<Vec<Z>> = (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| {
                            let d = if i == j { 2.0 } else { 0.0 };
                            Z::new(g.next() + d, g.next())
                        })
                        .collect()
                })
                .collect();
            let xs: Vec<Z> = (0..n).map(|_| Z::new(g.next(), g.next())).collect();
            let b = zmatvec(&a, &xs);
            let x = complex(a.clone(), b.clone()).unwrap();
            for i in 0..n {
                assert!(zclose(x[i], xs[i], 1e-10), "n={n} i={i}");
            }
            // [Re -Im; Im Re] [xr; xi] = [br; bi]
            let mut big = vec![vec![0.0; 2 * n]; 2 * n];
            let mut rhs = vec![0.0; 2 * n];
            for i in 0..n {
                for j in 0..n {
                    big[i][j] = a[i][j].re;
                    big[i][j + n] = -a[i][j].im;
                    big[i + n][j] = a[i][j].im;
                    big[i + n][j + n] = a[i][j].re;
                }
                rhs[i] = b[i].re;
                rhs[i + n] = b[i].im;
            }
            let y = real(big, rhs).unwrap();
            for i in 0..n {
                assert!(close(y[i], x[i].re, 1e-9) && close(y[i + n], x[i].im, 1e-9));
            }
        }
    }

    #[test]
    fn complex_purely_imaginary_pivot_structure() {
        // [0 j; j 0] x = [1; 2]  ->  x = [-2j, -j]
        let a = vec![vec![Z::ZERO, Z::I], vec![Z::I, Z::ZERO]];
        let x = complex(a, vec![Z::ONE, Z::from(2.0)]).unwrap();
        assert!(zclose(x[0], Z::new(0.0, -2.0), 1e-15));
        assert!(zclose(x[1], Z::new(0.0, -1.0), 1e-15));
    }

    #[test]
    fn complex_singular_systems() {
        // row 2 = j * row 1
        let a = vec![
            vec![Z::new(1.0, 1.0), Z::new(2.0, -1.0)],
            vec![Z::new(-1.0, 1.0), Z::new(1.0, 2.0)],
        ];
        let e = complex(a, vec![Z::ONE, Z::ONE]).unwrap_err();
        assert!(e.contains("singular"), "{e}");
        let e = complex(vec![vec![Z::ZERO]], vec![Z::ONE]).unwrap_err();
        assert!(e.contains("equation 0"), "{e}");
        let e = complex(
            vec![
                vec![Z::new(0.0, 1.0), Z::ZERO],
                vec![Z::new(1.0, 0.0), Z::ZERO],
            ],
            vec![Z::ONE, Z::ONE],
        )
        .unwrap_err();
        assert!(e.contains("unknown 1"), "{e}");
        // a capacitor-only node at DC (zero G row) in a complex matrix is fine
        // at nonzero frequency
        let w = 1e3;
        let ok = complex(vec![vec![Z::new(0.0, w * 1e-9)]], vec![Z::new(1e-9, 0.0)]).unwrap();
        assert!(zclose(ok[0], Z::new(0.0, -1.0 / w / 1e-9 * 1e-9), 1e-12));
    }

    #[test]
    fn complex_invalid_inputs() {
        let bad = vec![vec![Z::new(1.0, f64::NAN)]];
        assert!(complex(bad, vec![Z::ONE])
            .unwrap_err()
            .contains("not finite"));
        let bad = vec![vec![Z::ONE]];
        assert!(complex(bad.clone(), vec![Z::new(f64::INFINITY, 0.0)])
            .unwrap_err()
            .contains("not finite"));
        assert!(complex(bad, vec![Z::ONE, Z::ONE])
            .unwrap_err()
            .contains("right-hand side"));
        assert!(complex(vec![vec![Z::ONE, Z::ONE]], vec![Z::ONE])
            .unwrap_err()
            .contains("not square"));
        assert_eq!(complex(vec![], vec![]).unwrap(), vec![]);
    }

    #[test]
    fn complex_transpose_solve_is_plain_transpose() {
        let mut g = Lcg(31);
        let n = 8;
        let a: Vec<Vec<Z>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| Z::new(g.next() + if i == j { 2.0 } else { 0.0 }, g.next()))
                    .collect()
            })
            .collect();
        let at: Vec<Vec<Z>> = (0..n).map(|i| (0..n).map(|j| a[j][i]).collect()).collect();
        let b: Vec<Z> = (0..n).map(|_| Z::new(g.next(), g.next())).collect();
        let lu = ComplexLu::factor(&a).unwrap();
        let (x1, rep) = lu.solve_transpose(&b).unwrap();
        let x2 = complex(at, b).unwrap();
        for i in 0..n {
            assert!(zclose(x1[i], x2[i], 1e-11));
        }
        assert!(rep.backward_error < 1e-14);
    }

    #[test]
    fn complex_scaled_units_do_not_trigger_singularity() {
        // admittance of a 1 fF capacitor at 1 kHz next to unit branch rows
        let yc = Z::new(0.0, 2.0 * std::f64::consts::PI * 1e3 * 1e-15);
        let a = vec![vec![yc, Z::ONE], vec![Z::ONE, Z::ZERO]];
        let x = complex(a, vec![Z::ZERO, Z::from(2.0)]).unwrap();
        assert!(zclose(x[0], Z::from(2.0), 1e-14));
        assert!(zclose(x[1], -(yc * 2.0), 1e-14));
    }

    #[test]
    fn complex_maximum_dimension_boundary() {
        let n = 96;
        let a: Vec<Vec<Z>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        if i == j {
                            Z::new(2.0, 1.0)
                        } else if j + 1 == i || i + 1 == j {
                            Z::new(-0.5, 0.2)
                        } else {
                            Z::ZERO
                        }
                    })
                    .collect()
            })
            .collect();
        let b = vec![Z::ONE; n];
        let x = complex(a.clone(), b.clone()).unwrap();
        let ax = zmatvec(&a, &x);
        for i in 0..n {
            assert!(zclose(ax[i], b[i], 1e-13));
        }
    }

    fn ladder_system(n: usize, shunt: f64) -> (Vec<Vec<f64>>, Vec<f64>) {
        // Unknown 0 is pinned by a 1 V source row; node i couples to its
        // neighbours with unit conductance and to ground with `shunt`.
        let mut a = vec![vec![0.0; n]; n];
        let mut b = vec![0.0; n];
        a[0][0] = 1.0;
        b[0] = 1.0;
        for i in 1..n {
            a[i][i] = 2.0 + shunt;
            a[i][i - 1] = -1.0;
            if i + 1 < n {
                a[i][i + 1] = -1.0;
            } else {
                a[i][i] -= 1.0;
            }
        }
        (a, b)
    }

    #[test]
    fn decaying_rc_ladder_is_not_rejected_for_near_zero_far_rows() {
        // 150-section RC ladder solved with a stiff shunt (gmin/source
        // stepping, or a step into a stiff companion model): the solution
        // falls below 1e-300 within a few dozen rows, which used to give a
        // componentwise backward error of one.
        for &g in &[0.1, 1.0, 10.0, 1e3, 1e5, 1e7, 1e9] {
            let (a, b) = ladder_system(153, g);
            let (x, rep) = real_report(&a, &b, Options::default())
                .unwrap_or_else(|e| panic!("shunt {g:e}: {e}"));
            assert!(rep.backward_error <= 1e-14, "shunt {g:e}: {rep:?}");
            assert_eq!(x[0], 1.0);
            assert!(x[1] > 0.0 && x[1] < 1.0 / g.max(1.0));
            assert!(x.iter().all(|v| v.is_finite() && *v >= 0.0));
            // the transposed system takes the same path
            let lu = RealLu::factor(&a).unwrap();
            lu.solve_transpose(&b)
                .unwrap_or_else(|e| panic!("shunt {g:e} transpose: {e}"));
        }
    }

    #[test]
    fn complex_decaying_ladder_is_not_rejected() {
        let n = 153;
        let (a, b) = ladder_system(n, 1e6);
        let za: Vec<Vec<Z>> = a
            .iter()
            .enumerate()
            .map(|(i, row)| {
                row.iter()
                    .enumerate()
                    .map(|(j, &v)| {
                        if i == j && i > 0 {
                            Z::new(v, 1e3)
                        } else {
                            Z::from(v)
                        }
                    })
                    .collect()
            })
            .collect();
        let zb: Vec<Z> = b.iter().map(|&v| Z::from(v)).collect();
        let (_, rep) = complex_report(&za, &zb, Options::default()).unwrap();
        assert!(rep.backward_error <= 1e-14, "{rep:?}");
    }

    #[test]
    fn rounding_floor_does_not_hide_real_residuals() {
        let (a, b) = ladder_system(153, 1e5);
        let lu = RealLu::factor(&a).unwrap();
        let (x, _) = lu.solve(&b).unwrap();
        let (_, clean) = lu.residual(&b, &x, Op::Normal);
        assert!(clean <= 1e-14, "{clean:e}");
        // A change far below the rounding floor of the far rows is ignored...
        let mut y = x.clone();
        y[100] += 1e-60;
        assert!(lu.residual(&b, &y, Op::Normal).1 <= 1e-14);
        // ...while an error on the scale of the solution, or a relative error
        // in a component whose terms are all well above the floor, is not.
        let mut y = x.clone();
        y[100] += 1e-6;
        assert!(lu.residual(&b, &y, Op::Normal).1 > 1e-10);
        let mut y = x.clone();
        y[1] *= 1.0 + 1e-6;
        assert!(lu.residual(&b, &y, Op::Normal).1 > 1e-10);
        // A mild ladder with every component of order one: 1e-8 is real.
        let (a, b) = ladder_system(153, 0.5);
        let lu = RealLu::factor(&a).unwrap();
        let (x, _) = lu.solve(&b).unwrap();
        let mut y = x.clone();
        y[2] *= 1.0 - 1e-8;
        assert!(lu.residual(&b, &y, Op::Normal).1 > 1e-10);
    }

    #[test]
    fn rounding_floor_is_unit_independent_and_covers_transpose() {
        // Same ladder with equation 5 and unknown 7 rescaled by powers of ten
        // (milliamps against volts): the verdict must not change.
        let (mut a, mut b) = ladder_system(153, 1e5);
        for value in &mut a[5] {
            *value *= 1e9;
        }
        b[5] *= 1e9;
        for row in a.iter_mut() {
            row[7] *= 1e-9;
        }
        let lu = RealLu::factor(&a).unwrap();
        let (x, rep) = lu.solve(&b).unwrap();
        assert!(rep.backward_error <= 1e-14, "{rep:?}");
        let mut y = x.clone();
        y[100] += 1e-6;
        assert!(lu.residual(&b, &y, Op::Normal).1 > 1e-10);
        let (x, rep) = lu.solve_transpose(&b).unwrap();
        assert!(rep.backward_error <= 1e-14, "{rep:?}");
        let mut y = x.clone();
        y[100] += 1e-6;
        assert!(lu.residual(&b, &y, Op::Transpose).1 > 1e-10);
    }

    #[test]
    fn unbounded_dimension_exceeds_max_dim_real_and_complex() {
        let n = MAX_DIM + 4;
        let mut a = vec![vec![0.0; n]; n];
        let mut b = vec![0.0; n];
        for i in 0..n {
            a[i][i] = 4.0;
            if i > 0 {
                a[i][i - 1] = -1.0;
            }
            if i + 1 < n {
                a[i][i + 1] = -1.0;
            }
            b[i] = 1.0;
        }
        // Bounded callers stay rejected.
        let flag = std::sync::atomic::AtomicBool::new(false);
        let mut bounded = crate::new_budget(&flag);
        bounded.context.running = true;
        assert!(real(a.clone(), b.clone())
            .unwrap_err()
            .contains("exceeds the limit"));
        assert!(real_in(&a, &b, &mut bounded)
            .unwrap_err()
            .contains("exceeds the limit"));
        assert!(matches!(
            bounded.context.fatal,
            Some(crate::Stop::Resource { requested, .. }) if requested == n as u128
        ));

        // Unbounded solves real normal and transpose accurately above MAX_DIM.
        let opts = Options {
            limits: Limits::Unbounded,
            ..Options::default()
        };
        let (x, rep) = real_report(&a, &b, opts).unwrap();
        assert!(rep.backward_error < 1e-13, "{rep:?}");
        for value in matvec(&a, &x) {
            assert!((value - 1.0).abs() < 1e-12);
        }
        let mut open = crate::budget_with(&flag, Limits::Unbounded);
        let lu = RealLu::factor_in(&a, &mut open).unwrap();
        let (xt, trep) = lu.solve_transpose_in(&b, &mut open).unwrap();
        assert!(trep.backward_error < 1e-13, "{trep:?}");
        for (u, v) in x.iter().zip(&xt) {
            assert!((u - v).abs() < 1e-12);
        }

        // Complex solve above MAX_DIM.
        let za: Vec<Vec<Z>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        if i == j {
                            Z::new(4.0, 1.0)
                        } else if i.abs_diff(j) == 1 {
                            Z::new(-1.0, 0.25)
                        } else {
                            Z::ZERO
                        }
                    })
                    .collect()
            })
            .collect();
        let zb = vec![Z::ONE; n];
        assert!(complex(za.clone(), zb.clone())
            .unwrap_err()
            .contains("exceeds the limit"));
        let zx = complex_in(&za, &zb, &mut open).unwrap();
        let zax = zmatvec(&za, &zx);
        for value in zax {
            assert!(zclose(value, Z::ONE, 1e-12));
        }
    }

    #[test]
    fn unbounded_dense_solver_honors_cancellation() {
        let cancel = std::sync::atomic::AtomicBool::new(true);
        let mut open = crate::budget_with(&cancel, Limits::Unbounded);
        open.context.running = true;
        // Even on a singular system, cancellation must surface directly
        // without falling through to rescaling or reduction.
        let singular = vec![vec![1.0, 1.0], vec![1.0, 1.0]];
        let rhs = vec![1.0, 2.0];
        assert_eq!(
            real_in(&singular, &rhs, &mut open).unwrap_err(),
            "Simulation cancelled."
        );
        assert!(matches!(open.context.fatal, Some(crate::Stop::Cancelled)));

        let cancel2 = std::sync::atomic::AtomicBool::new(false);
        let mut open2 = crate::budget_with(&cancel2, Limits::Unbounded);
        open2.context.running = true;
        let id = vec![vec![2.0, 0.0], vec![0.0, 3.0]];
        let lu = RealLu::factor_in(&id, &mut open2).unwrap();
        cancel2.store(true, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(
            lu.solve_in(&[2.0, 3.0], &mut open2).unwrap_err(),
            "Simulation cancelled."
        );
        assert!(matches!(open2.context.fatal, Some(crate::Stop::Cancelled)));
    }

    #[test]
    fn unbounded_dense_solver_checks_overflow_and_numeric_validity() {
        assert!(alloc_square::<f64>(usize::MAX, 0.0, "test")
            .unwrap_err()
            .contains("overflows"));
        let opts = Options {
            limits: Limits::Unbounded,
            ..Options::default()
        };
        assert!(real_report(&[vec![f64::NAN]], &[1.0], opts)
            .unwrap_err()
            .contains("not finite"));
        assert!(
            real_report(&[vec![1.0, 1.0], vec![1.0, 1.0]], &[1.0, 2.0], opts)
                .unwrap_err()
                .contains("singular")
        );
        assert!(real_report(&[vec![1e-300]], &[1e300], opts)
            .unwrap_err()
            .contains("not finite"));
    }
}
