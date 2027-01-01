//! Sparse modified nodal equations. Keep the two coefficients separate
//! until the transient integration factor or AC frequency is known.
use super::{
    matrix::{Scalar, Z},
    Budget, Limits,
};
#[cfg(test)]
mod audit;
mod plan;
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};
pub(super) const MAX_SIZE: usize = 4096;
pub(super) const CROSSOVER: usize = 96;
pub(super) const MAX_ENTRIES: usize = 500_000;
pub(crate) type Row<T> = BTreeMap<usize, T>;
/// User thresholds apply to physical matrix entries, before row equilibration.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Pivot {
    absolute: f64,
    relative: f64,
}
impl Pivot {
    pub(super) fn from_circuit(c: &super::Circuit) -> Option<Self> {
        if !c.options.contains_key("pivtol") && !c.options.contains_key("pivrel") {
            return None;
        }
        Some(Self {
            absolute: c.options.get("pivtol").copied().unwrap_or(1e-13),
            relative: c.options.get("pivrel").copied().unwrap_or(1e-3),
        })
    }
}
pub(super) fn selected(c: &super::Circuit) -> bool {
    c.size() >= CROSSOVER || Pivot::from_circuit(c).is_some()
}

// After four record/fallback cycles without a verified replay, skip further
// trace maintenance for this analysis. All solves still run normally.
const MAX_ORDER_MISSES: u8 = 8;

// One owner per fixed unknown mapping (one transient or forward AC grid).
// Never attach this to a cloneable circuit, a segment or a reduction.
pub(super) struct Order<T> {
    saved: Option<Trace>,
    misses: u8,
    scalar: std::marker::PhantomData<T>,
}

impl<T> Order<T> {
    pub(super) fn new() -> Option<Self> {
        #[cfg(feature = "profile")]
        if std::env::var_os("TOKITO_DISABLE_ORDER").is_some() {
            return None;
        }
        #[cfg(test)]
        if audit::disabled() {
            return None;
        }
        Some(Self {
            saved: None,
            misses: 0,
            scalar: std::marker::PhantomData,
        })
    }

    pub(super) fn clear(&mut self) {
        self.saved = None;
    }
}

struct Trace {
    // Each sorted row is prefixed by its length, including empty rows.
    keys: Vec<usize>,
    pairs: Vec<(usize, usize)>,
    thresholds: Option<Pivot>,
    // The same elimination in flat arrays, once a cold pass has completed.
    plan: Option<plan::Plan>,
    streamed_miss: bool,
}

impl Trace {
    fn matches<T>(
        &self,
        rows: &[Row<T>],
        thresholds: Option<Pivot>,
        budget: &mut Budget<'_>,
    ) -> Result<bool, String> {
        if self.pairs.len() != rows.len() || self.thresholds != thresholds {
            return Ok(false);
        }
        let mut keys = self.keys.iter();
        for row in rows {
            budget.poll()?;
            if keys.next() != Some(&row.len()) || !row.keys().eq(keys.by_ref().take(row.len())) {
                return Ok(false);
            }
        }
        Ok(keys.next().is_none())
    }

    fn record<T>(
        rows: &[Row<T>],
        thresholds: Option<Pivot>,
        budget: &mut Budget<'_>,
    ) -> Result<Option<Self>, String> {
        #[cfg(test)]
        audit::recording();
        let n = rows.len();
        let mut keys = Vec::new();
        let mut pairs = Vec::new();
        let entries = rows
            .iter()
            .try_fold(n, |sum, row| sum.checked_add(row.len()));
        #[cfg(test)]
        let entries = entries.filter(|_| !audit::allocation_failure());
        if entries.is_none_or(|len| keys.try_reserve_exact(len).is_err())
            || pairs.try_reserve_exact(n).is_err()
        {
            count!("order_allocation");
            return Ok(None);
        }
        for row in rows {
            budget.poll()?;
            keys.push(row.len());
            keys.extend(row.keys().copied());
        }
        Ok(Some(Self {
            keys,
            pairs,
            thresholds,
            plan: None,
            streamed_miss: false,
        }))
    }
}

pub(super) struct Stamps {
    pivot: Option<Pivot>,
    limits: Limits,
    rows: Vec<Row<(f64, f64)>>,
    count: usize,
    pub(super) lines: Vec<super::line::AcStamp>,
    pub(super) lossy: Vec<super::lossy::AcLine>,
    pub(super) coupled: Vec<super::coupled::AcBundle>,
    pub(super) xfer: Vec<super::analog::TransferStamp>,
    pub(super) hfet: Vec<super::semi::hfet::Dispersion>,
    transposed: bool,
    trail: Option<StampTrail>,
    stamp_tails: Option<Vec<Row<(f64, f64)>>>,
}

// The device loader constructs its own Stamps. Enable compensated stamping
// only during the synchronous reload, leaving the usual load unchanged.
thread_local! {
    static AC_STAMP_TAILS: Cell<bool> = const { Cell::new(false) };
}

pub(super) fn with_ac_stamp_tails<T>(load: impl FnOnce() -> T) -> T {
    struct Reset<'a>(&'a Cell<bool>, bool);
    impl Drop for Reset<'_> {
        fn drop(&mut self) {
            self.0.set(self.1);
        }
    }
    AC_STAMP_TAILS.with(|flag| {
        let _reset = Reset(flag, flag.replace(true));
        load()
    })
}

// Record calls in load order, including zeros and repeated contributions.
// Coefficients are still read in sorted row order after finishing the load.
enum StampTrail {
    Record(Vec<(usize, usize)>),
    Replay {
        places: Vec<(usize, usize, usize)>,
        sums: Vec<(f64, f64)>,
        next: usize,
    },
}
impl Stamps {
    pub(super) fn new(n: usize, pivot: Option<Pivot>, limits: Limits) -> Self {
        let mut rows = vec![Row::new(); n];
        rows[0].insert(0, (1., 0.));
        Self {
            rows,
            pivot,
            limits,
            count: 1,
            lines: vec![],
            lossy: vec![],
            coupled: vec![],
            hfet: vec![],
            xfer: vec![],
            transposed: false,
            trail: None,
            stamp_tails: AC_STAMP_TAILS.get().then(|| vec![Row::new(); n]),
        }
    }
    /// Starts another load of the same equations. Bounded runs retain the
    /// ordinary stamp path, including its entry-limit accounting.
    pub(super) fn restamp(mut self, budget: &mut Budget<'_>) -> Result<Self, String> {
        budget.poll()?;
        if self.limits.bounded() || budget.limits.bounded() {
            return Ok(Self::new(self.rows.len(), self.pivot, self.limits));
        }
        match self.trail.take() {
            Some(StampTrail::Record(sites)) if !sites.is_empty() => {
                // A zero contribution may be the only stamp at its site.
                for chunk in sites.chunks(1024) {
                    budget.poll()?;
                    for &(i, j) in chunk {
                        self.rows[i].entry(j).or_default();
                    }
                }
                let mut slots = BTreeMap::new();
                for (i, row) in self.rows.iter().enumerate() {
                    budget.poll()?;
                    for &j in row.keys() {
                        slots.insert((i, j), slots.len());
                    }
                }
                let mut places = Vec::with_capacity(sites.len());
                for chunk in sites.chunks(1024) {
                    budget.poll()?;
                    places.extend(chunk.iter().map(|&(i, j)| (i, j, slots[&(i, j)])));
                }
                let mut sums = vec![(0., 0.); slots.len()];
                sums[0].0 = 1.;
                self.count = slots.len();
                self.trail = Some(StampTrail::Replay {
                    places,
                    sums,
                    next: 0,
                });
            }
            Some(StampTrail::Replay {
                places, mut sums, ..
            }) => {
                sums.fill((0., 0.));
                sums[0].0 = 1.;
                self.trail = Some(StampTrail::Replay {
                    places,
                    sums,
                    next: 0,
                });
            }
            _ => {
                self = Self::new(self.rows.len(), self.pivot, self.limits);
                self.trail = Some(StampTrail::Record(Vec::new()));
            }
        }
        self.lines.clear();
        self.lossy.clear();
        self.coupled.clear();
        self.xfer.clear();
        self.hfet.clear();
        Ok(self)
    }

    fn write_sums(rows: &mut [Row<(f64, f64)>], sums: &[(f64, f64)]) {
        for (pair, &sum) in rows.iter_mut().flat_map(Row::values_mut).zip(sums) {
            *pair = sum;
        }
    }

    pub(super) fn finish_stamps(&mut self, budget: &mut Budget<'_>) -> Result<(), String> {
        budget.poll()?;
        if let Some(StampTrail::Replay { places, sums, next }) = &self.trail {
            Self::write_sums(&mut self.rows, sums);
            if *next != places.len() {
                self.trail = None;
            } else {
                #[cfg(test)]
                audit::stamp_hit();
            }
        }
        budget.poll()
    }

    pub(super) fn stamp(&mut self, i: usize, j: usize, g: f64, c: f64) {
        if let Some(trail) = &mut self.trail {
            match trail {
                StampTrail::Record(sites) if sites.len() < MAX_ENTRIES => sites.push((i, j)),
                StampTrail::Record(_) => self.trail = None,
                StampTrail::Replay { places, sums, next } => {
                    if let Some(&(row, col, slot)) = places.get(*next) {
                        if (row, col) == (i, j) {
                            if g != 0. || c != 0. {
                                sums[slot].0 += g;
                                sums[slot].1 += c;
                            }
                            *next += 1;
                            return;
                        }
                    }
                    // Commit the matching prefix before reverting to map stamps.
                    Self::write_sums(&mut self.rows, sums);
                    self.trail = None;
                }
            }
        }
        if (g == 0. && c == 0.) || self.limits.exceeds(self.count, MAX_ENTRIES) {
            return;
        }
        let pair = self.rows[i].entry(j).or_insert_with(|| {
            self.count += 1;
            (0., 0.)
        });
        if let Some(tails) = &mut self.stamp_tails {
            let tail = tails[i].entry(j).or_default();
            let g = Wide::new(pair.0, tail.0) + Wide::from(g);
            let c = Wide::new(pair.1, tail.1) + Wide::from(c);
            *pair = (g.hi, c.hi);
            *tail = (g.lo, c.lo);
        } else {
            pair.0 += g;
            pair.1 += c;
        }
    }
    pub(super) fn into_pencil(
        self,
        budget: &mut Budget<'_>,
    ) -> Result<Vec<Row<(f64, f64)>>, String> {
        if self.limits.exceeds(self.count, MAX_ENTRIES) {
            return Err(budget.resource(self.count, "Sparse stamp limit exceeded"));
        }
        Ok(self.rows)
    }

    fn combine<T: Scalar>(&self, combine: impl Fn(f64, f64) -> T) -> Result<Vec<Row<T>>, String> {
        timed!("combine");
        if self.limits.exceeds(self.count, MAX_ENTRIES) {
            return Err("Sparse stamp limit exceeded".into());
        }
        Ok(self
            .rows
            .iter()
            .map(|r| {
                r.iter()
                    .filter_map(|(&j, &(g, c))| {
                        let a = combine(g, c);
                        (a != T::zero()).then_some((j, a))
                    })
                    .collect()
            })
            .collect())
    }
    pub(super) fn newton_scale(&self, i: usize, alpha: f64, x: &[f64], start: f64) -> f64 {
        self.rows[i].iter().fold(start, |scale, (&j, &(g, c))| {
            let v = g + alpha * c;
            if v == 0. {
                scale
            } else {
                scale + (v * x[j]).abs()
            }
        })
    }

    // Stream the combined coefficients straight into the recorded slots. Any
    // change in keys, pivots or accuracy goes back through the full map solve.
    // A failed speculative replay must never debit a bounded work budget.
    pub(super) fn replay<T: Scalar>(
        &self,
        combine: impl Fn(f64, f64) -> T,
        rhs: &[T],
        budget: &mut Budget<'_>,
        order: Option<&mut Order<T>>,
    ) -> Result<Option<Vec<T>>, String> {
        let Some(cache) = order else { return Ok(None) };
        if budget.limits.bounded() || self.limits.bounded() || cache.misses >= MAX_ORDER_MISSES {
            return Ok(None);
        }
        let Some(plan) = cache
            .saved
            .as_ref()
            .filter(|t| t.thresholds == self.pivot)
            .and_then(|t| t.plan.as_ref())
        else {
            return Ok(None);
        };
        let rows = || {
            self.rows.iter().map(|row| {
                row.iter().filter_map(|(&j, &(g, c))| {
                    let v = combine(g, c);
                    (v != T::zero()).then_some((j, v))
                })
            })
        };
        let fill = Fill::new(budget.limits);
        if let Some(x) = plan.solve(rows(), rhs, budget, self.pivot, &fill)? {
            let verified = verify_entries(rows(), rhs, &x, || budget.poll());
            budget.poll()?;
            if verified.is_ok() {
                cache.misses = 0;
                return Ok(Some(x));
            }
        }
        // Keep the pivot trace for the map fallback, but do not retry
        // the same flat elimination on the same coefficients.
        if let Some(trace) = &mut cache.saved {
            trace.streamed_miss = true;
        }
        Ok(None)
    }

    pub(super) fn newton_rows(
        &self,
        alpha: f64,
        budget: &mut Budget<'_>,
    ) -> Result<Vec<Row<f64>>, String> {
        self.transient(alpha)
            .map_err(|detail| budget.resource(self.count, &detail))
    }
    pub(super) fn transient(&self, alpha: f64) -> Result<Vec<Row<f64>>, String> {
        self.combine(|g, c| g + alpha * c)
    }
    pub(super) fn transpose(&self) -> Self {
        let mut rows = vec![Row::new(); self.rows.len()];
        for (i, row) in self.rows.iter().enumerate() {
            for (&j, &pair) in row {
                rows[j].insert(i, pair);
            }
        }
        Self {
            rows,
            pivot: self.pivot,
            limits: self.limits,
            count: self.count,
            lines: self.lines.clone(),
            lossy: self.lossy.clone(),
            coupled: self.coupled.clone(),
            hfet: self.hfet.clone(),
            xfer: self.xfer.clone(),
            transposed: !self.transposed,
            trail: None,
            stamp_tails: None,
        }
    }
    fn has_plain_ac_stamps(&self) -> bool {
        !self.transposed
            && self.lines.is_empty()
            && self.hfet.is_empty()
            && self.xfer.is_empty()
            && self.lossy.is_empty()
            && self.coupled.is_empty()
    }

    pub(super) fn ac_needs_wide_stamps(&self, budget: &mut Budget<'_>) -> Result<bool, String> {
        if !self.has_plain_ac_stamps() {
            return Ok(false);
        }
        // Compare like coefficients within each row. Row scaling cannot
        // restore digits lost when much larger stamps dominate one equation.
        // At this spread a subtraction can already cost about eight digits.
        for row in &self.rows {
            budget.poll()?;
            let mut min = [f64::INFINITY; 2];
            let mut max = [0_f64; 2];
            for &(g, c) in row.values() {
                for (k, v) in [g.abs(), c.abs()].into_iter().enumerate() {
                    if v != 0. {
                        min[k] = min[k].min(v);
                        max[k] = max[k].max(v);
                    }
                }
            }
            if (0..2).any(|k| max[k] * 1e-8 > min[k]) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn ac_wide(
        &self,
        omega: f64,
        tails: &[Row<(f64, f64)>],
        rhs: Vec<Z>,
        budget: &mut Budget<'_>,
    ) -> Result<Vec<Z>, String> {
        if self.limits.exceeds(self.count, MAX_ENTRIES) {
            return Err(budget.resource(self.count, "Sparse stamp limit exceeded"));
        }
        let mut rows = Vec::with_capacity(self.rows.len());
        for (row, tail) in self.rows.iter().zip(tails) {
            budget.poll()?;
            rows.push(
                row.iter()
                    .filter_map(|(&j, &(g, c))| {
                        let (dg, dc) = tail.get(&j).copied().unwrap_or_default();
                        let value = WideComplex {
                            re: Wide::new(g, dg),
                            im: Wide::new(c, dc) * Wide::from(omega),
                        };
                        (value != WideComplex::zero()).then_some((j, value))
                    })
                    .collect(),
            );
        }
        let rhs = rhs
            .into_iter()
            .map(|z| WideComplex {
                re: z.re.into(),
                im: z.im.into(),
            })
            .collect();
        solve(rows, rhs, budget, self.pivot)
            .map(|x| x.into_iter().map(|v| Z::new(v.re.hi, v.im.hi)).collect())
    }

    pub(super) fn reusable_ac_rows(&self) -> Option<&[Row<(f64, f64)>]> {
        (!self.limits.bounded()
            && self.pivot.is_none()
            && self.stamp_tails.is_none()
            && self.has_plain_ac_stamps())
        .then_some(&self.rows)
    }

    pub(super) fn ac(
        &self,
        frequency: f64,
        rhs: Vec<Z>,
        budget: &mut Budget<'_>,
    ) -> Result<Vec<Z>, String> {
        self.ac_ordered(frequency, rhs, budget, None)
    }

    pub(super) fn ac_ordered(
        &self,
        frequency: f64,
        rhs: Vec<Z>,
        budget: &mut Budget<'_>,
        mut order: Option<&mut Order<Z>>,
    ) -> Result<Vec<Z>, String> {
        let omega = std::f64::consts::TAU * frequency;
        if let Some(tails) = &self.stamp_tails {
            return self.ac_wide(omega, tails, rhs, budget);
        }
        let combine = |g, c| Z::new(g, c * omega);
        if self.has_plain_ac_stamps() {
            if let Some(x) = self.replay(combine, &rhs, budget, order.as_deref_mut())? {
                return Ok(x);
            }
        }
        let mut rows = self
            .combine(combine)
            .map_err(|detail| budget.resource(self.count, &detail))?;
        let mut add = |i: usize, j: usize, v: Z| {
            let (i, j) = if self.transposed { (j, i) } else { (i, j) };
            *rows[i].entry(j).or_insert(Z::ZERO) += v;
        };
        super::line::ac_fixup(&mut add, &self.lines, omega);
        super::semi::hfet::ac_fixup(&mut add, &self.hfet, frequency);
        super::analog::ac_fixup(&mut add, &self.xfer, frequency);
        super::lossy::ac_fixup(&mut add, &self.lossy, omega);
        super::coupled::ac_fixup(add, &self.coupled, omega);
        for row in &mut rows {
            row.retain(|_, v| *v != Z::ZERO);
        }
        if self.transposed {
            if let Some(o) = order {
                o.clear();
            }
            return solve(rows, rhs, budget, self.pivot);
        }
        Fill::new(budget.limits).finish(rows, rhs, budget, self.pivot, order)
    }
}

// Two-component arithmetic for the guarded sparse AC path. Retain the
// error-free sum/product of the leading terms and renormalize the result.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Wide {
    hi: f64,
    lo: f64,
}

impl Wide {
    fn new(hi: f64, lo: f64) -> Self {
        Self { hi, lo }
    }

    fn sum(a: f64, b: f64) -> Self {
        let hi = a + b;
        let bv = hi - a;
        Self::new(hi, (a - (hi - bv)) + (b - bv))
    }
}

impl From<f64> for Wide {
    fn from(value: f64) -> Self {
        Self::new(value, 0.)
    }
}

impl Add for Wide {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        let sum = Self::sum(self.hi, rhs.hi);
        Self::sum(sum.hi, sum.lo + (self.lo + rhs.lo))
    }
}

impl Neg for Wide {
    type Output = Self;

    fn neg(self) -> Self {
        Self::new(-self.hi, -self.lo)
    }
}

impl Sub for Wide {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        self + (-rhs)
    }
}

impl Mul for Wide {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        let product = self.hi * rhs.hi;
        let error = self.hi.mul_add(rhs.hi, -product);
        Self::sum(product, error + (self.hi * rhs.lo + self.lo * rhs.hi))
    }
}

impl Div for Wide {
    type Output = Self;

    fn div(self, rhs: Self) -> Self {
        let q = self.hi / rhs.hi;
        let remainder = self - rhs * Self::from(q);
        Self::sum(q, remainder.hi / rhs.hi)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct WideComplex {
    re: Wide,
    im: Wide,
}

impl Add for WideComplex {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl Neg for WideComplex {
    type Output = Self;

    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

impl Sub for WideComplex {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        self + (-rhs)
    }
}

impl Mul for WideComplex {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl Div for WideComplex {
    type Output = Self;

    fn div(self, rhs: Self) -> Self {
        // Smith division keeps the denominator at the pivot's scale.
        let (a, b) = (self.re, self.im);
        let (c, d) = (rhs.re, rhs.im);
        if d.hi == 0. {
            return Self {
                re: a / c,
                im: b / c,
            };
        }
        if c.hi.abs() >= d.hi.abs() {
            let ratio = d / c;
            let denom = c + d * ratio;
            Self {
                re: (a + b * ratio) / denom,
                im: (b - a * ratio) / denom,
            }
        } else {
            let ratio = c / d;
            let denom = d + c * ratio;
            Self {
                re: (a * ratio + b) / denom,
                im: (b * ratio - a) / denom,
            }
        }
    }
}

impl AddAssign for WideComplex {
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl SubAssign for WideComplex {
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl Scalar for WideComplex {
    fn zero() -> Self {
        Self::default()
    }

    fn abs1(self) -> f64 {
        self.re.hi.abs() + self.im.hi.abs()
    }

    fn modulus(self) -> f64 {
        self.re.hi.hypot(self.im.hi)
    }

    fn conj(self) -> Self {
        Self {
            im: -self.im,
            ..self
        }
    }

    fn is_finite(self) -> bool {
        [self.re.hi, self.re.lo, self.im.hi, self.im.lo]
            .into_iter()
            .all(f64::is_finite)
    }

    fn scale(self, k: f64) -> Self {
        self * Self::from_real(k)
    }

    fn unit(self) -> Self {
        if self == Self::zero() {
            Self::from_real(1.)
        } else {
            self / Self::from_real(self.modulus())
        }
    }

    fn real_part(self) -> f64 {
        self.re.hi
    }

    fn from_real(value: f64) -> Self {
        Self {
            re: value.into(),
            im: Wide::default(),
        }
    }
}

// Index each active column by its remaining row IDs. Among candidates
// within a factor of ten of the largest scaled pivot, prefer the shortest
// row to reduce fill. Never permute the returned voltage/current vector.
pub(super) fn solve<T: Scalar>(
    original: Vec<Row<T>>,
    rhs: Vec<T>,
    budget: &mut Budget<'_>,
    thresholds: Option<Pivot>,
) -> Result<Vec<T>, String> {
    Fill::new(budget.limits).finish(original, rhs, budget, thresholds, None)
}

const FILL_ERROR: &str = "Sparse factor fill limit exceeded";

/// Shared only by attempts at the same linear system, including device reductions.
pub(super) struct Fill {
    limit: Option<usize>,
    exceeded: Option<usize>,
}

impl Fill {
    pub(super) fn new(limits: Limits) -> Self {
        Self {
            limit: limits.bounded().then_some(MAX_ENTRIES),
            exceeded: None,
        }
    }

    #[cfg(test)]
    pub(super) fn limited(limit: usize) -> Self {
        Self {
            limit: Some(limit),
            exceeded: None,
        }
    }

    #[cfg(test)]
    pub(super) fn overflowed(&self) -> bool {
        self.exceeded.is_some()
    }

    pub(super) fn finish<T: Scalar>(
        mut self,
        rows: Vec<Row<T>>,
        rhs: Vec<T>,
        budget: &mut Budget<'_>,
        thresholds: Option<Pivot>,
        order: Option<&mut Order<T>>,
    ) -> Result<Vec<T>, String> {
        self.attempt_ordered(rows, rhs, budget, thresholds, order)
            .map_err(|error| {
                if let Some(n) = self.exceeded {
                    budget.resource(n, FILL_ERROR)
                } else {
                    error
                }
            })
    }

    pub(super) fn attempt<T: Scalar>(
        &mut self,
        original: Vec<Row<T>>,
        rhs: Vec<T>,
        budget: &mut Budget<'_>,
        thresholds: Option<Pivot>,
    ) -> Result<Vec<T>, String> {
        self.attempt_ordered(original, rhs, budget, thresholds, None)
    }

    fn attempt_ordered<T: Scalar>(
        &mut self,
        original: Vec<Row<T>>,
        rhs: Vec<T>,
        budget: &mut Budget<'_>,
        thresholds: Option<Pivot>,
        order: Option<&mut Order<T>>,
    ) -> Result<Vec<T>, String> {
        timed!("solve");
        // Only the original error survives a failed reduction. Discard fill
        // counts from earlier device attempts and from the fallback itself.
        self.exceeded = None;
        refine(&original, &rhs, budget, thresholds, self, order).or_else(|error| {
            budget.poll()?;
            let original_fill = self.exceeded;
            let result = reduced(&original, &rhs, |rows, rhs| {
                refine(&rows, &rhs, budget, thresholds, self, None)
            })
            .ok_or(error);
            self.exceeded = original_fill;
            budget.poll()?;
            result
        })
    }
}

/// Unknowns that a row with a single coefficient fixes are moved to the right
/// hand side, over and over, and `solve` gets the rest. `None` when no
/// row fixes an unknown or the rest has no solution.
pub(crate) fn reduced<T: Scalar>(
    original: &[Row<T>],
    rhs: &[T],
    solve: impl FnOnce(Vec<Row<T>>, Vec<T>) -> Result<Vec<T>, String>,
) -> Option<Vec<T>> {
    let n = original.len();
    let (mut rows, mut b) = (original.to_vec(), rhs.to_vec());
    let mut users = vec![Vec::new(); n];
    for (i, row) in rows.iter().enumerate() {
        for &j in row.keys() {
            users[j].push(i);
        }
    }
    let mut x: Vec<Option<T>> = vec![None; n];
    let mut used = vec![false; n];
    let mut ready: Vec<_> = (0..n).filter(|&i| rows[i].len() == 1).collect();
    while let Some(i) = ready.pop() {
        let (j, a) = rows[i].pop_first()?;
        let value = b[i] / a;
        (x[j], used[i]) = (Some(value), true);
        for &k in &users[j] {
            if let Some(a) = rows[k].remove(&j) {
                b[k] -= a * value;
                if rows[k].len() == 1 {
                    ready.push(k);
                }
            }
        }
    }
    let left: Vec<_> = (0..n).filter(|&j| x[j].is_none()).collect();
    if left.len() == n {
        return None;
    }
    let place: BTreeMap<_, _> = left.iter().enumerate().map(|(k, &j)| (j, k)).collect();
    let (core, target) = (0..n)
        .filter(|&i| !used[i])
        .map(|i| {
            let row = rows[i].iter().map(|(j, &v)| (place[j], v)).collect();
            (row, b[i])
        })
        .unzip();
    let solved = solve(core, target).ok()?;
    for (j, value) in left.into_iter().zip(solved) {
        x[j] = Some(value);
    }
    Some(x.into_iter().flatten().collect())
}

fn refine<T: Scalar>(
    original: &[Row<T>],
    rhs: &[T],
    budget: &mut Budget<'_>,
    thresholds: Option<Pivot>,
    fill: &mut Fill,
    order: Option<&mut Order<T>>,
) -> Result<Vec<T>, String> {
    timed!("refine");
    let mut order = order.filter(|cache| cache.misses < MAX_ORDER_MISSES);
    let mut reused = false;
    // Take ownership until the direct solution passes verification. Errors,
    // corrections and reductions leave the caller's slot empty.
    let mut trace = if let Some(cache) = order.as_mut() {
        timed!("order_match");
        // Count even a failed solve. Only a verified replay resets the streak.
        cache.misses += 1;
        match cache.saved.take() {
            Some(t) if t.matches(original, thresholds, budget)? => {
                reused = true;
                Some(t)
            }
            old => {
                if old.is_some() {
                    count!("order_pattern");
                } else {
                    count!("order_cold");
                }
                drop(old);
                if cache.misses == MAX_ORDER_MISSES {
                    None
                } else {
                    Trace::record(original, thresholds, budget)?
                }
            }
        }
    } else {
        None
    };
    let mut x = eliminate(original, rhs, budget, thresholds, fill, &mut trace)?;
    if let Some(t) = &mut trace {
        t.streamed_miss = false;
    }
    // Retain the original residual criterion. If fill-reducing pivot
    // choices lost precision, solve for the missing correction with
    // maximum physical pivots, charging each retry to the same budget.
    for _ in 0..2 {
        if verify(original, rhs, &x).is_ok() {
            if let (Some(cache), Some(t)) = (order, trace) {
                if reused {
                    cache.misses = 0;
                }
                #[cfg(feature = "profile")]
                crate::profile::peak(
                    "order_bytes",
                    (t.keys.capacity() + 2 * t.pairs.capacity()) * size_of::<usize>(),
                );
                cache.saved = Some(t);
            }
            return Ok(x);
        }
        trace = None;
        #[cfg(test)]
        audit::correction();
        count!("pivot_restart");
        let mut residual = Vec::with_capacity(rhs.len());
        for (row, &target) in original.iter().zip(rhs) {
            budget.tick(row.len())?;
            residual.push(row.iter().fold(target, |r, (&j, &a)| r - a * x[j]));
        }
        let delta = eliminate(
            original,
            &residual,
            budget,
            Some(Pivot {
                absolute: 0.,
                relative: 1.,
            }),
            fill,
            &mut None,
        )?;
        for (value, update) in x.iter_mut().zip(delta) {
            *value += update;
        }
    }
    verify(original, rhs, &x)?;
    Ok(x)
}

/// Smallest scaled magnitude a pivot candidate may have. As in SPICE, a column
/// with no entry that meets the absolute threshold falls back to its largest.
fn pivot_cutoff(thresholds: Option<Pivot>, peak: f64) -> f64 {
    match thresholds {
        None => 0.1 * peak,
        Some(t) => t.absolute.max(t.relative * peak).min(peak),
    }
}

fn eliminate<T: Scalar>(
    original: &[Row<T>],
    rhs: &[T],
    budget: &mut Budget<'_>,
    thresholds: Option<Pivot>,
    fill: &mut Fill,
    trace: &mut Option<Trace>,
) -> Result<Vec<T>, String> {
    timed!("sparse_factor");
    if let Some(plan) = trace
        .as_ref()
        .filter(|t| !t.streamed_miss)
        .and_then(|t| t.plan.as_ref())
    {
        if let Some(x) = plan.solve(entries(original), rhs, budget, thresholds, fill)? {
            return Ok(x);
        }
    }
    let n = original.len();
    let mut rows = original.to_vec();
    let mut b = rhs.to_vec();
    let mut cols = vec![BTreeSet::new(); n];
    let mut count = 0;
    let mut scales = vec![1.; n];
    for (i, r) in rows.iter_mut().enumerate() {
        let scale = r.values().map(|v| v.modulus()).fold(0., f64::max);
        if !scale.is_finite() || scale == 0. {
            return Err(format!("Singular or invalid sparse row {i}"));
        }
        if thresholds.is_some() {
            scales[i] = scale;
        }
        let s = T::from_real(scale);
        b[i] = b[i] / s;
        for (&j, v) in r.iter_mut() {
            *v = *v / s;
            if !v.is_finite() {
                return Err("Non-finite sparse coefficient".into());
            }
            cols[j].insert(i);
            count += 1;
        }
    }
    let mut pivots = Vec::with_capacity(n);
    // Eliminate low-degree columns first so a shared supply or substrate
    // cannot expand a sparse ladder into a dense block. Only columns in
    // the pivot row can change degree. Keep original indices throughout.
    let mut replay = trace.as_ref().is_some_and(|t| !t.pairs.is_empty());
    // A failed speculative replay can consume work twice. Bounded callers
    // require exactly the cold solve's accounting, including on fallback.
    let mut recorder = (matches!(budget.limits, Limits::Unbounded)
        && trace.is_some()
        && !replay
        && n < u32::MAX as usize)
        .then(plan::Recorder::new);
    let mut order = BTreeSet::new();
    if !replay {
        order = cols.iter().enumerate().map(|(k, c)| (c.len(), k)).collect();
    }
    for step in 0..n {
        let k = if replay {
            trace.as_ref().unwrap().pairs[step].0
        } else {
            order.pop_first().unwrap().1
        };
        let mut active = std::mem::take(&mut cols[k]);
        budget.tick(1 + active.len())?;
        let magnitude = |i: usize| rows[i][&k].modulus() * scales[i];
        let peak = active.iter().map(|&i| magnitude(i)).fold(0., f64::max);
        // Prefer a short row among sufficiently large pivots. As in SPICE,
        // fall back to the largest entry if none meets the absolute threshold.
        let cutoff = pivot_cutoff(thresholds, peak);
        let p = active
            .iter()
            .copied()
            .filter(|&i| magnitude(i) >= cutoff && peak > 0.)
            .min_by_key(|&i| rows[i].len())
            .ok_or_else(|| format!("Singular sparse matrix at column {k}"))?;
        #[cfg(test)]
        audit::pivot(k, p, count, budget);
        if let Some(r) = recorder.as_mut() {
            r.step(k, p, count, active.iter().map(|&i| (i, rows[i].len())));
        }
        let mut valid = true;
        if let Some(t) = trace {
            if replay {
                valid = t.pairs[step].1 == p;
                if !valid {
                    count!("order_winner");
                }
            } else {
                t.pairs.push((k, p));
            }
        }
        active.remove(&p);
        let mut row = std::mem::take(&mut rows[p]);
        let pivot = row.remove(&k).unwrap();
        if let Some(r) = recorder.as_mut() {
            r.pivot_row(row.keys().copied());
        }
        for &j in row.keys() {
            if !replay {
                order.remove(&(cols[j].len(), j));
            }
            cols[j].remove(&p);
        }
        let bp = b[p];
        for i in active {
            budget.tick(row.len())?;
            let factor = rows[i].remove(&k).ok_or("Invalid sparse column")? / pivot;
            count -= 1;
            b[i] -= factor * bp;
            for (&j, &u) in &row {
                let v = rows[i].get(&j).copied().unwrap_or_else(T::zero) - factor * u;
                if !v.is_finite() {
                    return Err("Non-finite sparse elimination".into());
                }
                if v == T::zero() {
                    if valid && trace.is_some() {
                        count!("order_zero");
                    }
                    valid = false;
                    if rows[i].remove(&j).is_some() {
                        cols[j].remove(&i);
                        count -= 1;
                    }
                } else if rows[i].insert(j, v).is_none() {
                    count!("fill");
                    count += 1;
                    if let Some(r) = recorder.as_mut() {
                        r.fill(i, j, count);
                    }
                    if fill.limit.is_some_and(|limit| count > limit) {
                        fill.exceeded.get_or_insert(count);
                        return Err(FILL_ERROR.into());
                    }
                    cols[j].insert(i);
                }
            }
        }
        if !replay {
            for &j in row.keys() {
                order.insert((cols[j].len(), j));
            }
        } else if !valid {
            // Same keys and winners imply the same fill until an update
            // vanishes. The suffix includes every unprocessed column,
            // even one just emptied by cancellation.
            count!("order_fallback");
            #[cfg(test)]
            audit::fallback();
            for &(j, _) in &trace.as_ref().unwrap().pairs[step + 1..] {
                budget.poll()?;
                order.insert((cols[j].len(), j));
            }
            replay = false;
        }
        if !valid {
            *trace = None;
            recorder = None;
        }
        pivots.push((k, pivot, row, bp));
    }
    if let (Some(t), Some(r)) = (trace.as_mut(), recorder) {
        t.plan = r.finish(original, budget);
        budget.poll()?;
    }
    let mut x = vec![T::zero(); n];
    timed!("triangular");
    for (k, pivot, row, y) in pivots.into_iter().rev() {
        let tail = row.iter().fold(y, |a, (&j, &v)| a - v * x[j]);
        x[k] = tail / pivot;
        if !x[k].is_finite() {
            return Err("Non-finite sparse solution".into());
        }
    }
    #[cfg(test)]
    audit::solution(&x);
    if replay {
        count!("order_hit");
        #[cfg(test)]
        audit::hit();
    }
    Ok(x)
}

fn entries<T: Scalar>(
    rows: &[Row<T>],
) -> impl ExactSizeIterator<Item = impl Iterator<Item = (usize, T)> + '_> {
    rows.iter().map(|row| row.iter().map(|(&j, &v)| (j, v)))
}

pub(super) fn verify<T: Scalar>(original: &[Row<T>], rhs: &[T], x: &[T]) -> Result<(), String> {
    verify_entries(entries(original), rhs, x, || Ok(()))
}

fn verify_entries<T: Scalar, I: Iterator<Item = (usize, T)>>(
    original: impl Iterator<Item = I>,
    rhs: &[T],
    x: &[T],
    mut poll: impl FnMut() -> Result<(), String>,
) -> Result<(), String> {
    let mut norm = 0.0_f64;
    for chunk in x.chunks(1024) {
        poll()?;
        norm = chunk.iter().map(|v| v.modulus()).fold(norm, f64::max);
    }
    for (i, r) in original.enumerate() {
        if i % 256 == 0 {
            poll()?;
        }
        let mut error = rhs[i];
        let mut scale = error.modulus();
        let mut sum = 0.;
        let mut len = 0usize;
        for (j, v) in r {
            len += 1;
            if len.is_multiple_of(1024) {
                poll()?;
            }
            error -= v * x[j];
            scale += v.modulus() * x[j].modulus();
            sum += v.modulus();
        }
        #[cfg(test)]
        audit::residual(i, error);
        let floor = (len + 1) as f64 * f64::EPSILON * sum * norm;
        if !error.is_finite()
            || !scale.is_finite()
            || !floor.is_finite()
            || error.modulus() > floor + 1e-10 * scale
        {
            return Err(format!("Sparse residual check failed at row {i}"));
        }
    }
    poll()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{matrix, new_budget, run, AtomicBool};
    // The fixed fifth variable costs one entry. Pivoting on column
    // zero adds two entries and removes one, before and after reduction.
    pub(crate) fn fill_case() -> (Vec<Row<f64>>, Vec<f64>) {
        (
            vec![
                Row::from([(0, 1.), (1, 1.), (2, 1.)]),
                Row::from([(0, 0.01), (3, 1.)]),
                Row::from([(1, 1.), (3, 1.)]),
                Row::from([(2, 1.), (3, 1.)]),
                Row::from([(4, 1.)]),
            ],
            vec![3., 1.01, 2., 2., 1.],
        )
    }

    #[test]
    fn reduced_solve_recovers_from_fill_limit() {
        let flag = AtomicBool::new(false);
        let mut b = new_budget(&flag);
        b.context.running = true;
        let (rows, rhs) = fill_case();
        let mut fill = Fill {
            limit: Some(10),
            exceeded: None,
        };
        assert_eq!(
            refine(&rows, &rhs, &mut b, None, &mut fill, None).unwrap_err(),
            FILL_ERROR
        );
        let x = fill.finish(rows, rhs, &mut b, None, None).unwrap();
        assert!(x.iter().all(|v| (v - 1.).abs() < 1e-12));
        b.tick(1).unwrap();
    }

    #[test]
    fn previous_reduction_fill_does_not_mask_singularity() {
        let flag = AtomicBool::new(false);
        let mut b = new_budget(&flag);
        b.context.running = true;
        let mut fill = Fill {
            limit: Some(9),
            exceeded: None,
        };
        let (rows, rhs) = fill_case();
        assert_eq!(
            fill.attempt(rows, rhs, &mut b, None).unwrap_err(),
            FILL_ERROR
        );
        let e = fill
            .finish(vec![Row::new()], vec![0.], &mut b, None, None)
            .unwrap_err();
        assert_eq!(e, "Singular or invalid sparse row 0");
        b.poll().unwrap();
    }

    #[test]
    fn exhausted_fill_stops_retries() {
        let flag = AtomicBool::new(false);
        let mut b = new_budget(&flag);
        b.context.running = true;
        let (rows, rhs) = fill_case();
        let fill = Fill {
            limit: Some(9),
            exceeded: None,
        };
        assert_eq!(
            fill.finish(rows, rhs, &mut b, None, None).unwrap_err(),
            FILL_ERROR
        );
        assert_eq!(b.tick(1).unwrap_err(), FILL_ERROR);
        assert!(matches!(
            b.context.fatal,
            Some(crate::Stop::Resource { .. })
        ));
    }

    #[test]
    fn stamp_limit_stops_newton_and_ac() {
        let flag = AtomicBool::new(false);
        for path in 0..3 {
            let mut stamps = Stamps::new(1, None, Limits::Bounded);
            stamps.count = MAX_ENTRIES + 1;
            let mut b = new_budget(&flag);
            b.context.running = true;
            let error = if path == 2 {
                stamps.into_pencil(&mut b).unwrap_err()
            } else if path == 1 {
                stamps.ac(1., vec![Z::ZERO], &mut b).unwrap_err()
            } else {
                stamps.newton_rows(0., &mut b).unwrap_err()
            };
            assert_eq!(error, "Sparse stamp limit exceeded");
            assert_eq!(b.poll().unwrap_err(), error);
            assert!(matches!(
                b.context.fatal,
                Some(crate::Stop::Resource { .. })
            ));
        }
    }

    #[test]
    fn high_degree_supply_first_does_not_exhaust_fill_budget() {
        let flag = AtomicBool::new(false);
        let mut budget = new_budget(&flag);
        // Natural order forces row 0 as pivot and creates a dense Schur
        // complement. Eliminate the local loads before the shared supply.
        let n = 800;
        let mut rows = vec![(0..n)
            .map(|j| (j, if j == 0 { 1000. } else { -1. }))
            .collect()];
        rows.extend((1..n).map(|i| Row::from([(0, -1.), (i, 20.)])));
        let mut rhs = vec![19.; n];
        rhs[0] = 201.;
        let x = solve(rows, rhs, &mut budget, None).unwrap();
        assert!(x.iter().all(|v| (v - 1.0_f64).abs() < 1e-12));
    }

    #[test]
    fn weak_pivot_is_refined_before_acceptance() {
        let flag = AtomicBool::new(false);
        let mut b = new_budget(&flag);
        let a = vec![
            Row::from([(0, 1e-12), (1, 1.)]),
            Row::from([(0, 1.), (1, 1.)]),
        ];
        let rhs = vec![1., 2.];
        let threshold = Some(Pivot {
            absolute: 0.,
            relative: 1e-14,
        });
        let raw = eliminate(
            &a,
            &rhs,
            &mut b,
            threshold,
            &mut Fill::new(Limits::Bounded),
            &mut None,
        )
        .unwrap();
        assert!(verify(&a, &rhs, &raw).is_err());
        let x = solve(a.clone(), rhs.clone(), &mut b, threshold).unwrap();
        verify(&a, &rhs, &x).unwrap();
        assert!((x[0] - 1.).abs() < 2e-12);
    }
    #[test]
    fn row_exchanges_and_fill_agree_with_dense_complex_lu() {
        let flag = AtomicBool::new(false);
        let mut b = new_budget(&flag);
        for n in [7, 21, 87, 151] {
            let mut dense = vec![vec![Z::default(); n]; n];
            let mut rhs = vec![Z::default(); n];
            for (i, row) in dense.iter_mut().enumerate() {
                row[(i + 3) % n] = Z::new(10., i as f64 * 0.001);
                row[(i * 11 + 5) % n] += Z::new(0.25, -0.5);
                row[(i + 2) % n] += Z::new(-2., 0.1);
                rhs[i] = Z::new(1., i as f64);
            }
            let rows = dense
                .iter()
                .map(|r| {
                    r.iter()
                        .copied()
                        .enumerate()
                        .filter(|(_, v)| *v != Z::default())
                        .collect()
                })
                .collect();
            let reference = matrix::complex(dense, rhs.clone()).unwrap();
            let x = solve(rows, rhs, &mut b, None).unwrap();
            for (v, w) in x.iter().zip(reference) {
                assert!((*v - w).abs() < 1e-10);
            }
        }
    }
    #[test]
    fn loaded_divider_adjoint_noise_and_transfer() {
        let mut deck = String::from("Divider\nv1 n0 0 dc 2 ac 1\n");
        for i in 0..600 {
            deck.push_str(&format!("r{i} n{i} n{} 1\n", i + 1));
        }
        deck.push_str(
            "rl n600 0 600\n.tf v(n600) v1\n.noise v(n600) v1 lin 2 1 10\n.sens v(n600)\n.end",
        );
        let (p, _) = run(&deck, &AtomicBool::new(false)).unwrap();
        let trace = |plot: usize, name: &str| {
            p[plot]
                .traces
                .iter()
                .find(|t| t.name == name)
                .unwrap()
                .values[0]
        };
        assert!((p[0].traces[0].values[0] - 0.5).abs() < 1e-8);
        assert!((p[0].traces[2].values[0] - 300.).abs() < 1e-6);
        let noise = (4. * 1.380649e-23_f64 * 300.15 * 300.).sqrt();
        assert!((trace(1, "onoise_spectrum") / noise - 1.).abs() < 1e-8);
        assert!((trace(3, "d(v(n600))/d(rl)") - 1. / 1200.).abs() < 1e-9);
    }
    #[test]
    fn thousand_section_loaded_divider_all_solve_paths() {
        let mut deck = String::from("Divider\nv1 n0 0 dc 2 ac 2\n");
        for i in 0..1000 {
            deck.push_str(&format!("r{i} n{i} n{} 1\n", i + 1));
        }
        deck.push_str("rl n1000 0 1k\n.save v(n1000) i(v1)\n.op\n.ac lin 2 1 10\n.dc v1 2 4 2\n.tran 1u 2u\n.end");
        let (p, _) = run(&deck, &AtomicBool::new(false)).unwrap();
        for plot in &p {
            assert!((plot.traces[0].values[0] - 1.).abs() < 1e-9);
        }
        assert!((p[2].traces[0].values[1] - 2.).abs() < 1e-9);
        assert!((p[0].traces[1].values[0] + 0.001).abs() < 1e-10);
    }
}
