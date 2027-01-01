//! Transient steps of a circuit made of independent sources, resistors,
//! capacitors and (coupled) inductors.
//!
//! `F` and `Q` are linear here, and only the sources move with time. The
//! matrix `G + a0 C` therefore changes only with the integration coefficient,
//! so its factors serve every step that shares one. The equations, the
//! convergence tests and the step control stay those of the general path.
//! Whenever the factors or the iteration are in doubt the step is handed back.

use crate::{passive, sparse, system, Budget, Circuit, Device};
use std::collections::{BTreeMap, BTreeSet};

/// Newton iterations before the general solver takes over. A linear system
/// needs one, and a second to confirm it.
const ITERATIONS: usize = 4;
/// Largest multiplier of an elimination between equilibrated rows. It is the
/// pivot threshold of `sparse`.
const GROWTH: f64 = 10.;
/// Largest residual relative to the terms of its equation, as `sparse` allows.
const RESIDUAL: f64 = 1e-10;

/// One device with resolved unknowns, in deck order so that sums round as in
/// `system::load`.
enum Element {
    Voltage {
        p: usize,
        n: usize,
        branch: usize,
    },
    Current {
        p: usize,
        n: usize,
    },
    Resistor {
        p: usize,
        n: usize,
        ohms: f64,
    },
    Capacitor {
        p: usize,
        n: usize,
        farads: f64,
    },
    Inductor {
        p: usize,
        n: usize,
        branch: usize,
        henries: f64,
    },
    Mutual {
        a: usize,
        b: usize,
        henries: f64,
    },
}

impl Element {
    fn new(c: &Circuit, d: &Device) -> Option<Self> {
        if d.analog.is_some()
            || d.bundle.is_some()
            || d.cider.is_some()
            || d.lossy.is_line()
            || d.branch2.is_some()
            || d.internal > 0
        {
            return None;
        }
        let kind = *d.name.as_bytes().first()?;
        if kind == b'k' {
            let (one, two) = d.control.split_once(' ')?;
            let (one, two) = (c.device(one).ok()?, c.device(two).ok()?);
            return Some(Self::Mutual {
                a: one.branch?,
                b: two.branch?,
                henries: d.value
                    * passive::raw_inductance(one).abs().sqrt()
                    * passive::raw_inductance(two).abs().sqrt(),
            });
        }
        let [p, n] = d.nodes[..] else { return None };
        match (kind, d.branch) {
            (b'v', Some(branch)) if !d.params.contains_key("z0") => {
                Some(Self::Voltage { p, n, branch })
            }
            (b'i', None) => Some(Self::Current { p, n }),
            (b'r', None) if d.value != 0. => Some(Self::Resistor {
                p,
                n,
                ohms: d.value,
            }),
            (b'c', None) => Some(Self::Capacitor {
                p,
                n,
                farads: d.value,
            }),
            (b'l', Some(branch)) => Some(Self::Inductor {
                p,
                n,
                branch,
                henries: d.value,
            }),
            _ => None,
        }
    }
}

/// Rows of `G` and `C` on their common pattern.
struct Pencil {
    start: Vec<usize>,
    column: Vec<usize>,
    g: Vec<f64>,
    c: Vec<f64>,
}

impl Pencil {
    fn new(rows: Vec<sparse::Row<(f64, f64)>>) -> Self {
        let mut p = Self {
            start: vec![0],
            column: vec![],
            g: vec![],
            c: vec![],
        };
        for row in rows {
            for (j, (g, c)) in row {
                p.column.push(j);
                p.g.push(g);
                p.c.push(c);
            }
            p.start.push(p.column.len());
        }
        p
    }

    fn row(&self, i: usize) -> std::ops::Range<usize> {
        self.start[i]..self.start[i + 1]
    }
}

pub(super) struct Linear {
    elements: Vec<Element>,
    /// Charge per volt that limits the step, for each capacitor.
    tracked: Vec<(usize, usize, f64)>,
    windings: Vec<usize>,
    pencil: Pencil,
    /// `G + a0 C` for the `a0` of `factors`.
    matrix: Vec<f64>,
    factors: Option<Factors>,
    /// Number of node equations. Branch equations follow them.
    nodes: usize,
    /// Tolerance of the update, and of the two kinds of unknowns.
    relative: f64,
    amperes: f64,
    volts: f64,
}

impl Linear {
    /// `None` when any part of the circuit is outside this subset.
    pub(super) fn new(
        c: &Circuit,
        x: &[f64],
        budget: &mut Budget<'_>,
    ) -> Result<Option<Self>, String> {
        let excluded = ["rshunt", "cshunt", "pivtol", "pivrel"];
        if c.mixed.active()
            || !c.dynamic.is_empty()
            || excluded.iter().any(|&o| c.options.contains_key(o))
        {
            return Ok(None);
        }
        let Some(elements) = c.devices.iter().map(|d| Element::new(c, d)).collect() else {
            return Ok(None);
        };
        let pencil = Pencil::new(system::sparse_linearize(c, x)?.into_pencil(budget)?);
        let branch = |d: &Device| d.name.starts_with('l').then_some(d.branch).flatten();
        // A direct solution has no use for a loose tolerance, and a tight
        // one shows when the factors are bad.
        let option = |name: &str, tight: f64| c.options.get(name).map_or(tight, |v| v.min(tight));
        Ok(Some(Self {
            elements,
            tracked: system::capacitors(c)
                .map(|(_, d)| (d.nodes[0], d.nodes[1], passive::single_capacitance(c, d)))
                .collect(),
            windings: c.devices.iter().filter_map(branch).collect(),
            matrix: vec![0.; pencil.column.len()],
            pencil,
            factors: None,
            nodes: c.nodes.len(),
            relative: option("reltol", 1e-8),
            amperes: option("abstol", 1e-12),
            volts: option("vntol", 1e-9),
        }))
    }

    /// Static currents and charges of the equations at `x`.
    fn load(&self, c: &Circuit, x: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (mut f, mut q) = (vec![0.; x.len()], vec![0.; x.len()]);
        for (e, d) in self.elements.iter().zip(&c.devices) {
            let (p, n, current) = match *e {
                Element::Voltage { p, n, branch } => {
                    f[branch] += x[p] - x[n] - d.value;
                    (p, n, x[branch])
                }
                Element::Current { p, n } => (p, n, d.value),
                Element::Resistor { p, n, ohms } => (p, n, (x[p] - x[n]) / ohms),
                Element::Capacitor { p, n, farads } => {
                    let charge = farads * (x[p] - x[n]);
                    q[p] += charge;
                    q[n] -= charge;
                    continue;
                }
                Element::Inductor {
                    p,
                    n,
                    branch,
                    henries,
                } => {
                    f[branch] += x[p] - x[n];
                    q[branch] -= henries * x[branch];
                    (p, n, x[branch])
                }
                Element::Mutual { a, b, henries } => {
                    q[a] -= henries * x[b];
                    q[b] -= henries * x[a];
                    continue;
                }
            };
            f[p] += current;
            f[n] -= current;
        }
        f[0] = x[0];
        q[0] = 0.;
        (f, q)
    }

    /// `system::transient_charges` at a solution.
    pub(super) fn charges(&self, c: &Circuit, x: &[f64]) -> Result<(Vec<f64>, Vec<f64>), String> {
        let (f, q) = self.load(c, x);
        if f.iter().chain(&q).any(|v| !v.is_finite()) {
            return Err("Non-finite device response".into());
        }
        let mut states = Vec::with_capacity(1 + self.tracked.len() + self.windings.len());
        states.push(0.);
        states.extend(self.tracked.iter().map(|&(p, n, c)| c * (x[p] - x[n])));
        states.extend(self.windings.iter().map(|&i| q[i]));
        Ok((q, states))
    }

    /// `system::currents` at a solution.
    pub(super) fn currents(&self, c: &Circuit, x: &[f64]) -> Vec<f64> {
        let current = |(e, d): (&Element, &Device)| match *e {
            Element::Voltage { branch, .. } | Element::Inductor { branch, .. } => x[branch],
            Element::Current { .. } => d.value,
            Element::Resistor { p, n, ohms } => (x[p] - x[n]) / ohms,
            Element::Capacitor { .. } | Element::Mutual { .. } => 0.,
        };
        self.elements.iter().zip(&c.devices).map(current).collect()
    }

    /// Solves `F + alpha Q + history = 0` as `system::newton` does. `None`
    /// asks for the general solver. Only an exhausted budget is an error.
    pub(super) fn step(
        &mut self,
        c: &Circuit,
        initial: &[f64],
        alpha: f64,
        history: &[f64],
        budget: &mut Budget<'_>,
    ) -> Result<Option<Vec<f64>>, String> {
        if !self.factor(alpha, budget)? {
            return Ok(None);
        }
        let Some(factors) = &self.factors else {
            return Ok(None);
        };
        let work = self.elements.len() + 2 * self.matrix.len() + factors.entries();
        let size = initial.len();
        let relative = self.relative.min(RESIDUAL);
        let mut x = initial.to_vec();
        let mut rhs = vec![0.; size];
        let mut delta = vec![0.; size];
        let mut hidden = vec![0.; size];
        for _ in 0..ITERATIONS {
            count!("newton");
            budget.iteration(work)?;
            let (f, q) = self.load(c, &x);
            let mut settled = true;
            for i in 0..size {
                let r = f[i] + alpha * q[i] + history[i];
                rhs[i] = -r;
                let floor = if i < self.nodes {
                    self.amperes
                } else {
                    self.volts
                };
                // The terms matter only until one equation fails.
                settled = settled
                    && (r.abs() <= floor
                        || r.abs() <= floor + relative * self.terms(i, &x, history));
            }
            factors.solve(&rhs, &mut delta, &mut hidden);
            for (i, (v, dv)) in x.iter_mut().zip(&delta).enumerate() {
                let floor = if i < self.nodes {
                    self.volts
                } else {
                    self.amperes
                };
                settled &= dv.abs() <= self.relative * v.abs() + floor;
                *v += dv;
                if !v.is_finite() {
                    return Ok(None);
                }
            }
            if settled {
                return Ok(Some(x));
            }
        }
        Ok(None)
    }

    /// Factors `G + alpha C`, unless that is the last matrix.
    fn factor(&mut self, alpha: f64, budget: &mut Budget<'_>) -> Result<bool, String> {
        if self.factors.as_ref().is_some_and(|f| f.alpha == alpha) {
            return Ok(true);
        }
        for (a, (g, c)) in self
            .matrix
            .iter_mut()
            .zip(self.pencil.g.iter().zip(&self.pencil.c))
        {
            *a = g + alpha * c;
        }
        if let Some(f) = &mut self.factors {
            budget.tick(f.work)?;
            if f.refresh(&self.matrix, alpha) {
                return Ok(true);
            }
        }
        // The first matrix, or one whose pivots moved.
        count!("linear_order");
        self.factors = None;
        let Some(pivots) = pivots(&self.pencil, &self.matrix, budget)? else {
            return Ok(false);
        };
        let Some(mut f) = Factors::new(&self.pencil, &pivots, budget)? else {
            return Ok(false);
        };
        budget.tick(f.work)?;
        let sound = f.refresh(&self.matrix, alpha);
        self.factors = Some(f);
        Ok(sound)
    }

    /// Sum of the magnitudes in equation `i`.
    fn terms(&self, i: usize, x: &[f64], history: &[f64]) -> f64 {
        let row = self.pencil.row(i);
        let terms = self.pencil.column[row.clone()]
            .iter()
            .zip(&self.matrix[row]);
        terms.fold(history[i].abs(), |s, (&j, a)| s + (a * x[j]).abs())
    }
}

/// Pivot rows and columns in elimination order: the column with the fewest
/// entries, then its shortest row among the large enough ones. `None` for a
/// singular matrix.
fn pivots(
    pencil: &Pencil,
    matrix: &[f64],
    budget: &mut Budget<'_>,
) -> Result<Option<Vec<(usize, usize)>>, String> {
    let size = pencil.start.len() - 1;
    let mut rows = Vec::with_capacity(size);
    let mut columns = vec![BTreeSet::new(); size];
    for i in 0..size {
        let range = pencil.row(i);
        let peak = peak(&matrix[range.clone()]);
        let mut row = BTreeMap::new();
        for (&j, a) in pencil.column[range.clone()].iter().zip(&matrix[range]) {
            row.insert(j, a / peak);
            columns[j].insert(i);
        }
        rows.push(row);
    }
    let mut order: BTreeSet<_> = (0..size).map(|j| (columns[j].len(), j)).collect();
    let mut pivots = Vec::with_capacity(size);
    while let Some((_, k)) = order.pop_first() {
        let mut active = std::mem::take(&mut columns[k]);
        budget.tick(1 + active.len())?;
        let size_of = |i: usize| rows[i][&k].abs();
        let largest = active.iter().map(|&i| size_of(i)).fold(0., f64::max);
        let Some(p) = active
            .iter()
            .copied()
            .filter(|&i| largest > 0. && size_of(i) * GROWTH >= largest)
            .min_by_key(|&i| rows[i].len())
        else {
            return Ok(None);
        };
        pivots.push((p, k));
        active.remove(&p);
        let mut row = std::mem::take(&mut rows[p]);
        let Some(pivot) = row.remove(&k) else {
            return Ok(None);
        };
        for &j in row.keys() {
            order.remove(&(columns[j].len(), j));
            columns[j].remove(&p);
        }
        for i in active {
            budget.tick(row.len())?;
            let factor = rows[i].remove(&k).unwrap_or(0.) / pivot;
            for (&j, a) in &row {
                *rows[i].entry(j).or_insert(0.) -= factor * a;
                columns[j].insert(i);
            }
        }
        order.extend(row.keys().map(|&j| (columns[j].len(), j)));
    }
    Ok(Some(pivots))
}

fn peak(row: &[f64]) -> f64 {
    row.iter().fold(0., |m, a| a.abs().max(m))
}

/// `L U` of the matrix with equilibrated rows, in pivot order and on a fixed
/// pattern. `L` has a unit diagonal and `U` keeps the reciprocal of its own.
struct Factors {
    alpha: f64,
    row: Vec<usize>,
    column: Vec<usize>,
    /// Place in pivot order of each matrix entry, by pencil row.
    place: Vec<usize>,
    start: Vec<usize>,
    scale: Vec<f64>,
    lower: Triangle,
    upper: Triangle,
    diagonal: Vec<f64>,
    hidden: Vec<f64>,
    /// Multiplications of one factorization.
    work: usize,
}

#[derive(Default)]
struct Triangle {
    start: Vec<usize>,
    column: Vec<usize>,
    value: Vec<f64>,
}

impl Triangle {
    fn row(&self, k: usize) -> std::ops::Range<usize> {
        self.start[k]..self.start[k + 1]
    }

    fn dot(&self, k: usize, y: &[f64]) -> f64 {
        let row = self.row(k);
        let terms = self.column[row.clone()].iter().zip(&self.value[row]);
        terms.fold(0., |s, (&j, a)| s + a * y[j])
    }

    fn close(&mut self) {
        self.value.resize(self.column.len(), 0.);
        self.start.push(self.column.len());
    }
}

impl Factors {
    /// Fill of the elimination in the order of `pivots`. `None` when it is
    /// over the limit of a bounded run.
    fn new(
        pencil: &Pencil,
        pivots: &[(usize, usize)],
        budget: &mut Budget<'_>,
    ) -> Result<Option<Self>, String> {
        let size = pivots.len();
        let mut place = vec![0; size];
        for (k, &(_, j)) in pivots.iter().enumerate() {
            place[j] = k;
        }
        let triangle = || Triangle {
            start: vec![0],
            ..Default::default()
        };
        let (mut lower, mut upper) = (triangle(), triangle());
        let mut work = pencil.column.len();
        for (k, &(i, _)) in pivots.iter().enumerate() {
            let columns = pencil.column[pencil.row(i)].iter();
            let mut row: BTreeSet<_> = columns.map(|&j| place[j]).collect();
            let mut next = 0;
            while let Some(&j) = row.range(next..k).next() {
                let eliminated = &upper.column[upper.row(j)];
                budget.tick(1 + eliminated.len())?;
                work += 1 + eliminated.len();
                row.extend(eliminated);
                next = j + 1;
            }
            lower.column.extend(row.range(..k));
            upper.column.extend(row.range(k + 1..));
            lower.close();
            upper.close();
            if budget
                .limits
                .exceeds(lower.column.len() + upper.column.len(), sparse::MAX_ENTRIES)
            {
                return Ok(None);
            }
        }
        Ok(Some(Self {
            alpha: f64::NAN,
            row: pivots.iter().map(|p| p.0).collect(),
            column: pivots.iter().map(|p| p.1).collect(),
            place: pencil.column.iter().map(|&j| place[j]).collect(),
            start: pencil.start.clone(),
            scale: vec![0.; size],
            lower,
            upper,
            diagonal: vec![0.; size],
            hidden: vec![0.; size],
            work,
        }))
    }

    fn entries(&self) -> usize {
        self.row.len() + self.lower.column.len() + self.upper.column.len()
    }

    /// Numerical factorization. False when a pivot is no longer large enough,
    /// which leaves factors of no matrix.
    fn refresh(&mut self, matrix: &[f64], alpha: f64) -> bool {
        self.alpha = f64::NAN;
        self.hidden.fill(0.);
        let row = &mut self.hidden;
        for (k, &i) in self.row.iter().enumerate() {
            let range = self.start[i]..self.start[i + 1];
            let scale = peak(&matrix[range.clone()]).recip();
            self.scale[k] = scale;
            for (&j, a) in self.place[range.clone()].iter().zip(&matrix[range]) {
                row[j] = a * scale;
            }
            for t in self.lower.row(k) {
                let j = self.lower.column[t];
                let factor = std::mem::take(&mut row[j]) * self.diagonal[j];
                if factor.is_nan() || factor.abs() > GROWTH {
                    return false;
                }
                self.lower.value[t] = factor;
                let eliminated = self.upper.row(j);
                let columns = &self.upper.column[eliminated.clone()];
                for (&l, u) in columns.iter().zip(&self.upper.value[eliminated]) {
                    row[l] -= factor * u;
                }
            }
            self.diagonal[k] = std::mem::take(&mut row[k]).recip();
            if !self.diagonal[k].is_finite() {
                return false;
            }
            for t in self.upper.row(k) {
                self.upper.value[t] = std::mem::take(&mut row[self.upper.column[t]]);
            }
        }
        self.alpha = alpha;
        true
    }

    fn solve(&self, rhs: &[f64], x: &mut [f64], y: &mut [f64]) {
        for (k, &i) in self.row.iter().enumerate() {
            y[k] = rhs[i] * self.scale[k] - self.lower.dot(k, y);
        }
        for (k, &j) in self.column.iter().enumerate().rev() {
            y[k] = (y[k] - self.upper.dot(k, y)) * self.diagonal[k];
            x[j] = y[k];
        }
    }
}
