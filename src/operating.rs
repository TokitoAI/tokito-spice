//! Search for the operating point that ngspice settles on.
//!
//! A bistable circuit has several exact solutions, and the starting voltages,
//! junction limits and continuation decide which one an iteration reaches.
//! This follows `NIiter` and `CKTop` of ngspice step by step. The result has
//! only their loose tolerance, so an operating point is polished with the
//! residual controlled Newton iteration. Circuits that the search does not
//! cover use a continuation of their own. When nothing converges, a short
//! transient from the last state stands in for the operating point.
//!
//! The errors that `NIiter` leaves in each point of a transient decide where a
//! latch falls or how an oscillator starts, so a transient takes its points
//! from the same iteration, unpolished.

use super::semi::{
    limit::{covers, Held, Input, Limits, Phase},
    vdmos,
};
use super::system::load_limited;
use super::*;

/// Lowest iteration limit of `NIiter`.
const ITERATIONS: usize = 100;
/// `CKTdcTrcvMaxIter`, which paces the conductance steps.
const PACE: usize = 50;

/// What ends an iteration, and what solves its equations.
struct Rules {
    rel: f64,
    abs: f64,
    /// Smallest tolerance of each unknown.
    least: Vec<f64>,
    sparse: bool,
    /// Work of one solution.
    work: usize,
}

struct Search {
    nodeset: Vec<(usize, f64)>,
    /// Fraction of the source values, which also applies to the node sets.
    level: f64,
    x: Vec<f64>,
    limits: Limits,
}

pub(super) enum Found {
    /// An operating point within the tolerance of ngspice.
    Point(Vec<f64>),
    /// Every method failed. This is the state they left behind.
    Nothing(Vec<f64>),
    /// The circuit has devices without a rule here.
    Uncovered,
}

enum End {
    Converged(usize),
    Failed,
}

/// Whether the iteration has rules for every device of the circuit, of which
/// at least one is a `kind`.
fn covered(c: &Circuit, kind: fn(&Device) -> bool, others: fn(&Device) -> bool) -> bool {
    let tnom = c.options.get("tnom").copied().unwrap_or(27.);
    let applies = |d: &Device| {
        if semiconductor(d) {
            covers(d, c.temp, tnom)
        } else {
            others(d) && d.analog.is_none() && !d.name.starts_with('a')
        }
    };
    c.dynamic.is_empty() && c.devices.iter().any(kind) && c.devices.iter().all(applies)
}

fn semiconductor(d: &Device) -> bool {
    d.name.starts_with(['d', 'q', 'j', 'm', 'z'])
}

fn limits(c: &Circuit, phase: Phase) -> Limits {
    let rules = Rules::of(c);
    Limits {
        phase,
        hfet_ratio: 0.,
        held: vec![Held::default(); c.devices.len()],
        tolerance: (rules.rel, rules.abs),
        rate: 0.,
        history: Vec::new(),
        inputs: Vec::new(),
    }
}

pub(super) fn search(c: &Circuit, budget: &mut Budget<'_>) -> Result<Found, String> {
    timed!("search");
    if c.mixed.active() || !covered(c, semiconductor, |d| !switch::is_switch(d)) {
        return Ok(Found::Uncovered);
    }
    let nodeset = c.nodeset.iter().map(|(name, &v)| Ok((c.node(name)?, v)));
    let mut search = Search {
        nodeset: nodeset.collect::<Result<_, String>>()?,
        level: 1.,
        x: vec![0.; c.size()],
        limits: limits(c, Phase::Junction),
    };
    let found = search.converges(c, budget)?
        || search.shunted(c, budget)?
        || search.leaky(c, budget)?
        || search.supplied(c, budget)?;
    Ok(if found {
        Found::Point(search.x)
    } else {
        Found::Nothing(search.x)
    })
}

/// `OPtran`: 10 us of a transient from the state `x`, with the sources held
/// at their first transient values. A node without a DC path ends up with the voltage that
/// its charges give it.
pub(super) fn settle(
    c: &Circuit,
    x: Vec<f64>,
    budget: &mut Budget<'_>,
) -> Result<Vec<f64>, String> {
    if c.mixed.active() {
        return Err("Digital devices need an operating point".into());
    }
    let mut held = c.clone();
    held.measures.clear();
    held.save.clear();
    held.options.remove("savecurrents");
    for d in &mut held.devices {
        if d.name.starts_with(['v', 'i']) {
            d.source.hold(d.value, (1e-7, 1e-5));
        }
    }
    let mut segment = crate::pss::Segment::from_state(x);
    let card = ["100n", "10u"].map(String::from);
    let stream = &mut variation::Stream::new(1)?;
    tran::integrate(&held, &card, budget, stream, Some(&mut segment))?;
    budget.notes.push(
        "The operating point did not converge. The result is the end of a 10 us transient with \
         constant sources. The voltage of a node without a DC path depends on its charge"
            .into(),
    );
    Ok(segment.last().x)
}

impl Rules {
    fn of(c: &Circuit) -> Self {
        let option = |name: &str, default: f64| c.options.get(name).copied().unwrap_or(default);
        let sparse = sparse::selected(c);
        let size = c.size();
        let (volt, abs) = (option("vntol", 1e-6), option("abstol", 1e-12));
        let mut least = vec![volt; c.nodes.len()];
        least.resize(size, abs);
        for d in &c.devices {
            for &row in crate::coupled::port_currents(d) {
                least[row] = abs;
            }
            if vdmos::heated(d) {
                least[d.nodes[vdmos::SUPPLY]] = abs;
            }
            // ngspice takes the port currents of T and O lines for voltages.
            if d.name.starts_with(['t', 'o']) {
                for row in [d.branch, d.branch2].into_iter().flatten() {
                    least[row] = volt;
                }
            }
        }
        Self {
            rel: option("reltol", 1e-3),
            abs,
            least,
            sparse,
            work: c.devices.len() + if sparse { size } else { size.saturating_pow(3) },
        }
    }

    /// `NIconvTest`: whether the solution `next` of the equations at `x`
    /// agrees with it, for the unknowns and for the currents of the devices.
    fn settled(&self, c: &Circuit, x: &[f64], next: &[f64], held: &[Held]) -> bool {
        let close = |((a, b), least): ((&f64, &f64), &f64)| {
            (a - b).abs() <= self.rel * a.abs().max(b.abs()) + least
        };
        x.iter().zip(next).zip(&self.least).all(close)
            && c.devices.iter().zip(held).all(|(d, held)| {
                let local: Vec<_> = d.nodes.iter().map(|&i| next[i]).collect();
                held.settled(&local, (self.rel, self.abs))
            })
    }
}

/// Solution of the equations `y`, linearized at `x`, with `rate` for the
/// charges.
fn solution(
    c: &Circuit,
    x: &[f64],
    y: &mut system::Load,
    rate: f64,
    budget: &mut Budget<'_>,
    mut order: Option<&mut sparse::Order<f64>>,
) -> Result<Vec<f64>, String> {
    timed!("solution");
    #[cfg(feature = "profile")]
    crate::profile::residual(&y.f);
    let rhs: Vec<_> = y.f.iter().map(|f| -f).collect();
    let delta = if let Some(m) = &y.sparse {
        match m.replay(|g, c| g + rate * c, &rhs, budget, order.as_deref_mut())? {
            Some(delta) => delta,
            None => sparse::Fill::new(budget.limits).finish(
                m.newton_rows(rate, budget)?,
                rhs,
                budget,
                sparse::Pivot::from_circuit(c),
                order,
            )?,
        }
    } else {
        let mut pencil = y.jac.take().ok_or("Missing Jacobian")?;
        for (g, c) in pencil.g.iter_mut().zip(&pencil.c) {
            for (g, c) in g.iter_mut().zip(c) {
                *g += rate * c;
            }
        }
        matrix::real_in(&pencil.g, &rhs, budget)?
    };
    let next: Vec<_> = x.iter().zip(delta).map(|(x, d)| x + d).collect();
    if next.iter().any(|v| !v.is_finite()) {
        return Err("Non-finite Newton update".into());
    }
    Ok(next)
}

/// The iteration of ngspice for the points of a transient.
pub(super) struct Follow {
    /// The last iterate, also of a step that was rejected, unless
    /// [`Self::rewind`] dropped it.
    x: Vec<f64>,
    limits: Limits,
    stamps: Option<sparse::Stamps>,
}

impl Follow {
    /// Starts from the point `x`, when the circuit is covered.
    pub(super) fn new(c: &Circuit, x: &[f64]) -> Result<Option<Self>, String> {
        let kind = |d: &Device| semiconductor(d) || switch::is_switch(d);
        let kind = if c.mixed.active() {
            |_: &Device| true
        } else {
            kind
        };
        if !covered(c, kind, |_| true) {
            return Ok(None);
        }
        let mut follow = Self {
            x: x.to_vec(),
            limits: limits(c, Phase::Resume),
            stamps: None,
        };
        for v in c.mixed.probes(c, x)? {
            follow.limits.inputs.push(Input::at(v));
        }
        load_limited(
            c,
            x,
            sparse::selected(c).then(|| system::stamps(c)),
            &mut follow.limits,
        )?;
        // Both of the last points are the start.
        follow.accept(c, x);
        follow.accept(c, x);
        Ok(Some(follow))
    }

    /// Charges of the devices at the last iterate.
    pub(super) fn charges(&self) -> Vec<f64> {
        self.limits.charges()
    }

    /// States of the switches at the last iterate, one for each device.
    pub(super) fn switches(&self) -> impl Iterator<Item = switch::State> + '_ {
        self.limits.held.iter().map(|held| held.switch)
    }

    /// Notes an accepted point, after the devices have their charges there.
    pub(super) fn accept(&mut self, c: &Circuit, x: &[f64]) {
        for (held, d) in self.limits.held.iter_mut().zip(&c.devices) {
            held.remember(d, x);
        }
        self.limits.inputs.iter_mut().for_each(Input::accept);
    }

    /// Returns to the accepted point `accepted` if a failed solve left an iterate
    /// whose rounding alone exceeds the tolerance of the convergence test.
    /// Tangents are extrapolated to the iterate, so there the biases that the
    /// devices predict for the retry cancel. ngspice keeps any iterate, which
    /// the devices that do not predict every voltage read.
    pub(super) fn rewind(&mut self, c: &Circuit, accepted: &[f64]) {
        let rules = Rules::of(c);
        let drowned = |((x, a), least): ((&f64, &f64), &f64)| {
            f64::EPSILON * x.abs() > rules.rel * a.abs() + least
        };
        if self.x.iter().zip(accepted).zip(&rules.least).any(drowned) {
            self.x.copy_from_slice(accepted);
        }
    }

    /// Solves `F + rate Q + history = 0` from the guess that `phase` gives.
    /// `charges` is the history of [`Self::charges`]. The result is the point of the last
    /// linearization, as in ngspice, not the solution there.
    pub(super) fn step(
        &mut self,
        c: &Circuit,
        (phase, hfet_ratio): (Phase, f64),
        rate: f64,
        (history, charges): (&[f64], Vec<f64>),
        budget: &mut Budget<'_>,
        mut order: Option<&mut sparse::Order<f64>>,
    ) -> Result<Vec<f64>, String> {
        let rules = Rules::of(c);
        // Bounded transient solves retain the cold accounting and stamp limits.
        if c.limits.bounded() || budget.limits.bounded() {
            order = None;
        }
        let limit = c.options.get("itl4").copied().unwrap_or(10.) as usize;
        self.limits.rate = rate;
        self.limits.history = charges;
        self.limits.phase = phase;
        self.limits.hfet_ratio = hfet_ratio;
        let limit = limit.max(ITERATIONS);
        for count in 1..=limit + 1 {
            count!("newton");
            budget.iteration(rules.work)?;
            let mut stamps = rules
                .sparse
                .then(|| self.stamps.take().unwrap_or_else(|| system::stamps(c)));
            if order.is_some() {
                stamps = stamps.map(|m| m.restamp(budget)).transpose()?;
            }
            let mut y = load_limited(c, &self.x, stamps, &mut self.limits)?;
            if let Some(m) = y.sparse.as_mut().filter(|_| order.is_some()) {
                m.finish_stamps(budget)?;
            }
            for ((f, q), h) in y.f.iter_mut().zip(&y.q).zip(history) {
                *f += rate * q + h;
            }
            let next = solution(c, &self.x, &mut y, rate, budget, order.as_deref_mut());
            if order.is_some() {
                self.stamps = y.sparse.take();
            }
            let next = next?;
            if count > limit {
                break;
            }
            let inputs = self.limits.inputs.iter().all(Input::settled);
            if count > 1 && inputs && rules.settled(c, &self.x, &next, &self.limits.held) {
                return Ok(self.x.clone());
            }
            self.x = next;
            self.limits.phase = Phase::Float;
        }
        Err("Newton iteration did not converge".into())
    }
}

impl Search {
    /// `NIiter`, with a conductance `shunt` from every node to ground. An
    /// error is an exhausted budget. The state stays as the last iteration
    /// left it.
    fn iterate(&mut self, c: &Circuit, shunt: f64, budget: &mut Budget<'_>) -> Result<End, String> {
        let rules = Rules::of(c);
        let limit = c.options.get("itl1").copied().unwrap_or(100.) as usize;
        // Released node sets need one more iteration than the test asks for.
        let mut released = false;
        let limit = limit.max(ITERATIONS);
        let diagonal = if shunt == 0. { Vec::new() } else { diagonal(c) };
        // The device voltages also remember one linearization past the limit.
        for count in 1..=limit + 1 {
            count!("newton");
            budget.iteration(rules.work)?;
            let Ok(next) = self.next(c, (shunt, &diagonal), rules.sparse, budget) else {
                budget.tick(1)?;
                return Ok(End::Failed);
            };
            if count > limit {
                break;
            }
            let mut settled = count > 1 && rules.settled(c, &self.x, &next, &self.limits.held);
            match self.limits.phase {
                Phase::Junction => self.limits.phase = Phase::Fix,
                Phase::Fix => {
                    if settled {
                        self.limits.phase = Phase::Float;
                    }
                    released = !self.nodeset.is_empty();
                }
                Phase::Float => {
                    settled &= !std::mem::take(&mut released);
                    if settled {
                        // The point of the last linearization is the result.
                        return Ok(End::Converged(count));
                    }
                }
                // Only a transient has these.
                Phase::Resume | Phase::Predict(_) => return Ok(End::Failed),
            }
            self.x = next;
        }
        Ok(End::Failed)
    }

    fn next(
        &mut self,
        c: &Circuit,
        (shunt, diagonal): (f64, &[(usize, usize)]),
        sparse: bool,
        budget: &mut Budget<'_>,
    ) -> Result<Vec<f64>, String> {
        let mut y = load_limited(
            c,
            &self.x,
            sparse.then(|| system::stamps(c)),
            &mut self.limits,
        )?;
        if shunt != 0. {
            for &(row, col) in diagonal {
                y.add(&self.x, row, col, shunt);
            }
        }
        if self.limits.phase != Phase::Float {
            for &(node, volts) in &self.nodeset {
                y.stamp(node, node, 1e10, 0.);
                y.f[node] += 1e10 * (self.x[node] - volts * self.level);
            }
        }
        solution(c, &self.x, &mut y, 0., budget, None)
    }

    /// Whether the circuit itself converges from the present state.
    fn converges(&mut self, c: &Circuit, budget: &mut Budget<'_>) -> Result<bool, String> {
        Ok(matches!(self.iterate(c, 0., budget)?, End::Converged(_)))
    }

    fn restart(&mut self) {
        self.x.fill(0.);
        self.limits.phase = Phase::Junction;
        self.limits.held.fill(Held::default());
    }

    fn saved(&self) -> (Vec<f64>, Vec<Held>) {
        (self.x.clone(), self.limits.held.clone())
    }

    fn restore(&mut self, saved: &(Vec<f64>, Vec<Held>)) {
        self.x.clone_from(&saved.0);
        self.limits.held.clone_from(&saved.1);
    }

    /// Lowers a conductance from 1e-3 to `target` as fast as the iteration
    /// follows. `slow` gives the next factor after a slow step.
    fn descend(
        &mut self,
        target: f64,
        slow: fn(f64) -> f64,
        budget: &mut Budget<'_>,
        mut step: impl FnMut(&mut Self, f64, &mut Budget<'_>) -> Result<End, String>,
    ) -> Result<bool, String> {
        self.restart();
        let mut factor = 10_f64;
        let mut solved = 1e-2;
        let mut conductance = solved / factor;
        let mut last = self.saved();
        loop {
            match step(self, conductance, budget)? {
                End::Converged(_) if conductance <= target => return Ok(true),
                End::Converged(count) => {
                    last = self.saved();
                    if count <= PACE / 4 {
                        factor = factor.powf(1.5).min(10.);
                    }
                    if count > 3 * PACE / 4 {
                        factor = slow(factor);
                    }
                    solved = conductance;
                    if conductance < factor * target {
                        factor = conductance / target;
                        conductance = target;
                    } else {
                        conductance /= factor;
                    }
                }
                End::Failed if factor < 1.00005 => return Ok(false),
                End::Failed => {
                    factor = factor.powf(0.25);
                    conductance = solved / factor;
                    self.restore(&last);
                }
            }
        }
    }

    /// `dynamic_gmin`: lower a shunt from every node to ground. The circuit
    /// itself is tried from the last state even after a step failed.
    fn shunted(&mut self, c: &Circuit, budget: &mut Budget<'_>) -> Result<bool, String> {
        let slow = |factor: f64| factor.sqrt().max(1.00005);
        self.descend(gmin(c), slow, budget, |search, shunt, budget| {
            search.iterate(c, shunt, budget)
        })?;
        self.converges(c, budget)
    }

    /// `new_gmin`: lower the junction conductance of the devices, then
    /// proceed likewise.
    fn leaky(&mut self, c: &Circuit, budget: &mut Budget<'_>) -> Result<bool, String> {
        let target = gmin(c);
        if target <= 0. {
            return Ok(false);
        }
        let mut trial = c.clone();
        let slow = |factor: f64| factor.sqrt().max(3.);
        self.descend(target, slow, budget, |search, leak, budget| {
            trial.options.insert("gmin".into(), leak);
            for (d, original) in trial.devices.iter_mut().zip(&c.devices) {
                d.gmin = original.gmin * (leak / target);
            }
            search.iterate(&trial, 0., budget)
        })?;
        self.converges(c, budget)
    }

    /// `gillespie_src`: raise all independent sources from zero.
    fn supplied(&mut self, c: &Circuit, budget: &mut Budget<'_>) -> Result<bool, String> {
        if c.devices.iter().any(|d| d.name.starts_with('b')) {
            return Ok(false);
        }
        let mut trial = c.clone();
        self.restart();
        supply(c, &mut trial, 0.);
        self.level = 0.;
        if !self.converges(&trial, budget)? {
            let mut shunt = gmin(c) * 1e10;
            for _ in 0..=10 {
                if matches!(self.iterate(&trial, shunt, budget)?, End::Failed) {
                    return Ok(false);
                }
                shunt /= 10.;
            }
        }
        let mut last = self.saved();
        let (mut solved, mut raise) = (0., 0.001);
        let mut level: f64 = raise;
        loop {
            supply(c, &mut trial, level);
            self.level = level;
            match self.iterate(&trial, 0., budget)? {
                End::Converged(_) if level >= 1. => return Ok(true),
                End::Converged(count) => {
                    last = self.saved();
                    solved = level;
                    level = solved + raise;
                    if count <= PACE / 4 {
                        raise *= 1.5;
                    }
                    if count > 3 * PACE / 4 {
                        raise *= 0.5;
                    }
                }
                End::Failed => {
                    if level - solved < 1e-8 {
                        return Ok(false);
                    }
                    raise = (raise / 10.).min(0.01);
                    if raise < 1e-7 {
                        return Ok(false);
                    }
                    level = solved;
                    self.restore(&last);
                }
            }
            level = level.min(1.);
        }
    }
}

/// Rows and columns of the matrix elements that a shunt adds to: the diagonal,
/// after `spMNA_Preorder` has swapped columns to put the unit elements of
/// voltage sources there. A shunt thus also reaches a source, whose voltage
/// falls by this fraction.
fn diagonal(c: &Circuit) -> Vec<(usize, usize)> {
    // The devices enter the matrix by type, and each type backwards.
    const ORDER: &str = "bqcfhwdlijzmrstgev";
    let kind = |d: &Device| d.name.chars().next().and_then(|k| ORDER.find(k));
    let mut devices: Vec<_> = c.devices.iter().rev().collect();
    devices.sort_by_key(|d| kind(d).unwrap_or(ORDER.len()));

    let mut swapped = vec![None; c.size()];
    let mut place = vec![usize::MAX; c.size()];
    let mut sources = Vec::new();
    let mut inductors = Vec::new();
    for (i, d) in devices.into_iter().enumerate() {
        for (j, &node) in d.nodes.iter().enumerate() {
            place[node] = place[node].min(16 * i + j);
        }
        match (d.branch, d.nodes.first(), d.nodes.get(1)) {
            (Some(row), ..) if d.name.starts_with('l') => inductors.push(row),
            (Some(row), Some(&a), Some(&b)) if d.name.starts_with(['b', 'h', 'e', 'v']) => {
                sources.push((row, a, b));
            }
            _ => {}
        }
    }
    // A source that can take only one node goes first.
    let mut pending = sources;
    while !pending.is_empty() {
        let mut progress = false;
        let mut later = Vec::new();
        for (row, a, b) in pending {
            let free = |node: usize| node != 0 && a != b && swapped[node].is_none();
            match (free(a), free(b)) {
                (true, true) => later.push((row, a, b)),
                (false, false) => {}
                (first, _) => {
                    swapped[if first { a } else { b }] = Some(row);
                    progress = true;
                }
            }
        }
        if !progress && !later.is_empty() {
            let (row, a, b) = later.remove(0);
            swapped[if place[a] < place[b] { a } else { b }] = Some(row);
        }
        pending = later;
    }
    (1..c.nodes.len())
        .flat_map(|node| match swapped[node] {
            Some(row) => vec![(node, row), (row, node)],
            None => vec![(node, node)],
        })
        .chain(inductors.into_iter().map(|row| (row, row)))
        .collect()
}

/// Sets the independent sources of `trial` to a fraction of those of `c`.
fn supply(c: &Circuit, trial: &mut Circuit, level: f64) {
    for (d, original) in trial.devices.iter_mut().zip(&c.devices) {
        if d.name.starts_with(['v', 'i']) {
            d.value = original.value * level;
        }
    }
}

fn gmin(c: &Circuit) -> f64 {
    c.options.get("gmin").copied().unwrap_or(1e-12)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_stepping_reaches_an_operating_point() {
        let deck = "t\nv1 c 0 5\nr1 c b 100k\nr2 c a 1k\nq1 a b 0 n\n\
                    .model n npn is=1e-15 bf=100\n.op\n.end\n";
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let mut budget = new_budget(&cancel);
        let lines = expand::expand(deck, &mut budget, None).unwrap();
        let c = parse::parse(&lines, crate::Limits::Bounded).unwrap();
        let mut search = Search {
            level: 1.,
            nodeset: Vec::new(),
            x: vec![0.; c.size()],
            limits: limits(&c, Phase::Junction),
        };
        assert!(search.supplied(&c, &mut budget).unwrap());
        let exact = system::solve(&c, &mut budget).unwrap();
        for (got, want) in search.x.iter().zip(&exact) {
            assert!(
                (got - want).abs() < 1e-3 * want.abs() + 1e-6,
                "{got} {want}"
            );
        }
        assert!((search.x[c.node("c").unwrap()] - 5.).abs() < 1e-9);
    }
}
