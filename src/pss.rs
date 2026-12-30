//! Periodic shooting. Fix the phase of a free-running oscillator by returning
//! to the same rising voltage crossing. For forced circuits use a stroboscopic
//! section locked to the source period. Solve the return-map fixed point
//! with a short multisecant history, including the unobserved MNA states.
use super::*;
use crate::semi::phase::State as Phase;

struct Request {
    guess: f64,
    settle: f64,
    node: String,
    points: usize,
    harmonics: usize,
    iterations: usize,
    tol: f64,
    uic: bool,
}
pub(super) fn validate(args: &[String]) -> Result<(), String> {
    Request::parse(args).map(|_| ())
}

impl Request {
    fn parse(a: &[String]) -> Result<Self, String> {
        let uic = a.last().is_some_and(|v| v == "uic");
        if a.len() != 7 + usize::from(uic) {
            return Err("Expected .pss frequency stabilization node samples harmonics iterations tolerance [uic]".into());
        }
        let count = |s: &str, low: usize, high: usize| -> Result<usize, String> {
            let x = number(s)?;
            if x.fract() != 0. || x < low as f64 || x > high as f64 {
                return Err(format!(
                    "PSS count {s} must be an integer in {low}..={high}"
                ));
            }
            Ok(x as usize)
        };
        let guess = number(&a[0])?;
        let settle = number(&a[1])?;
        let tol = number(&a[6])?;
        if guess <= 0. || settle < 0. || tol <= 0. || tol >= 1. || !(1. / guess).is_finite() {
            return Err("PSS requires a positive frequency, nonnegative settling time and tolerance in (0,1)".into());
        }
        let points = count(&a[3], 4, 65536)?;
        Ok(Self {
            guess,
            settle,
            node: a[2].clone(),
            points,
            harmonics: count(&a[4], 1, points / 2 + 1)?,
            iterations: count(&a[5], 1, 1000)?,
            tol,
            uic,
        })
    }
}

/// Output values held by a temporary integration. They count against the
/// output budget while it runs, so every pass keeps the original cap, and
/// return to it once the stored states are dropped. Only output values are
/// refunded. Time, work and cancellation are never given back.
struct Scratch(usize);
impl Scratch {
    fn open(b: &Budget<'_>) -> Self {
        Self(b.left)
    }
    fn release(self, b: &mut Budget<'_>) {
        b.left = b.left.max(self.0);
    }
}

/// Everything a restart needs: the nodal state and the accepted
/// excess-phase history of every Gummel-Poon transistor with a delay.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Orbit {
    pub(crate) x: Vec<f64>,
    pub(crate) phase: Vec<Phase>,
}
impl Orbit {
    /// The vector the shooting solver closes: nodal state, then the filter
    /// output and its slope for each delayed transistor. The slope stands in
    /// for the older point, which depends on the step that produced it.
    fn closure(&self) -> Vec<f64> {
        let mut v = self.x.clone();
        for p in &self.phase {
            v.extend([p.previous, p.slope()]);
        }
        v
    }
    /// Invert `closure`. Intervals are not closed. They only say how the
    /// older point was spaced, and come from the shot that ended.
    fn from_closure(v: &[f64], intervals: &Orbit) -> Self {
        let n = intervals.x.len();
        Self {
            x: v[..n].to_vec(),
            phase: v[n..]
                .chunks_exact(2)
                .zip(&intervals.phase)
                .map(|(p, i)| Phase::from_slope(p[0], p[1], i.interval))
                .collect(),
        }
    }
}

#[derive(Default)]
pub(crate) struct Segment {
    pub(crate) origin: f64,
    pub(crate) init: Option<Vec<f64>>,
    /// Accepted excess-phase history that goes with `init`.
    pub(crate) init_phase: Vec<Phase>,
    states: Vec<Vec<f64>>,
    // `width` histories per accepted point, flattened.
    phases: Vec<Phase>,
    width: usize,
}
impl Segment {
    pub(crate) fn seeded(origin: f64, start: Orbit) -> Self {
        Self {
            origin,
            init: Some(start.x),
            init_phase: start.phase,
            ..Default::default()
        }
    }
    /// A run from the node voltages and branch currents `x` alone.
    pub(crate) fn from_state(x: Vec<f64>) -> Self {
        Self {
            init: Some(x),
            ..Default::default()
        }
    }
    pub(crate) fn accept(
        &mut self,
        x: &[f64],
        phase: &[Phase],
        b: &mut Budget<'_>,
    ) -> Result<(), String> {
        if self.states.is_empty() {
            self.width = phase.len();
        } else if phase.len() != self.width {
            return Err("PSS excess phase history changed between accepted points".into());
        }
        b.output(x.len() + Phase::VALUES * phase.len())?;
        self.states.push(x.to_vec());
        self.phases.extend_from_slice(phase);
        Ok(())
    }
    fn phase_at(&self, k: usize) -> &[Phase] {
        &self.phases[k * self.width..(k + 1) * self.width]
    }
    pub(crate) fn point(&self, k: usize) -> Orbit {
        Orbit {
            x: self.states[k].clone(),
            phase: self.phase_at(k).to_vec(),
        }
    }
    pub(crate) fn last(&self) -> Orbit {
        self.point(self.states.len() - 1)
    }
    fn phase_bounds(&self, i: usize, value: impl Fn(Phase) -> f64) -> (f64, f64) {
        (0..self.states.len()).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), k| {
            let v = value(self.phase_at(k)[i]);
            (lo.min(v), hi.max(v))
        })
    }
    fn bounds(&self, j: usize) -> (f64, f64) {
        self.states
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| {
                (lo.min(x[j]), hi.max(x[j]))
            })
    }
    fn crossings(&self, t: &[f64], j: usize, level: f64) -> Vec<(usize, f64)> {
        self.states
            .windows(2)
            .enumerate()
            .filter_map(|(k, p)| {
                let (a, b) = (p[0][j], p[1][j]);
                (a < level && b >= level)
                    .then(|| (k, t[k] + (t[k + 1] - t[k]) * ((level - a) / (b - a))))
            })
            .collect()
    }
    /// Start of a shot at an interpolated crossing. The excess-phase history
    /// is interpolated the same way as the nodal state. A segment that does not
    /// hold a history for every accepted point cannot give a consistent restart.
    fn state(&self, t: &[f64], k: usize, when: f64) -> Result<Orbit, String> {
        if self.phases.len() != self.states.len() * self.width {
            return Err("PSS lost the excess phase history at the crossing".into());
        }
        let f = (when - t[k]) / (t[k + 1] - t[k]);
        Ok(Orbit {
            x: self.states[k]
                .iter()
                .zip(&self.states[k + 1])
                .map(|(a, b)| a + (b - a) * f)
                .collect(),
            phase: self
                .phase_at(k)
                .iter()
                .zip(self.phase_at(k + 1))
                .map(|(&a, &b)| Phase::blend(a, b, f))
                .collect(),
        })
    }
}

// Columns are changes of scaled closure residuals. The matching combination
// of return states cancels the slowly decaying part of the next iterate.
#[derive(Default)]
struct History {
    pairs: Vec<(Vec<f64>, Vec<f64>)>,
}
impl History {
    fn next(&mut self, start: &[f64], end: Vec<f64>, scale: &[f64]) -> Vec<f64> {
        let residual = end
            .iter()
            .zip(start)
            .map(|(y, x)| y - x)
            .collect::<Vec<_>>();
        let n = self.pairs.len();
        let mut next = end.clone();
        if n > 0 {
            let cols = self
                .pairs
                .iter()
                .map(|(r, _)| {
                    r.iter()
                        .zip(&residual)
                        .zip(scale)
                        .map(|((a, b), s)| (a - b) / s)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(u, v)| u * v).sum::<f64>();
            let rhs = residual
                .iter()
                .zip(scale)
                .map(|(v, s)| -v / s)
                .collect::<Vec<_>>();
            let mut gram = cols
                .iter()
                .map(|a| cols.iter().map(|b| dot(a, b)).collect::<Vec<_>>())
                .collect::<Vec<_>>();
            let largest = (0..n).map(|i| gram[i][i]).fold(0., f64::max);
            for (i, row) in gram.iter_mut().enumerate() {
                row[i] += largest * 1e-12;
            }
            if let Ok(coeff) = matrix::real(gram, cols.iter().map(|a| dot(a, &rhs)).collect()) {
                for ((_, prior), f) in self.pairs.iter().zip(coeff) {
                    for ((x, p), y) in next.iter_mut().zip(prior).zip(&end) {
                        *x += f * (p - y);
                    }
                }
                if next
                    .iter()
                    .zip(&end)
                    .zip(scale)
                    .any(|((x, y), s)| !x.is_finite() || (x - y).abs() > 100. * s)
                {
                    next.clone_from(&end);
                    self.pairs.clear();
                }
            }
        }
        self.pairs.push((residual, end));
        if self.pairs.len() > 6 {
            self.pairs.remove(0);
        }
        next
    }
}
fn excitation(c: &Circuit, r: &Request) -> Result<bool, String> {
    if c.distributed || !c.dynamic.is_empty() || c.mixed.active() {
        return Err("PSS requires lumped dynamics represented in the circuit state".into());
    }
    let mut driven = false;
    for d in &c.devices {
        if d.analog.is_some()
            || d.cider.is_some()
            || matches!(d.name.as_bytes()[0], b's' | b'w' | b't' | b'o')
            || d.expr
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .any(|s| s == "time")
        {
            return Err(format!(
                "{}: unsupported history or time dependence in PSS",
                d.name
            ));
        }
        if let Some(period) = d
            .source
            .pss_period(r.settle)
            .map_err(|e| format!("{}: {e}", d.name))?
        {
            let ratio = 1. / (r.guess * period);
            if !ratio.is_finite() || ratio.round() < 1. || (ratio - ratio.round()).abs() > 1e-9 {
                return Err(format!(
                    "{}: source period is incompatible with the PSS period",
                    d.name
                ));
            }
            driven = true;
        }
    }
    Ok(driven)
}

pub(super) fn run(
    c: &Circuit,
    args: &[String],
    budget: &mut Budget<'_>,
    stream: &mut variation::Stream,
    report: &mut String,
) -> Result<Vec<Plot>, String> {
    let r = Request::parse(args)?;
    let driven = excitation(c, &r)?;
    let mut period = 1. / r.guess;
    let mut w = c.clone();
    w.measures.clear();
    w.options.remove("autostop");
    let choose = match c.node(&r.node) {
        Ok(j) if j > 0 => Some(j),
        Err(_) if r.node == "auto" && c.external_nodes > 1 => None,
        _ => {
            return Err(format!(
                "PSS needs a non-ground monitor node, got {}",
                r.node
            ))
        }
    };
    // Only retain the tail used for phase selection. An integer number
    // of drive periods keeps every forced shooting pass at the same phase.
    let warm = if driven {
        (r.settle / period).ceil().max(1.) * period
    } else {
        r.settle + 4. * period
    };
    let step = period / 100.;
    let mut warm_args = vec![
        step.to_string(),
        warm.to_string(),
        if driven {
            warm - period * 0.5
        } else {
            r.settle
        }
        .to_string(),
        (period / 48.).to_string(),
    ];
    if r.uic {
        warm_args.push("uic".into())
    }
    let warm_held = Scratch::open(budget);
    let mut seed = Segment::default();
    let mut setup = w.clone();
    setup.save = vec![format!("v({})", c.nodes[choose.unwrap_or(1)])];
    let transient = tran::integrate(&setup, &warm_args, budget, stream, Some(&mut seed))?;
    let j = choose.unwrap_or_else(|| {
        (1..c.external_nodes)
            .max_by(|&a, &b| {
                let range = |k| {
                    let (l, h) = seed.bounds(k);
                    h - l
                };
                range(a).total_cmp(&range(b))
            })
            .unwrap_or(1)
    });
    let (lo, hi) = seed.bounds(j);
    let level = (lo + hi) / 2.;
    let mut start = if driven {
        seed.last()
    } else {
        if hi - lo < 1e-8 {
            return Err("PSS found no oscillator activity during stabilization".into());
        }
        let crossings = seed.crossings(&transient.x, j, level);
        if crossings.len() < 2 {
            return Err("PSS needs two rising crossings after startup. Check the monitor node or frequency guess".into());
        }
        let (k, t) = crossings[crossings.len() - 1];
        period = t - crossings[crossings.len() - 2].1;
        seed.state(&transient.x, k, t)?
    };
    drop(seed);
    drop(transient);
    warm_held.release(budget);
    let voltage = c.options.get("vntol").copied().unwrap_or(1e-6);
    let current = c.options.get("abstol").copied().unwrap_or(1e-12);
    let mut history = History::default();
    let mut residual = f64::INFINITY;
    for pass in 1..=r.iterations {
        budget.poll()?;
        let held = Scratch::open(budget);
        let mut segment = Segment::seeded(warm, start.clone());
        // The output grid can be much coarser than the integration grid.
        let max = period / (r.points.max(256) as f64);
        let stop = if driven { period } else { 1.5 * period };
        let shot = tran::integrate(
            &w,
            &[
                (period / 100.).to_string(),
                stop.to_string(),
                "0".into(),
                max.to_string(),
            ],
            budget,
            stream,
            Some(&mut segment),
        )?;
        let (bottom, top) = segment.bounds(j);
        // A forced circuit closes stroboscopically, so its monitor may sit
        // at DC or in a stopband. Only a free-running phase reference must swing.
        if !driven && (top - bottom < 1e-8 || top - bottom < (hi - lo) * 0.1) {
            return Err("PSS monitor has no sustained oscillation".into());
        }
        let previous = period;
        let end = if driven {
            segment.last()
        } else {
            let (k, t) = segment
                .crossings(&shot.x, j, level)
                .into_iter()
                .find(|&(_, t)| t > period * 0.5)
                .ok_or("PSS lost the rising phase crossing")?;
            period = t;
            segment.state(&shot.x, k, t)?
        };
        // Check closure on every state. A small floor relative to the
        // bias avoids dividing by zero on nearly constant supply nodes.
        let span = |(l, h): (f64, f64), abs: f64| {
            (h - l).max(h.abs().max(l.abs()) * 1e-3).max(abs / r.tol)
        };
        let mut scale = (0..start.x.len())
            .map(|k| {
                span(
                    segment.bounds(k),
                    if k < c.nodes.len() { voltage } else { current },
                )
            })
            .collect::<Vec<_>>();
        // The filter output is a current. Its slope closes per period.
        for i in 0..segment.width {
            scale.push(span(segment.phase_bounds(i, |p| p.previous), current));
            scale.push(span(
                segment.phase_bounds(i, Phase::slope),
                current / period,
            ));
        }
        let (from, to) = (start.closure(), end.closure());
        residual = from
            .iter()
            .zip(&to)
            .zip(&scale)
            .map(|((x, y), s)| (x - y).abs() / s)
            .fold((period / previous - 1.).abs(), f64::max);
        budget.tick(from.len().saturating_mul(segment.states.len()))?;
        if residual <= r.tol {
            report.push_str(&format!("PSS converged in {pass} passes at {:.10e} Hz with normalized closure error {residual:.4e} on {}\n",1./period,c.nodes[j]));
            drop(segment);
            held.release(budget);
            return output(shot, &r, period, budget);
        }
        start = Orbit::from_closure(&history.next(&from, to, &scale), &end);
        drop(shot);
        drop(segment);
        held.release(budget);
    }
    Err(budget.numerical(format!(
        "PSS failed to converge after {} passes (closure {residual:.5e}, tolerance {:.5e})",
        r.iterations, r.tol
    )))
}

fn output(shot: Plot, r: &Request, period: f64, b: &mut Budget<'_>) -> Result<Vec<Plot>, String> {
    let n = r.points;
    b.output(
        shot.traces
            .len()
            .saturating_add(1)
            .saturating_mul(n.saturating_add(1).saturating_add(r.harmonics)),
    )?;
    let mut time = Plot {
        name: "Time Domain Periodic Steady State Analysis".into(),
        axis: "s".into(),
        x: (0..=n).map(|i| period * (i as f64 / n as f64)).collect(),
        traces: vec![],
    };
    let mut freq = Plot {
        name: "Frequency Domain Periodic Steady State Analysis".into(),
        axis: "Hz".into(),
        x: (0..r.harmonics).map(|k| k as f64 / period).collect(),
        traces: vec![],
    };
    let knots = time
        .x
        .iter()
        .map(|t| {
            let i = shot.x.partition_point(|x| x < t).clamp(1, shot.x.len() - 1);
            (i, (t - shot.x[i - 1]) / (shot.x[i] - shot.x[i - 1]))
        })
        .collect::<Vec<_>>();
    for mut trace in shot.traces {
        let y = knots
            .iter()
            .map(|&(i, f)| trace.values[i - 1] + f * (trace.values[i] - trace.values[i - 1]))
            .collect::<Vec<_>>();
        // Sample N closes the time plot and duplicates the phase of
        // sample zero. Use only N distinct phases for the one-sided DFT.
        let mut values = vec![];
        for k in 0..r.harmonics {
            b.tick(n)?;
            if k == 0 {
                values.push(y[..n].iter().sum::<f64>() / n as f64);
                continue;
            }
            let angle = std::f64::consts::TAU * k as f64 / n as f64;
            let (mut re, mut im) = (0., 0.);
            for (i, value) in y[..n].iter().enumerate() {
                let (sin, cos) = (angle * i as f64).sin_cos();
                re += value * cos;
                im += value * sin;
            }
            let factor = if k * 2 == n { 1. } else { 2. };
            values.push(factor * re.hypot(im) / n as f64);
        }
        freq.traces.push(Trace {
            values,
            name: trace.name.clone(),
            unit: trace.unit.clone(),
        });
        trace.values = y;
        time.traces.push(trace);
    }
    Ok(vec![time, freq])
}

#[cfg(test)]
mod tests {
    use super::*;
    fn simulate(text: &str) -> Result<(Vec<Plot>, String), String> {
        crate::run(text, &AtomicBool::new(false))
    }
    fn y<'a>(p: &'a Plot, name: &str) -> &'a [f64] {
        &p.traces.iter().find(|s| s.name == name).unwrap().values
    }

    const RC: &str = "forced RC
vin in 0 sin(1 2 1k)
r1 in out 1k
c1 out 0 1u
.save v(out)
.pss 1k 0 out 128 9 12 1u
.end";
    #[test]
    fn shooting_progress_omits_local_time() {
        crate::run_with_progress(RC, &AtomicBool::new(false), |p| {
            assert_eq!((p.time, p.stop_time), (None, None));
            Ok(())
        })
        .unwrap();
    }
    #[test]
    fn failed_closure_is_numerical() {
        let deck = RC.replace("12 1u", "1 1p");
        let e = crate::run_with_progress(&deck, &AtomicBool::new(false), |_| Ok(())).unwrap_err();
        assert!(matches!(e, crate::Stop::Numerical(_)), "{e:?}");
        assert!(e.to_string().starts_with("PSS failed to converge"));
    }
    #[test]
    fn driven_shooting_and_spectrum() {
        let (plots, report) = simulate(RC).unwrap();
        assert_eq!(plots.len(), 2);
        assert!(report.contains("PSS converged"));
        assert_eq!(plots[0].axis, "s");
        assert_eq!(plots[1].axis, "Hz");
        assert_eq!(plots[0].x.len(), 129);
        assert_eq!(plots[1].x.len(), 9);
        assert_eq!(plots[0].traces.len(), 1);
        let tau = std::f64::consts::TAU;
        let gain = 2. / (1. + tau * tau).sqrt();
        for (x, v) in plots[0].x.iter().zip(y(&plots[0], "v(out)")) {
            let expected = 1. + gain * (tau * 1000. * x - tau.atan()).sin();
            assert!((v - expected).abs() < 1e-4);
        }
        let spectrum = y(&plots[1], "v(out)");
        assert!((spectrum[0] - 1.).abs() < 1e-5);
        assert!((spectrum[1] - gain).abs() < 5e-5);
        assert!(spectrum[2..].iter().all(|v| v.abs() < 1e-5));
        assert_eq!(plots[1].x[1], 1e3);
        let control = RC
            .replace(".pss ", ".control\npss ")
            .replace(".end", ".endc\n.end");
        assert_eq!(simulate(&control).unwrap().0, plots);
    }
    #[test]
    fn autonomous_lc_recovers_period_and_current() {
        let (p, _) = simulate(
            "LC oscillator
l1 x 0 1m
c1 x 0 1u ic=1
.options reltol=1e-6
.pss 4k 0 x 128 8 12 5m uic",
        )
        .unwrap();
        let f = 1. / (std::f64::consts::TAU * 1e-9_f64.sqrt());
        assert!((p[1].x[1] / f - 1.).abs() < 1e-4);
        assert!((y(&p[1], "v(x)")[1] - 1.).abs() < 3e-4);
        assert!((y(&p[1], "i(l1)")[1] - 1e-3_f64.sqrt()).abs() < 1e-5);
    }
    #[test]
    fn diode_harmonics_match_ngspice47_transient() {
        let (p, _) = simulate(
            "rectifier
vin in 0 sin(0 1 1k)
r1 in out 1k
d1 out 0 dn
.model dn d(is=1e-12)
c1 out 0 100n
.pss 1k 250u out 128 8 12 1u",
        )
        .unwrap();
        // 128 uniform samples of the last cycle of a 20 ms transient,
        // maximum step 1 us and reltol=1e-7.
        for (v, reference) in y(&p[1], "v(out)")
            .iter()
            .zip([-0.0859620, 0.7169721, 0.0781410, 0.0383974, 0.0157524])
        {
            assert!((v - reference).abs() < 6e-5);
        }
    }
    #[test]
    fn forced_circuit_closes_with_a_monitor_that_does_not_swing() {
        let flat = "forced RC with a quiet monitor
vin in 0 sin(1 2 1k)
r1 in out 1k
c1 out 0 1u
e1 m 0 out 0 1e-12
.save v(out) v(m)
.pss 1k 0 m 128 9 12 1u
.end";
        let (plots, report) = simulate(flat).unwrap();
        assert!(report.contains("PSS converged"), "{report}");
        let quiet = y(&plots[0], "v(m)");
        assert!(quiet.iter().all(|v| v.abs() < 1e-8));
        let peak = y(&plots[0], "v(out)")
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        // At 1 kHz with RC = 1 ms, the amplitude falls by sqrt(1 + (2π)²).
        let expected = 1. + 2. / 1.0_f64.hypot(std::f64::consts::TAU);
        assert!((peak - expected).abs() < 2e-4, "{peak} vs {expected}");
    }
    // The collector current is the base current delayed by td = 60 deg * 10 us,
    // and the only memory in the circuit. The drive period is 100 us.
    const DELAYED: &str = "forced excess phase
vcc vcc 0 5
vin b 0 sin(0.7 0.02 10k)
rc vcc c 1k
q1 c b 0 q
.model q npn(is=1e-15 bf=100 tf=10u ptf=60)
.save v(c)
.pss 10k 0 c 128 8 12 10u
.end";
    #[test]
    fn driven_shots_continue_the_excess_phase_filter() {
        let (plots, report) = simulate(DELAYED).unwrap();
        assert!(report.contains("PSS converged"), "{report}");
        let v = y(&plots[0], "v(c)");
        let n = v.len() - 1;
        assert_eq!(n, 128);
        let bend = |a: f64, b: f64, c: f64| (a - 2. * b + c).abs();
        let interior = (1..n)
            .map(|i| bend(v[i - 1], v[i], v[i + 1]))
            .fold(0., f64::max);
        // Sample N closes the plot onto sample 0. A filter that restarts at
        // the bias leaves a jump of a tenth of a volt right after the seam,
        // two orders of magnitude above the curvature anywhere else.
        let seam = bend(v[n - 1], v[0], v[1]);
        assert!(interior > 0. && seam < 2. * interior, "{seam} {interior}");
        // The electrical state closes to far better than the curvature.
        assert!((v[n] - v[0]).abs() < interior, "{} {interior}", v[n] - v[0]);
    }
    #[test]
    fn negative_excess_phase_delay_is_refused_before_shooting() {
        let error = simulate(&DELAYED.replace("ptf=60", "ptf=-60")).unwrap_err();
        assert!(error.contains("negative excess phase delay"), "{error}");
    }
    #[test]
    fn closure_carries_the_filter_output_and_its_slope() {
        let p = |previous, older, interval| Phase {
            previous,
            older,
            interval,
        };
        let o = Orbit {
            x: vec![1., 2.],
            phase: vec![p(2., 1.5, 0.25), p(3., 3., 0.)],
        };
        assert_eq!(o.closure(), [1., 2., 2., 2., 3., 0.]);
        assert_eq!(Orbit::from_closure(&o.closure(), &o), o);
        // A solver update moves the slope. The older point follows it over
        // the interval of the shot that ended, which is not itself closed.
        let next = Orbit::from_closure(&[5., 6., 7., 8., 9., 10.], &o);
        assert_eq!(next.x, [5., 6.]);
        assert_eq!(next.phase, [p(7., 5., 0.25), p(9., 9., 0.)]);
    }
    #[test]
    fn segment_interpolates_charges_and_refuses_missing_phase_history() {
        let cancel = AtomicBool::new(false);
        let mut b = crate::new_budget(&cancel);
        let before = b.left;
        let p = |previous, older, interval| Phase {
            previous,
            older,
            interval,
        };
        let mut s = Segment::default();
        s.accept(&[1., 2.], &[p(1., 0., 1.)], &mut b).unwrap();
        s.accept(&[3., 4.], &[p(4., 1., 1.)], &mut b).unwrap();
        assert_eq!(before - b.left, 2 * (2 + Phase::VALUES));
        let error = s.accept(&[5., 6.], &[], &mut b).unwrap_err();
        assert!(error.contains("changed"), "{error}");
        assert_eq!(s.states.len(), 2);
        assert_eq!(s.last().phase, [p(4., 1., 1.)]);
        // The crossing is half way. Interpolate the filter output and its slope.
        let t = [0., 2.];
        let mid = s.state(&t, 0, 1.).unwrap();
        assert_eq!(mid.x, [2., 3.]);
        assert_eq!(mid.phase, [p(2.5, 0.5, 1.)]);
        s.phases.pop();
        let error = s.state(&t, 0, 1.).unwrap_err();
        assert!(error.contains("excess phase history"), "{error}");
        // The history is output too: a full budget refuses the point.
        let mut tight = Segment::default();
        b.left = 2 + Phase::VALUES - 1;
        let error = tight
            .accept(&[1., 2.], &[p(1., 0., 1.)], &mut b)
            .unwrap_err();
        assert!(error.contains("eight million"), "{error}");
        assert!(tight.states.is_empty() && tight.phases.is_empty());
        // Without delayed transistors nothing changes.
        let mut plain = Segment::default();
        plain.accept(&[1., 2.], &[], &mut b).unwrap();
        plain.accept(&[3., 4.], &[], &mut b).unwrap();
        assert_eq!(plain.state(&[0., 2.], 0, 1.).unwrap().x, [2., 3.]);
    }
    #[test]
    fn autonomous_runs_still_need_a_swinging_monitor() {
        let tank = "decaying tank
r1 x 0 1k
l1 x 0 1m
c1 x 0 1u ic=1
e1 m 0 x 0 1e-12
.pss 4k 0 m 128 8 12 5m uic";
        let error = simulate(tank).unwrap_err();
        assert!(
            error.contains("no sustained oscillation") || error.contains("no oscillator activity"),
            "{error}"
        );
    }
    #[test]
    fn discarded_passes_return_their_output_budget_but_never_work() {
        let cancel = AtomicBool::new(false);
        let mut b = crate::new_budget(&cancel);
        b.left = 100;
        let work = b.work;
        for _ in 0..3 {
            let held = Scratch::open(&b);
            b.output(60).unwrap();
            assert_eq!(b.left, 40);
            held.release(&mut b);
            assert_eq!(b.left, 100);
        }
        assert_eq!(work - b.work, 3, "one work unit per charge stays spent");
        let held = Scratch::open(&b);
        let error = b.output(101).unwrap_err();
        assert!(error.contains("eight million"), "{error}");
        held.release(&mut b);
        cancel.store(true, Ordering::Relaxed);
        assert!(b.output(1).unwrap_err().contains("cancelled"));
        b.cancel.store(false, Ordering::Relaxed);
        b.work = 0;
        assert!(b.output(1).unwrap_err().contains("work limit"));
    }
    #[test]
    fn many_passes_cost_only_the_final_output() {
        let spent = |deck: &str| {
            let cancel = AtomicBool::new(false);
            let mut b = crate::new_budget(&cancel);
            let before = b.left;
            let mut stream = crate::variation::Stream::new(1).unwrap();
            let (_, report) = crate::simulate(deck, &mut b, &mut stream).unwrap();
            (before - b.left, report)
        };
        // One cycle of RC memory needs several shooting passes. A 1 pF
        // capacitor settles within the first cycle.
        let (slow, slow_report) = spent(RC);
        let (fast, fast_report) = spent(&RC.replace("1u\n.save", "1p\n.save"));
        assert!(
            !slow_report.contains("converged in 1 passes"),
            "{slow_report}"
        );
        assert!(fast_report.contains("PSS converged"), "{fast_report}");
        assert_eq!(slow, fast);
        // The final output is 2 * 138 values. Each discarded pass alone held more.
        assert!(slow < 600, "{slow}");
    }
    #[test]
    fn refuses_missing_activity_bad_periods_and_failed_shoots() {
        for (deck,msg) in [
            (RC.replace("12 1u","1 1u"),"failed to converge"),
            (RC.replace("1k 0 out","2k 0 out"),"incompatible"),
            (RC.replace("sin(1 2 1k)","1"),"no oscillator activity"),
            (RC.replace("128 9","8 9"),"integer"),
            (RC.replace("128 9","128 0"),"integer"),
            (RC.replace("0 out 128","0 miss 128"),"monitor node"),
            (String::from("decaying tank\nr1 x 0 1k\nl1 x 0 1m\nc1 x 0 1u ic=1\n.pss 4k 0 x 128 8 12 5m uic"),"no sustained oscillation"),
        ]{
            let error=simulate(&deck).unwrap_err();assert!(error.contains(msg),"{deck}: {error}");
        }
    }
}
