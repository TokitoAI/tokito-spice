//! Time-based analog code models. Delay memory belongs to the instance,
//! not the shared model. Newton trials read history without modifying it.
use super::{join, Block, Fields, Model, Response};
use crate::Circuit;

#[derive(Debug)]
pub(crate) struct Delay {
    fixed: f64,
    range: Option<(f64, f64)>,
    buffer_size: Option<usize>,
}

impl Delay {
    pub(super) fn parse(p: &mut Fields) -> Result<Self, String> {
        let fixed = p.scalar("delay", 0.)?;
        let controlled = p.flag("has_delay_cnt", false)?;
        let low = p.scalar("delmin", 0.)?;
        let high = p.scalar("delmax", f64::INFINITY)?;
        let buffer_size = if p.0.contains_key("buffer_size") {
            let n = p.scalar("buffer_size", 0.)?;
            if !(1.0..=i32::MAX as f64).contains(&n) || n.fract() != 0. {
                return Err("delay buffer_size must be a positive integer".into());
            }
            Some(n as usize)
        } else {
            None
        };
        if low < 0. || high < low {
            return Err("delay needs nonnegative delays and delmin <= delmax".into());
        }
        Ok(Self {
            fixed,
            range: controlled.then_some((low, high)),
            buffer_size,
        })
    }

    pub(super) fn negative(&self) -> bool {
        self.fixed < 0.
    }

    fn interval(&self, step: f64, stop: f64, control: f64) -> f64 {
        if let Some((lo, hi)) = self.range {
            let lo = lo.min(stop);
            lo + (hi.min(stop) - lo) * control.clamp(0., 1.)
        } else if self.fixed < step {
            0.
        } else {
            self.fixed
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct Samples {
    step: f64,
    stop: f64,
    ring: Vec<f64>,
    index: usize,
    start: f64,
    previous: f64,
    time: f64,
}

impl Samples {
    fn tick(&self, time: f64) -> usize {
        // A PULSE corner and a sampling edge can be the same instant
        // reached by different floating-point sums. Resolve a few ULPs
        // of roundoff without advancing an earlier integration step.
        let n = (time / self.step) as usize;
        if (n + 1) as f64 * self.step <= time * (1. + 2. * f64::EPSILON) {
            n + 1
        } else {
            n
        }
    }

    fn sample(&self, k: usize, end: f64, input: f64) -> (f64, f64) {
        // The first clock edge in a step latches the last accepted value.
        // If TMAX crosses more clock edges, reconstruct the intervening
        // input samples linearly with a consistent trial derivative.
        if k == self.index + 1 {
            return (self.previous, 0.);
        }
        let fraction = ((k as f64 * self.step - self.time) / (end - self.time)).clamp(0., 1.);
        (self.previous + fraction * (input - self.previous), fraction)
    }

    pub(super) fn response(&self, model: &Delay, time: f64, input: f64, control: f64) -> Response {
        let delay = model.interval(self.step, self.stop, control);
        if time == 0. || delay == 0. {
            return Response::single(input, 1.);
        }
        if time * (1. + 2. * f64::EPSILON) < delay {
            return Response::single(self.start, 0.);
        }
        let n = self.tick(time);
        let taps = ((delay + 0.5 * self.step) / self.step) as usize;
        // ngspice addresses relative to the next write, with hold between
        // samples. A positive controlled delay below half a step reads
        // the as-yet unwritten slot.
        if taps == 0 {
            return Response::single(0., 0.);
        }
        let Some(k) = (n + 1).checked_sub(taps) else {
            return Response::single(self.start, 0.);
        };
        let (value, slope) = if k > self.index {
            self.sample(k, time, input)
        } else {
            (self.ring[k % self.ring.len()], 0.)
        };
        Response::single(value, slope)
    }

    fn accept(&mut self, time: f64, input: f64) {
        if time == 0. {
            self.start = input;
        }
        let n = self.tick(time);
        let size = self.ring.len();
        for k in (self.index + 1).max((n + 1).saturating_sub(size))..=n {
            self.ring[k % size] = self.sample(k, time, input).0;
        }
        self.index = n;
        self.previous = input;
        self.time = time;
    }
}

pub(crate) fn prepare(c: &mut Circuit, step: f64, stop: f64) -> Result<(), String> {
    // Cap the combined history before allocating. Only reachable taps
    // require storage, even if a larger buffer was requested.
    let mut available = 8_000_000;
    for d in &mut c.devices {
        let Some(a) = &mut d.analog else { continue };
        let Model::Delay(delay) = &*a.model else {
            continue;
        };
        if c.limits.exceeds_f64(stop / step, 10_000_000.) {
            return Err("delay sampling grid exceeds ten million steps".into());
        }
        let max = delay.interval(step, stop, 1.);
        let size = if max > stop {
            1
        } else {
            (((max + 0.5 * step) / step) as usize).max(1)
        };
        if delay.buffer_size.is_some_and(|n| n < size) {
            return Err(format!(
                "{}: buffer_size cannot hold {size} delay samples",
                d.name
            ));
        }
        if c.limits.exceeds(size, available) {
            return Err("Analog delay history exceeds eight million samples".into());
        }
        available = available.saturating_sub(size);
        let mut ring = Vec::new();
        ring.try_reserve_exact(size)
            .map_err(|_| "Not enough memory for the analog delay history".to_string())?;
        ring.resize(size, 0.);
        a.history.delay = Some(Box::new(Samples {
            step,
            stop,
            ring,
            index: 0,
            start: 0.,
            previous: 0.,
            time: 0.,
        }));
    }
    Ok(())
}

pub(super) fn accept(a: &mut Block, time: f64, x: &[f64]) {
    if let Some(samples) = &mut a.history.delay {
        let p = &a.inputs[0];
        samples.accept(time, x[p.node] - x[p.neg]);
    }
}

#[derive(Debug)]
struct Knot {
    time: f64,
    value: f64,
    width: f64,
    left: f64,
    right: f64,
}

#[derive(Debug)]
pub(crate) struct Timeline {
    knots: Vec<Knot>,
    breaks: Vec<f64>,
}
impl Timeline {
    pub(super) fn parse(p: &mut Fields) -> Result<Self, String> {
        let x = p.vector("x_array")?;
        let y = p.vector("y_array")?;
        let fraction = p.flag("fraction", true)?;
        let hold = p.flag("limit", false)?;
        let domain = p.scalar("input_domain", 0.01)?;
        if x.len() < 2 || x.len() != y.len() || !(1e-12..=0.5).contains(&domain) {
            return Err("pwlts requires equal arrays of at least two values and input_domain in [1e-12,0.5]".into());
        }
        let dt = |i: usize| x[i + 1] - x[i];
        let slope = |i: usize| (y[i + 1] - y[i]) / dt(i);
        let last = x.len() - 1;
        if (0..last).any(|i| {
            dt(i) <= 0.
                || !dt(i).is_finite()
                || !slope(i).is_finite()
                || (!fraction && dt(i) < 2. * domain * (1. - 1e-9))
        }) {
            return Err(
                "pwlts needs increasing times and nonoverlapping smoothing intervals".into(),
            );
        }
        let mut knots = Vec::with_capacity(x.len());
        let mut breaks = Vec::new();
        for (i, &time) in x.iter().enumerate() {
            let a = i.saturating_sub(1);
            let b = i.min(last - 1);
            let width = if fraction {
                domain * dt(a).min(dt(b))
            } else {
                domain
            };
            if width == 0. || !(time + width).is_finite() {
                return Err("Invalid pwlts smoothing interval".into());
            }
            if time > width {
                breaks.extend([time - width, time, time + width]);
            }
            knots.push(Knot {
                time,
                value: y[i],
                width,
                left: if hold && i == 0 { 0. } else { slope(a) },
                right: if hold && i == last { 0. } else { slope(b) },
            });
        }
        breaks.sort_by(f64::total_cmp);
        Ok(Self { knots, breaks })
    }

    pub(super) fn value(&self, time: f64) -> f64 {
        let right = self.knots.partition_point(|k| k.time < time);
        let i = if right == 0 {
            0
        } else if right == self.knots.len()
            || time - self.knots[right - 1].time < self.knots[right].time - time
        {
            right - 1
        } else {
            right
        };
        let k = &self.knots[i];
        join(time, k.time, k.value, k.width, k.left, k.right).0
    }
}

impl Block {
    pub(crate) fn timed_break(&self, after: f64) -> Option<f64> {
        let Model::Pwlts(t) = &*self.model else {
            return None;
        };
        t.breaks
            .get(t.breaks.partition_point(|&v| v <= after))
            .copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{run, Plot};
    use std::sync::atomic::AtomicBool;

    fn deck(body: &str) -> Result<Plot, String> {
        Ok(run(
            &format!("Timed models\n{body}\n.end"),
            &AtomicBool::new(false),
        )?
        .0
        .remove(0))
    }
    fn values<'a>(plot: &'a Plot, name: &str) -> &'a [f64] {
        &plot.traces.iter().find(|t| t.name == name).unwrap().values
    }

    #[test]
    fn only_accepted_steps_change_history() {
        let mut s = Samples {
            step: 1.,
            stop: 20.,
            ring: vec![0.; 2],
            index: 0,
            start: 0.,
            previous: 0.,
            time: 0.,
        };
        let model = Delay {
            fixed: 2.,
            range: None,
            buffer_size: None,
        };
        s.accept(0., 3.);
        s.accept(0.8, 4.);
        assert_eq!(s.response(&model, 1.1, 200., 0.).value, 3.);
        assert_eq!(s.response(&model, 2.1, 100., 0.).value, 4.);
        assert_eq!(s.index, 0);
        s.accept(1.1, 5.);
        s.accept(1.8, 6.);
        assert_eq!(s.response(&model, 2.1, 7., 0.).value, 4.);
        s.accept(2.1, 7.);
        assert_eq!(s.response(&model, 3.1, 8., 0.).value, 6.);
        // A single trial spanning multiple ticks uses interpolation at
        // the intermediate tap. The derivative is with respect to input.
        let r = s.response(&model, 5.1, 10., 0.);
        assert!((r.value - 8.9).abs() < 1e-12);
        assert!((r.grad[0] - 1.9 / 3.).abs() < 1e-12);
    }

    #[test]
    fn delay_grid_and_control_clamp() {
        let p = deck(
            "v1 i 0 pwl(0 0 10 10)
v2 c 0 2
a1 i out null d
a2 i out2 c ctrl
a3 i out3 d0
.model d delay(delay=3 buffer_size=3)
.model ctrl delay(has_delay_cnt=true delmin=1 delmax=3)
.model d0 delay(delay=.2)
.tran 1 10 0 .5",
        )
        .unwrap();
        for i in 0..p.x.len() {
            assert_eq!(values(&p, "v(out)")[i], values(&p, "v(out2)")[i]);
            assert_eq!(values(&p, "v(out3)")[i], values(&p, "v(i)")[i]);
        }
        // ngspice 47. The sample latched at the first tick is 0.512.
        for (i, y) in [(14, 0.), (15, 0.512), (16, 0.512), (17, 1.512), (29, 7.512)] {
            assert!((values(&p, "v(out)")[i] - y).abs() < 1e-12);
        }
    }

    #[test]
    fn time_source_smoothing_and_permanent_corners() {
        let p = deck(
            "a1 out t
.model t pwlts(x_array=[1 2 3] y_array=[2 3 1] limit=true input_domain=.1)
.tran .17 4",
        )
        .unwrap();
        for (t, expected) in [
            (0., 2.),
            (0.9, 2.),
            (1., 2.025),
            (1.1, 2.1),
            (2., 2.925),
            (3., 1.05),
            (4., 1.),
        ] {
            let i = p.x.iter().position(|x| (x - t).abs() < 1e-10).unwrap();
            assert!((values(&p, "v(out)")[i] - expected).abs() < 1e-10);
        }
    }

    #[test]
    fn zero_ac_gain_and_time_zero_bias() {
        let body = "v1 i 0 dc 3 ac 2
a1 i out d
a2 %i out2 t
r2 out2 0 2
.model d delay(delay=1u)
.model t pwlts(x_array=[1 2] y_array=[2 3])";
        let p = deck(&format!("{body}\n.op")).unwrap();
        assert_eq!(values(&p, "v(out)"), [3.]);
        assert_eq!(values(&p, "v(out2)"), [-2.]);
        let p = deck(&format!("{body}\n.ac lin 1 1k 1k")).unwrap();
        assert_eq!(values(&p, "v(out)"), [0.]);
        assert_eq!(values(&p, "v(out2)"), [0.]);
    }

    #[test]
    fn reject_bad_ports_arrays_and_history() {
        for (ports, model) in [
            ("i o", "delay(buffer_size=1.2)"),
            ("i o", "delay(buffer_size=0)"),
            ("i o", "delay(buffer_size=1 delay=2)"),
            ("i o", "delay(delmin=2 delmax=1)"),
            ("i o", "delay(delay=bad)"),
            ("i %i o", "delay(delay=1)"),
            ("%i i o", "delay(delay=1)"),
            ("i o i i", "delay(delay=1)"),
            ("o", "pwlts(x_array=[1 2] y_array=[2])"),
            ("o", "pwlts(x_array=[1 1] y_array=[2 3])"),
            (
                "o",
                "pwlts(x_array=[1 1.1] y_array=[2 3] fraction=false input_domain=.1)",
            ),
            ("o", "pwlts(x_array=[1 2] y_array=[2 3] fraction=none)"),
        ] {
            assert!(
                deck(&format!(
                    "v1 i 0 1\na1 {ports} m\n.model m {model}\n.tran 1 5"
                ))
                .is_err(),
                "{ports} {model}"
            );
        }
    }
}
