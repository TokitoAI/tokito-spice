//! Controlled oscillators and edge-triggered pulses. Frequency and width
//! use piecewise-linear interpolation, extended on the outer segments.
use super::{Block, Circuit, Fields, Model};

#[derive(Debug)]
pub(crate) struct Wave {
    control: Vec<f64>,
    values: Vec<f64>,
    low: f64,
    high: f64,
    shape: Shape,
}
#[derive(Debug)]
enum Shape {
    Sine,
    Triangle(f64),
    Square {
        duty: f64,
        rise: f64,
        fall: f64,
    },
    Shot {
        threshold: f64,
        positive: bool,
        retrigger: bool,
        rise: f64,
        fall: f64,
        delay: f64,
        hold: f64,
    },
}
#[derive(Clone, Copy, Debug)]
pub(super) struct State {
    phase: f64,
    // Start/end of each ramp. A triangle uses its first three slots
    // for the peak, end of the falling ramp and start of the next rise.
    edges: [f64; 4],
    latched: bool,
    clock: f64,
    pub(super) value: f64,
}
impl Wave {
    pub(super) fn parse(kind: &str, fields: &mut Fields) -> Result<Self, String> {
        let pulse = kind == "oneshot";
        let mut control = fields.vector("cntl_array")?;
        let mut values = fields.vector(if pulse { "pw_array" } else { "freq_array" })?;
        if control.is_empty() {
            control = vec![0., 1.];
        }
        if values.is_empty() {
            values = if pulse {
                vec![1e-6, 0.9999999]
            } else {
                vec![1e3, 2e3]
            };
        }
        if values.len() != control.len()
            || values.len() < 2
            || control.windows(2).any(|w| w[0] >= w[1])
            || values.iter().any(|v| *v < 0.)
        {
            return Err(format!(
                "{kind} needs increasing control points and matching nonnegative values"
            ));
        }
        let low = fields.scalar("out_low", if pulse { 0. } else { -1. })?;
        let high = fields.scalar("out_high", 1.)?;
        let duration = |fields: &mut Fields, key: &str| -> Result<f64, String> {
            let t = fields.scalar(key, 1e-9)?;
            if t < 0. {
                return Err(format!("Negative {kind} {key}"));
            }
            Ok(t)
        };
        let shape = match kind {
            "sine" => Shape::Sine,
            "oneshot" => Shape::Shot {
                threshold: fields.scalar("clk_trig", 0.5)?,
                positive: fields.flag("pos_edge_trig", true)?,
                retrigger: fields.flag("retrig", false)?,
                rise: duration(fields, "rise_time")?,
                fall: duration(fields, "fall_time")?,
                delay: duration(fields, "rise_delay")?,
                hold: duration(fields, "fall_delay")?,
            },
            _ => {
                let duty = fields.scalar("duty_cycle", 0.5)?;
                if !(1e-6..=0.999999).contains(&duty) {
                    return Err("Invalid oscillator duty_cycle".into());
                }
                if kind == "triangle" {
                    Shape::Triangle(duty)
                } else {
                    Shape::Square {
                        duty,
                        rise: duration(fields, "rise_time")?,
                        fall: duration(fields, "fall_time")?,
                    }
                }
            }
        };
        Ok(Self {
            control,
            values,
            low,
            high,
            shape,
        })
    }

    pub(super) fn shot(&self) -> bool {
        matches!(self.shape, Shape::Shot { .. })
    }
    fn lookup(&self, x: f64) -> f64 {
        let i = self
            .control
            .partition_point(|&v| v < x)
            .clamp(1, self.control.len() - 1);
        let a = (x - self.control[i - 1]) / (self.control[i] - self.control[i - 1]);
        self.values[i - 1] + a * (self.values[i] - self.values[i - 1])
    }
    pub(super) fn advance(&self, block: &Block, time: f64, x: &[f64]) -> State {
        let h = &block.history;
        let mut s = h.wave.as_deref().copied().unwrap_or(State {
            phase: 0.,
            edges: [-1., -1., 0., -1.],
            latched: false,
            clock: 0.,
            value: if matches!(self.shape, Shape::Sine) {
                0.5 * (self.high + self.low)
            } else {
                self.low
            },
        });
        if time <= h.time {
            return s;
        }
        let read = |k: usize| {
            let p = &block.inputs[k];
            x[p.node] - x[p.neg]
        };
        let u = read(0);
        let span = self.high - self.low;
        if let Shape::Shot {
            threshold,
            positive,
            retrigger,
            rise,
            fall,
            delay,
            hold,
        } = self.shape
        {
            let was_low = s.value == self.low;
            let clear = !h.null_clear && read(2) > threshold;
            if clear {
                s.edges = [-1.; 4];
                s.latched = false;
                s.clock = u;
                s.value = self.low;
                return s;
            }
            let direction = if positive { 1. } else { -1. };
            let moving = (u - s.clock) * direction;
            let level = (u - threshold) * direction;
            if !s.latched && moving > 0. && level > 0. {
                s.latched = true;
                if h.time >= s.edges[3] || retrigger {
                    let start = time + delay;
                    let end = start + rise;
                    let finish = end + self.lookup(read(1)).max(0.) + hold;
                    if was_low {
                        s.edges[0] = start;
                        s.edges[1] = end;
                    }
                    s.edges[2] = finish;
                    s.edges[3] = finish + fall;
                }
            } else if moving < 0. && level < 0. {
                s.latched = false;
            }
            s.clock = u;
            let [a, b, c, d] = s.edges;
            s.value = if time < a {
                self.low
            } else if time < b {
                self.low + span * ((time - a) / (b - a))
            } else if time < c {
                self.high
            } else if time < d {
                self.high - span * ((time - c) / (d - c))
            } else {
                self.low
            };
            return s;
        }
        let hz = self.lookup(u).max(1e-16);
        let fraction = s.phase.fract();
        // XSPICE uses the trial endpoint's frequency for the entire step.
        s.phase += hz * (time - h.time);
        let edge = |target: f64| {
            h.time + (target - fraction + if fraction > target { 1. } else { 0. }) / hz
        };
        match self.shape {
            Shape::Sine => {
                s.value = 0.5 * (self.high + self.low)
                    + 0.5 * span * (std::f64::consts::TAU * s.phase).sin()
            }
            Shape::Triangle(duty) => {
                let [peak, end, start, _] = s.edges;
                if time >= peak && time <= end {
                    let next = edge(1.);
                    s.edges[1] = next;
                    s.edges[2] = next;
                    s.value = self.high - span * ((time - peak) / (next - peak));
                } else {
                    let top = edge(duty);
                    s.edges[0] = top;
                    s.edges[1] = edge(1.);
                    s.value = self.low + span * ((time - start) / (top - start));
                }
            }
            Shape::Square { duty, rise, fall } => {
                let [a, b, c, d] = s.edges;
                if (a..=c).contains(&time) || (a..=b).contains(&time) {
                    let finish = edge(1.);
                    s.edges[2] = finish;
                    s.edges[3] = finish + fall;
                    s.value = if time <= b && b > a {
                        self.low + span * ((time - a) / (b - a))
                    } else {
                        self.high
                    };
                } else {
                    let start = edge(1. - duty);
                    s.edges[0] = start;
                    s.edges[1] = start + rise;
                    s.value = if (c..=d).contains(&time) && d > c {
                        self.high - span * ((time - c) / (d - c))
                    } else {
                        self.low
                    };
                }
            }
            Shape::Shot { .. } => unreachable!(),
        }
        s
    }
}
pub(super) fn accept(a: &mut Block, time: f64, x: &[f64]) -> Result<(), String> {
    if let Model::Wave(wave) = &*a.model {
        let s = wave.advance(a, time, x);
        if !s.value.is_finite() || !s.phase.is_finite() {
            return Err("Non-finite oscillator state".into());
        }
        **a.history.wave.get_or_insert_with(|| Box::new(s)) = s;
        a.history.time = time;
    }
    Ok(())
}
/// One-shot events remain on the SPICE time grid even after clearing
/// or extending a pulse. Oscillator predictions change on every step.
pub(crate) struct Corners {
    indices: Vec<usize>,
    // IEEE bits sort chronologically for nonnegative finite times.
    pulses: std::collections::BTreeSet<u64>,
    predicted: f64,
}
impl Corners {
    pub(crate) fn new(c: &Circuit) -> Self {
        let indices = c
            .devices
            .iter()
            .enumerate()
            .filter_map(|(i, d)| {
                let block = d.analog.as_ref()?;
                matches!(*block.model, Model::Wave(_)).then_some(i)
            })
            .collect();
        Self {
            indices,
            pulses: Default::default(),
            predicted: f64::INFINITY,
        }
    }
    // A temporary corner is the earliest forecast made during this
    // Newton solve. Include the starting control as well as the converged
    // value. On a slowing ramp the first prediction is usually earlier.
    pub(crate) fn predict(&mut self, c: &Circuit, x: &[f64], min_break: f64) {
        self.predicted = f64::INFINITY;
        for &i in &self.indices {
            let Some(block) = &c.devices[i].analog else {
                continue;
            };
            let Model::Wave(w) = &*block.model else {
                continue;
            };
            if !matches!(w.shape, Shape::Square { .. } | Shape::Triangle(_)) {
                continue;
            }
            let trial = w.advance(block, c.time, x);
            for t in trial.edges {
                if t > c.time + min_break {
                    self.predicted = self.predicted.min(t);
                }
            }
        }
    }
    pub(crate) fn next(&mut self, c: &Circuit, after: f64, stop: f64, x: &[f64]) -> (f64, f64) {
        while self
            .pulses
            .first()
            .is_some_and(|&t| f64::from_bits(t) <= after)
        {
            self.pulses.pop_first();
        }
        let mut temporary = self.predicted;
        for &i in &self.indices {
            let Some(block) = &c.devices[i].analog else {
                continue;
            };
            let Model::Wave(w) = &*block.model else {
                continue;
            };
            let Some(s) = block.history.wave.as_deref() else {
                continue;
            };
            if c.time == 0. {
                let target = match w.shape {
                    Shape::Triangle(duty) => duty,
                    Shape::Square { duty, .. } => 1. - duty,
                    _ => continue,
                };
                let p = &block.inputs[0];
                let first = target / w.lookup(x[p.node] - x[p.neg]).max(1e-16);
                if first > after {
                    temporary = temporary.min(first);
                }
            }
            for edge in s.edges {
                if edge > after && edge < stop {
                    if w.shot() {
                        self.pulses.insert(edge.to_bits());
                    } else {
                        temporary = temporary.min(edge)
                    }
                }
            }
        }
        (
            self.pulses
                .first()
                .map_or(f64::INFINITY, |&t| f64::from_bits(t)),
            temporary,
        )
    }
}
// Only the width and asynchronous clear inputs are optional. A null
// width selects zero control. Distinguish null clear from a grounded
// input when the trigger threshold is negative.
pub(super) fn shot_ports(
    tokens: &[String],
    host: &mut dyn crate::mixed::Host,
) -> Result<(Vec<crate::mixed::ConnData>, bool), String> {
    let mut adjusted = Vec::new();
    let mut null_clear = false;
    let tokens = if tokens.iter().any(|t| t == "null") {
        adjusted.extend_from_slice(tokens);
        let mut pos = 1;
        for index in 0..4 {
            let differential = matches!(tokens.get(pos).map(String::as_str), Some("%vd" | "%id"));
            if tokens.get(pos).is_some_and(|t| t.starts_with('%')) {
                pos += 1;
            }
            if tokens.get(pos).is_some_and(|t| t == "null") {
                if !matches!(index, 1 | 2) || differential {
                    return Err("Invalid null oneshot port".into());
                }
                adjusted[pos] = "0".into();
                null_clear |= index == 2;
            }
            pos += if differential { 2 } else { 1 };
        }
        &adjusted[..]
    } else {
        tokens
    };
    Ok((
        crate::mixed::analog_ports(tokens, host, false, 3, true)?,
        null_clear,
    ))
}

#[cfg(test)]
mod tests {
    use crate::{run, Plot};
    use std::sync::atomic::AtomicBool;

    fn simulate(deck: &str) -> Plot {
        run(deck, &AtomicBool::new(false)).unwrap().0.remove(0)
    }
    fn check(plot: &Plot, node: &str, time: f64, expected: f64) {
        let i = plot
            .x
            .iter()
            .position(|t| (t - time).abs() < 1e-14)
            .unwrap_or_else(|| panic!("missing breakpoint {time}"));
        let value = plot.traces.iter().find(|t| t.name == node).unwrap().values[i];
        assert!(
            (value - expected).abs() < 1e-8,
            "{node} at {time}: {value} vs {expected}"
        );
    }

    // Times and amplitudes from ngspice 47 batch runs.
    #[test]
    fn steady_oscillators() {
        let p = simulate(
            "fixed oscillators
v1 x 0 1 ac 1
a1 x s sinx
a2 x t trix
a6 x q sq
.model sinx sine(cntl_array=[0 1] freq_array=[500 1000] out_high=5 out_low=1)
.model trix triangle(cntl_array=[0 1] freq_array=[500 1000] duty_cycle=0.3)
.model sq square(cntl_array=[0 1] freq_array=[500 1000] duty_cycle=0.4 rise_time=10u fall_time=20u)
.tran 37u 3m
.end",
        );
        assert_eq!(p.x.len(), 113);
        check(&p, "v(s)", 0., 3.);
        check(&p, "v(s)", 112.4e-6, 4.2979402860133);
        check(&p, "v(t)", 300e-6, 1.);
        check(&p, "v(t)", 1e-3, -1.);
        for (t, v) in [(600., -1.), (610., 1.), (1000., 1.), (1020., -1.)] {
            check(&p, "v(q)", t * 1e-6, v);
        }
    }

    #[test]
    fn falling_frequency_and_first_corner() {
        let deck = "changing frequency
v1 x 0 pwl(0 1 3m 0)
a2 x t trix
.model trix triangle(cntl_array=[0 1] freq_array=[500 1000] duty_cycle=0.3)
.tran 37u 3m
.end";
        let p = simulate(deck);
        check(&p, "v(t)", 308.7960014074765e-6, 1.);
        let p = simulate(
            &deck
                .replace("pwl(0 1 3m 0)", "1")
                .replace("duty_cycle=0.3", "duty_cycle=1e-5"),
        );
        check(&p, "v(t)", 1e-8, 1.);
    }

    #[test]
    fn trigger_clear_and_retrigger() {
        let p=simulate("Pulse controls
v1 x 0 pulse(0 1 10u 5u 5u 20u 50u)
v2 reset 0 pulse(0 1 125u 1u 1u 10u)
a5 x null null a p1
a6 x 0 reset b p2
a7 x 0 0 c p3
.model p1 oneshot(cntl_array=[0 1] pw_array=[70u 70u] rise_time=1u fall_time=3u rise_delay=2u fall_delay=4u)
.model p2 oneshot(cntl_array=[0 1] pw_array=[70u 70u] rise_time=1u fall_time=3u rise_delay=2u fall_delay=4u retrig=true)
.model p3 oneshot(cntl_array=[0 1] pw_array=[20u 20u] rise_time=1u fall_time=3u rise_delay=2u fall_delay=4u pos_edge_trig=false)
.tran 3u 200u
.end");
        assert_eq!(p.x.len(), 265);
        check(&p, "v(a)", 15.55e-6, 0.);
        check(&p, "v(a)", 16.55e-6, 1.);
        check(&p, "v(a)", 93.55e-6, 0.);
        check(&p, "v(b)", 93.55e-6, 1.);
        check(&p, "v(b)", 140.84e-6, 0.);
        check(&p, "v(c)", 140.84e-6, 1.);
        check(&p, "v(c)", 165.47e-6, 0.79);
    }

    #[test]
    fn invalid_controls() {
        for (name, params) in [
            ("square", "duty_cycle=1"),
            ("triangle", "cntl_array=[1 0]"),
            ("sine", "freq_array=[1]"),
            ("oneshot", "fall_time=-1n"),
        ] {
            assert!(
                super::super::model(name, params, &mut Vec::new(), crate::Limits::Bounded).is_err()
            );
        }
    }
}
