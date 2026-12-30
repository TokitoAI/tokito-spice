//! Random sources only advance at accepted corners. Trial steps (including
//! retries and Newton iterations) read the same held value or noise table.
use super::{arity, non_negative, Wave};
use crate::{matrix::Z, variation::Stream, Budget, Circuit};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Signal {
    dc: f64,
    period: f64,
    next: f64,
    kind: Kind,
}

#[derive(Clone, Debug, PartialEq)]
enum Kind {
    Hold {
        distribution: u8,
        scale: f64,
        offset: f64,
        value: f64,
        delay: f64,
    },
    Noise {
        rms: f64,
        alpha: f64,
        amplitude: f64,
        samples: Arc<[f64]>,
        trap: Option<Trap>,
    },
}

#[derive(Clone, Debug, PartialEq)]
struct Trap {
    amplitude: f64,
    capture: f64,
    emission: f64,
    start: f64,
    end: f64,
}

impl Signal {
    pub(super) fn build(name: &str, args: &[f64], dc: f64) -> Result<Self, String> {
        arity(name, args, 2, if name == "trrandom" { 5 } else { 7 })?;
        let arg = |i| args.get(i).copied().unwrap_or(0.);
        let period = non_negative(name, "sample interval", arg(1))?;
        let (next, kind) = if name == "trrandom" {
            if !matches!(arg(0), 1.0 | 2.0 | 3.0 | 4.0) || period == 0. {
                return Err("trrandom requires type 1–4 and a positive sample interval".into());
            }
            let scale = non_negative(name, "scale", args.get(3).copied().unwrap_or(1.))?;
            let offset = arg(4);
            (
                non_negative(name, "delay", arg(2))?,
                Kind::Hold {
                    distribution: arg(0) as u8,
                    scale,
                    offset,
                    value: offset,
                    delay: arg(2),
                },
            )
        } else {
            for &v in args {
                non_negative(name, "noise parameter", v)?;
            }
            let trap = if arg(4) > 0. {
                if arg(5) == 0. || arg(6) == 0. {
                    return Err(
                        "trnoise telegraph noise requires positive capture and emission times"
                            .into(),
                    );
                }
                Some(Trap {
                    amplitude: arg(4),
                    capture: arg(5),
                    emission: arg(6),
                    start: f64::INFINITY,
                    end: 0.,
                })
            } else {
                None
            };
            (
                if period > 0. { period } else { f64::INFINITY },
                Kind::Noise {
                    rms: arg(0),
                    alpha: arg(2),
                    amplitude: arg(3),
                    samples: Arc::default(),
                    trap,
                },
            )
        };
        Ok(Self {
            dc,
            period,
            next,
            kind,
        })
    }

    pub(super) fn at(&self, t: f64) -> f64 {
        self.dc
            + match &self.kind {
                Kind::Hold { value, .. } => *value,
                Kind::Noise { samples, trap, .. } => {
                    let mut result = 0.;
                    if !samples.is_empty() {
                        let x = t / self.period;
                        let i = x as usize;
                        if i >= samples.len() - 1 {
                            return f64::NAN;
                        }
                        result = samples[i] + (samples[i + 1] - samples[i]) * x.fract();
                    }
                    if let Some(p) = trap {
                        if t >= p.start {
                            result += p.amplitude;
                        }
                    }
                    result
                }
            }
    }
    pub(super) fn next_break(&self, after: f64) -> Option<f64> {
        let mut next = self.next;
        if let Kind::Noise { trap: Some(p), .. } = &self.kind {
            next = next.min(if after < p.start { p.start } else { p.end });
        }
        (next > after && next.is_finite()).then_some(next)
    }
}

fn exponential(stream: &mut Stream, mean: f64) -> f64 {
    -((stream.uniform() + 1.) * 0.5).ln() * mean
}

// Invert the Poisson CDF using ngspice's 1000-count cutoff.
fn poisson(stream: &mut Stream, mean: f64) -> f64 {
    let target = (stream.uniform() + 1.) * 0.5;
    let mut p = (-mean).exp();
    let mut cdf = p;
    for k in 0..1000 {
        if cdf >= target {
            return f64::from(k);
        }
        p *= mean / f64::from(k + 1);
        cdf += p;
    }
    1000.
}

pub(crate) struct Events {
    devices: Vec<usize>,
    spare: Option<f64>,
    epsilon: f64,
    has_noise: bool,
}

impl Events {
    pub(crate) fn new(
        w: &mut Circuit,
        stream: &mut Stream,
        stop: f64,
        epsilon: f64,
        budget: &mut Budget<'_>,
    ) -> Result<Self, String> {
        let mut events = Self {
            devices: Vec::new(),
            spare: None,
            epsilon,
            has_noise: false,
        };
        // ngspice visits current sources before voltage sources, in reverse
        // instance order within each group. This defines shared draw order.
        let mut remaining = 1usize << 20;
        let mut noise_stream = None;
        for prefix in ['i', 'v'] {
            for (i, d) in w.devices.iter_mut().enumerate().rev() {
                let Wave::Random(signal) = &mut d.source.wave else {
                    continue;
                };
                if !d.name.starts_with(prefix) {
                    continue;
                }
                events.devices.push(i);
                if signal.period > 0. && signal.period <= 2. * epsilon {
                    return Err(format!(
                        "{} sample interval is below transient time resolution",
                        d.name
                    ));
                }
                if let Kind::Noise {
                    rms,
                    alpha,
                    amplitude,
                    samples,
                    ..
                } = &mut signal.kind
                {
                    if signal.period > 0. && (*rms > 0. || (*alpha > 0. && *amplitude > 0.)) {
                        let n = ((stop / signal.period) as usize).saturating_add(10);
                        remaining = remaining
                            .checked_sub(n)
                            .ok_or("trnoise exceeds the 1048576 sample limit")?;
                        // Keep the Gaussian sequence separate from the draws
                        // used to schedule traps and TRRANDOM events.
                        if noise_stream.is_none() {
                            let key = ((stream.clone().uniform() + 1.) * 1073741823.) as u32;
                            noise_stream = Some(Stream::new(key + 1)?);
                            events.has_noise = true;
                        }
                        let rng = noise_stream.as_mut().unwrap();
                        *samples = noise(n, *rms, *alpha, *amplitude, rng, budget)?.into();
                    }
                }
            }
        }
        events.accept(w, 0., stream)?;
        Ok(events)
    }

    // Account for the independent noise stream once per analysis so that
    // Monte Carlo trials advance even if there are no TRRANDOM sources.
    pub(crate) fn finish(self, stream: &mut Stream) {
        if self.has_noise {
            stream.uniform();
        }
    }

    pub(crate) fn accept(
        &mut self,
        w: &mut Circuit,
        t: f64,
        stream: &mut Stream,
    ) -> Result<(), String> {
        for &i in &self.devices {
            let current = w.devices[i].name.starts_with('i');
            let Wave::Random(s) = &mut w.devices[i].source.wave else {
                continue;
            };
            if let Kind::Noise { trap: Some(p), .. } = &mut s.kind {
                if t + self.epsilon >= p.end {
                    p.start = t + exponential(stream, p.capture);
                    p.end = p.start + exponential(stream, p.emission);
                    if p.start <= t + self.epsilon || p.end <= p.start + self.epsilon {
                        return Err("trnoise event is below transient time resolution".into());
                    }
                }
            }
            let delay = match s.kind {
                Kind::Hold { delay, .. } => delay,
                Kind::Noise { .. } => 0.,
            };
            if current {
                // ISRC only schedules a successor when another breakpoint
                // lands on its grid. A positive TD does not force a first
                // breakpoint on its own (ngspice 42 and 47).
                if s.period == 0. {
                    continue;
                }
                let elapsed = t - delay;
                if elapsed < 0. {
                    s.next = f64::INFINITY;
                    continue;
                }
                let n = (elapsed / s.period).round();
                if elapsed.to_bits().abs_diff((n * s.period).to_bits()) > 3 {
                    if t + self.epsilon >= s.next {
                        s.next = f64::INFINITY;
                    }
                    continue;
                }
                s.next = (n + 1.) * s.period + delay;
            } else {
                if s.next > t + self.epsilon {
                    continue;
                }
                // VSRC keeps its first scheduled edge exact, then carries
                // the minBreak adjustment into the following intervals.
                let first = s.next == delay;
                s.next += s.period;
                if !first {
                    s.next -= self.epsilon;
                }
            }
            if let Kind::Hold {
                distribution,
                scale,
                offset,
                value,
                ..
            } = &mut s.kind
            {
                *value = *offset
                    + match *distribution {
                        1 => *scale * stream.uniform(),
                        2 => {
                            let draw = match self.spare.take() {
                                Some(x) => x,
                                None => {
                                    let [a, b] = stream.pair()?;
                                    self.spare = Some(a);
                                    b
                                }
                            };
                            *scale * draw
                        }
                        3 => exponential(stream, *scale),
                        _ => poisson(stream, *scale),
                    };
            }
        }
        Ok(())
    }
}

// Kasdin fractional integration using a circular convolution. As in the
// non-FFTW build, pad to the next power of two and remove the initial value.
// Use the paired polar Gaussian generator instead of a PID-seeded Wallace
// pool so that a run is reproducible across processes and machines.
fn noise(
    n: usize,
    rms: f64,
    alpha: f64,
    amplitude: f64,
    rng: &mut Stream,
    budget: &mut Budget<'_>,
) -> Result<Vec<f64>, String> {
    let mut out = vec![0.; n];
    if alpha > 0. && amplitude > 0. {
        let m = n.next_power_of_two();
        let mut h = vec![Z::ZERO; m];
        let mut x = vec![Z::ZERO; m];
        h[0] = Z::ONE;
        for i in 1..m {
            h[i] = h[i - 1] * ((alpha * 0.5 + (i - 1) as f64) / i as f64);
        }
        for pair in x.chunks_exact_mut(2) {
            let [a, b] = rng.pair()?;
            pair[0].re = a * amplitude;
            pair[1].re = b * amplitude;
        }
        fft(&mut h, false, budget)?;
        fft(&mut x, false, budget)?;
        for (v, k) in x.iter_mut().zip(h) {
            *v *= k;
        }
        fft(&mut x, true, budget)?;
        for (v, s) in out.iter_mut().zip(&x) {
            *v = (s.re - x[0].re) / m as f64;
        }
    }
    if rms > 0. {
        budget.tick(n * 8)?;
        for pair in out[1..].chunks_mut(2) {
            for (v, x) in pair.iter_mut().zip(rng.pair()?) {
                *v += rms * x;
            }
        }
    }
    Ok(out)
}

fn fft(data: &mut [Z], inverse: bool, budget: &mut Budget<'_>) -> Result<(), String> {
    let n = data.len();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - n.ilog2());
        if j > i {
            data.swap(i, j);
        }
    }
    for level in 1..=n.ilog2() {
        budget.tick(n * 4)?;
        let len = 1 << level;
        let phase = std::f64::consts::TAU / len as f64;
        let root = Z::from_polar(1., if inverse { phase } else { -phase });
        for block in data.chunks_exact_mut(len) {
            let (left, right) = block.split_at_mut(len / 2);
            let mut z = Z::ONE;
            for (a, b) in left.iter_mut().zip(right) {
                let v = z * *b;
                *b = *a - v;
                *a += v;
                z *= root;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
