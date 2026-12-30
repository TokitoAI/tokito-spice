//! Three-pole TXL approximation of a line with resistance and leakage.
use super::*;
use crate::coupled::{pade, Fit, State as Memory};

/// Convolutions of both ports. Index `j` is the port that a wave arrives at.
#[derive(Clone, Copy, Default)]
struct Filters {
    admittance: Memory,
    current: Memory,
    propagated: [Memory; 2],
}

pub(super) struct State {
    admittance: Fit,
    current: Fit,
    /// Terms of `current * admittance`, at the poles of each.
    propagated: [Fit; 2],
    accepted: Filters,
    trial: Filters,
    step: f64,
    trial_weight: f64,
    history: Vec<(f64, [f64; 4])>,
}

/// Fit of a transfer that is `direct` at infinity, from its moments `b[1..]`
/// there and its value `1 - b[0]` at zero frequency, relative to `direct`.
fn fit(b: [f64; 6], scale: f64, direct: f64, rate: f64) -> Option<Fit> {
    // Scale the whole moment system to keep its pivots away from zero.
    let b = b.map(|v| v / scale);
    let fit = pade(b[0], &b, scale * direct, rate)?;
    let last = if fit.pair { fit.pole[1] } else { fit.pole[2] };
    let stable = fit.pole[0] < 0. && fit.pole[1] < 0. && last < 0.;
    stable.then_some(Fit { direct, ..fit })
}

/// Delayless part of `exp(-td sqrt((s + r)(s + leak)))`, with `loss = r td`
/// and frequencies in units of `r`.
fn propagation(loss: f64, leak: f64, rate: f64) -> Option<Fit> {
    // Taylor coefficients of sqrt((1 + u)(1 + leak u)) in u = r/s.
    let mut root = [1., 0.5 * (1. + leak), 0., 0., 0., 0., 0.];
    root[2] = 0.5 * (leak - root[1] * root[1]);
    for k in 3..7 {
        root[k] = -0.5 * (1..k).map(|i| root[i] * root[k - i]).sum::<f64>();
    }
    let mut b = [1.; 6];
    for k in 1..6 {
        b[k] = -loss / (k as f64)
            * (1..=k)
                .map(|i| i as f64 * root[i + 1] * b[k - i])
                .sum::<f64>();
    }
    b[0] = -(loss * (root[1] - leak.sqrt())).exp_m1();
    fit(b, loss, (-loss * root[1]).exp(), rate)
}

/// Characteristic admittance `sqrt((s + leak)/(s + r))` in the same units.
fn admittance(leak: f64, direct: f64, rate: f64) -> Option<Fit> {
    // b(u)^2 (1 + u) = 1 + leak u.
    let mut b = [1.; 6];
    let mut square = leak - 1.;
    for k in 1..6 {
        b[k] = 0.5 * (square - (1..k).map(|i| b[i] * b[k - i]).sum::<f64>());
        square = -square;
    }
    b[0] = 1. - leak.sqrt();
    fit(b, 1. - leak, direct, rate)
}

/// ngspice drops the series loss of such a line after dc.
pub(super) fn lossless(m: &Model) -> bool {
    m.r / m.l < 5e5 && m.leak == 0.
}

impl State {
    /// `None` without a stable fit.
    pub(super) fn new(m: &Model, initial: [f64; 4]) -> Option<Self> {
        let (admittance, current, propagated) = if lossless(m) {
            let ideal = |direct| Fit {
                direct,
                pole: [-1.; 3],
                ..Fit::default()
            };
            (ideal(m.admit), ideal(1.), [ideal(0.); 2])
        } else {
            let rate = m.r / m.l;
            let leak = m.leak / rate;
            let y = admittance(leak, m.admit, rate)?;
            let p = propagation(rate * m.td, leak, rate)?;
            (y, p, [y.times(&p), p.times(&y)])
        };
        if (propagated.iter().flat_map(|f| f.residue)).any(|v| !v.is_finite()) {
            return None;
        }
        // TXL also divides the two parts of a conjugate pair one by one.
        let settle = |f: &Fit, bias: [f64; 2]| {
            bias.map(|v| std::array::from_fn(|k| -v * f.residue[k] / f.pole[k]))
        };
        let [near, far] = [initial[0], initial[2]];
        let accepted = Filters {
            admittance: settle(&admittance, [near, far]),
            current: Memory::default(),
            propagated: propagated.map(|f| settle(&f, [far, near])),
        };
        Some(Self {
            admittance,
            current,
            propagated,
            accepted,
            trial: accepted,
            step: 0.,
            trial_weight: 0.,
            history: vec![(0., initial)],
        })
    }

    fn delayed(&self, ps: f64) -> [f64; 4] {
        let k = self.history.partition_point(|r| r.0 < ps);
        if k == 0 {
            let v = self.history[0].1;
            return [v[0], 0., v[2], 0.];
        }
        let (x, a) = self.history[k - 1];
        let Some(&(y, b)) = self.history.get(k) else {
            return a;
        };
        std::array::from_fn(|i| a[i] + (b[i] - a[i]) * (ps - x) / (y - x))
    }

    pub(super) fn predict(&mut self, m: &Model, t: f64, step: f64) -> Stamp {
        self.step = step;
        self.trial = self.accepted;
        let &(ps, v) = self.history.last().unwrap();
        let a = self.delayed(ps - m.td * 1e12);
        // Even with step <= td, quantizing the two endpoints to whole
        // picoseconds can put the delayed sample inside this trial. Split
        // its linear interpolation into a known value and a matrix term.
        let now = (t * 1e12).floor();
        let delayed = now - m.td * 1e12;
        self.trial_weight = if delayed > ps {
            (delayed - ps) / (now - ps)
        } else {
            0.
        };
        let b = if self.trial_weight > 0. {
            v.map(|u| (1. - self.trial_weight) * u)
        } else {
            self.delayed(delayed)
        };
        let half = 0.5 * step;
        let through = |f: &Fit| half * f.sum(&f.residue);
        let g = m.admit + through(&self.admittance);
        let attenuation = self.current.direct;
        let mut rhs = [0.; 2];
        for (j, sum) in rhs.iter_mut().enumerate() {
            let i = 2 * (1 - j);
            let f = &self.admittance;
            let next = f.advance(
                &self.accepted.admittance[j],
                &f.decay(step),
                half,
                v[2 * j],
                0.,
            );
            *sum = attenuation * (m.admit * b[i] + b[i + 1]) - f.sum(&next);
            let banks = std::iter::once((&self.current, &mut self.trial.current, i + 1)).chain(
                (self.propagated.iter().zip(&mut self.trial.propagated)).map(|(f, s)| (f, s, i)),
            );
            for (f, memory, k) in banks {
                memory[j] = f.advance(&memory[j], &f.decay(step), half, a[k], b[k]);
                *sum += f.sum(&memory[j]);
            }
        }
        let mut rows = [[g, -g, 0., 0., -1., 0.], [0., 0., g, -g, 0., -1.]];
        if self.trial_weight > 0. {
            let [p, q] = &self.propagated;
            let y = self.trial_weight * (attenuation * m.admit + through(p) + through(q));
            let i = self.trial_weight * (attenuation + through(&self.current));
            rows = [[g, -g, -y, y, -1., -i], [-y, y, g, -g, -i, -1.]];
        }
        Stamp { rows, rhs }
    }

    pub(super) fn accept(&mut self, t: f64, v: [f64; 4]) {
        // TXL accepts at discrete picoseconds. Its local filter uses
        // the endpoint slope, successively scaled by each pole gain.
        let ps = (t * 1e12).floor();
        let &(prev, old) = self.history.last().unwrap();
        if ps <= prev {
            return;
        }
        self.accepted = self.trial;
        for j in 0..2 {
            // Finish the delayed convolution only after Newton and the
            // local error test have accepted the remote terminal values.
            if self.trial_weight > 0. {
                let remote = 2 * (1 - j);
                // ngspice update_delayed_cnv: h *= 0.5e-12 on the integer
                // picosecond knot interval, not on CKTdelta.
                let weight = 0.5e-12 * (ps - prev) * self.trial_weight;
                let add = |f: &Fit, memory: &mut Memory, signal: f64| {
                    for (s, r) in memory[j].iter_mut().zip(f.residue) {
                        *s += weight * r * signal;
                    }
                };
                add(&self.current, &mut self.accepted.current, v[remote + 1]);
                for (f, memory) in self.propagated.iter().zip(&mut self.accepted.propagated) {
                    add(f, memory, v[remote]);
                }
            }
            let (old, new) = (old[2 * j], v[2 * j]);
            let memory = &mut self.accepted.admittance[j];
            *memory = (self.admittance).follow(memory, self.step, ps - prev, old, new);
        }
        self.history.push((ps, v));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fractional_delay_couples_the_trial_ports_without_committing_a_retry() {
        let m = Model {
            r: 5e5,
            l: 1.,
            td: 9.25e-12,
            admit: 0.02,
            ..Default::default()
        };
        // Smallest loss with a fitted kernel. It sets the relative error
        // of the lossless values below.
        let loss = m.r / m.l * m.td;
        let mut state = State::new(&m, [0.; 4]).unwrap();
        // Just past a whole picosecond, so the end admittance adds nothing.
        let first = 8.000001e-12;
        state.predict(&m, first, first);
        state.accept(first, [2., 0.01, 1., -0.01]);

        // The history interval is [8,18] ps. At 8.75 ps the travelling
        // wave is 92.5% of the accepted wave and 7.5% of the trial wave.
        let s = state.predict(&m, 18.1e-12, 18.1e-12 - first);
        for (actual, expected) in [
            (s.rows[0][2], -0.075 * m.admit),
            (s.rows[1][4], -0.075),
            (s.rhs[0], 0.925 * (m.admit - 0.01)),
            (s.rhs[1], 0.925 * (2. * m.admit + 0.01)),
        ] {
            assert!(
                (actual - expected).abs() < 2. * loss * expected.abs(),
                "{actual} vs {expected}"
            );
        }

        let retry = state.predict(&m, 17.1e-12, 17.1e-12 - first);
        assert_eq!(retry.rows[0][2], 0.);
        assert_eq!(retry.rows[1][4], 0.);
        let expected = 7.75 / 8. * 0.05;
        assert!((retry.rhs[1] - expected).abs() < 2. * loss * expected);
    }

    #[test]
    fn every_stamp_row_entry_has_its_port_symmetric_sign() {
        let m = Model {
            r: 5e5,
            l: 1.,
            td: 9.25e-12,
            admit: 0.02,
            ..Default::default()
        };
        let mut state = State::new(&m, [0.; 4]).unwrap();
        state.predict(&m, 8.9e-12, 8.9e-12);
        state.accept(8.9e-12, [2., 0.01, 1., -0.01]);

        // Columns are v1, v1', v2, v2', i1, i2. Each port sees its own
        // admittance and branch current; the remote port enters through the
        // delayed fraction with the opposite sign on both rows.
        let s = state.predict(&m, 18.1e-12, 9.2e-12);
        let (g, y, i) = (s.rows[0][0], s.rows[0][3], -s.rows[0][5]);
        assert!(g > 0. && y > 0. && i > 0.);
        assert_eq!(s.rows, [[g, -g, -y, y, -1., -i], [-y, y, g, -g, -i, -1.]]);
        for row in s.rows {
            assert_eq!(row[0] + row[1] + row[2] + row[3], 0.);
        }

        // Without a delayed sample inside the trial the ports decouple.
        let s = state.predict(&m, 17.1e-12, 8.2e-12);
        let g = s.rows[0][0];
        assert_eq!(s.rows, [[g, -g, 0., 0., -1., 0.], [0., 0., g, -g, 0., -1.]]);
    }

    #[test]
    fn resistive_delayed_residual_uses_knot_interval_and_maps_banks_after_reject() {
        let m = Model {
            r: 10.,
            l: 1e-6,
            td: 9.25e-12,
            admit: 0.02,
            ..Default::default()
        };
        let mut state = State::new(&m, [0.; 4]).unwrap();
        for f in state.propagated.iter().chain([&state.current]) {
            assert!(f.pole.iter().all(|&p| p < 0.) && f.residue.iter().all(|&r| r != 0.));
        }
        state.predict(&m, 8.9e-12, 8.9e-12);
        state.accept(8.9e-12, [2., 0.01, 1., -0.01]);
        let snapshot = state.accepted;

        // Trial reaching 18 ps, then rejected by a shorter retry.
        state.predict(&m, 18.1e-12, 9.2e-12);
        state.predict(&m, 17.1e-12, 8.2e-12);
        assert_eq!(state.trial_weight, 0.);
        assert_eq!(state.accepted.propagated, snapshot.propagated);
        assert_eq!(state.accepted.current, snapshot.current);

        // Re-run the 18 ps trial: loaded coefficient keeps CKTdelta (9.2 ps).
        let s = state.predict(&m, 18.1e-12, 9.2e-12);
        let (w, step) = (state.trial_weight, 9.2e-12);
        assert!((w - 0.075).abs() < 1e-15);
        let sum = |f: &Fit| f.residue.iter().sum::<f64>();
        let attenuation = state.current.direct;
        let [p, q] = &state.propagated;
        let y = w * (attenuation * m.admit + 0.5 * step * (sum(p) + sum(q)));
        let i = w * (attenuation + 0.5 * step * sum(&state.current));
        assert!((s.rows[0][2] + y).abs() < 1e-15 * y.abs().max(1.));
        assert!((s.rows[0][5] + i).abs() < 1e-15 * i.abs().max(1.));
        assert!((s.rows[1][4] + i).abs() < 1e-15 * i.abs().max(1.));

        // Accept: residual uses 0.5e-12 * (18 - 8) ps, not 0.5 * CKTdelta.
        let trial = state.trial;
        let v = [3., 0.02, 1.5, -0.03];
        state.accept(18.1e-12, v);
        let h = 0.5e-12 * 10. * w;
        for j in 0..2 {
            let remote = 2 * (1 - j);
            let check = |f: &Fit, new: &Memory, old: &Memory, signal: f64| {
                for k in 0..3 {
                    let expected = old[j][k] + h * f.residue[k] * signal;
                    assert!((new[j][k] - expected).abs() <= 1e-13 * expected.abs().max(1e-30));
                }
            };
            let after = &state.accepted;
            check(
                &state.current,
                &after.current,
                &trial.current,
                v[remote + 1],
            );
            for (k, f) in state.propagated.iter().enumerate() {
                check(f, &after.propagated[k], &trial.propagated[k], v[remote]);
            }
        }
    }
}
