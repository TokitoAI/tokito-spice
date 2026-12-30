//! Gummel-Poon forward-transport delay. Use the nominal transit time,
//! independent of the bias and temperature corrections to diffusion charge.
use super::{build, hfet::Dispersion, junction_current, vars, Device, Kind, D};
use crate::{system::Load, Circuit};

pub(crate) mod disto;

pub(crate) fn delay(d: &Device) -> f64 {
    let p = &d.model.params;
    p.get("ptf").copied().unwrap_or_default().to_radians()
        * p.get("tf").copied().unwrap_or_default()
}

pub(crate) fn stamp(
    d: &Device,
    volts: &[f64],
    temp: f64,
    nominal: f64,
    y: &mut Load,
) -> Result<(), String> {
    let td = delay(d);
    if td != 0. {
        if let Kind::Bjt(m) = build(d, temp, nominal)?.kind {
            // At fixed Vbc, gm + go is minus the emitter derivative of
            // collector current. Delay only this intrinsic Vbe contribution.
            let out = m.eval(&vars(volts), 1., false, true);
            let gain = -out.i[m.ci].g[m.ei];
            Dispersion::excess_phase(y, [m.ci, m.ei, m.bi].map(|i| d.nodes[i]), gain, td);
        }
    }
    Ok(())
}

/// Accepted excess-phase history of one transistor. It is the whole of what
/// the next step reads from the past, so a restart that supplies it continues
/// the filter instead of resetting it to the bias.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct State {
    pub(crate) previous: f64,
    pub(crate) older: f64,
    /// Width of the accepted step that produced `previous` from `older`.
    pub(crate) interval: f64,
}
impl State {
    /// Stored values, charged against the output budget at every accepted point.
    pub(crate) const VALUES: usize = 3;

    /// Backward-difference slope of the filter output. The memory term scales
    /// it by the trial step, so the slope is the state and `interval` only
    /// says how `older` was spaced.
    pub(crate) fn slope(self) -> f64 {
        if self.interval > 0. {
            (self.previous - self.older) / self.interval
        } else {
            0.
        }
    }

    /// Rebuild a history from its slope. Without an interval there is no
    /// difference to carry, so the memory term is zero.
    pub(crate) fn from_slope(previous: f64, slope: f64, interval: f64) -> Self {
        if interval > 0. {
            Self {
                previous,
                older: previous - slope * interval,
                interval,
            }
        } else {
            Self {
                previous,
                older: previous,
                interval: 0.,
            }
        }
    }

    /// Linear interpolation of the accepted history between two points. This
    /// matches the interpolation of the nodal state and keeps the slope, which
    /// is the quantity the next step uses. The later point's interval is kept.
    pub(crate) fn blend(a: Self, b: Self, f: f64) -> Self {
        let lerp = |x: f64, y: f64| x + (y - x) * f;
        Self::from_slope(
            lerp(a.previous, b.previous),
            lerp(a.slope(), b.slope()),
            b.interval,
        )
    }

    fn valid(self) -> bool {
        self.previous.is_finite()
            && self.older.is_finite()
            && self.interval.is_finite()
            && self.interval >= 0.
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct History {
    td: f64,
    previous: f64,
    older: f64,
    interval: f64,
    step: f64,
}
impl History {
    fn seeded(td: f64, s: State) -> Self {
        Self {
            td,
            previous: s.previous,
            older: s.older,
            interval: s.interval,
            step: 0.,
        }
    }
    fn state(self) -> State {
        State {
            previous: self.previous,
            older: self.older,
            interval: self.interval,
        }
    }
    // Weil's second-order approximation: y + td*y' + td^2*y''/3 = x.
    // The first and second differences use backward Euler even when
    // the circuit integrates junction charges with another method.
    pub(super) fn forward(self, input: D) -> D {
        if self.step == 0. {
            return D::c(self.previous);
        }
        let scale = self.step.max(self.td);
        let h = self.step / scale;
        let t = self.td / scale;
        let memory = if self.interval > 0. {
            (self.previous - self.older) * (self.step / self.interval)
        } else {
            0.
        };
        let a = 3. * h * h;
        let b = (3. * h + t) * t;
        (a * input + (b * self.previous + t * t * memory)) / (a + b)
    }
}

fn input(d: &Device, x: &[f64], temp: f64, nominal: f64) -> Result<f64, String> {
    let Kind::Bjt(m) = build(d, temp, nominal)?.kind else {
        return Err(format!(
            "{}: excess phase requires a Gummel-Poon model",
            d.name
        ));
    };
    let v = d.local(x);
    let v = |i: usize| v[i];
    let be = D::c(m.ty * (v(m.bi) - v(m.ei)));
    let bc = D::c(m.ty * (v(m.bi) - v(m.ci)));
    let f = junction_current(be, m.isbe, m.vt * m.tnf);
    let r = junction_current(bc, m.isbc, m.vt * m.tnr);
    Ok(f.v / m.base_charge(be, bc, f, r).v)
}

/// Start the excess-phase filters. A restart passes the accepted history of
/// every active transistor in circuit order; without one the filters start
/// settled at the bias of `x`. A seed that does not fit the circuit is refused.
pub(crate) fn initialize(
    c: &mut Circuit,
    x: &[f64],
    seed: Option<&[State]>,
) -> Result<Vec<usize>, String> {
    let nominal = c.options.get("tnom").copied().unwrap_or(27.);
    let mut active = Vec::new();
    for (i, d) in c
        .devices
        .iter_mut()
        .enumerate()
        .filter(|(_, d)| d.name.starts_with('q'))
    {
        let td = delay(d);
        if td == 0. {
            continue;
        }
        if td < 0. {
            return Err(format!(
                "{}: negative excess phase delay in transient analysis",
                d.name
            ));
        }
        let history = if let Some(seed) = seed {
            let state = seed.get(active.len()).copied().ok_or_else(|| {
                format!("{}: the restart carries no excess phase history", d.name)
            })?;
            if !state.valid() {
                return Err(format!(
                    "{}: invalid excess phase history in the restart",
                    d.name
                ));
            }
            History::seeded(td, state)
        } else {
            let bias = input(d, x, c.temp, nominal)?;
            History::seeded(
                td,
                State {
                    previous: bias,
                    older: bias,
                    interval: 0.,
                },
            )
        };
        d.bjt_phase = Some(Box::new(history));
        active.push(i);
    }
    if let Some(seed) = seed.filter(|s| s.len() != active.len()) {
        return Err(format!(
            "the restart carries {} excess phase histories for {} transistors",
            seed.len(),
            active.len()
        ));
    }
    Ok(active)
}

/// Accepted history of every active transistor, in the order `initialize` seeds it.
pub(crate) fn snapshot(c: &Circuit, active: &[usize]) -> Vec<State> {
    active
        .iter()
        .filter_map(|&i| c.devices[i].bjt_phase.as_deref().map(|h| h.state()))
        .collect()
}

pub(crate) fn trial(c: &mut Circuit, active: &[usize], step: f64) {
    for &i in active {
        if let Some(h) = &mut c.devices[i].bjt_phase {
            h.step = step;
        }
    }
}

pub(crate) fn accept(c: &mut Circuit, active: &[usize], x: &[f64]) -> Result<(), String> {
    let nominal = c.options.get("tnom").copied().unwrap_or(27.);
    for &i in active {
        let d = &mut c.devices[i];
        let raw = input(d, x, c.temp, nominal)?;
        if let Some(h) = &mut d.bjt_phase {
            let next = h.forward(D::c(raw)).v;
            h.older = h.previous;
            h.previous = next;
            h.interval = h.step;
            h.step = 0.;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    #[test]
    fn phase_rotates_intrinsic_gain() {
        for (kind, s) in [("npn", 1.), ("pnp", -1.)] {
            let run = |phase: f64| {
                let text=format!("phase\nvc c 0 {}\nvb b 0 {} ac 1\nq1 c b 0 q\n.model q {kind}(is=1e-15 bf=100 tf=1n ptf={phase})\n.ac lin 1 159154943.091895 159154943.091895\n.end",s*2.,s*0.7);
                let p = crate::run(&text, &AtomicBool::new(false))
                    .unwrap()
                    .0
                    .remove(0);
                let get = |name: &str| p.traces.iter().find(|t| t.name == name).unwrap().values[0];
                (get("i(vc)"), get("phase(i(vc))"))
            };
            let (dc, _) = run(0.);
            let (ac, angle) = run(90.);
            assert!(
                (ac / dc - 1.).abs() < 1e-7 && (angle - 90.).abs() < 1e-5,
                "{dc} {ac} {angle}"
            );
        }
    }

    #[test]
    fn delayed_parallel_devices_with_series_resistance() {
        let deck = "Delayed transistor
VCC vcc 0 5
RC vcc c 1k
VB b 0 dc .65 ac 1
Q1 c b 0 q m=2
.model q NPN(is=1e-15 bf=120 tf=.8n ptf=45 rb=15 re=2 rc=4 cje=1p cjc=.6p)
.sens v(c) ac lin 3 1g 10g
.noise v(c) vb dec 10 1meg 10gig
.end";
        let plots = crate::run(deck, &AtomicBool::new(false)).unwrap().0;
        let read = |i: usize, name: &str, k: usize| {
            plots[i]
                .traces
                .iter()
                .find(|t| t.name == name)
                .unwrap()
                .values[k]
        };
        // Central differences of ngspice 47 AC sweeps at PTF = 45 ± 0.001°.
        for (k, (re, im)) in [
            (-0.06541241835, 0.10911509027),
            (-0.03722434665, 0.04292028182),
            (-0.03312467287, -0.00198081611),
        ]
        .into_iter()
        .enumerate()
        {
            let mag = read(0, "d(v(c))/d(q1:ptf)", k);
            let phase = read(0, "phase(d(v(c))/d(q1:ptf))", k).to_radians();
            assert!((mag * phase.cos() - re).hypot(mag * phase.sin() - im) < 1e-5 * mag);
        }
        for (key, reference) in [
            ("v(onoise_total)", 0.00016906446278),
            ("v(inoise_total)", 0.00015121724698),
        ] {
            assert!((read(2, key, 0) / reference - 1.).abs() < 0.005);
        }
    }

    fn transistor(ptf: f64) -> (Circuit, Vec<f64>) {
        let deck = format!("phase state\nvc c 0 2\nvb b 0 0.7\nq1 c b 0 q\n.model q npn(is=1e-15 bf=100 tf=1n ptf={ptf})\n.op\n.end");
        let cancel = AtomicBool::new(false);
        let mut b = crate::new_budget(&cancel);
        let text = crate::expand::expand(&deck, &mut b, None).unwrap();
        let mut c = crate::parse::parse(&text, crate::Limits::Bounded).unwrap();
        c.allocate_internal_nodes().unwrap();
        let mut x = vec![0.; c.size()];
        x[c.node("c").unwrap()] = 2.;
        x[c.node("b").unwrap()] = 0.7;
        (c, x)
    }

    #[test]
    fn slope_is_the_interval_independent_state() {
        let s = State {
            previous: 2.,
            older: 1.5,
            interval: 0.25,
        };
        assert_eq!(s.slope(), 2.);
        assert_eq!(State::from_slope(2., 2., 0.25), s);
        // The same slope over another interval gives the same memory term.
        let t = State::from_slope(2., 2., 0.5);
        assert_eq!((t.previous - t.older) / t.interval, s.slope());
        // No interval, no difference to carry.
        let flat = State::from_slope(2., 7., 0.);
        assert_eq!((flat.older, flat.interval, flat.slope()), (2., 0., 0.));
        let a = State {
            previous: 1.,
            older: 0.,
            interval: 1.,
        };
        let b = State {
            previous: 4.,
            older: 1.,
            interval: 1.,
        };
        // Previous 2.5 and slope 2 over the later point's interval.
        assert_eq!(
            State::blend(a, b, 0.5),
            State {
                previous: 2.5,
                older: 0.5,
                interval: 1.
            }
        );
        assert_eq!(State::blend(a, b, 0.), a);
        assert_eq!(State::blend(a, b, 1.), b);
    }

    #[test]
    fn seeded_history_continues_and_rejected_trials_leave_it_alone() {
        let (mut c, x) = transistor(30.);
        let active = initialize(&mut c, &x, None).unwrap();
        assert_eq!(active.len(), 1);
        let q = &c.devices[active[0]];
        let nominal = c.options.get("tnom").copied().unwrap_or(27.);
        let bias = input(q, &x, c.temp, nominal).unwrap();
        let td = delay(q);
        assert!(td > 0.);
        assert_eq!(
            snapshot(&c, &active),
            [State {
                previous: bias,
                older: bias,
                interval: 0.
            }]
        );

        let seed = State {
            previous: 2. * bias,
            older: 1.5 * bias,
            interval: 2e-10,
        };
        let active = initialize(&mut c, &x, Some(&[seed])).unwrap();
        assert_eq!(snapshot(&c, &active), [seed]);
        // A rejected trial changes only the proposed step.
        trial(&mut c, &active, 1e-9);
        assert_eq!(snapshot(&c, &active), [seed]);
        trial(&mut c, &active, 3e-10);
        assert_eq!(snapshot(&c, &active), [seed]);
        accept(&mut c, &active, &x).unwrap();

        let mut expected = History::seeded(td, seed);
        expected.step = 3e-10;
        let next = expected.forward(D::c(bias)).v;
        assert_eq!(
            snapshot(&c, &active),
            [State {
                previous: next,
                older: seed.previous,
                interval: 3e-10
            }]
        );
        let mut reset = History::seeded(
            td,
            State {
                previous: bias,
                older: bias,
                interval: 0.,
            },
        );
        reset.step = 3e-10;
        assert!(
            (next - reset.forward(D::c(bias)).v).abs() > 0.1 * bias,
            "the seed must reach the next step"
        );
        // The accepted step is what the following step differences against.
        trial(&mut c, &active, 1e-10);
        accept(&mut c, &active, &x).unwrap();
        let state = snapshot(&c, &active)[0];
        assert_eq!((state.older, state.interval), (next, 1e-10));
    }

    #[test]
    fn restart_must_fit_the_transistors_with_excess_phase() {
        let (mut c, x) = transistor(30.);
        let good = State {
            previous: 1e-3,
            older: 1e-3,
            interval: 1e-10,
        };
        let empty: &[State] = &[];
        for (seed, message) in [
            (empty, "no excess phase history"),
            (&[good, good][..], "2 excess phase histories for 1"),
            (
                &[State {
                    interval: -1.,
                    ..good
                }][..],
                "invalid excess phase history",
            ),
            (
                &[State {
                    previous: f64::NAN,
                    ..good
                }][..],
                "invalid excess phase history",
            ),
        ] {
            let error = initialize(&mut c, &x, Some(seed)).unwrap_err();
            assert!(error.contains(message), "{error}");
        }
        let (mut plain, x) = transistor(0.);
        assert!(initialize(&mut plain, &x, Some(&[])).unwrap().is_empty());
        let error = initialize(&mut plain, &x, Some(&[good])).unwrap_err();
        assert!(error.contains("1 excess phase histories for 0"), "{error}");
    }

    #[test]
    fn negative_delay_is_refused_with_or_without_a_restart() {
        let (mut c, x) = transistor(-30.);
        let seed = State {
            previous: 1e-3,
            older: 1e-3,
            interval: 1e-10,
        };
        for given in [None, Some(&[seed][..])] {
            let error = initialize(&mut c, &x, given).unwrap_err();
            assert!(error.contains("negative excess phase delay"), "{error}");
        }
    }

    #[test]
    fn backward_differences_use_accepted_step_width() {
        let mut h = History {
            td: 1.,
            previous: 0.,
            older: 0.,
            interval: 0.,
            step: 1.,
        };
        let y = h.forward(D::var(1., 0));
        assert!((y.v - 3. / 7.).abs() < 1e-14 && y.g[0] == y.v);
        h.previous = y.v;
        h.interval = 1.;
        h.step = 0.5;
        // (0.75 + 3 * 3/7) / (1 + 1.5 + 0.75)
        assert!((h.forward(D::c(1.)).v - 57. / 91.).abs() < 1e-14);
    }
}
