//! User-defined real event nodes. Each driver retains its own value,
//! and all drivers on the same node sum at the same event time.
use super::*;
impl Netlist {
    pub(crate) fn real_nodes(
        &mut self,
        index: &std::collections::HashMap<String, usize>,
    ) -> Result<(), String> {
        let mut types = vec![None; self.dnodes.len()];
        for p in self
            .insts
            .iter()
            .flat_map(|i| &i.conns)
            .flat_map(|c| &c.ports)
            .filter(|p| matches!(p.ty, Pt::Real | Pt::D))
        {
            if types[p.node].replace(p.ty).is_some_and(|old| old != p.ty)
                || p.ty == Pt::Real && index.contains_key(&self.dnodes[p.node])
            {
                return Err(format!(
                    "conflicting node types for {}",
                    self.dnodes[p.node]
                ));
            }
            if p.ty == Pt::Real {
                self.real.insert(p.node, 0.);
            }
        }
        Ok(())
    }
}
#[derive(Clone)]
pub(super) struct Driver {
    limits: crate::Limits,
    node: usize,
    now: f64,
    input: Option<f64>,
    pub(super) queue: VecDeque<(f64, f64)>,
}
impl Driver {
    pub(super) fn new(node: usize, limits: crate::Limits) -> Self {
        Self {
            limits,
            node,
            now: 0.,
            input: None,
            queue: VecDeque::new(),
        }
    }
    pub(super) fn apply(&mut self, t: f64) {
        if let Some((_, value)) = self.queue.pop_front_if(|e| e.0 == t) {
            self.now = value;
        }
    }
    fn post(&mut self, t: f64, delay: f64, y: f64) -> Result<(), String> {
        let due = t + delay;
        if !due.is_finite() || due < t || (delay > 0. && due == t) || !y.is_finite() {
            return Err("invalid real event delay or output".into());
        }
        if self.queue.back().map_or(self.now, |e| e.1) != y {
            if self.limits.exceeds(self.queue.len() + 1, 8192) {
                return Err("too many real events".into());
            }
            // The initial gain evaluation is delayed by one additional
            // interval. Earlier input events can supersede that evaluation.
            while self.queue.back().is_some_and(|e| e.0 >= due) {
                self.queue.pop_back();
            }
            if self.queue.back().map_or(self.now, |e| e.1) != y {
                self.queue.push_back((due, y));
            }
        }
        Ok(())
    }
}
impl Inst {
    // Each accepted analog point restarts the real_to_v interpolation
    // from the unscaled level reached during the preceding interval.
    pub(super) fn restart(&self, s: &mut Ramp, t: f64, to: f64) -> Result<(), String> {
        let end = t + self.p("transition_time");
        let gain = self.p("gain");
        if !(to * gain).is_finite() {
            return Err("real_to_v output overflow".into());
        }
        *s = Ramp {
            dev: s.dev,
            from: if t == 0. { to } else { s.raw(t) },
            start: t,
            end: if t == 0. { 0. } else { end },
            to,
            real_gain: Some(gain),
        };
        Ok(())
    }

    pub(super) fn real_event(
        &self,
        d: &[Dig],
        r: &BTreeMap<usize, f64>,
        m: &mut Memory,
        t: f64,
    ) -> Result<(), String> {
        let pin = |j: usize| &self.conns[j].ports[0];
        let v = || r[&pin(0).node];
        if self.kind == Kind::RealToV {
            let s = &mut m.ramps[0];
            if t == 0. || s.to != v() {
                self.restart(s, t, v())?;
            }
            return Ok(());
        }
        let output = m.real.as_mut().unwrap();
        let delay = self.p("delay");
        // A zero-delay gain starts at ic and evaluates in the same
        // event slot as an actual input transition, never on unrelated
        // events elsewhere in the network.
        if self.kind == Kind::RealGain {
            let signal = v();
            if output.input.replace(signal) == Some(signal) && t > 0. {
                return Ok(());
            }
        }
        let y = match self.kind {
            Kind::DToReal => {
                if !self.conns[1].null && pin(1).read(d) != ONE {
                    0.
                } else {
                    let a = self.p("zero");
                    let b = self.p("one");
                    match pin(0).read(d) {
                        ZERO => a,
                        ONE => b,
                        _ => (a + b) * 0.5,
                    }
                }
            }
            Kind::RealGain => self.p("gain") * (v() + self.p("in_offset")) + self.p("out_offset"),
            Kind::RealDelay => {
                let clk = pin(1).read(d);
                let old = std::mem::replace(&mut m.clock, clk);
                if t == 0. || old == clk || clk != ONE {
                    return Ok(());
                }
                v()
            }
            _ => unreachable!(),
        };
        if t == 0. {
            output.queue.clear();
            if self.kind == Kind::RealGain {
                output.now = self.p("ic");
                if delay > 0. {
                    output.post(t, 2. * delay, y)?;
                } else if delay < 0. {
                    return Err("negative real_gain delay".into());
                }
            } else {
                output.now = y
            }
            Ok(())
        } else {
            output.post(t, delay, y)
        }
    }
}
impl Events {
    pub(super) fn resolve_real(&self, real: &mut BTreeMap<usize, f64>) -> Result<bool, String> {
        if real.is_empty() {
            return Ok(false);
        }
        let mut sum = BTreeMap::new();
        for d in self.state.iter().filter_map(|m| m.real.as_ref()) {
            *sum.entry(d.node).or_insert(0.) += d.now;
        }
        let mut changed = false;
        for (k, v) in sum {
            if !v.is_finite() {
                return Err("real event sum overflow".into());
            }
            changed |= real.insert(k, v) != Some(v);
        }
        Ok(changed)
    }
    // real_to_v follows the event timeline without inserting DAC breakpoints.
    pub(crate) fn trial_drive(
        &self,
        c: &mut Circuit,
        t: f64,
        b: &mut Budget<'_>,
    ) -> Result<(), String> {
        // Direction is a digital input to the analog stamp. Preview it
        // at this trial time, and recalculate it on every retry.
        if !(c.mixed.bidi.is_empty() && c.mixed.real.is_empty()) && self.pending() <= t {
            let mut values = c.mixed.values.clone();
            let mut preview = self.clone();
            let mut bridges = c.mixed.bidi.clone();
            preview.advance(
                &c.mixed.insts,
                &mut values,
                &mut c.mixed.real.clone(),
                &mut bridges,
                t,
                b,
            )?;
            for (b, after) in c.mixed.bidi.iter_mut().zip(&bridges) {
                b.preview_mode(&values);
                b.preview(Some(after));
            }
            preview.drive(c, t);
        } else {
            for b in &mut c.mixed.bidi {
                b.preview_mode(&c.mixed.values);
                b.preview(None);
            }
            self.drive(c, t)
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Limits;

    fn flood(limits: Limits, events: usize) -> Result<Driver, String> {
        let mut d = Driver::new(0, limits);
        for k in 1..=events {
            d.post(k as f64, 1e9, k as f64)?;
        }
        Ok(d)
    }

    #[test]
    fn pending_real_events_are_capped_only_when_bounded() {
        assert_eq!(flood(Limits::Bounded, 8192).unwrap().queue.len(), 8192);
        assert!(flood(Limits::Bounded, 8193).is_err());
        assert_eq!(
            flood(Limits::Unbounded, 30_000).unwrap().queue.len(),
            30_000
        );
    }

    #[test]
    fn unbounded_real_events_still_reject_invalid_values() {
        let mut d = Driver::new(0, Limits::Unbounded);
        assert!(d.post(1., 1., f64::NAN).is_err());
        assert!(d.post(1., f64::NAN, 1.).is_err());
        assert!(d.post(1., -1., 1.).is_err());
    }
}
