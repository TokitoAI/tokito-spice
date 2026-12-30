//! Automatic digital bridges. Group matching supplies and directions so
//! a vector converter has the same timing as an explicit bridge card.
use super::*;
use crate::semi::limit::{Input, Limits};

#[derive(Clone, Copy, PartialEq)]
enum Direction {
    Input,
    Output,
    Both,
}

impl Netlist {
    pub(super) fn attach_bridges(&mut self) {
        for (owner, i) in self
            .insts
            .iter()
            .enumerate()
            .filter(|(_, i)| i.kind == Kind::Bidi)
        {
            for (j, p) in i.conns[0].ports.iter().enumerate() {
                self.bidi.push(Bidi {
                    node: p.node,
                    neg: p.neg,
                    channel: bidi::Channel::new(i, j),
                    digital: i.conns[1].ports[j].node,
                    owner,
                    time: 0.,
                    scaled: 0.5,
                    current: 0.,
                    input: Dig::initial(),
                    drive: Dig { s: UNKNOWN, k: HIZ },
                    ahead: None,
                    corners: VecDeque::new(),
                });
            }
        }
    }
    pub(crate) fn bridge(
        &mut self,
        host: &mut dyn Host,
        analog: &std::collections::HashMap<String, usize>,
    ) -> Result<(), String> {
        let mut links = vec![(false, false, 0, 3.3); self.dnodes.len()];
        for i in &self.insts {
            let depth = i.name.matches('.').count();
            for (spec, conn) in conns(i.kind).iter().zip(&i.conns) {
                for p in &conn.ports {
                    if p.ty != Pt::D {
                        continue;
                    }
                    let link = &mut links[p.node];
                    if spec.output {
                        link.1 = true
                    } else {
                        link.0 = true
                    }
                    if depth >= link.2 {
                        link.2 = depth;
                        link.3 = i.supply.unwrap_or(3.3);
                    }
                }
            }
        }
        type BridgeGroup = (Direction, f64, Vec<(usize, usize)>);
        let mut groups: Vec<BridgeGroup> = vec![];
        for (k, (input, output, _, vcc)) in links.into_iter().enumerate() {
            let Some(&node) = analog.get(&self.dnodes[k]) else {
                continue;
            };
            let dir = match (input, output) {
                (true, true) => Direction::Both,
                (_, true) => Direction::Output,
                _ => Direction::Input,
            };
            if !vcc.is_finite() || vcc <= 0. {
                return Err("Automatic digital bridges need a positive supply".into());
            }
            self.dnodes[k] = format!("{}#digital", self.dnodes[k]);
            if let Some(group) = groups.iter_mut().find(|g| g.0 == dir && g.1 == vcc) {
                group.2.push((k, node));
            } else {
                groups.push((dir, vcc, vec![(k, node)]));
            }
        }
        // The generated bridge deck begins with a title and one model
        // per group. The pending vectors flush in reverse creation order.
        let offset = groups.len() + 1;
        for (index, (dir, vcc, links)) in groups.into_iter().rev().enumerate() {
            let dac = dir == Direction::Output;
            let tag = match dir {
                Direction::Output => "dac",
                Direction::Input => "adc",
                Direction::Both => "bidi",
            };
            let name = format!("auto_{tag}{}", offset + index);
            if self.insts.iter().any(|i| i.name == name) {
                return Err(format!("Automatic bridge conflicts with {name}"));
            }
            let kind = if dac { Kind::Dac } else { Kind::Adc };
            let given = if dac {
                BTreeMap::from([("out_low".into(), 0.), ("out_high".into(), vcc)])
            } else {
                BTreeMap::from([
                    ("in_low".into(), vcc / 2.),
                    ("in_high".into(), vcc / 2.),
                    ("$auto".into(), 1.),
                ])
            };
            let mut ports = vec![ConnData::default(); 2];
            for (j, (digital, node)) in links.into_iter().enumerate() {
                let port = |ty, node, dev| PortSpec {
                    ty,
                    node,
                    neg: 0,
                    inv: false,
                    dev,
                    vnam: String::new(),
                };
                let dev = dac.then(|| host.source(b'v', format!("v{name}#branch_1_{j}"), node, 0));
                ports[usize::from(dac)].ports.push(port(Pt::V, node, dev));
                ports[usize::from(!dac)]
                    .ports
                    .push(port(Pt::D, digital, None));
                if dir == Direction::Both {
                    self.bidi.push(Bidi {
                        neg: 0,
                        channel: bidi::Channel::standard(vcc),
                        node,
                        digital,
                        owner: self.insts.len(),
                        time: 0.,
                        scaled: 0.5,
                        current: 0.,
                        input: Dig::initial(),
                        drive: Dig { s: UNKNOWN, k: HIZ },
                        ahead: None,
                        corners: VecDeque::from([1.0001e-9]),
                    });
                }
            }
            self.insts.push(Inst {
                name,
                kind,
                given,
                conns: ports,
                supply: None,
                data: Default::default(),
            });
        }
        Ok(())
    }
    /// Values at `x` of the analog inputs, those of the bridges first.
    pub(crate) fn probes(&self, c: &Circuit, x: &[f64]) -> Result<Vec<f64>, String> {
        let ports = self
            .insts
            .iter()
            .filter(|i| i.kind != Kind::Bidi)
            .flat_map(|i| i.conns.first())
            .flat_map(|conn| &conn.ports)
            .filter(|p| matches!(p.ty, Pt::V | Pt::Vd | Pt::I | Pt::Id | Pt::Vnam));
        let bridges = self.bidi.iter().map(|b| Ok(x[b.node] - x[b.neg]));
        bridges.chain(ports.map(|p| p.analog(c, x))).collect()
    }
    /// Loads the bridges, linearized at the voltages that `limits` allows.
    pub(crate) fn load(
        &self,
        c: &Circuit,
        x: &[f64],
        limits: Option<&mut Limits>,
        y: &mut crate::system::Load,
    ) -> Result<(), String> {
        let mut inputs = Vec::new();
        if let Some(limits) = limits.filter(|_| self.active()) {
            let probes = self.probes(c, x)?;
            limits.inputs.resize(probes.len(), Input::default());
            for (input, v) in limits.inputs.iter_mut().zip(probes) {
                input.follow(v, limits.phase);
            }
            inputs.clone_from(&limits.inputs);
        }
        for (k, bridge) in self.bidi.iter().enumerate() {
            let v = x[bridge.node] - x[bridge.neg];
            let at = inputs.get(k).map_or(v, |input| input.value);
            let (_, i, g) = bridge.trial(c.time, at);
            let i = i + g * (v - at);
            y.f[bridge.node] += i;
            if bridge.neg != 0 {
                y.f[bridge.neg] -= i;
                y.stamp(bridge.neg, bridge.neg, g, 0.);
                y.stamp(bridge.neg, bridge.node, -g, 0.);
                y.stamp(bridge.node, bridge.neg, -g, 0.);
            }
            y.stamp(bridge.node, bridge.node, g, 0.);
        }
        Ok(())
    }
    pub(crate) fn bridge_corner(&self, t: f64) -> f64 {
        self.bidi
            .iter()
            .filter_map(|b| b.corners.iter().copied().find(|&v| v > t))
            .fold(f64::INFINITY, f64::min)
    }
}
#[derive(Clone, Debug)]
pub(super) struct Bidi {
    neg: usize,
    channel: bidi::Channel,
    node: usize,
    digital: usize,
    owner: usize,
    time: f64,
    scaled: f64,
    current: f64,
    input: Dig,
    drive: Dig,
    /// Drive at the end of the present step, where it changes without a change
    /// of the digital input. It is then in force for the whole step.
    ahead: Option<Dig>,
    corners: VecDeque<f64>,
}
impl Bidi {
    fn driven(&self) -> Dig {
        self.ahead.unwrap_or(self.drive)
    }
    /// Notes the state that `after` reaches at the end of a trial step.
    pub(super) fn preview(&mut self, after: Option<&Self>) {
        self.ahead = after.filter(|b| b.input == self.input).map(|b| b.drive);
    }
    /// Level of the output driver, current and conductance at the end of a step.
    pub(super) fn trial(&self, time: f64, v: f64) -> (f64, f64, f64) {
        let dt = (time - self.time).max(0.);
        self.channel
            .trial(dt, self.scaled, self.current, self.driven(), v)
    }
    pub(super) fn commit(&mut self, t: f64, x: &[f64]) {
        (self.scaled, self.current, _) = self.trial(t, x[self.node] - x[self.neg]);
        self.time = t;
        self.ahead = None;
        while self.corners.front().is_some_and(|time| *time <= t) {
            self.corners.pop_front();
        }
    }
    pub(super) fn external(&self, state: &[Memory]) -> Dig {
        state
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != self.owner)
            .flat_map(|(_, m)| &m.outputs)
            .filter(|d| d.node == self.digital)
            .map(|d| if d.inv { d.now.invert() } else { d.now })
            // The bridge takes part with an open output, which leaves an
            // undetermined strength without a state.
            .fold(Dig { s: UNKNOWN, k: HIZ }, combine)
    }
    pub(super) fn preview_mode(&mut self, values: &[Dig]) {
        self.channel.set_mode(values);
    }
    // A slew posts a permanent corner even if the input switches again
    // before completion. Rise and fall durations can differ, so these
    // times need not arrive in chronological order.
    fn schedule(&mut self, when: f64, limits: crate::Limits) -> Result<(), String> {
        let j = self.corners.partition_point(|&t| t < when);
        if self.corners.get(j) != Some(&when) {
            if limits.exceeds(self.corners.len() + 1, 8192) {
                return Err("too many pending bridge breakpoints".into());
            }
            self.corners.insert(j, when);
        }
        Ok(())
    }
    pub(super) fn change(
        &mut self,
        state: &[Memory],
        values: &[Dig],
        time: f64,
        limits: crate::Limits,
    ) -> Result<bool, String> {
        let external = self.external(state);
        let c = &mut self.channel;
        c.set_mode(values);
        // A receiving bridge presents an open analog port. Keep the last
        // transmitted state for the first interval back.
        if c.sensing {
            return Ok(false);
        }
        self.drive = c.input(values, values[self.digital], external);
        if self.input == values[self.digital] {
            return Ok(false);
        }
        self.input = values[self.digital];
        let when = time + 1.0001 * c.duration(self.input.s);
        // During DC iteration the digital input starts at zero before the
        // connected devices post their initial outputs.
        let first = (time == 0.).then(|| 1.0001 * c.duration(ZERO));
        if let Some(t) = first {
            self.schedule(t, limits)?;
        }
        self.schedule(when, limits)?;
        Ok(true)
    }
}

impl Netlist {
    // Stop Newton updates at the nearest change between a limited-current
    // and resistive interval, avoiding oscillation between the two rails.
    pub(crate) fn damping(&self, time: f64, x: &[f64], delta: &[f64]) -> f64 {
        let mut factor = 1_f64;
        for b in &self.bidi {
            let v = x[b.node] - x[b.neg];
            let step = delta[b.node] - delta[b.neg];
            let (_, start, g) = b.trial(time, v);
            if g > 0. || step == 0. || time <= b.time {
                continue;
            }
            // If Newton crosses a clipped segment, land on the conducting
            // interval before recomputing the slope.
            let (_, end, slope) = b.trial(time, v + step);
            if start != end && slope == 0. {
                let middle = 0.5 * (start + end);
                let (mut left, mut right) = (0., 1.);
                for _ in 0..40 {
                    let mid = 0.5 * (left + right);
                    if (b.trial(time, v + step * mid).1 < middle) == (start < end) {
                        left = mid;
                    } else {
                        right = mid;
                    }
                }
                factor = factor.min(right);
            }
        }
        factor
    }
}

#[cfg(test)]
mod limit_tests {
    use super::*;
    use crate::Limits;

    fn bridge() -> Bidi {
        Bidi {
            neg: 0,
            channel: bidi::Channel::standard(5.),
            node: 1,
            digital: 0,
            owner: 0,
            time: 0.,
            scaled: 0.5,
            current: 0.,
            input: Dig::initial(),
            drive: Dig { s: UNKNOWN, k: HIZ },
            ahead: None,
            corners: VecDeque::new(),
        }
    }

    #[test]
    fn pending_bridge_breakpoints_are_capped_only_when_bounded() {
        let mut bounded = bridge();
        for k in 1..=8192 {
            bounded.schedule(k as f64, Limits::Bounded).unwrap();
        }
        assert!(bounded.schedule(9000., Limits::Bounded).is_err());
        // A time already pending is not a new breakpoint.
        bounded.schedule(8192., Limits::Bounded).unwrap();
        let mut open = bridge();
        for k in 1..=20_000 {
            open.schedule(k as f64, Limits::Unbounded).unwrap();
        }
        assert_eq!(open.corners.len(), 20_000);
    }
}
