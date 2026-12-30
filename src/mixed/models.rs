//! Digital truth tables and voltage/current controlled clocks.
use super::*;
#[derive(Default, Debug, Clone)]
pub(super) struct Data {
    pub(super) tables: tables::Tables,
    table: Option<std::sync::Arc<[u8]>>,
    arrays: BTreeMap<String, std::sync::Arc<[f64]>>,
}
impl Data {
    pub(super) fn field(&mut self, k: Kind, key: &str, value: &str) -> Result<bool, String> {
        if matches!(k, Kind::Stimulus | Kind::State) {
            if matches!(key, "input_file" | "state_file") {
                return Err("Use Import models to select the digital data file".into());
            }
            if key == "rows" {
                if self.tables.rows.replace(value.into()).is_some() {
                    return Err("Duplicate digital rows".into());
                }
                return Ok(true);
            }
        }
        let lut = matches!(k, Kind::Lut | Kind::Genlut);
        if lut && key == "table_values" {
            if self.table.is_some() {
                return Err("duplicate table_values".into());
            }
            self.table = Some(value.as_bytes().into());
            return Ok(true);
        }
        if !(k == Kind::Osc && matches!(key, "cntl_array" | "freq_array")
            || k == Kind::Pwm && matches!(key, "cntl_array" | "dc_array")
            || lut && matches!(key, "input_load" | "rise_delay" | "fall_delay")
            || k == Kind::Genlut && key == "input_delay")
        {
            return Ok(false);
        }
        let mut a = vec![];
        for item in value
            .strip_prefix('[')
            .and_then(|v| v.strip_suffix(']'))
            .unwrap_or(value)
            .split_whitespace()
        {
            let v = number(item).map_err(|_| format!("bad {key} value {item}"))?;
            a.push(match key {
                "dc_array" if v <= 0. => 0.01,
                "dc_array" if v >= 1. => 0.99,
                "freq_array" if v <= 0. => 1e-16,
                "rise_delay" | "fall_delay" => v.max(1e-12),
                _ => v,
            })
        }
        if a.is_empty()
            || k == Kind::Lut && a.len() != 1
            || self.arrays.insert(key.into(), a.into()).is_some()
        {
            return Err(format!("invalid or repeated {key}"));
        }
        Ok(true)
    }
    pub(super) fn validate(&mut self, k: Kind) -> Result<(), String> {
        if matches!(k, Kind::Osc | Kind::Pwm) {
            let (key, controls, vals) = if k == Kind::Pwm {
                ("dc_array", [-1., 1.], [0.01, 0.99])
            } else {
                ("freq_array", [0., 1.], [1e6, 2e6])
            };
            self.arrays
                .entry("cntl_array".into())
                .or_insert_with(|| controls.into());
            self.arrays.entry(key.into()).or_insert_with(|| vals.into());
            let x = &self.arrays["cntl_array"];
            if x.len() != self.arrays[key].len()
                || x.len() < 2
                || x.windows(2).any(|w| w[0] >= w[1])
            {
                return Err(format!("{key} needs paired values and increasing controls"));
            }
        }
        if matches!(k, Kind::Lut | Kind::Genlut) && self.table.is_none() {
            return Err("missing table_values".into());
        }
        Ok(())
    }
    fn delay(&self, name: &str, j: usize) -> f64 {
        self.arrays
            .get(name)
            .map_or(if name == "input_delay" { 0. } else { 1e-9 }, |v| {
                v[j.min(v.len() - 1)]
            })
    }
}
impl Inst {
    pub(super) fn lookup(&self, values: &[Dig], m: &mut Memory, t: f64) -> Result<(), String> {
        let pins = &self.conns[0].ports;
        m.bits.resize(pins.len(), UNKNOWN);
        let (mut addr, mut valid, mut delay) = (0usize, true, 0f64);
        for (j, p) in pins.iter().enumerate() {
            let bit = p.read(values);
            if bit != m.bits[j] {
                delay = delay.max(self.data.delay("input_delay", j));
                m.bits[j] = bit;
            }
            valid &= bit != UNKNOWN;
            addr |= usize::from(bit == ONE) << j;
        }
        let lut = self.data.table.as_ref().unwrap();
        for (j, d) in m.outputs.iter_mut().enumerate() {
            let index = j
                .checked_mul(1usize << pins.len())
                .and_then(|b| b.checked_add(addr));
            let entry = index.filter(|_| valid).and_then(|i| lut.get(i)).copied();
            let bit = match entry {
                Some(b'0') => Dig { s: ZERO, k: STRONG },
                Some(b'1') => Dig { s: ONE, k: STRONG },
                Some(b'z') if self.kind == Kind::Genlut => Dig { s: UNKNOWN, k: HIZ },
                _ => Dig {
                    s: UNKNOWN,
                    k: if self.kind == Kind::Genlut {
                        UNDET
                    } else {
                        STRONG
                    },
                },
            };
            let rise = bit.s == ONE || bit.s == UNKNOWN && d.target().s == ZERO;
            d.post(
                t,
                bit,
                delay
                    + self
                        .data
                        .delay(if rise { "rise_delay" } else { "fall_delay" }, j),
                false,
            )?;
        }
        Ok(())
    }
    fn timing(&self, c: &Circuit, x: &[f64]) -> Result<(f64, f64), String> {
        let u = self.conns[0].ports[0].analog(c, x)?;
        let a = &self.data.arrays["cntl_array"];
        let f = &self.data.arrays[if self.kind == Kind::Pwm {
            "dc_array"
        } else {
            "freq_array"
        }];
        let j = a.partition_point(|v| *v <= u).clamp(1, a.len() - 1);
        let i = j - 1;
        let value = f[i] + (u - a[i]) * ((f[j] - f[i]) / (a[j] - a[i]));
        if self.kind == Kind::Pwm {
            return Ok((1. / self.p("frequency"), value.clamp(0.01, 0.99)));
        }
        let hz = value;
        if !hz.is_finite() || hz <= 0. {
            return Err(format!("{}: nonpositive d_osc frequency", self.name));
        }
        Ok((1. / hz, self.p("duty_cycle")))
    }
    pub(super) fn clock(
        &self,
        c: &Circuit,
        x: &[f64],
        m: &mut Memory,
        t: f64,
    ) -> Result<(), String> {
        let d = &mut m.outputs[0];
        if t > 0. && !d.queue.is_empty() {
            return Ok(());
        }
        let (period, duty) = self.timing(c, x)?;
        m.period = period;
        m.duty = duty;
        if t == 0. {
            let mut phase = self.p("init_phase") / 360.;
            if self.kind == Kind::Osc && phase >= 1. {
                phase -= 1.
            }
            if phase < 0. {
                phase += 1.;
            }
            let high = 1. - duty - phase < 0. || self.kind == Kind::Osc && 1. - duty - phase == 0.;
            m.last_edge = period * if high { 1. - duty - phase } else { -phase };
            m.clock = u8::from(high);
            // PWM suppresses the DC output unless an edge is scheduled.
            // Its private phase can differ from the undriven node.
            d.now = if self.kind == Kind::Pwm {
                Dig::initial()
            } else {
                Dig {
                    s: m.clock,
                    k: STRONG,
                }
            };
            d.queue.clear();
        }
        let width = period * if m.clock == ONE { duty } else { 1. - duty };
        // The event model predicts an edge after 75% of its half-cycle.
        // rise_delay and fall_delay are accepted but unused by d_osc and d_pwm in 47.
        // At 80% of the current width the event kernel samples the
        // last accepted control, even when no analog knot falls there.
        m.wake = None;
        if width <= 0. || !width.is_finite() || t + width <= t {
            return Err("digital clock period outside time resolution".into());
        }
        if t >= m.last_edge + 0.75 * width {
            let due = (m.last_edge + width).max(t);
            if !due.is_finite() {
                return Err("digital oscillator period out of range".into());
            }
            m.last_edge = due;
            if t == 0. {
                // The DC event posts its predicted state immediately.
                m.clock = not(m.clock);
                d.now = Dig {
                    s: m.clock,
                    k: STRONG,
                };
                let next = period * if m.clock == ONE { duty } else { 1. - duty };
                m.wake = Some((due + 0.8 * next, due + next));
            } else {
                d.queue.push_back((
                    due,
                    Dig {
                        s: not(m.clock),
                        k: STRONG,
                    },
                ));
            }
        } else {
            m.wake = Some((m.last_edge + 0.8 * width, m.last_edge + width));
        }
        Ok(())
    }
}
impl Events {
    // A fast change of the control can move a predicted edge behind
    // the trial point. Re-evaluate inside that interval before accepting.
    pub(crate) fn clock_retry(
        &self,
        c: &Circuit,
        x: &[f64],
        start: f64,
        end: f64,
        min: f64,
    ) -> Result<Option<f64>, String> {
        let mut stop = end;
        for (i, m) in c.mixed.insts.iter().zip(&self.state) {
            if !matches!(i.kind, Kind::Osc | Kind::Pwm)
                || !m.outputs[0].queue.is_empty()
                || m.wake.is_some_and(|w| w.0 <= end)
            {
                continue;
            }
            let (period, duty) = i.timing(c, x)?;
            let width = period * if m.clock == ONE { duty } else { 1. - duty };
            let edge = m.last_edge + width;
            if end >= edge {
                let early = m.last_edge + 0.8 * width;
                let retry = if early > start + min {
                    early
                } else {
                    0.5 * (start + edge)
                };
                if retry > start + min && retry < stop - min {
                    stop = retry;
                }
            }
        }
        Ok((stop < end).then_some(stop - start))
    }
}
