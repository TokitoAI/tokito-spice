//! Explicit XSPICE bidirectional bridges. A digital port drives the
//! sensed state and, in duplex mode, probes the other drivers on its net.
use super::*;
pub(super) fn params() -> Vec<ParamSpec> {
    let mode = |name, def| ParamSpec {
        name,
        ty: Ty::Int,
        def,
        lo: Some(0.),
        hi: Some(2.),
    };
    let r = |name, def| real(name, def, Some(1e-6));
    vec![
        mode("direction", 2.),
        mode("smooth", 0.),
        mode("strength", 0.),
        real("input_load", 1e-12, None),
        real("in_low", 0.1, None),
        real("in_high", 0.9, None),
        real("out_low", 0., None),
        real("out_high", 3.3, None),
        real("drive_low", 0.02, Some(0.)),
        real("drive_high", 0.02, Some(0.)),
        r("r_stl", 20.),
        r("r_sth", 20.),
        r("r_low", 1e4),
        r("r_high", 1e4),
        real("t_rise", 1e-9, DELAY),
        real("t_fall", 1e-9, DELAY),
        real("rise_delay", 1e-9, DELAY),
        real("fall_delay", 1e-9, DELAY),
    ]
}
fn direction(mode: u8, control: Option<&PortSpec>, values: &[Dig]) -> u8 {
    if mode != UNKNOWN {
        mode
    } else {
        control.map_or(UNKNOWN, |p| p.read(values))
    }
}
impl Inst {
    pub(super) fn sense_bridge(
        &self,
        values: &[Dig],
        m: &mut Memory,
        x: &[f64],
        t: f64,
    ) -> Result<(), String> {
        let lo = self.p("in_low");
        let hi = self.p("in_high");
        m.bits.resize(m.outputs.len(), UNKNOWN);
        for (j, p) in self.conns[0].ports.iter().enumerate() {
            let v = x[p.node] - x[p.neg];
            m.bits[j] = if v > hi.max(lo) {
                ONE
            } else if v < hi.min(lo) {
                ZERO
            } else if lo > hi {
                m.bits[j]
            } else {
                UNKNOWN
            };
        }
        self.bridge_outputs(values, m, t)
    }
    pub(super) fn bridge_outputs(
        &self,
        values: &[Dig],
        m: &mut Memory,
        t: f64,
    ) -> Result<(), String> {
        let rise = self.p("rise_delay");
        let fall = self.p("fall_delay");
        for (j, d) in m.outputs.iter_mut().enumerate() {
            let mode = direction(
                self.p("direction") as u8,
                self.conns[2].ports.get(j),
                values,
            );
            let (s, k, delay) = if mode == ZERO {
                (UNKNOWN, HIZ, rise.max(fall))
            } else {
                let s = m.bits[j];
                (
                    s,
                    self.p("strength") as u8,
                    match s {
                        ONE => rise,
                        ZERO => fall,
                        _ => rise.min(fall),
                    },
                )
            };
            d.post(t, Dig { s, k }, delay, false)?;
        }
        Ok(())
    }
}
#[derive(Clone, Debug)]
pub(super) struct Channel {
    mode: u8,
    pub(super) sensing: bool,
    dir: Option<PortSpec>,
    invert: bool,
    smooth: u8,
    rails: [f64; 2],
    strong: [f64; 2],
    weak: [f64; 2],
    drive: [f64; 2],
    slew: [f64; 2],
}
impl Channel {
    pub(super) fn new(i: &Inst, j: usize) -> Self {
        let pair = |a, b| [i.p(a), i.p(b)];
        Self {
            sensing: false,
            mode: i.p("direction") as u8,
            dir: i.conns[2].ports.get(j).cloned(),
            invert: i.conns[1].ports[j].inv,
            smooth: i.p("smooth") as u8,
            rails: pair("out_low", "out_high"),
            strong: pair("r_stl", "r_sth"),
            weak: pair("r_low", "r_high"),
            drive: pair("drive_low", "drive_high"),
            slew: pair("t_fall", "t_rise"),
        }
    }
    /// The bridge that ngspice adds between an analog and a digital node.
    pub(super) fn standard(high: f64) -> Self {
        Self {
            sensing: false,
            mode: UNKNOWN,
            dir: None,
            invert: false,
            smooth: 0,
            rails: [0., high],
            strong: [20.; 2],
            weak: [1e4; 2],
            drive: [0.02; 2],
            slew: [1e-9; 2],
        }
    }
    pub(super) fn set_mode(&mut self, values: &[Dig]) {
        self.sensing = direction(self.mode, self.dir.as_ref(), values) == ONE;
    }
    pub(super) fn input(&self, values: &[Dig], net: Dig, external: Dig) -> Dig {
        let data = match direction(self.mode, self.dir.as_ref(), values) {
            ONE => Dig { s: UNKNOWN, k: HIZ },
            ZERO => net,
            _ => external,
        };
        if self.invert {
            data.invert()
        } else {
            data
        }
    }
    pub(super) fn duration(&self, s: u8) -> f64 {
        if s == UNKNOWN {
            self.slew[0].min(self.slew[1])
        } else {
            self.slew[s as usize]
        }
    }
    pub(super) fn trial(
        &self,
        dt: f64,
        level: f64,
        current: f64,
        d: Dig,
        v: f64,
    ) -> (f64, f64, f64) {
        if self.sensing {
            return (0.5, 0., 0.);
        }
        let [lo, hi] = self.rails;
        let [sink, source] = self.drive;
        let [fall, rise] = self.slew;
        let strong = d.k == STRONG;
        let [rl, rh] = if strong { self.strong } else { self.weak };
        let aim = match d.s {
            ZERO => 0.,
            ONE => 1.,
            _ if !strong => rl / (rl + rh),
            _ if source > sink => 1.,
            _ => 0.5,
        };
        let next = if d.k == HIZ {
            0.5
        } else {
            level + (aim - level).clamp(-dt / fall, dt / rise)
        };
        let smooth = |z: f64| {
            if z < 0.5 {
                2. * z * z
            } else {
                1. - 2. * (1. - z).powi(2)
            }
        };
        let alpha = if self.smooth > 0 { smooth(next) } else { next };
        let voc = lo + (hi - lo) * alpha;
        let mut g = match d.s {
            ZERO => 1. / rl,
            ONE => 1. / rh,
            _ => 1. / rl + 1. / rh,
        };
        let mut aim = (v - voc) * g;
        let span = if d.k == HIZ {
            g = 0.;
            aim = 0.;
            source.max(sink)
        } else if strong {
            let cutoff = |x: f64| {
                let r = x.clamp(0., 1.);
                if self.smooth > 1 {
                    smooth(r)
                } else {
                    r
                }
            };
            let target = aim.clamp(
                -source * cutoff((alpha - 0.3) / 0.7),
                sink * cutoff((0.7 - alpha) / 0.7),
            );
            if aim != target {
                g = 0.;
            }
            aim = target;
            source + sink
        } else {
            match d.s {
                ZERO if v < voc => {
                    aim = 0.;
                    g = 0.;
                }
                ONE if v > voc => {
                    aim = 0.;
                    g = 0.;
                }
                UNKNOWN if v < lo => {
                    g = 1. / rh;
                    aim = (v - hi) * g;
                }
                UNKNOWN if v >= hi => {
                    g = 1. / rl;
                    aim = (v - lo) * g;
                }
                _ => {}
            }
            (hi / rh + lo / rl).abs()
        };
        let limit = if aim > current { rise } else { fall };
        let step = dt * span / limit;
        // ngspice keeps the slope of the target while the current ramps.
        (next, current + (aim - current).clamp(-step, step), g)
    }
}
