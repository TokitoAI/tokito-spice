//! Four-port XSPICE current-limited driver. The return current goes to
//! the positive or negative supply according to the direction of flow.
use super::*;
#[derive(Debug)]
pub(crate) struct Driver {
    gain: f64,
    offset: f64,
    rs: f64,
    rk: f64,
    is: f64,
    ik: f64,
    vs: f64,
    ws: f64,
    wk: f64,
    domain: f64,
}
impl Driver {
    pub(super) fn parse(p: &mut Fields) -> Result<Self, String> {
        let d = Self {
            gain: p.scalar("gain", 1.)?,
            offset: p.scalar("in_offset", 0.)?,
            rs: p.scalar("r_out_source", 1.)?,
            rk: p.scalar("r_out_sink", 1.)?,
            is: p.scalar("i_limit_source", 0.01)?,
            ik: p.scalar("i_limit_sink", 0.01)?,
            vs: p.scalar("v_pwr_range", 1e-6)?,
            ws: p.scalar("i_source_range", 1e-9)?,
            wk: p.scalar("i_sink_range", 1e-9)?,
            domain: p.scalar("r_out_domain", 1e-9)?,
        };
        if d.rs <= 0.
            || d.rk <= 0.
            || d.is <= 0.
            || d.ik <= 0.
            || d.vs < 0.
            || d.ws < 0.
            || d.wk < 0.
            || d.domain < 0.
        {
            return Err("Invalid ilimit resistances, limits or smoothing ranges".into());
        }
        Ok(d)
    }
    pub(super) fn ports(
        t: &[String],
        host: &mut dyn mixed::Host,
    ) -> Result<Vec<mixed::ConnData>, String> {
        let mut names = vec![t[0].clone()];
        let mut words = t[1..t.len() - 1].iter().peekable();
        let mut omitted = [false; 4];
        for (i, null) in omitted.iter_mut().enumerate() {
            let spec = words.next_if(|s| s.starts_with('%')).map(String::as_str);
            let ty = match (i, spec) {
                (0, t) => t.unwrap_or("%v"),
                (1 | 2, Some("%gd")) => "%vd",
                (1 | 2, None | Some("%g")) => "%v",
                (3, None | Some("%g")) => "%i",
                (3, Some("%gd")) => "%id",
                _ => return Err("ilimit requires conductance supply and output ports".into()),
            };
            names.push(ty.to_string());
            if matches!(i, 1 | 2) && words.next_if(|s| s.as_str() == "null").is_some() {
                *null = true;
                names.push("0".into());
                if ty == "%vd" {
                    names.push("0".into())
                }
            } else {
                for _ in 0..if matches!(ty, "%id" | "%vd") { 2 } else { 1 } {
                    names.push(words.next().ok_or("Missing ilimit terminal")?.clone());
                }
            }
        }
        if words.next().is_some() {
            return Err("Extra ilimit ports".into());
        }
        names.push(t.last().unwrap().clone());
        let mut ports = mixed::analog_ports(&names, host, false, 3, true)?;
        for (port, null) in ports.iter_mut().zip(omitted) {
            port.ports[0].inv = null;
        }
        Ok(ports)
    }
    pub(super) fn current(&self, ports: &[PortSpec], x: &[f64]) -> Response {
        let read = |i: usize, default: f64| {
            let p = &ports[i];
            if p.inv {
                default
            } else {
                x[p.node] - x[p.neg]
            }
        };
        let vin = (read(0, 0.) + self.offset) * self.gain;
        let hi = read(1, 1e6);
        let lo = read(2, -1e6);
        let width = self.vs.min(((hi - lo) / 2.).max(0.));
        let (eq, slope) = Limits { lo, hi, width }.apply(vin);
        let upper = if vin >= hi - width { 1. - slope } else { 0. };
        let delta = eq - read(3, 0.);
        // Two quadratic arcs join the sink and source resistance plateaus.
        let (r, dr) = if delta >= self.domain {
            (self.rs, 0.)
        } else if delta <= -self.domain {
            (self.rk, 0.)
        } else {
            let f = 1. - delta.abs() / self.domain;
            let diff = self.rs - self.rk;
            (
                if delta > 0. {
                    self.rs - 0.5 * diff * f * f
                } else {
                    self.rk + 0.5 * diff * f * f
                },
                diff * f / self.domain,
            )
        };
        let raw = delta / r;
        let (i, s) = if raw >= 0. {
            join(raw, self.is, self.is, self.ws, 1., 0.)
        } else {
            join(raw, -self.ik, -self.ik, self.wk, 0., 1.)
        };
        let g = -s * (1. - raw * dr) / r;
        Response {
            value: -i,
            grad: vec![
                g * slope * self.gain,
                g * upper,
                g * (1. - slope - upper),
                -g,
            ],
            states: vec![],
        }
    }
    pub(super) fn supplies(&self, y: &mut Load, p: &[PortSpec], r: &Response) {
        let i = -r.value;
        let (rail, w) = if i >= 0. { (1, self.ws) } else { (2, self.wk) };
        let supply = &p[rail];
        if supply.inv {
            return;
        }
        let (v, s) = if i.abs() < 2. * w {
            let (a, b) = join(i.abs(), w, 0., w, 0., 1.);
            (a * i.signum(), b)
        } else {
            (i, 1.)
        };
        for (row, k) in [(supply.node, 1.), (supply.neg, -1.)] {
            y.f[row] += k * v;
            for (port, g) in p.iter().zip(&r.grad) {
                y.stamp(row, port.node, -k * s * g, 0.);
                y.stamp(row, port.neg, k * s * g, 0.);
            }
        }
    }
}
