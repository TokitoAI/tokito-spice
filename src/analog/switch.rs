//! XSPICE conductance ports. ASWITCH extrapolates unless LIMIT is set.
//! PSWITCH includes the input shunt and joins the log end values with
//! zero slope at both ends (also for a decreasing control voltage).
use super::*;

#[derive(Debug)]
pub(crate) struct Switch {
    off: f64,
    on: f64,
    roff: f64,
    ron: f64,
    log: bool,
    limit: bool,
    shunt: Option<f64>,
}
impl Switch {
    pub(super) fn parse(p: &mut Fields, ps: bool) -> Result<Self, String> {
        let mut off = p.scalar("cntl_off", 0.)?;
        let mut on = p.scalar("cntl_on", 1.)?;
        if (on - off).abs() < 1e-12 {
            if !ps {
                return Err("aswitch needs distinct control thresholds".into());
            }
            on += 0.001;
            off -= 0.001;
        }
        let ron = p.scalar("r_on", 1.)?.max(1e-3);
        let mut roff = p.scalar("r_off", 1e12)?;
        let shunt = if ps {
            roff = roff.min(1e12);
            let r = p.scalar("r_cntl_in", 1e12)?;
            if r <= 0. {
                return Err("r_cntl_in must be positive".into());
            }
            Some(r.recip())
        } else {
            None
        };
        if roff <= 0. || off == on {
            return Err("Invalid switch resistance or control interval".into());
        }
        Ok(Self {
            off,
            on,
            ron,
            roff,
            shunt,
            log: p.flag("log", true)?,
            limit: ps || p.flag("limit", false)?,
        })
    }
    pub(super) fn ports(
        &self,
        t: &[String],
        host: &mut dyn mixed::Host,
    ) -> Result<Vec<mixed::ConnData>, String> {
        let mut names = t.to_vec();
        let ps = self.shunt.is_some();
        let mut idx = 1;
        if ps && !names[idx].starts_with('%') {
            names.insert(idx, "%gd".into())
        }
        let count = match names[idx].as_str() {
            "%gd" if ps => {
                names[idx] = "%vd".into();
                3
            }
            "%g" if ps => {
                names[idx] = "%v".into();
                2
            }
            _ if ps => return Err("pswitch control needs a conductance port".into()),
            "%vd" | "%id" => 3,
            a if a.starts_with('%') => 2,
            _ => 1,
        };
        idx += count;
        if idx + 3 == names.len() {
            names.insert(idx, "%gd".into())
        }
        if names.get(idx).map(String::as_str) != Some("%gd") {
            return Err("Switch needs a differential conductance output".into());
        }
        names[idx] = "%id".into();
        mixed::analog_ports(&names, host, false, 1, true)
    }
    pub(super) fn current(&self, u: f64, v: f64) -> Response {
        let span = self.on - self.off;
        let t = (u - self.off) / span;
        let ps = self.shunt.is_some();
        let (r, deriv) = if ps && !(0.0..=1.).contains(&t) {
            (if t < 0. { self.roff } else { self.ron }, 0.)
        } else if self.log {
            let ratio = self.ron.ln() - self.roff.ln();
            let (w, scale) = if ps {
                (t * t * (3. - 2. * t), 6. * t * (1. - t))
            } else {
                (t, 1.)
            };
            let r = (self.roff.ln() + ratio * w).exp();
            (r, ratio * scale / span)
        } else {
            let r = self.roff * (1. - t) + self.ron * t;
            (r, (self.ron - self.roff) / span)
        };
        let limited = if self.limit {
            r.max(self.ron).min(self.roff)
        } else {
            r.max(1e-9)
        };
        let slope = if self.log { deriv } else { deriv / limited };
        let value = v / limited;
        Response {
            value,
            grad: vec![-slope * value, limited.recip()],
            states: vec![],
        }
    }
    pub(super) fn load_control(&self, y: &mut Load, p: &PortSpec, x: &[f64]) {
        if let Some(g) = self.shunt {
            let (a, b) = (p.node, p.neg);
            let i = (x[a] - x[b]) * g;
            y.f[a] += i;
            y.f[b] -= i;
            for (row, s) in [(a, g), (b, -g)] {
                y.stamp(row, a, s, 0.);
                y.stamp(row, b, -s, 0.);
            }
        }
    }
}
