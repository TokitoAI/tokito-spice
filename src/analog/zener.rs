//! XSPICE zener conductance. The forward and breakdown exponentials
//! meet at a common tangent, or directly at zero for broad knees.
use super::*;
#[derive(Debug)]
pub(crate) struct Zener {
    bv: f64,
    ib: f64,
    scale: f64,
    leakage: f64,
    sat: f64,
    vt: f64,
    pub(super) limit: bool,
}
impl Zener {
    pub(super) fn parse(p: &mut Fields) -> Result<Self, String> {
        let bv = p.scalar("v_breakdown", 0.)?;
        let ib = p.scalar("i_breakdown", 0.02)?;
        let scale = ib * p.scalar("r_breakdown", 1.)?;
        let leakage = p.scalar("i_rev", 1e-6)? / bv;
        let sat = p.scalar("i_sat", 1e-12)?;
        let vt = 0.026 * p.scalar("n_forward", 1.)?;
        if [bv, ib, scale, sat, vt]
            .iter()
            .any(|&x| x <= 0. || !x.is_finite())
            || leakage < 0.
            || !leakage.is_finite()
        {
            return Err("Zener requires positive v_breakdown, i_breakdown, r_breakdown, i_sat and n_forward, and nonnegative i_rev".into());
        }
        Ok(Self {
            bv,
            ib,
            scale,
            leakage,
            sat,
            vt,
            limit: p.flag("limit_switch", false)?,
        })
    }
    pub(super) fn current(&self, v: f64) -> Response {
        let knee = self.vt * (self.vt / 10.).ln();
        let slope = self.sat / 10.;
        let rev = -self.bv + self.scale * (self.ib / self.scale / slope).ln();
        let forward = || {
            (
                self.sat * (v / self.vt).exp_m1(),
                self.sat * (v / self.vt).exp() / self.vt,
            )
        };
        let (i, g) = if rev < knee {
            if v >= knee {
                forward()
            } else {
                let line = |x: f64| slope * (x - knee + self.vt) - self.sat;
                if v >= rev {
                    (line(v), slope)
                } else {
                    let di = self.ib * (-(v + self.bv) / self.scale).exp();
                    (line(rev) + slope * self.scale - di, di / self.scale)
                }
            }
        } else {
            let i0 = self.ib / (self.bv / self.scale).exp_m1();
            let diff = i0 / self.scale - self.sat / self.vt;
            if v >= 0. {
                let (curr, g) = forward();
                (curr + v * diff.max(0.), g + diff.max(0.))
            } else {
                let a = -v / self.scale;
                (
                    -i0 * a.exp_m1() - v * diff.min(0.),
                    i0 * a.exp() / self.scale - diff.min(0.),
                )
            }
        };
        Response::single(i + v * self.leakage, g + self.leakage)
    }
}
