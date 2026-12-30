//! Channel noise evaluated at the same two surface potentials and effective
//! channel length as the bias current. SI units throughout.
use super::super::GateNoise;
use super::{HiSim, Src, KB, QE};

pub(super) struct Channel {
    pub start: f64,
    pub potential: f64,
    pub length: f64,
    pub oxide: f64,
    pub drop: f64,
    pub flux: f64,
    pub low: f64,
    pub mobility: f64,
    pub alpha: f64,
    pub sheet: f64,
    pub field: f64,
}

impl Channel {
    pub fn stamp(
        &self,
        m: &HiSim,
        nodes: [usize; 3],
        bias: [f64; 4],
        sources: &mut Vec<Src>,
        gate: Option<&mut Option<GateNoise>>,
    ) {
        let [drain, source, g] = nodes;
        let [ds, id, cgs, fraction] = bias;
        let area = self.length * m.width;
        if m.flicker > 0. {
            // Integrate the trap number and correlated mobility fluctuation
            // terms over a linear interpolation of the carrier density.
            let offset = (self.oxide + self.start / self.potential + m.interface) * m.vt;
            let a = (self.start + offset) / QE;
            let b = (2. * self.sheet * m.length / self.length - self.start + offset) / QE;
            let u = m.scattering * self.field * self.mobility;
            let logmean = if a == b {
                1. / a
            } else {
                ((b - a) / a).ln_1p() / (b - a)
            };
            let psd = m.m * id.powi(2) * m.flicker * m.vt / area
                * (1. / (a * b) + u * (2. * logmean + u));
            sources.push(Src {
                p: drain,
                q: source,
                white: 0.,
                flick: Some((psd, m.exponent)),
            });
        }
        if !m.thermal {
            return;
        }
        // The drain endpoint has its own high-field mobility. Integrate
        // the quadratic noise weighting in the local mobility ratio.
        let field = self.drop / self.length;
        let speed = self.low * field
            / if m.hv1.is_some() || m.hv2.is_some() {
                1e7
            } else {
                1e5
            };
        let factor = if m.power == 1. || m.power == 2. {
            speed.powf(m.power)
        } else {
            speed * field.powf(m.power - 1.)
        };
        let end = self.low / (1. + factor).powf(1. / m.power);
        let r = end / self.mobility;
        let a = self.alpha;
        let gamma = ((1. + 3. * a + 6. * a * a) * r * r
            + (3. + 4. * a + 3. * a * a) * r
            + 6.
            + 3. * a
            + a * a)
            * 4.
            / (15. * (1. + a) * (1. + r).powi(2));
        let conductance = m.width / self.length * self.mobility * self.oxide;
        let v = self.start / self.oxide;
        let white = 4. * KB * m.temp * m.m * conductance * v * gamma;
        sources.insert(
            0,
            Src {
                p: drain,
                q: source,
                white,
                flick: None,
            },
        );
        if !m.induced || self.start < 1e-10 || -cgs <= 1e-6 * self.oxide * m.width * m.length {
            return;
        }
        let smooth = |x: f64| 0.5 * (x + x.hypot(2e-3));
        let x = smooth(v * v);
        let y = smooth(v * v - 2. * self.flux / self.oxide);
        if x - y < 1e-10 {
            return;
        }
        let w = y.sqrt();
        let sum = v + w;
        let moment = 4. * (x * x + y * y) + 42. * x * y + 20. * v * w * (x + y);
        let corr = 15f64.sqrt() * (x - y) * (x + y + 4. * v * w)
            / (6. * sum * (gamma * sum * v * moment).sqrt());
        let inv = self.low / self.mobility;
        let correction = if ds > 1e-10 {
            inv + 2. / 3. * (self.low / end - inv) * (x + y + v * w) / (ds * sum)
        } else {
            self.low / end
        };
        let density = (m.m * 16. / 135. * QE * m.vt * cgs * cgs / conductance * moment
            / sum.powi(5)
            * correction)
            .max(0.);
        if m.hv1.is_some() || m.hv2.is_some() {
            // HiSIM-HV refers this contribution to the drain, in Hz.
            sources.push(Src {
                p: drain,
                q: source,
                white: 0.,
                flick: Some((density * corr * corr, -2.)),
            });
        } else if let Some(out) = gate {
            *out = Some(GateNoise {
                gate: g,
                density,
                correlation: corr,
                partition: fraction,
            });
        }
    }
}
