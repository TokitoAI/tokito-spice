//! Homogeneous semiconductor properties used by CIDER. Lengths are in
//! centimetres, energies in eV, mobilities in cm²/(V s). Array entries
//! are ordered by carrier (electron, hole), or by dopant (donor, acceptor).
use super::num;
use std::collections::BTreeMap;

pub(super) const VACUUM: f64 = 8.854e-14;
const STATES: f64 = 2.509e19;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Law {
    Ct,
    Sg,
    Ga,
}

#[derive(Debug, PartialEq)]
pub(super) struct Medium {
    pub eps: f64,
    pub affinity: f64,
    pub gaas: bool,
    gap: f64,
    alpha: f64,
    beta: f64,
    states: [f64; 2],
    pub narrowing: [f64; 2],
    pub ref_bgn: [f64; 2],
    pub lifetime: [f64; 2],
    pub ref_srh: [f64; 2],
    pub auger: [f64; 2],
}

impl Medium {
    pub fn new(gaas: bool) -> Self {
        Self {
            gaas,
            eps: VACUUM * if gaas { 10.9 } else { 11.7 },
            affinity: if gaas { 4.07 } else { 4.05 },
            gap: if gaas { 1.43 } else { 1.1245 },
            alpha: if gaas { 5.405e-4 } else { 4.73e-4 },
            beta: if gaas { 204. } else { 636. },
            states: if gaas {
                [0.0705f64, 0.427].map(|m| STATES * m.powf(1.5))
            } else {
                [0.; 2]
            },
            narrowing: [0.012, 0.0097],
            ref_bgn: [1e18, 1e17],
            lifetime: if gaas { [1e-7; 2] } else { [3e-5, 1e-5] },
            ref_srh: if gaas { [5e16; 2] } else { [1e17; 2] },
            auger: if gaas {
                [2.8e-31, 9.9e-32]
            } else {
                [1.8e-31, 8.3e-32]
            },
        }
    }
    pub fn read(&mut self, args: &mut BTreeMap<&str, &str>) -> Result<(), String> {
        // Remove only the first alias. The caller rejects remaining keys,
        // including duplicate parameters supplied under a different name.
        let mut take = |keys: &str, x: f64| {
            keys.split_ascii_whitespace()
                .find_map(|k| args.remove(k))
                .map_or(Ok(x), num)
        };
        self.eps = take("epsilon permittivity", self.eps)?;
        if self.eps > 0.1 {
            self.eps *= VACUUM;
        }
        self.affinity = take("affinity", self.affinity)?;
        self.gap = take("eg eg0 eg300", self.gap)?;
        self.alpha = take("deg.dt egalpha", self.alpha)?;
        self.beta = take("eg.tref egbeta", self.beta)?;
        self.states = [
            take("nc nc0 nc300", self.states[0])?,
            take("nv nv0 nv300", self.states[1])?,
        ];
        self.lifetime = [
            take("tn tn0 taun0", self.lifetime[0])?,
            take("tp tp0 taup0", self.lifetime[1])?,
        ];
        self.ref_srh = [
            take("nsrhn srh.nref", self.ref_srh[0])?,
            take("nsrhp srh.pref", self.ref_srh[1])?,
        ];
        self.auger = [
            take("cn cnaug augn", self.auger[0])?,
            take("cp cpaug augp", self.auger[1])?,
        ];
        let scale = take("deg.dc", f64::NAN)?;
        if scale.is_finite() {
            self.narrowing = [scale; 2];
        }
        let reference = take("nbgn eg.cref", f64::NAN)?;
        if reference.is_finite() {
            self.ref_bgn = [reference; 2];
        }
        self.narrowing = [
            take("deg.dn", self.narrowing[0])?,
            take("deg.dp", self.narrowing[1])?,
        ];
        self.ref_bgn = [
            take("nbgnn eg.nref", self.ref_bgn[0])?,
            take("nbgnp eg.pref", self.ref_bgn[1])?,
        ];
        if self.eps <= 0.
            || self.gap <= 0.
            || self.beta < 0.
            || self
                .ref_bgn
                .into_iter()
                .chain(self.ref_srh)
                .chain(self.lifetime)
                .any(|v| v <= 0.)
            || self.auger.into_iter().chain(self.states).any(|v| v < 0.)
        {
            return Err("CIDER invalid semiconductor properties".into());
        }
        Ok(())
    }
    fn si_mass(t: f64) -> [f64; 2] {
        [
            1.039 + 5.477e-4 * t - 2.326e-7 * t * t,
            0.262 * (0.259 * t).ln(),
        ]
    }
    // CIDER scales the solver with silicon even for a different bulk material.
    pub fn normalization(t: f64) -> f64 {
        let [n, p] = Self::si_mass(t);
        STATES * (t / 300.).powf(1.5) * (n * p).powf(0.75)
    }
    // Varshni shift from the specified nominal temperature. Explicit
    // densities of states stay fixed. Otherwise silicon uses fitted masses.
    pub fn bands(&self, t: f64, nominal: f64) -> (f64, [f64; 2]) {
        let shift = |x: f64| self.alpha * x * x / (x + self.beta);
        let mut mass = Self::si_mass(t);
        for (m, n) in mass.iter_mut().zip(self.states) {
            if n > 0. {
                *m = (n / STATES).powf(2. / 3.) * nominal / t;
            }
        }
        (self.gap + shift(nominal) - shift(t), mass)
    }
}

#[derive(Debug)]
pub(super) struct Transport {
    law: [Law; 2],
    // Low mobility, range, reference concentration, exponent.
    scatter: [[f64; 4]; 2],
    velocities: [[f64; 2]; 2],
}
impl Transport {
    pub fn new(gaas: bool, law: [Option<Law>; 2], temp: Option<f64>) -> Self {
        let mut scatter = if gaas {
            [[50., 4950., 1e17, 1.], [40., 360., 1e17, 1.]]
        } else {
            [[88., 1252., 1.26e17, 0.88], [130., 370., 8e17, 1.25]]
        };
        let mut velocities = if gaas {
            [[7.7e6, 2.31e7]; 2]
        } else {
            [[1.38e7, 4.9e6], [9e6, 2.928e6]]
        };
        if let Some(t) = temp {
            let r = t / 300.;
            for (j, [lo, span, n, p]) in scatter.iter_mut().enumerate() {
                *lo *= r.powf(-0.57);
                *span *= r.powf([-2.33, -2.23][j]);
                *n *= r.powf(2.4);
                *p *= r.powf(-0.146);
                let factor = ([175., 312.][j] / t).tanh().sqrt();
                velocities[j] = velocities[j].map(|v| v * factor);
            }
        }
        let default = if gaas { Law::Ga } else { Law::Ct };
        Self {
            law: law.map(|v| v.unwrap_or(default)),
            scatter,
            velocities,
        }
    }
    pub fn mobility(&self, c: f64) -> [f64; 2] {
        self.scatter.map(|[lo, span, n, p]| {
            if self.law[0] == Law::Sg {
                let hi = lo + span;
                let range = (hi / lo).powf(1. / p) - 1.;
                hi / (1. + c / (n + c / range)).powf(p)
            } else {
                lo + span / (1. + (c / n).powf(p))
            }
        })
    }
    // Return mu(E)/mu(0) and its logarithmic derivative with respect to
    // the signed potential drop in units of the thermal voltage.
    pub fn field(&self, j: usize, drift: f64, z: f64) -> (f64, f64) {
        let [sat, warm] = self.velocities[j];
        let slope = drift / sat;
        let r = slope * z;
        match self.law[1] {
            Law::Ga => {
                // Transferred electrons populate a slower valley at high
                // field. Beyond the velocity peak dv/dE may be negative.
                let u = drift / warm;
                let x = u * z.abs();
                let k = sat / warm;
                let x3 = x * x * x;
                let a = 1. + k * x3;
                let b = 1. + x * x3;
                (a / b, z.signum() * u * (3. * k * x * x / a - 4. * x3 / b))
            }
            Law::Sg => {
                let a = drift / warm;
                let x = a * z.abs();
                let h = x / (x + [8.8, 1.6][j]);
                let inv = 1. / (1. + x * h + r * r);
                (
                    inv.sqrt(),
                    -inv * (slope * r + 0.5 * a * z.signum() * h * (2. - h)),
                )
            }
            Law::Ct if j == 1 => {
                let w = 1. / (1. + r.abs());
                (w, -r.signum() * slope * w)
            }
            Law::Ct => {
                let w = 1. / (1. + r * r);
                (w.sqrt(), -r * slope * w)
            }
        }
    }
}

// Polysilicon has the silicon band structure. A grain-boundary
// mobility reduction applies to both limits of each scattering law,
// before velocity saturation. The interface belongs to neither edge.
#[derive(Debug)]
pub(super) struct Layers {
    limits: crate::Limits,
    domains: BTreeMap<usize, (usize, f64, f64)>,
    materials: BTreeMap<usize, (Medium, bool)>,
    laws: BTreeMap<usize, [Option<Law>; 2]>,
}
impl Layers {
    pub fn new(limits: crate::Limits) -> Self {
        Self {
            limits,
            domains: BTreeMap::new(),
            materials: BTreeMap::new(),
            laws: BTreeMap::new(),
        }
    }
    fn id(&self, x: f64) -> Result<usize, String> {
        super::whole(x, self.limits).ok_or_else(|| "CIDER invalid material or domain number".into())
    }
    pub fn domain(&mut self, n: f64, m: f64, lo: f64, hi: f64) -> Result<(), String> {
        let (n, m) = (self.id(n)?, self.id(m)?);
        if lo >= hi || self.domains.insert(n, (m, lo, hi)).is_some() {
            return Err("CIDER duplicate or empty domain".into());
        }
        Ok(())
    }
    pub fn material(&mut self, n: f64, m: Medium, poly: bool) -> Result<(), String> {
        let n = self.id(n)?;
        if self.materials.insert(n, (m, poly)).is_some() {
            return Err("CIDER duplicate material".into());
        }
        Ok(())
    }
    pub fn law(&mut self, n: f64) -> Result<&mut [Option<Law>; 2], String> {
        let id = self.id(n)?;
        Ok(self.laws.entry(id).or_default())
    }
    pub fn assign(mut self, s: &mut super::Spec) -> Result<(), String> {
        let fail="CIDER domains must reference defined materials and cover every mesh interval exactly once";
        if self.laws.keys().any(|k| !self.materials.contains_key(k)) || self.domains.is_empty() {
            return Err(fail.into());
        }
        let index = |x: f64| {
            s.points
                .iter()
                .position(|&a| (a - x).abs() <= 32. * f64::EPSILON * x.abs().max(1.))
                .ok_or(fail)
        };
        let mut cells = super::filled(s.points.len() - 1, None)?;
        let mut common = None;
        for &(id, lo, hi) in self.domains.values() {
            let left = if lo.is_finite() { index(lo)? } else { 0 };
            let right = if hi.is_finite() {
                index(hi)?
            } else {
                cells.len()
            };
            if left >= right {
                return Err(fail.into());
            }
            let (medium, poly) = self.materials.get(&id).ok_or(fail)?;
            let law = self.laws.get(&id).copied().unwrap_or_default();
            let default = if medium.gaas { Law::Ga } else { Law::Ct };
            let law = law.map(|x| Some(x.unwrap_or(default)));
            if common.is_some_and(|known| known != (medium, law)) {
                return Err("CIDER heterojunctions and different transport laws across domains are unsupported".into());
            }
            common = Some((medium, law));
            for cell in &mut cells[left..right] {
                if cell.replace(*poly).is_some() {
                    return Err(fail.into());
                }
            }
        }
        s.poly = cells
            .into_iter()
            .collect::<Option<Vec<bool>>>()
            .ok_or(fail)?;
        s.law = common.ok_or(fail)?.1;
        let first = self.domains.values().next().ok_or(fail)?.0;
        s.medium = self.materials.remove(&first).ok_or(fail)?.0;
        Ok(())
    }
}
