//! Differential transmission lines. Port order runs around the perimeter,
//! so XOR 1 changes ends and XOR 3 exchanges conductors at the same end.
use super::*;
use crate::matrix::Z;
use std::f64::consts::{E, LN_10, PI, TAU};
const LIGHT: f64 = 299792458.;
const FREE: f64 = 120. * PI;

// ngspice 47 CPMLIN evaluates its unparenthesized square macro on er-1
// as er - 1*er - 1. Only the four macro sites share this behavior.
// Keep explicit powers of (er-1) elsewhere in the dispersion equations.
const NG47_CPMLIN_ER_SQUARE: f64 = -1.;

#[derive(Clone, Copy, Debug)]
struct Mode {
    z: f64,
    er: f64,
    alpha: f64,
}
#[derive(Debug)]
struct Line {
    len: f64,
    n: usize,
    strip: Option<Strip>,
    modes: [Mode; 2],
    delay: f64,
}
#[derive(Clone, Debug)]
pub(crate) struct Branch {
    line: Arc<Line>,
    nodes: Arc<[(usize, usize)]>,
    i: usize,
}

pub(super) fn ports(
    t: &[String],
    host: &mut dyn mixed::Host,
    a: &Branch,
) -> Result<Vec<(usize, Block)>, String> {
    let mut words = &t[1..t.len() - 1];
    let mut inputs = Vec::new();
    let mut nodes = Vec::new();
    let mut ids = Vec::new();
    for i in 0..a.line.n {
        let (p, n) = magnetic::terminals(&mut words, host, "h", false)?;
        let k = host.source(b'v', format!("v{}#rf{i}", t[0]), p, n);
        ids.push(k);
        nodes.push((p, n));
        let mut port = magnetic::pair(0, 0);
        port.ty = Pt::Id;
        port.dev = Some(k);
        inputs.push(port);
    }
    for _ in 0..a.line.n {
        let (p, n) = magnetic::terminals(&mut words, host, "v", false)?;
        inputs.push(magnetic::pair(p, n));
    }
    if !words.is_empty() {
        return Err("Extra transmission line terminals".into());
    }
    let nodes: Arc<[_]> = nodes.into();
    Ok(ids
        .into_iter()
        .enumerate()
        .map(|(i, k)| {
            (
                k,
                Block {
                    model: Arc::new(Model::Line(Branch {
                        i,
                        line: a.line.clone(),
                        nodes: nodes.clone(),
                    })),
                    inputs: inputs.clone(),
                    history: History::default(),
                    rows: vec![],
                    distortion: false,
                },
            )
        })
        .collect())
}

impl Branch {
    pub(super) fn parse(kind: &str, p: &mut Fields) -> Result<Self, String> {
        let n = if kind.starts_with("cp") { 4 } else { 2 };
        let len = p.scalar("l", if kind == "mlin" { 0.01 } else { 1. })?;
        let strip = matches!(kind, "mlin" | "cpmlin")
            .then(|| Strip::parse(p, n == 4))
            .transpose()?;
        let modes = if let Some(s) = &strip {
            s.static_modes()
        } else {
            let mut mode = |suffix: &str| -> Result<Mode, String> {
                Ok(Mode {
                    z: p.scalar(&format!("z{suffix}"), 50.)?,
                    er: if n == 4 {
                        p.scalar(&format!("er{suffix}"), 1.)?
                    } else {
                        1.
                    },
                    alpha: p.scalar(&format!("a{suffix}"), 0.)? * LN_10 / 40.,
                })
            };
            if n == 4 {
                [mode("e")?, mode("o")?]
            } else {
                [mode("")?; 2]
            }
        };
        if len <= 0.
            || modes.iter().any(|m| {
                m.z <= 0. || m.er <= 0. || m.alpha < 0. || !(m.z + m.er + m.alpha).is_finite()
            })
        {
            return Err("Invalid transmission line length, impedance, permittivity or loss".into());
        }
        // ngspice's coupled transient model uses a common free-space delay.
        let delay = if strip.is_some() && !p.flag("tranmodel", false)? {
            0.
        } else {
            len / LIGHT * if n == 2 { modes[0].er.sqrt() } else { 1. }
        };
        Ok(Self {
            line: Arc::new(Line {
                len,
                n,
                strip,
                modes,
                delay,
            }),
            nodes: Arc::from([]),
            i: 0,
        })
    }

    // Propagate the two modal waves directly rather than forming coth(gamma*l)
    // and csch(gamma*l), which diverge at a lossless half-wave resonance.
    pub(super) fn ac(
        &self,
        stamp: &mut impl FnMut(usize, usize, Z),
        currents: &[usize; 4],
        f: f64,
    ) {
        let l = &self.line;
        let modes = l.strip.as_ref().map_or(l.modes, |s| s.disperse(f, l.modes));
        let i = self.i;
        let r = currents[i];
        for (k, m) in modes.iter().enumerate().take(l.n / 2) {
            let propagation = Z::from_polar(
                (-l.len * m.alpha).exp(),
                -TAU * f * l.len * m.er.sqrt() / LIGHT,
            );
            for j in [i, i ^ 3].into_iter().take(l.n / 2) {
                let scale = if l.n == 2 {
                    1.
                } else if k == 1 && i != j {
                    -0.5
                } else {
                    0.5
                };
                stamp(r, currents[j], Z::from(-scale * m.z));
                stamp(r, currents[j ^ 1], propagation * (-scale * m.z));
                let (p, n) = self.nodes[j ^ 1];
                if p != 0 {
                    stamp(r, p, propagation * (-scale))
                }
                if n != 0 {
                    stamp(r, n, propagation * scale)
                }
            }
        }
    }
    pub(super) fn response(&self, t: f64, read: impl Fn(usize) -> f64, h: &History) -> Response {
        let l = &self.line;
        let i = self.i;
        let [e, o] = l.modes;
        let mut grad = vec![0.; 2 * l.n];
        let mut incident = 0.;
        let target = t - l.delay;
        // The first trial at or after the delay cutoff in XSPICE carries
        // the preceding step's solution. Select it from accepted samples
        // directly, keeping rejected Newton trials out of the history.
        let wave = h
            .waves
            .as_ref()
            .filter(|_| l.delay > 0. && target > 0.)
            .and_then(|q| {
                q.partition_point(|&(s, _)| s < target)
                    .checked_sub(1)
                    .and_then(|j| q.get(j))
            });
        if let Some(&(_, v)) = wave {
            incident = v;
            grad[i] = (e.z + o.z) * 0.5;
            if l.n == 4 {
                grad[i ^ 3] = (e.z - o.z) * 0.5;
            }
        } else if !(t > 0. && t <= l.delay && l.n == 4 && l.strip.is_none()) {
            let z = (e.z * o.z).sqrt();
            grad[i] = z;
            grad[i ^ 1] = z;
            grad[l.n + (i ^ 1)] = 1.;
        }
        let value = incident
            + grad
                .iter()
                .enumerate()
                .map(|(j, g)| read(j) * g)
                .sum::<f64>();
        Response {
            value,
            grad,
            states: vec![],
        }
    }
}

pub(super) fn accept(
    a: &mut Block,
    t: f64,
    x: &[f64],
    limits: crate::Limits,
) -> Result<(), String> {
    let Model::Line(b) = &*a.model else {
        return Ok(());
    };
    let l = &b.line;
    if t == 0. {
        a.history.waves = None;
    }
    if l.delay == 0. {
        return Ok(());
    }
    let read = |j: usize| {
        let p = &a.inputs[j];
        x[p.node] - x[p.neg]
    };
    let [e, o] = l.modes;
    let j = b.i ^ 1;
    let mut outgoing = read(l.n + j) + 0.5 * (e.z + o.z) * read(j);
    if l.n == 4 {
        outgoing += 0.5 * (e.z - o.z) * read(j ^ 3)
    }
    let q = a.history.waves.get_or_insert_with(Default::default);
    while q.get(1).is_some_and(|&(s, _)| s < t - l.delay) {
        q.pop_front();
    }
    if limits.exceeds(q.len() + 1, 65536) {
        return Err("Transmission line history exceeds 65536 samples per port".into());
    }
    q.push_back((t, outgoing));
    Ok(())
}

#[derive(Debug)]
struct Strip {
    model: u8,
    disp: u8,
    u: f64,
    h: f64,
    t: f64,
    g: Option<f64>,
    er: f64,
    rho: f64,
    roughness: f64,
    tand: f64,
}

// Hammerstad-Jensen filling factor and air-line impedance.
fn filling(u: f64, r: f64) -> f64 {
    let width = 1.
        + ((u.powi(4) + (u / 52.).powi(2)) / (u.powi(4) + 0.432)).ln() / 49.
        + (u / 18.1).powi(3).ln_1p() / 18.7;
    let dielectric = 0.564 * ((r - 0.9) / (r + 3.)).powf(0.053);
    (1. + 10. / u).powf(-width * dielectric)
}
fn air(u: f64) -> f64 {
    let shape = 6. + (TAU - 6.) * (-(30.666 / u).powf(0.7528)).exp();
    FREE / TAU * (shape / u + (2. / u).hypot(1.)).ln()
}
fn rise(x: f64) -> f64 {
    -(-x).exp_m1()
}
impl Strip {
    fn parse(p: &mut Fields, coupled: bool) -> Result<Self, String> {
        let h = p.scalar("h", 1e-3)?;
        let w = p.scalar("w", 1e-3)?;
        let gap = if coupled {
            Some(p.scalar("s", 1e-3)? / h)
        } else {
            None
        };
        let model = p.scalar("model", 0.)?;
        let disp = p.scalar("disp", 0.)?;
        if coupled {
            if !matches!(model, 0. | 1.) || !matches!(disp, 0. | 4.) {
                return Err("CPMLIN requires model 0 or 1 and disp 0 or 4".into());
            }
        } else if !matches!(model, 0. | 2. | 3.)
            || !(0. ..=6.).contains(&disp)
            || disp.fract() != 0.
        {
            return Err("MLIN requires model 0, 2 or 3 and integer disp 0 through 6".into());
        }
        let s = Self {
            model: model as u8,
            disp: disp as u8,
            u: w / h,
            h,
            t: p.scalar("t", 35e-6)?,
            g: gap,
            er: p.scalar("er", 9.8)?,
            rho: p.scalar("rho", 2.2e-8)?,
            roughness: p.scalar("d", 1.5e-7)?,
            tand: p.scalar("tand", 2e-4)?,
        };
        if h <= 0.
            || w <= 0.
            || gap.is_some_and(|g| g <= 0.)
            || s.t < 0.
            || s.er <= 1.
            || s.rho < 0.
            || s.roughness < 0.
            || s.tand < 0.
        {
            return Err("Invalid microstrip geometry, permittivity or loss".into());
        }
        Ok(s)
    }
    // Wheeler's narrow and wide limits use different crossover widths for
    // impedance and effective permittivity. All dimensions here are h-normalized.
    fn wheeler(&self) -> Mode {
        let (u, t, r) = (self.u, self.t / self.h, self.er);
        let spread = if t == 0. {
            0.
        } else {
            t / PI * (4. * E / t.hypot(1. / (PI * (u / t + 1.1)))).ln()
        };
        let width = u + spread * (1. + r.recip()) * 0.5;
        let fringe = 0.5 * (r - 1.) / (r + 1.) * ((PI / 2.).ln() + (4. / PI).ln() / r);
        let z = if u < 3.3 {
            let a = 4. / width;
            FREE / PI * ((a + a.hypot(2f64.sqrt())).ln() - fringe) / (2. * (r + 1.)).sqrt()
        } else {
            let edge = 1. + (PI / 2. * (width * 0.5 + 0.94)).ln();
            let offset = (1. + (PI * PI / 16.).ln()) * (r - 1.) / (r * r);
            let effective = width + (4. * 2f64.ln() + (r + 1.) / r * edge + offset) / PI;
            FREE / (effective * r.sqrt())
        };
        let er = if u < 1.3 {
            let shape = (8. / width).ln() + width * width / 32.;
            0.5 * (r + 1.) * (shape / (shape - fringe)).powi(2)
        } else {
            let correction = (r - 1.) / (TAU * r) * ((2.1349 * width + 4.0137).ln() - 0.5169 / r);
            let shape = 0.5 * width + (8.5397 * width + 16.0547).ln() / PI;
            r * (1. - correction / shape).powi(2)
        };
        Mode { z, er, alpha: 0. }
    }

    fn schneider(&self) -> Mode {
        let (mut u, t, r) = (self.u, self.t / self.h, self.er);
        if t > 0. && 2. * t < u {
            let span = if u < 1. / TAU { TAU * u } else { 1. };
            let spread = t / PI * (1. + (2. * span / t).ln());
            if t / spread < 0.75 {
                u += spread;
            }
        }
        let er = 0.5 * (r + 1. + (r - 1.) / (1. + 10. / u).sqrt());
        let normalized = if u < 1. {
            (8. / u + u * 0.25).ln() / TAU
        } else {
            (u + 2.42 - 0.44 / u + (1. - 1. / u).powi(6)).recip()
        };
        Mode {
            z: FREE * normalized / er.sqrt(),
            er,
            alpha: 0.,
        }
    }

    // Kirschning-Jansen coupled lines. Finite thickness separates the
    // electrical widths of even and odd modes when the gap is large.
    fn kirschning_pair(&self, g: f64) -> [Mode; 2] {
        let (u, t, r) = (self.u, self.t / self.h, self.er);
        let (even, odd) = if t > 0. && g > 20. * t {
            let spread = if u >= 1. / TAU && 2. * t < 1. / TAU {
                t * (1. + (2. / t).ln()) / PI
            } else if u > 2. * t {
                t * (1. + (2. * TAU * u / t).ln()) / PI
            } else {
                0.
            };
            let delta = 2. * t / (g * r);
            let width = u + spread * (1. - 0.5 * (-0.69 * spread / delta).exp());
            (width, width + delta)
        } else {
            (u, u)
        };
        let mean = (r + 1.) * 0.5;
        let perm = |w| mean + (r - 1.) * 0.5 * filling(w, r);
        let decay = (-g).exp();
        let ee = perm(even * (1. + 10. / (10. + g * g)) + g * decay);
        let isolated = perm(odd);
        let exponent = 0.593 + 0.694 * (-0.562 * odd).exp();
        let asymptote = 0.747 * r / (r + 0.15);
        let coupling = asymptote - (asymptote - 0.207) * (-0.414 * odd).exp();
        let eo = isolated
            - (isolated - mean)
                * (1. - 0.7287 * rise(0.179 * odd))
                * (-coupling * g.powf(exponent)).exp();

        let gap_shape = 1. + 0.7519 * g + 0.189 * g.powf(2.31);
        let log_gap = |scale: f64| (g.powi(10) / (1. + (g / scale).powi(10))).ln();
        let power = 0.1975 + (16.6 + (8.4 / g).powi(6)).powf(-0.387) + log_gap(3.4) / 241.;
        let p = even.powf(power);
        let common = 2. * 0.8695 * even.powf(0.194) / (decay * p + (2. - decay) / p);
        let strength = 1.794 + 1.14 * (0.638 / (g + 0.517 * g.powf(2.43))).ln_1p();
        let tilt = 0.2305 + log_gap(5.8) / 281.3 + (0.598 * g.powf(1.154)).ln_1p() / 5.1;
        let shape = ((10. + 190. * g * g) / (1. + 82.3 * g.powi(3))).ln()
            * ((-6.5 - 0.95 * g.ln() - (g / 0.15).powi(5)).exp() + 1. / 16.5);
        let difference = strength * odd.powf(tilt * odd.powf(-shape));
        let z = air(u);
        let mode = |er: f64, c: f64| Mode {
            z: z / (er.sqrt() * (1. - z * c / (FREE * gap_shape))),
            er,
            alpha: 0.,
        };
        [mode(ee, common), mode(eo, common - difference)]
    }

    fn alternate_dispersion(&self, f: f64, k: usize, m: &mut Mode) {
        let (r, u, e, z) = (self.er, self.u, m.er, m.z);
        let fh = f * self.h;
        let normalized = 8e-7 * PI * fh / z;
        let transverse = 4. * fh / LIGHT * (r - 1.).sqrt();
        let interpolate = |x: f64| r - (r - e) / (1. + x);
        match self.disp {
            1 => {
                // Kobayashi
                let gap = r - e;
                let corner = (r * ((e - 1.) / gap).sqrt()).atan() * LIGHT / (TAU * gap.sqrt());
                let ratio = fh * (0.75 + (0.75 - 0.332 / r.powf(1.73)) * u) / corner;
                let weight = 1. / (1. + u.sqrt());
                let narrow = if u < 0.7 {
                    1. + 1.4 / (1. + u) * (0.15 - 0.235 * (-0.45 * ratio).exp())
                } else {
                    1.
                };
                let exponent = ((1. + weight + 0.32 * weight.powi(3)) * narrow).min(2.32);
                m.er = interpolate(ratio.powf(exponent));
            }
            2 => {
                // Yamashita. The ngspice 47 square macro expands 1+x to 1+2x.
                let weight = (transverse * (1.5 + 4. * (1. + u).log10())).powf(1.5) / 4.;
                m.er = ((e.sqrt() + weight * r.sqrt()) / (1. + weight)).powi(2);
            }
            3 => {
                // Hammerstad-Jensen
                let factor = PI * PI / 12. * (r - 1.) / e * (TAU * z / FREE).sqrt();
                m.er = interpolate(factor * normalized.powi(2));
                m.z *= (e / m.er).sqrt() * (m.er - 1.) / (e - 1.);
            }
            4 => {
                // Getsinger group delay, with symmetry-plane half circuits
                let ratio = if self.g.is_none() {
                    1.
                } else if k == 0 {
                    0.5
                } else {
                    2.
                };
                let weight = (0.6 + 0.009 * z * ratio) * (normalized / ratio).powi(2);
                m.er = interpolate(weight);
                let correction = (m.er - e) / (m.er * (1. + weight));
                m.z *= (m.er / e).sqrt() / (1. + correction);
            }
            5 => {
                // Schneider
                let square = transverse.powi(2);
                m.z *= (1. + (e / r).sqrt() * square) / (1. + square);
                m.er = e * (z / m.z).powi(2);
            }
            6 => {
                // Pramanick-Bhartia
                let weight = normalized.powi(2) * e / r;
                m.er = interpolate(weight);
                let width = (FREE / (z * e.sqrt()) + u * weight) / (1. + weight);
                m.z = FREE / (width * m.er.sqrt());
            }
            _ => unreachable!(),
        }
    }

    fn static_modes(&self) -> [Mode; 2] {
        match self.model {
            1 => return self.kirschning_pair(self.g.unwrap()),
            2 => return [self.wheeler(); 2],
            3 => return [self.schneider(); 2],
            _ => {}
        }
        let (u, r) = (self.u, self.er);
        let perm = |factor: f64| 1. + 0.5 * (r - 1.) * (1. + factor);
        let Some(g) = self.g else {
            let t = self.t / self.h;
            let spread = if t > 0. {
                t / PI * (4. * E * (6.517 * u).sqrt().tanh().powi(2) / t).ln_1p()
            } else {
                0.
            };
            let loaded = u + spread * 0.5 * (1. + (r - 1.).sqrt().cosh().recip());
            let z = air(loaded);
            let er = perm(filling(loaded, r));
            return [Mode {
                z: z / er.sqrt(),
                er: er * (air(u + spread) / z).powi(2),
                alpha: 0.,
            }; 2];
        };
        // Edge coupling of the symmetric and antisymmetric fields.
        let m = 0.2175
            + (4.113 + (20.36 / g).powi(6)).powf(-0.251)
            + (g.powi(10) / (1. + (g / 13.8).powi(10))).ln() / 323.;
        let a = 0.5 * (-g).exp();
        let gap_factor = 1. + g / 1.45 + g.powf(2.09) / 3.95;
        let even = 0.8645 * u.powf(0.172) / (gap_factor * (a * u.powf(m) + (1. - a) * u.powf(-m)));
        let n = (1. / 17.7 + (-6.424 - 0.76 * g.ln() - (g / 0.23).powi(5)).exp())
            * ((10. + 68.3 * g * g) / (1. + 32.5 * g.powf(3.093))).ln();
        let power = 0.2306
            + (g.powi(10) / (1. + (g / 3.73).powi(10))).ln() / 301.8
            + (0.646 * g.powf(1.175)).ln_1p() / 5.3;
        let odd = even
            - (1.729 + 1.175 * (0.627 / (g + 0.327 * g.powf(2.17))).ln_1p())
                * u.powf(power * u.powf(-n))
                / gap_factor;
        let exponent =
            1. + 0.15 * (1. - (1. - NG47_CPMLIN_ER_SQUARE / 8.2).exp() / (1. + g.powi(-6)));
        let gap_fill =
            rise(0.179 * g.powf(0.15) + 0.328 * g.powf(exponent) / (E + (g / 7.).powf(2.8)).ln());
        let odd_fill = gap_fill
            * ((-0.745 * g.powf(0.295)).exp() / g.powf(0.68).cosh() * u.ln()
                + (-1.366 - g).exp() * (PI * u.log10()).sin())
            .exp();
        let even_width = g * (-g).exp() + u * (20. + g * g) / (10. + g * g);
        let z = air(u) / perm(filling(u, r)).sqrt();
        let mode = |c: f64, f: f64| Mode {
            z: z / (1. - z * c / FREE),
            er: perm(f),
            alpha: 0.,
        };
        [
            mode(even, filling(even_width, r)),
            mode(odd, odd_fill * filling(u, r)),
        ]
    }

    fn disperse(&self, f: f64, base: [Mode; 2]) -> [Mode; 2] {
        let (r, u, x) = (self.er, self.u, f * self.h / 1e6);
        let mut result = base;
        let surface = PI * (4e-7 * f * self.rho).sqrt();
        let rough = if surface == 0. || self.t == 0. {
            0.
        } else {
            1. + 2. / PI * (1.4 * (self.roughness * surface / self.rho).powi(2)).atan()
        };
        let conductor =
            surface * rough * (-1.2 * ((base[0].z + base[1].z) / (2. * FREE)).powf(0.7)).exp()
                / (u * self.h);
        for (k, m) in result.iter_mut().enumerate() {
            let dielectric = PI * r / (r - 1.) * self.tand * f / LIGHT;
            m.alpha = conductor / m.z + dielectric * (m.er - 1.) / m.er.sqrt();
            if self.disp != 0 {
                self.alternate_dispersion(f, k, m);
                continue;
            }
            let isolated = effective(r, u, x, m.er, None);
            m.z *= impedance(r, u, x, m.er, isolated, None);
            m.er = isolated;
            if let Some(g) = self.g {
                let d = self.t / self.h;
                let spread = if d > 0. {
                    d / PI * (1. + (2. * if u < 0.1592 { TAU * u } else { 1. } / d).ln())
                } else {
                    0.
                };
                let split = d / (r * g);
                let ue = if d > 0. {
                    u + spread * (1. - 0.5 * (-0.69 * spread / split).exp())
                } else {
                    u
                };
                m.er = effective(r, ue + k as f64 * split, x, base[k].er, Some((g, k)));
                if k == 0 {
                    m.z = base[k].z * impedance(r, u, x, base[k].er, isolated, Some(g))
                } else {
                    m.z = odd_impedance(r, u, x, g, base[k], *m)
                }
            }
        }
        result
    }
}

// Kirschning-Jansen dispersion. x is the frequency-height product in GHz mm.
fn effective(r: f64, u: f64, x: f64, static_er: f64, coupled: Option<(f64, usize)>) -> f64 {
    let width = u * (0.6315 + 0.525 / (1. + 0.0157 * x).powi(20));
    let shape = if coupled.is_none() {
        0.27488 + width
    } else {
        0.27488 * width
    } - 0.065683 * (-8.7513 * u).exp();
    let bend = 0.0363
        * (-4.6 * u).exp()
        * rise((x / 38.7).powf(4.97))
        * (1. + 2.751 * rise((r / 15.916).powi(8)));
    let scale = match coupled {
        None => bend + 0.1844,
        Some((g, 0)) => {
            let coupling = (0.334 * (-3.3 * (r / 15.).powi(3)).exp() + 0.746)
                * g.powf(0.479)
                * (-(x / 18.).powf(0.368) - 1.347 * g.powf(0.595) - 0.17 * g.powf(2.5)).exp();
            bend + 0.1844 * (1. + 4.069 * coupling)
        }
        Some((g, _)) => {
            let low = 0.7168 * (1. + 1.076 / (1. + 0.0576 * (r - 1.)))
                - 0.7913 * rise((x / 20.).powf(1.424)) * (2.481 * (r / 8.).powf(0.946)).atan();
            let weight = low + (1. - low) / (1. + 1.183 * u.powf(1.376));
            let a = 0.242 * (r - 1.).powf(0.55);
            let decay = (-1.695 * a / (0.414 + 1.605 * a) * g.powf(1.092)).exp();
            // Preserve the fitted coefficient in the upstream microstrip model.
            #[allow(clippy::approx_constant)]
            let high = 1. - 0.6366 * rise(0.3401 * x) * (1.263 * (u / 3.).powf(1.629)).atan();
            (bend + 0.1844)
                * (1.
                    - 0.8928 * high * decay * weight
                        / (0.8928 + 0.1072 * rise(0.42 * (x / 20.).powf(3.215))))
                .abs()
        }
    };
    r - (r - static_er) / (1. + shape * 0.33622 * rise(0.03442 * r) * (scale * x).powf(1.5763))
}

fn impedance(r: f64, u: f64, x: f64, initial: f64, isolated: f64, gap: Option<f64>) -> f64 {
    let d = r - 1.;
    let mut power = 1.
        + 1.275
            * rise(
                0.004625
                    * 4.766
                    * (-3.228 * u.powf(0.641)).exp()
                    * r.powf(1.674)
                    * (x / 18.365).powf(2.745),
            );
    let mut factor = 1.;
    if let Some(g) = gap {
        let a = (x / 20.).powf(4.91);
        let b = 1. + 0.038 * (r / 8.).powf(5.1);
        let c = (r / 15.).powi(4);
        let field = 1.887 * (-1.5 * g.powf(0.84)).exp() * g.powf(1. + 1.203 * c / (1. + c))
            / (1. + 0.41 * (x / 15.).powi(3) * u.powf(2. / b) / (0.125 + u.powf(1.626 / b)));
        power += field * (1. + 9. / (1. + 0.403 * NG47_CPMLIN_ER_SQUARE))
            - 2.121 * a / (1. + 0.893 * (1. - 0.3 / (1. + 0.7 * d)) * a)
                * (-2.87 * g).exp()
                * g.powf(0.902)
            - 0.394 * rise(1.47 * (u / 7.).powf(0.672)) * rise(4.25 * (x / 20.).powf(1.87))
            + 0.61 * rise(2.31 * (u / 8.).powf(1.593)) / (1. + 6.544 * g.powf(4.17))
            + 0.21 * g.powi(4) * (0.09 + 1. / (1. + 0.1 * d.powf(2.7)))
                / ((1. + 0.18 * g.powf(4.9)) * (1. + 0.1 * u * u) * (1. + (x / 24.).powi(3)));
        factor = (1.
            - 42.54 * g.powf(0.133) * (-0.812 * g).exp() * u.powf(2.5) / (1. + 0.033 * u.powf(2.5)))
        .abs()
    }
    let a = 0.016 + (0.0514 * r * factor).powf(4.524);
    let b = (x / 28.843).powi(12);
    let correction = 5.086 * a * b * (-22.2 * u.powf(1.92)).exp() * d.powi(6)
        / ((0.3838 + 0.386 * a) * (1. + 1.2992 * b) * (1. + 10. * d.powi(6)));
    let rolloff = (0.00044 * r.powf(2.136) + 0.0184) * 0.707 * (x / 12.3).powf(1.097);
    let q = (x / 19.47).powi(6);
    let shape = 1. + 0.0503 * r * r * q / (1. + 0.0962 * q) * rise((u / 15.).powi(6));
    let exponent = (1.206 - 0.3144 * (-0.03891 * r.powf(1.4)).exp() * rise(0.267 * u.powi(7)))
        * (1.
            - 1.1241 * (-0.026 * x.powf(1.15656) - rolloff).exp()
                / ((1. + 0.00245 * u * u) * shape));
    ((0.9408 * isolated.powf(power) - 0.9603)
        / ((0.9408 - correction) * initial.powf(power) - 0.9603))
        .powf(exponent)
}
fn odd_impedance(r: f64, u: f64, x: f64, g: f64, initial: Mode, isolated: Mode) -> f64 {
    let d = r - 1.;
    let a = (d / 13.).powi(12);
    let corner = 30. - 22.2 * a / (1. + 3. * a) - 15.16 / (1. + 0.196 * NG47_CPMLIN_ER_SQUARE);
    let power = 0.925 * (x / corner).powf(1.536) / (1. + 0.3 * (x / 30.).powf(1.536));
    let gap = 0.4 * g.powf(0.84) * (1. + 2.5 * d.powf(1.5) / (5. + d.powf(1.5)));
    let weight = 1. + 0.005 * x * gap / ((1. + 0.812 * (x / 15.).powf(1.9)) * (1. + 0.025 * u * u));
    let high = 2.506 * 0.149 * d.powi(3) / (94.5 + 0.038 * d.powi(3)) * u.powf(0.894)
        / (3.575 + u.powf(0.894))
        * ((1. + 1.3 * u) * x / 99.25).powf(4.29);
    let low = 0.3 * x * x / (10. + x * x)
        * (1. + 2.333 * NG47_CPMLIN_ER_SQUARE / (5. + NG47_CPMLIN_ER_SQUARE));
    isolated.z
        + (initial.z * (isolated.er / initial.er).powf(power) - isolated.z * weight)
            / (1. + high + (0.46 * g).powf(2.2) * low)
}

#[cfg(test)]
mod history_tests {
    use crate::{analog, expand, new_budget, parse, Circuit, Limits};
    use std::sync::atomic::AtomicBool;

    /// A line one hundred microseconds long between two resistors.
    fn line() -> Circuit {
        let deck = "line\nv1 s 0 1\nr1 s a 50\nr2 b 0 50\n\
            a1 %hd(a 0) %hd(b 0) %vd(a 0) %vd(b 0) tl\n\
            .model tl tline(l=30000 z=50)\n.tran 1n 1u\n.end";
        let flag = AtomicBool::new(false);
        let mut b = new_budget(&flag);
        let mut c = parse::parse(
            &expand::expand(deck, &mut b, None).unwrap(),
            Limits::Bounded,
        )
        .unwrap();
        c.allocate_internal_nodes().unwrap();
        analog::resolve(&mut c).unwrap();
        c
    }

    /// Accept `points` one nanosecond apart, as a transient run does.
    fn accept(limits: Limits, points: usize) -> Result<usize, String> {
        let mut c = line();
        let x = vec![0.; c.size()];
        let a = c
            .devices
            .iter_mut()
            .find_map(|d| d.analog.as_mut())
            .unwrap();
        for k in 0..=points {
            super::accept(a, k as f64 * 1e-9, &x, limits)?;
        }
        Ok(a.history.waves.as_ref().map_or(0, |q| q.len()))
    }

    #[test]
    fn a_delay_line_history_is_capped_only_when_bounded() {
        assert_eq!(accept(Limits::Bounded, 65_535).unwrap(), 65_536);
        let error = accept(Limits::Bounded, 65_536).unwrap_err();
        assert!(error.contains("65536"), "{error}");
        assert_eq!(accept(Limits::Unbounded, 70_000).unwrap(), 70_001);
    }
}
