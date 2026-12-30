//! HiSIM2 geometry and reciprocal short-channel model (level 68).
use super::{HiSim, D, QE, SI};
use crate::Params;

#[derive(Clone)]
pub(super) struct Profile {
    pub base: f64,
    pub doping: f64,
    pub pocket: f64,
    pub depth: f64,
    pub phonon: f64,
    pub rough: f64,
    pub field: f64,
    pub clm: f64,
    pub vfb: f64,
    pub vmax: f64,
    pub gate_r: f64,
    pub rsh: [f64; 2],
    pub overlap: bool,
    pub add_overlap: bool,
    pub slope: f64,
    pub magnitude: f64,
    pub vadd: f64,
    pz: f64,
    pub scp: [f64; 5],
    inv_width: f64,
    narrow: f64,
    pocket_v: f64,
    pub ninvd: f64,
    punch: [f64; 4],
    gdl: f64,
    quantum: [f64; 4],
    pub clamp: f64,
    pub fringe: f64,
    pub sheet: f64,
    pub delays: Option<[f64; 3]>,
    pub body_g: Option<[f64; 5]>,
    tunnel: Option<[f64; 13]>,
    sti: Option<[f64; 6]>,
    gidl: Option<[f64; 7]>,
    sub: Option<[f64; 6]>,
}

fn minimum(x: f64, y: f64, d: f64) -> f64 {
    let gap = y - x - d;
    y - 0.5 * (gap + gap.hypot(2. * (d * y).abs().sqrt()))
}
fn maximum(x: f64, y: f64, d: f64) -> f64 {
    let gap = x - y - d;
    y + 0.5 * (gap + gap.hypot(2. * (d * y).abs().sqrt()))
}

impl Profile {
    pub(super) fn build(
        model: &mut Params,
        instance: &mut Params,
        dim: [f64; 6],
        label: &str,
    ) -> Result<Self, String> {
        let [l, w, length, width, nf, tox] = dim;
        for key in [
            "codfm", "coadov", "coovlp", "coisub", "coiigs", "cogidl", "coisti", "corg", "corbnet",
            "conqs", "coign", "cothrml", "coflick",
        ] {
            if model.get(key).is_some_and(|x| !matches!(*x, 0. | 1.))
                || instance.get(key).is_some_and(|x| !matches!(*x, 0. | 1.))
            {
                return Err(format!("{label}: HiSIM2 {key} must be zero or one"));
            }
        }
        let parl2 = model.get("parl2").copied().unwrap_or(1e-8);
        let mut p = |k: &str, d: f64| model.remove(k).unwrap_or(d);
        let mut i = |k: &str, d: f64| instance.remove(k).unwrap_or(d);
        let lg = l * 1e6;
        let wg = w * 1e6;
        let area = lg * wg;
        let mut base = p("nsubc", 5e17);
        let mut pocket = p("nsubp", 1e18);
        let lp = p("lp", 15e-9);
        let mut extension = p("npext", base);
        let mut mobility = 1.;
        let dfm = i("nsubcdfm", base);
        let mph = i("mphdfm", p("mphdfm", -0.3));
        if p("codfm", 0.) != 0. {
            mobility += mph * (dfm / base).ln();
            pocket += dfm - base;
            extension += dfm - base;
            base = dfm;
        }
        let proximity = i("sca", 0.) + i("scb", 0.) * p("web", 0.) + i("scc", 0.) * p("wec", 0.);
        base = (base + p("nsubcwpe", 0.) * proximity).max(1e15);
        pocket = (pocket + p("nsubpwpe", 0.) * proximity).max(1e15);
        extension = (extension + p("npextwpe", 0.) * proximity).max(1e15);
        let factor = p("nsubpfac", 1.);
        let pl = p("nsubpl", 0.001);
        let delta = p("nsubpdlt", 0.01).clamp(1e-50, 0.1);
        if factor < 1. {
            let f = 1. + 2. * (1. - factor) * (lg / pl - 1.);
            pocket *= maximum(minimum(f, 1., delta), factor, delta);
        }
        let mut wp = pocket * (1. + p("nsubpw", 0.) / wg.powf(p("nsubpwp", 1.)));
        let cw = (1. + p("nsubcw", 0.) / wg.powf(p("nsubcwp", 1.)))
            * (1. + p("nsubcw2", 0.) / wg.powf(p("nsubcwp2", 1.)));
        base *= minimum(cw, p("nsubcmax", 5e18) / base, 0.01);
        // Mean diffusion length measured at each finger, normalized to the
        // reference layout, controls the three stress-dependent parameters.
        let (sa, sb, sd) = (i("sa", 0.), i("sb", 0.), i("sd", 0.));
        let (ra, rb) = (p("saref", 1e-6), p("sbref", 1e-6));
        let spacing = |a: f64, b: f64, j: f64| {
            let mid = 0.5 * l + j * (l + sd);
            1. / (a + mid) + 1. / (b + mid)
        };
        let mut stress = |prefix: &str| {
            let a = p(&format!("{prefix}1"), 0.);
            let b = p(&format!("{prefix}2"), 0.);
            let c = p(&format!("{prefix}3"), 1.);
            if sa <= 0. || sb <= 0. || (nf > 1. && sd <= 0.) || a == 0. {
                return 1.;
            }
            let inv = (0..nf as usize)
                .map(|j| spacing(sa, sb, j as f64))
                .sum::<f64>()
                / (2. * nf);
            let f = |x: f64| 1. + (a * 0.01 * x).powf(c) / (1. + b);
            f(inv) / f(spacing(ra, rb, 0.) / 2.)
        };
        if !(1.0..=4096.).contains(&nf) {
            return Err(format!("{label}: invalid HiSIM2 finger count"));
        }
        mobility *= stress("muesti");
        wp *= stress("nsubpsti");
        base *= stress("nsubcsti");
        let n = if l > lp {
            base + (wp - base) * lp / l
        } else {
            wp + (wp - base) * (1. - l / lp)
        };
        let x = 0.5 * l - lp;
        let edge = 0.5 * (x + x.hypot(2e-10));
        let le = p("lpext", 1e-50).max(0.);
        let doping = n + if le > 0. {
            edge * le / (edge + le) * (extension - base) / l
        } else {
            0.
        };
        let pocket_v = if l <= 2. * lp {
            ((2. * wp - base - (wp - base) * l / lp) / base).ln()
        } else {
            0.
        };
        let phonon = mobility
            * (1. + p("muephw", 0.) / (wg + p("muepwd", 0.) * 1e6).powf(p("muepwp", 1.)))
            * (1. + p("muephl", 0.) / (lg + p("muepld", 0.) * 1e6).powf(p("mueplp", 1.)))
            * (1. + p("muephl2", 0.) / lg.powf(p("mueplp2", 1.)))
            * (1. + p("muephw2", 0.) / wg.powf(p("muepwp2", 1.)))
            * (1. + p("muephs", 0.) / area.powf(p("muepsp", 1.)));
        let rough = (1. + p("muesrl", 0.) / lg.powf(p("mueslp", 1.)))
            * (1. + p("muesrw", 0.) / wg.powf(p("mueswp", 1.)));
        let field = 1.
            / (1. + p("ndepl", 0.) / lg.powf(p("ndeplp", 1.)))
            / (1. + p("ndepw", 0.) / wg.powf(p("ndepwp", 1.)));
        let vmax = 1. + p("vovers", 0.) / area.powf(p("voversp", 1.));
        let vfb = 1. + p("vfbcl", 0.) / lg.powf(p("vfbclp", 1.));
        let clm = 1. + lg.powf(p("clm5", 1.)) * p("clm6", 0.);
        let inv_width = p("wfc", 0.) * 1e4 / width;
        let narrow = p("wvth0", 0.) / wg + p("wl2", 0.) / area.powf(p("wl2p", 1.));
        let vadd = p("vzadd0", 0.02);
        let pz = p("pzadd0", 0.02);
        let scp = [
            p("scp1", 1.),
            p("scp3", 0.),
            p("scp21", 0.),
            p("scp22", 0.),
            p("vbi", 1.1),
        ];
        let punch = [
            p("ptl", 0.) / lg.powf(p("ptlp", 1.)),
            p("ptp", 3.5),
            p("pt2", 0.),
            p("pt4", 0.) / lg.powf(p("pt4p", 1.)),
        ];
        let gdl = p("gdl", 0.) / (lg + p("gdld", 0.) * 1e6).powf(p("gdlp", 0.));
        let quantum = [p("qme1", 0.), p("qme2", 2.), p("qme3", 0.), tox];
        let ninvd = p("ninvd", 0.);
        let clamp = p("sc3vbs", 0.);
        let delays = if p("conqs", 0.) == 1. {
            let values = [p("dly1", 1e-10), p("dly2", 0.7), p("dly3", 8e-7) * 1e-4];
            if values.iter().any(|x| *x <= 0.) {
                return Err(format!(
                    "{label}: nonpositive HiSIM2 relaxation coefficient"
                ));
            }
            Some(values)
        } else {
            None
        };
        let body_g = if i("corbnet", p("corbnet", 0.)) == 1. {
            let min = p("gbmin", 1e-12);
            Some(["rbpb", "rbpd", "rbps", "rbdb", "rbsb"].map(|key| {
                let ohms = i(key, p(key, 50.));
                if ohms < 1e-3 {
                    1e3
                } else {
                    min + 1. / ohms
                }
            }))
        } else {
            None
        };
        let tunnel = if p("coiigs", 0.) == 1. {
            Some([
                p("gleak1", 50.),
                p("gleak2", 1e7) * 100.,
                p("gleak3", 0.06),
                p("gleak4", 4.),
                p("gleak5", 7500.) * 100.,
                p("gleak6", 0.25),
                p("gleak7", 1e-6) * 1e-4,
                p("glksd1", 1e-15) * 1e-8,
                p("glksd2", 5e6) * 100.,
                p("glksd3", -5e6),
                p("glkb1", 5e-16),
                p("glkb2", 1.) * 100.,
                p("glkb3", 0.),
            ])
        } else {
            None
        };
        let sti = if p("coisti", 0.) != 0. {
            let small = l + p("wl1", 0.) / area.powf(p("wl1p", 1.));
            let w = p("wsti", 0.)
                * (1. + p("wstil", 0.) / (small * 1e6).powf(p("wstilp", 1.)))
                * (1. + p("wstiw", 0.) / wg.powf(p("wstiwp", 1.)));
            let pl = parl2;
            let factor = ((l - pl) / (small - pl)).powi(2);
            Some([
                p("nsti", 5e17) * 1e6,
                w,
                p("scsti1", 0.) * factor,
                p("scsti2", 0.) * factor,
                p("vthsti", 0.),
                p("vdsti", 0.),
            ])
        } else {
            None
        };
        let gidl = (p("cogidl", 0.) != 0.).then(|| {
            [
                p("gidl1", 2.) / 10.,
                p("gidl2", 3e7) * 100.,
                p("gidl3", 0.9),
                p("gidl4", 0.),
                p("gidl5", 0.2),
                p("gidl6", 0.),
                p("gidl7", 1.),
            ]
        });
        let sub = if p("coisub", 0.) != 0. {
            if p("ibpc1", 0.) != 0. {
                return Err(format!(
                    "{label}: unsupported HiSIM2 impact-ionization feedback"
                ));
            }
            let scaled = |x: f64, e: f64| x / (100. * l).powf(e);
            let vg = p("svgs", 0.8) * (1. + scaled(p("svgsl", 0.), p("svgslp", 1.)))
                / (1. + p("svgsw", 0.) / (100. * width).powf(p("svgswp", 1.)));
            let vb = p("svbs", 0.5) * (1. + scaled(p("svbsl", 0.), p("svbslp", 1.)));
            let gate = p("slg", 30e-9) * 0.01 * (1. + scaled(p("slgl", 0.), p("slglp", 1.)));
            let a = p("sub1", 10.) * (1. + scaled(p("sub1l", 2.5e-3), p("sub1lp", 1.)));
            let b = p("sub2", 25.) * (1. + scaled(p("sub2l", 2e-6), 1.));
            Some([vg, vb, l / (l + gate), a, b, p("svds", 0.8)])
        } else {
            None
        };
        let sheet = p("rsh", 0.);
        let rsh = [sheet * i("nrd", 0.), sheet * i("nrs", 0.)];
        let contacts = i("ngcon", 1.);
        let gate_sheet = p("rshg", 0.);
        let gate_r = if i("corg", p("corg", 0.)) == 1. && gate_sheet > 0. {
            (gate_sheet * (i("xgw", 0.) + width / (3. * contacts))
                / (contacts * (l - i("xgl", 0.)) * nf))
                .max(1e-3)
                * nf
        } else {
            0.
        };
        let overlap = p("coovlp", 1.) == 1.;
        let add_overlap = p("coadov", 1.) == 1.;
        // OVSLP is supplied in centimetres, while the overlap length is in metres.
        let slope = p("ovslp", 2.1e-7) * 0.01;
        let magnitude = p("ovmag", 0.6);
        let fringe =
            3.453133e-11 * std::f64::consts::FRAC_2_PI * (p("tpoly", 200e-9) / tox).ln_1p();
        if p("corecip", 1.) != 1. || p("pgd1", 0.) != 0. {
            return Err(format!(
                "{label}: unsupported HiSIM2 nonreciprocal or gate depletion model"
            ));
        }
        // In reciprocal mode lateral charge and asymmetric SCE are disabled.
        // bs1/bs2 belong to the disabled depletion correction (codqb=0).
        for key in "scp2 sc4 coqy xqy xqy1 xqy2 qyrat bs1 bs2 pgd2 pgd4 nsti wsti wstil wstilp wstiw wstiwp scsti1 scsti2 vthsti vdsti wl1 wl1p".split_whitespace(){p(key,0.);}
        if ![
            length, width, base, doping, pocket, phonon, rough, field, vmax, clm, vadd, pz,
        ]
        .iter()
        .all(|x| x.is_finite() && *x > 0.)
            || lp < 0.
            || !pocket_v.is_finite()
        {
            return Err(format!(
                "{label}: invalid HiSIM2 derived geometry or doping"
            ));
        }
        Ok(Profile {
            fringe,
            sheet,
            delays,
            body_g,
            tunnel,
            sti,
            gidl,
            sub,
            base,
            doping: doping * 1e6,
            pocket: pocket * 1e6,
            depth: lp,
            phonon,
            rough,
            field,
            vmax,
            vfb,
            clm,
            inv_width,
            narrow,
            pocket_v,
            vadd,
            pz,
            scp,
            punch,
            gdl,
            quantum,
            ninvd,
            clamp,
            rsh,
            gate_r,
            overlap,
            add_overlap,
            slope,
            magnitude,
        })
    }
}

pub(super) fn positive(x: D, d: f64) -> D {
    0.5 * (x + (x.sq() + 4. * d * d).sqrt())
}

// Near zero Vds, subtracting the surface potentials can round the
// nonnegative channel drop to either side of zero. Preserve its one-sided
// slope there so successive Jacobians agree.
fn channel_drop(ds: D, ps: D, pd: D) -> D {
    let mut drop = ds - (pd - ps);
    let roundoff = 64. * f64::EPSILON * (ps.v.abs() + pd.v.abs() + ds.v.abs());
    if drop.v >= -roundoff {
        drop.v = drop.v.max(0.);
        drop
    } else {
        D::c(0.)
    }
}

// Symmetric bias displacement (the reciprocal of a truncated exponential
// divided difference), finite at zero drain voltage.
pub(super) fn bias(x: D, width: f64) -> D {
    let mut sum = D::c(1.);
    for n in (2..=7).rev() {
        sum = 1. + sum * x / (width * n as f64);
    }
    width / sum
}

impl Profile {
    pub(super) fn oxide(&self, m: &HiSim, gate: D, body: D) -> D {
        let [a, b, c, tox] = self.quantum;
        if b == 0. || (a == 0. && c == 0.) {
            return D::c(m.cox);
        }
        let p = 2. / 38.68283 * (m.doping / 1.04e16).ln();
        let vth = p + m.vfb + m.scale / m.cox * (p / m.vt).sqrt();
        let max = 1. / (2. * vth.abs()).max(m.vfb - vth + b);
        let gap = max - 1. / positive(gate + m.vfb - body - vth + b, 1e-4) - 1e-4;
        let add = a * (max - 0.5 * (gap + (gap.sq() + 4e-4 * max.abs()).sqrt())) + c;
        m.cox * tox / (tox + add)
    }
    fn shift(&self, m: &HiSim, charge_depth: D, vds: D, c: D) -> D {
        let root = m.scale / m.vt.sqrt();
        let width = root * (1. / c - 1. / (c + self.inv_width)) + self.narrow;
        let minimum = 2. * m.vt * (5. * c / m.scale).ln();
        // Continue the depletion root along its tangent below 10 mV
        // to retain finite feedback through the accumulation region.
        let depth = charge_depth + minimum;
        let sqrt_depth = if depth.v > 0.01 {
            depth.sqrt()
        } else {
            0.1 + 5. * (depth - 0.01)
        };
        let short = m.short[0] * m.cox / c * (m.short[1] + m.short[3] * charge_depth) * sqrt_depth;
        if self.depth <= 0. {
            return width + short;
        }
        let [a, b, d, e, built_in] = self.scp;
        let delta = (root - (2. * QE * SI * self.base * 1e6).sqrt()) / c + m.vt * self.pocket_v;
        let reference = 2. / 38.68283 * (m.doping / 1.04e16).ln();
        let lp = self.depth;
        let reduction = 2. * (built_in - reference) * SI * (2. * SI / (QE * self.pocket)).sqrt()
            / (lp * lp)
            / c;
        width
            + short
            + delta * reduction * positive(charge_depth, 0.01).sqrt() * (a + b * charge_depth / lp)
            - e / ((d + vds).sq() + 1e-20)
    }

    // Prevent gate feedback from turning the body transconductance around
    // under reverse body bias. The bound is evaluated once per temperature.
    pub(super) fn limit(&self, m: &HiSim) -> f64 {
        let sc = m.short[3];
        if self.clamp >= 0. || sc <= 0. || m.short[0] <= 0. {
            return sc;
        }
        let c = m.cox;
        let t = m.vt;
        let a = m.scale / c;
        let estimate = |gate: f64| {
            let mut psi = 0.;
            for _ in 0..4 {
                psi = m.potential + 2. * t * ((gate - psi) / a).max(1e-20).ln();
            }
            psi
        };
        let drive = 2. - m.vfb;
        let depth = estimate(drive) - self.clamp;
        let shift = self.shift(m, D::var(depth, 0), D::c(0.), D::c(c));
        let gate = drive + shift.v;
        let psi = estimate(gate);
        let z = gate - psi;
        let y = ((psi - self.clamp) / t - 1.).max(1e-20).sqrt();
        let r = z + a * y;
        let n = ((psi - m.potential) / t).exp();
        let max = (r + 0.5 * a * n / y) / (t * (2. * z * r / (a * a) - n));
        let x = (depth + 2. * t * (5. / a).ln()).sqrt();
        let limit = sc + (max - shift.g[0]) / (m.short[0] * (x + 0.5 * depth / x));
        if limit < 0.999 * sc {
            limit.max(1e-20)
        } else {
            sc
        }
    }

    pub(super) fn channel(&self, m: &HiSim, gate: D, b: D, ds: D, c: D, vz: D) -> (D, D, D) {
        let mut mid = D::c(m.potential);
        let a = SI * QE * m.doping / c.sq();
        let n = m.saturation;
        for _ in 0..32 {
            let g = gate + self.shift(m, mid - b - vz, ds + 2. * vz, c);
            let ps = if g.v < b.v {
                b + accumulation(g - b, m.vt, c, m.scale, 2. * m.vt * (5. * c / m.scale).ln())
            } else {
                m.surface(g, b, D::c(0.), c)
            };
            let sat = positive(
                g + vz + a * (1. - positive(1. + 2. * (g - b - m.vt) / a, 0.05).sqrt()),
                0.01,
            );
            let end = ds / (1. + (ds / sat).maxf(1e-25).powf(n)).powf(1. / n);
            let pd = if g.v < b.v {
                ps
            } else {
                m.surface(g, b, end, c)
            };
            let target = ps + bias(channel_drop(ds, ps, pd), self.pz);
            if (target.v - mid.v).abs() < 1e-11
                && mid
                    .g
                    .iter()
                    .zip(target.g)
                    .all(|(x, y)| (x - y).abs() < 1e-8)
            {
                return (g, ps, pd);
            }
            mid = target;
        }
        (D::c(f64::NAN), D::c(f64::NAN), D::c(f64::NAN))
    }

    pub(super) fn parasitic(&self, ds: D, ps: D, span: D, b: D, c: D, vz: D) -> D {
        let v = ds + 2. * vz;
        let potential = ps + bias((ds - span).maxf(0.), 0.01);
        let [a, p, t, r] = self.punch;
        let punch =
            a * positive(1.1 - potential, 0.05).powf(p) * (1. + v * (t + r * (potential - b - vz)));
        c * span * (punch + self.gdl * v).maxf(0.)
    }
}

impl Profile {
    pub(super) fn body(&self, m: &HiSim, v: D) -> (D, D) {
        let bulk = 2. / 38.68283 * (self.base * 1e6 / 1.04e16).ln();
        let limit = 0.8f64.min(m.potential.min(bulk) - self.vadd);
        let half = 0.5 * limit;
        if v.v <= half {
            return (v, D::c(1.));
        }
        let x = (v - half) / half;
        let den = 1. + x + x.sq() + x.sq() * x + x.sq().sq();
        let slope = (1. + 2. * x + 3. * x.sq() + 4. * x.sq() * x) / den.sq();
        (limit - half / den, slope)
    }

    pub(super) fn overlap_charge(&self, m: &HiSim, vg: D, body: D, psi: D) -> (D, D) {
        if m.drift_charge == 0. {
            return (
                -m.cox
                    * m.width
                    * (m.overlap_length * vg - (1.2 - psi) * self.slope * (self.magnitude + vg)),
                D::c(0.),
            );
        }
        let gate = body - vg + m.drift_flat;
        let b = self.body(m, body).0;
        let x = gate - b;
        let scale = m.width * m.overlap_length;
        if x.v <= 1e-10 {
            // The accumulation charge follows the cubic expansion of
            // the majority-carrier Poisson integral with band limiting.
            let limited = accumulation(x, m.vt, D::c(m.cox), m.drift_charge, D::c(m.drift_limit));
            return (scale * m.cox * (x - limited), D::c(0.));
        }
        // Depletion plus inversion of the oppositely doped overlap.
        let surface = m.solve(
            gate,
            b,
            D::c(0.),
            D::c(m.cox),
            m.drift_charge,
            m.over_potential,
        );
        let u = (surface - b) / m.vt;
        let bulk = m.drift_charge * depletion(u);
        let total = m.cox * (gate - surface);
        (scale * bulk, scale * (total - bulk))
    }
}

// Polynomial continuation of the majority and minority charge integrals
// near flat band, avoiding cancellation in exp(u) - u - 1.
pub(super) fn depletion(u: D) -> D {
    if u.v >= 5. {
        return (u - 1.).sqrt();
    }
    let r = 2.0f64.sqrt();
    u * (r / 2.
        + u * (-r / 12.
            + u * ((187. - 112. * r) / 1600.
                + u * ((-131. + 88. * r) / 4000. + u * (1509. - 1040. * r) / 600000.))))
}
pub(super) fn inversion(u: D) -> D {
    (u * u * u * (0.29693154855771 + u * (-0.07053654284009762 + u * 0.00611528889513318))).sq()
}
impl Profile {
    pub(super) fn leakage(
        &self,
        m: &HiSim,
        biases: [D; 7],
        id: D,
        contacts: [usize; 2],
        reverse: bool,
    ) -> [D; 2] {
        let [ds, b, gate, g, ps, span, vz] = biases;
        let mut out = [D::c(0.); 2];
        if let Some([a, beta, r, off, drain, bulk, exp]) = self.gidl {
            let c = self.oxide(m, gate, b);
            let refbody = 2. / 38.68283 * (m.doping / 1.04e16).ln();
            let depletion = m.scale * ((refbody - b - vz) / m.vt).maxf(1e-24).sqrt() / c;
            let narrow = m.scale / m.vt.sqrt() * (1. / c - 1. / (c + self.inv_width)) + self.narrow;
            let offset = drain * (g - gate - narrow) - bulk * depletion;
            for (i, (vd, vg, vj)) in [(ds, gate + m.vfb, ds - b), (-ds, gate + m.vfb - ds, -b)]
                .into_iter()
                .enumerate()
            {
                if vj.v <= 0. {
                    continue;
                }
                let field =
                    positive((r * (vd + off) - vg + offset) / self.quantum[3], 1.).maxf(1e-30);
                let barrier = beta * m.gap.powf(1.5) / field.powf(exp);
                if barrier.v < 34. {
                    let j = vj.sq() * vj;
                    // HiSIM2 uses this empirical small-signal slope also
                    // when the exponent GIDL7 differs from one.
                    let factor = a * QE * m.width / m.gap.sqrt() * (-barrier.v).exp() * field.v;
                    let slope = factor * (2. + barrier.v * field.v.powf(1. - exp));
                    out[i] = field.chain(factor * field.v, slope) * j / (0.5 + j);
                }
            }
        }
        // HiSIM2 stamps the source-side leakage derivative with
        // source-referenced coordinates in the external terminal order.
        let [drain, source] = contacts;
        let branch = usize::from(!reverse);
        out[branch].g.swap(drain, source);
        if let Some([vg, vb, length, a, beta, vd]) = self.sub {
            if (ps - b).v >= 3. * m.vt && id.v != 0. && a > 0. {
                let q = QE * SI * m.doping / m.cox.powi(2);
                let sat = vg * g
                    + q * (1.
                        - positive(1. + 2. * (vg * g - m.vt - vb * (b + vz)) / q, 1e-3).sqrt());
                let excess = positive(
                    vd * (ds + 2. * vz) + ps + bias((ds - span).maxf(0.), self.pz) - length * sat,
                    1e-3,
                );
                out[0] = out[0] + a * id * excess * (-beta / excess).lexp();
            }
        }
        out
    }
}

impl Profile {
    pub(super) fn gate_current(&self, m: &HiSim, values: [D; 9]) -> [D; 3] {
        let Some([a, barrier, channel, coupling, ey0, v0, scale, s0, s1, s2, b0, b1, b2]) =
            self.tunnel
        else {
            return [D::c(0.); 3];
        };
        let [ds, body, gate, g, ps, span, vz, qi, ey] = values;
        let vgs = gate + m.vfb;
        let area = m.length * m.width;
        let tox = self.quantum[3];
        let mut ig = D::c(0.);
        if (ps - body).v >= 3. * m.vt && qi.v > 0. {
            let vd = ds + 2. * vz;
            let end = ps + bias((ds - span).maxf(0.), self.pz) + vd;
            let field = (gate + vz + coupling * (g - gate) * m.length - channel * end) / tox;
            let factor = (positive(vgs + vz, 1e-3) - self.vadd) / 0.1;
            let e = positive(field * (1. + ey / ey0), 0.01) * (1. - 1. / (1. + factor.sq()));
            let action = barrier * m.gap.powf(1.5) / (e + 1e-20);
            if action.v < 34. {
                ig = 0.5 * a * QE * area / m.gap.sqrt() * scale / (scale + area) * v0 / (v0 + vd)
                    * e.sq()
                    * (-action).exp()
                    * ((qi + m.cox * 1e-12) / m.scale).sqrt();
            }
        }
        let side =
            |v: D| ig + v.v.signum() * s0 * m.width * (v / tox).sq() * ((s2 - s1 * v) * tox).lexp();
        let e = positive((body - gate + b2) / tox, 0.01) + 1e-20;
        let bulk = if b1 / e.v < 34. {
            -b0 * area * e.sq() * (-b1 / e).exp()
        } else {
            D::c(0.)
        };
        [side(vgs - ds), side(vgs), bulk]
    }

    pub(super) fn isolation(&self, m: &HiSim, state: [D; 7]) -> D {
        let Some([n, w, s1, s2, vth, vd]) = self.sti else {
            return D::c(0.);
        };
        let [gate, ds, b, vz, c, mu, length] = state;
        let vt = m.vt;
        let v = b + vz;
        let reference = 2. / 38.68283 * (m.doping / 1.04e16).ln();
        let delta = vth
            + m.short[0] * m.cox / c
                * (reference - v).maxf(1e-10).sqrt()
                * (s1 + s2 * (ds + 2. * vz));
        let drive = gate + vz + delta - vd * ds;
        let charge = (2. * QE * SI * n * vt).sqrt();
        let minority = (m.doping / n).powi(2) * (-m.potential / vt).exp();
        let k = (charge / c).sq();
        let floor = vt - k / (4. * vt) + m.vfb - delta;
        let d = gate + m.vfb + vz - floor - 0.005;
        let eff = floor + 0.5 * (d + (d.sq() + 0.02 * floor.v.signum() * floor).sqrt()) - m.vfb
            + delta
            - v;
        let a = drive + k / (2. * vt) * (1. - positive(1. + 4. * vt * (eff - vt) / k, 0.01).sqrt());
        let z = (drive.sq() / (k * minority)).maxf(1e-30).ln() * drive / (drive / vt + 2.);
        let r = z - a - 0.002;
        let psi = z - 0.5 * (r + (r.sq() + 0.008 * z).maxf(1e-20).sqrt());
        let u = (psi - v) / vt - 1.;
        let q = charge
            * (positive(u + minority * (psi / vt).lexp(), 0.01).sqrt() - positive(u, 0.01).sqrt());
        let ratio = ds / positive(a - psi, 0.1);
        2. * w * vt * mu * q / length * ratio / (1. + ratio.sq().sq().sq()).powf(0.125)
    }
}

pub(super) fn accumulation(x: D, t: f64, c: D, scale: f64, limit: D) -> D {
    let a = t * c / scale;
    let k = 2.0f64.sqrt();
    let y = 7. * k - 9. * a * (x / t - 2.);
    let root = ((8. * (2. + 3. * k * a).powf(3.) + y.sq()).sqrt() - y)
        .maxf(1e-30)
        .powf(1. / 3.);
    let drop = t * (2. + k * root - (4. * k + 12. * a) / root);
    drop / (1. + (drop / limit).sq()).sqrt()
}

#[cfg(test)]
mod tests;

#[test]
fn stable_slope_at_zero_drain_bias() {
    let mut ds = D::c(16. * f64::EPSILON);
    ds.g[0] = 1.;
    let ps = D::c(1.1);
    for ulps in [12., 16., 20.] {
        let mut pd = ps + ulps * f64::EPSILON;
        pd.g[0] = 0.75;
        let drop = channel_drop(ds, ps, pd);
        assert!(drop.v >= 0.);
        assert_eq!(drop.g[0], 0.25);
    }
    let negative = channel_drop(ds, ps, ps + 1e-6);
    assert_eq!((negative.v, negative.g[0]), (0., 0.));
}
