//! HiSIM-HV2 model equations credited to Hiroshima University and STARC.
//! The drift layer and the channel use different carrier concentrations.
//! Their common electrostatic boundary is the drain overlap potential.
use super::{
    need,
    profile::{accumulation, bias, depletion, positive},
    Device, HiSim, D, QE, SI,
};
use crate::Params;

fn upper(x: D, limit: D, delta: f64) -> D {
    let z = limit - x - delta;
    limit - 0.5 * (z + (z.sq() + 4. * delta * limit).sqrt())
}
fn lower(x: D, limit: D, delta: f64) -> D {
    let z = x - limit - delta;
    limit + 0.5 * (z + (z.sq() + 4. * delta * limit).sqrt())
}
fn c(x: f64) -> D {
    D::c(x)
}

#[derive(Clone)]
pub(super) struct Heat {
    resistance: f64,
    capacity: f64,
    fraction: f64,
    pub(super) limit: f64,
}
#[derive(Clone)]
pub(super) struct Hv {
    pub heat: Option<Heat>,
    pub gate_r: f64,
    pub aux: super::Profile,
    pub body_g: Option<[f64; 5]>,
    p: std::sync::Arc<Params>,
    nominal: f64,
    ni: f64,
    base: f64,
    pocket: f64,
    lp: f64,
    l: f64,
    drift: bool,
    series: f64,
    length: f64,
    depth: f64,
    mu: f64,
    velocity: f64,
    power: f64,
    ov: [f64; 2],
    n: [f64; 2],
    dynamic: [bool; 2],
    fringe: f64,
    junction: [(f64, f64); 2],
    sheet: f64,
    rd: f64,
    slope: f64,
}
impl Hv {
    pub fn get(&self, k: &str, x: f64) -> f64 {
        self.p.get(k).copied().unwrap_or(x)
    }
    fn z(&self, k: &str) -> f64 {
        self.get(k, 0.)
    }
    pub fn parameters(
        d: &Device,
        p: &mut Params,
        i: &mut Params,
        label: &str,
    ) -> Result<(), String> {
        let model = &d.model.params;
        for key in "coselfheat cogidl coisub coiigs codfm coisti corg corbnet conqs coadov coovlp coovlps cosym cordrift".split_whitespace() {
            need(model.get(key).is_none_or(|v|matches!(*v,0.|1.)),||format!("{label}: invalid HiSIM-HV2 {key}"))?;
            p.remove(key);
        }
        for group in [
            "coiprv copprv coerrrep",
            "saref sbref muesti1 muesti2 muesti3 nsubpsti1 nsubpsti2 nsubpsti3 nsubp0 nsubwp nsubcw nsubcwp lpext npext mphdfm",
            "scp1 scp2 scp3 sc4 vzadd0 pzadd0",
            "rsh rshg gbmin rbpb rbdb rbsb rdvd rd20 rd21 rd22 rd22d rd23 rd24 rd25 rdvdl rdvdlp rdvds rdvdsp rd23l rd23lp rd23s rd23sp rds rdsp",
            "rdrvmax rdrmuetmp rdrvtmp rdrcx rdrcar rdrdl1 rdrdl2 rdrvmaxw rdrvmaxwp rdrvmaxl rdrvmaxlp rdrmuel rdrmuelp rdrqover rdrbb rdrbbtmp",
            "tpoly novers qovadd ovslp ovmag cvdsover vdiffj cjswg mjsw mjswg pbsw pbswg njsw xti",
            "sub1 sub2 svgs svbs svbsl svds slg sub1l sub2l svgsl svgslp svgswp svgsw svbslp slgl slglp sub1lp",
            "nsti wsti wstil wstilp wstiw wstiwp scsti1 scsti2 vthsti vdsti",
            "gidl1 gidl2 gidl3 gidl4 gidl5 gleak1 gleak2 gleak3 gleak4 gleak5 gleak6 gleak7 glpart1 glksd1 glksd2 glksd3 glkb1 glkb2 glkb3 fn1 fn2 fn3 fvbs",
            "dly1 dly2 dly3 rth0 cth0 powrat rth0w rth0wp rth0nf rthtemp1 rthtemp2 prattemp1 prattemp2 shemax",
            // Inactive coefficients of disabled mechanisms (required zero
            // amplitudes below), including the absent substrate terminal.
            "rdov12 rdov13 subld1lp wl1p wl2p xqy2 pgd2 pgd4 ndeplp muepwp mueplp muepsp mueswp mueslp bs2 qme2 voversp ibpc1lp ptp ptlp gdlp gdld pt4p rdvg12 ninvdwp rdvsub rdvdsub ddrift vbisub nsubsub",
        ]{for key in group.split_whitespace(){p.remove(key);}}
        if model.get("coflick").copied().unwrap_or(0.) == 0. {
            p.remove("nfalp");
            p.remove("cit");
        }
        for (keys,default) in [
            ("coqovsm clm5 qdftvd",1.),
            ("cotemp vmaxt1 vmaxt2 rdov11 subld1 subld1l subld2 xpdv xpvdth xpvdthg wl1 wl2 xqy xqy1 pgd1 ndepl muephw muephl muephs wvth0 muesrl muesrw scp21 scp22 bs1 xti2 cisb cvb ctemp cisbk divx clm6 wfc qme1 qme3 vovers ibpc1 ibpc1l ibpc2 ptl pt2 gdl pt4 rdvg11 tcjbd tcjbs tcjbdsw tcjbssw tcjbdswg tcjbsswg dlyov rdtemp1 rdtemp2 rdvdtemp1 rdvdtemp2 ninvd ninvdw ninvdt1 ninvdt2 rdvb",0.),
        ]{
            for key in keys.split_whitespace(){if p.get(key)==Some(&default){p.remove(key);}}
        }
        i.retain(|k, _| !matches!(k.as_str(), "nsubcdfm" | "sa" | "sb" | "sd"));
        Ok(())
    }
    pub fn build(
        d: &Device,
        m: &mut HiSim,
        [l, w, nominal, ni, l1, l2, source, drain]: [f64; 8],
        label: &str,
    ) -> Result<Self, String> {
        let p = &d.model.params;
        let get = |key: &str, x: f64| p.get(key).copied().unwrap_or(x);
        let ip = |key: &str, x: f64| d.params.get(key).copied().unwrap_or(x);
        let sym = get("cosym", 0.) == 1.;
        // With zero overlap doping there is no conductive drift layer.
        let requested = get("cordrift", 1.) == 1.;
        let drift = requested && get("nover", 3e16) > 0.;
        let series = if requested || (get("rd", 0.) == 0. && get("rs", 0.) == 0.) {
            0.
        } else {
            get("corsrd", 3.)
        };
        let tr = m.temp / nominal;
        let dt = m.temp - nominal;
        let gap = get("eg0", 1.1785) - nominal * (90.25e-6 + nominal * 1e-7);
        let intrinsic =
            gap - dt * (get("bgtmp1", 9.025e-5) + get("bgtmp2", 1e-7) * (m.temp + nominal));
        let activation = (gap * tr - intrinsic) / m.vt + get("xti", 2.) * tr.ln();
        let js = get("js0", 5e-7) * (activation / m.ideality).exp();
        let side = get("js0sw", 0.) * (activation / get("njsw", 1.)).exp();
        m.diode = [
            ip("ad", 0.) * js + ip("pd", 0.) * side,
            ip("as", 0.) * js + ip("ps", 0.) * side,
        ];
        let um = l * 1e6;
        let wu = w * 1e6;
        let base = get("nsubc", 3e17);
        let adjust = if get("codfm", 0.) == 1. {
            ip("nsubcdfm", base) - base
        } else {
            0.
        };
        m.phonon[0] *= 1. + get("mphdfm", -0.3) * ((base + adjust) / base).ln();
        let mut shared = p.clone();
        // These three effects use the same channel quantities as HiSIM2.
        shared.remove("cogidl");
        shared.remove("coiigs");
        let aux = super::Profile::build(
            &mut shared,
            &mut d.params.clone(),
            [l, w, m.length, m.width, m.nf, get("tox", 7e-9)],
            label,
        )?;
        let (sa, sb, sd) = (ip("sa", 0.), ip("sb", 0.), ip("sd", 0.));
        let stress = |name: &str| {
            if sa <= 0. || sb <= 0. || (m.nf > 1. && sd <= 0.) {
                return 1.;
            }
            let a = 0.01 * get(&format!("{name}1"), 0.);
            let b = get(&format!("{name}2"), 0.);
            let exponent = get(&format!("{name}3"), 1.);
            let weight = |u: f64, v: f64, mid: f64| 0.5 / (u + mid) + 0.5 / (v + mid);
            let f = |inv: f64| 1. + (a * inv).powf(exponent) / (1. + b);
            let mean = (0..m.nf as usize)
                .map(|j| weight(sa, sb, l * 0.5 + j as f64 * (l + sd)))
                .sum::<f64>()
                / m.nf;
            f(mean) / f(weight(get("saref", 1e-6), get("sbref", 1e-6), l * 0.5))
        };
        m.phonon[0] *= stress("muesti");
        let base = (base + adjust) * 1e6 * (1. + get("nsubcw", 0.) / wu.powf(get("nsubcwp", 1.)));
        let pocket = (get("nsubp", 1e18) + adjust) * 1e6;
        let lp = get("lp", 15e-9);
        let ps =
            pocket * (1. + get("nsubp0", 0.) / wu.powf(get("nsubwp", 1.))) * stress("nsubpsti");
        let le = get("lpext", 1e-50);
        let edge = (0.5 * l - lp).max(0.);
        m.doping = if l > lp {
            base + (ps - base) * lp / l
        } else {
            ps + (ps - base) * (1. - l / lp)
        };
        if le > 0. {
            m.doping +=
                (get("npext", 5e17) * 1e6 + adjust * 1e6 - base) * le * edge / (edge + le) / l;
        }
        m.potential = 2. * m.vt * (m.doping / ni).ln();
        m.scale = (2. * SI * QE * m.doping * m.vt).sqrt();
        let n = get("nover", 3e16) * 1e6;
        let depth = get("xldld", 1e-6);
        let mu =
            1e-4 * get("rdrmue", 1e3) * (1. + get("rdrmuel", 0.) / um.powf(get("rdrmuelp", 1.)))
                / tr.powf(get("rdrmuetmp", 0.));
        let velocity = 0.01
            * get("rdrvmax", 3e7)
            * (1. + get("rdrvmaxl", 0.) / um.powf(get("rdrvmaxlp", 1.)))
            * (1. + get("rdrvmaxw", 0.) / wu.powf(get("rdrvmaxwp", 1.)))
            / (1.8 + 0.4 * tr + 0.1 * tr * tr + get("rdrvtmp", 0.) * (tr - 1.));
        let power = get("rdrbb", 1.) + get("rdrbbtmp", 0.) * (m.temp - nominal);
        let rd = get("rd", 0.);
        let rs = get("rs", if sym { rd } else { 0. });
        let sheet = get("rsh", 0.) * ip("nrd", 1.) * m.nf;
        let length = l1 + l2;
        let width = m.width;
        let factor = (l1 * 1e6 * get("rdslp1", 0.) + get("rdict1", 1.))
            * (l2 * 1e6 * get("rdslp2", 1.) + get("rdict2", 0.));
        let rd_scale = 1. + get("rds", 0.) / (wu * um).powf(get("rdsp", 1.));
        let base_r = |r: f64| lower(c(r * rd_scale), c(0.005 * r), 0.01 * r).v;
        let slope = if rd > 0. || rs > 0. {
            0.01 * get("rdvd", 0.07)
        } else {
            0.
        };
        let slope_scale = factor
            * (1. + get("rdvds", 0.) / (wu * um).powf(get("rdvdsp", 1.)))
            * (-get("rdvdl", 0.) * um.powf(get("rdvdlp", 1.))).exp();
        let slope = lower(
            slope
                * upper(
                    lower(c(slope_scale), c(slope_scale), 0.01),
                    c(slope_scale),
                    5e-5,
                ),
            c(0.005 * slope),
            0.01 * slope,
        )
        .v;
        let rd = base_r(rd) * factor;
        m.resistance = if drift {
            length / (QE * mu * width * n * depth.hypot(get("rdrdjunc", 1e-6)))
        } else if matches!(series, 1. | 3.) {
            (rd + slope) / width + sheet
        } else {
            0.
        };
        m.source_r = if matches!(series, 1. | 3.) && rs > 0. {
            (base_r(rs) + if sym { 0.02 * slope } else { 0. }) / width
                + get("rsh", 0.) * ip("nrs", 1.) * m.nf
        } else {
            0.
        };
        let source = if sym && !p.contains_key("lovers") && !p.contains_key("lover") {
            drain
        } else {
            source
        };
        let co = get("coovlp", 1.);
        let fringe = 2. * 3.453133e-11 / std::f64::consts::PI
            * width
            * (1. + get("tpoly", 2e-7) / get("tox", 7e-9)).ln();
        let gate_r = if get("corg", 0.) == 1. {
            get("rshg", 0.) * width / (3. * l)
        } else {
            0.
        };
        let body_g = if get("corbnet", 0.) == 1. {
            Some(["rbpb", "rbdb", "rbsb"].map(|k| get("gbmin", 1e-12) + 1. / get(k, 50.)))
                .map(|[a, b, c]| [a, b, c, 0., 0.])
        } else {
            None
        };
        need(
            base > 0. && pocket > 0. && mu > 0. && velocity > 0. && depth > 0. && power > 0.,
            || format!("{label}: invalid HiSIM-HV2 geometry or transport parameters"),
        )?;
        let heat = if get("coselfheat", 0.) == 1. && get("rth0", 0.1) > 0. {
            let resistance = (0.01 * get("rth0", 0.1)
                + dt * (get("rthtemp1", 0.) + (m.temp + nominal) * get("rthtemp2", 0.)))
                * (1. + get("rth0w", 0.) / wu.powf(get("rth0wp", 1.)))
                / (m.m * width * m.nf.powf(get("rth0nf", 0.)));
            let capacity = 100. * get("cth0", 1e-7) * m.m * width;
            let ratio = get("powrat", 1.);
            let fraction = if ratio == 1. {
                1.
            } else {
                upper(
                    lower(
                        c(ratio
                            + dt * (get("prattemp1", 0.)
                                + (m.temp + nominal) * get("prattemp2", 0.))),
                        c(0.),
                        0.05,
                    ),
                    c(1.),
                    0.05,
                )
                .v
            };
            let limit = get("shemax", 500.);
            need(resistance > 0. && capacity >= 0. && limit > 0., || {
                format!("{label}: invalid thermal network")
            })?;
            Some(Heat {
                resistance,
                capacity,
                fraction,
                limit,
            })
        } else {
            None
        };
        Ok(Self {
            heat,
            p: std::sync::Arc::new(p.clone()),
            aux,
            base,
            pocket,
            lp,
            l,
            nominal,
            ni,
            drift,
            series,
            length,
            depth,
            mu,
            velocity,
            power,
            ov: [drain, source],
            n: [n, get("novers", if sym { n * 1e-6 } else { 1e17 }) * 1e6],
            dynamic: [co != 0., get("coovlps", if sym { co } else { 0. }) != 0.],
            fringe,
            gate_r,
            body_g,
            junction: [(ip("ad", 0.), ip("pd", 0.)), (ip("as", 0.), ip("ps", 0.))],
            sheet,
            rd,
            slope,
        })
    }
    pub fn allocate(&self, owner: &mut Vec<usize>) {
        if self.gate_r > 0. {
            owner.push(1);
        }
        if self.body_g.is_some() {
            owner.extend([3, 3, 3]);
        }
        if self.aux.delays.is_some() {
            owner.extend([1, 1]);
        }
        if self.heat.is_some() {
            owner.push(2);
        }
    }
    fn phi(&self, n: f64) -> f64 {
        2. / 38.68283 * (n / 1.04e16).ln()
    }
    pub fn body(&self, m: &HiSim, b: D) -> (D, D) {
        let delta = self.get("vzadd0", 0.01);
        let limit = upper(c(m.potential - delta), c(0.8), 0.1)
            .v
            .min(self.phi(m.doping) - delta)
            .min(self.phi(self.base) - delta);
        let half = limit * 0.5;
        if b.v <= half {
            return (b, c(1.));
        }
        let x = (b - half) / half;
        let den = 1. + x + x.sq() + x.sq() * x + x.sq().sq();
        (
            limit - half / den,
            (1. + 2. * x + 3. * x.sq() + 4. * x.sq() * x) / den.sq(),
        )
    }
    pub fn saturation(&self, m: &HiSim, gate: D, b: D) -> D {
        let a = SI * QE * m.doping / m.cox.powi(2);
        let v = gate
            + a * (1.
                - positive(
                    1. + 2. * (gate - m.vt * self.nominal / m.temp - b) / a,
                    1e-3,
                )
                .sqrt());
        lower(v - self.phi(self.base), c(0.1), 0.05)
    }
    pub fn channel(&self, m: &HiSim, gate: D, b: D, ds: D, slope: D) -> (D, D, D) {
        let shift = bias(ds * slope, self.get("vzadd0", 0.01)).maxf(1e-12);
        let body = b + shift;
        let d = ds + 2. * shift;
        let phi = self.phi(m.doping);
        let base = self.phi(self.base);
        let depth = phi - upper(body, c(0.95 * phi), 0.001);
        let factor = 2. * (self.get("vbi", 1.1) - phi) * SI / m.cox * (2. * SI * depth / QE).sqrt();
        let mut g = gate
            + factor / (m.doping.sqrt() * (self.l - self.get("parl2", 1e-8)).powi(2))
                * (m.short[1] + m.short[2] * d * (1. + self.z("sc4") * depth) + m.short[3] * depth);
        if self.lp > 0. {
            let qb = (2. * SI * QE * m.doping * (phi - body)).sqrt() / m.cox;
            let refq = (2. * SI * QE * self.base * (base - body)).sqrt() / m.cox;
            let bend = upper(body, c(0.93 * phi), 1e-3);
            let qlim = (2. * SI * QE * m.doping * (phi - bend)).sqrt() / m.cox;
            let pocket = factor / (self.pocket.sqrt() * self.lp.powi(2))
                * (self.z("scp1") + self.z("scp2") * d + self.z("scp3") * depth / self.lp);
            g = g + pocket * (phi - base + qb - refq) + qb - qlim;
        }
        let ox = c(m.cox);
        if g.v < b.v {
            let surface = b + accumulation(
                g - b,
                m.vt,
                ox,
                m.scale,
                c(2. * m.vt * (100. * m.cox / m.scale).ln()),
            );
            return (g, surface, surface);
        }
        let ps = m.surface(g, b, c(0.), ox);
        let a = SI * QE * m.doping / ox.sq();
        let limit = positive(
            g + a * (1. - positive(1. + 2. * (g - m.vt - body) / a, 0.001).sqrt()),
            0.01,
        );
        let v = ds / (1. + (ds / limit).maxf(1e-25).powf(m.saturation)).powf(1. / m.saturation);
        (g, ps, m.surface(g, b, v, ox))
    }
    pub fn access(&self, m: &HiSim, id: D, ds: D, external: D, gate: D, body: D) -> D {
        if !matches!(self.series, 2. | 3.) {
            return id;
        }
        let lg = self.l * 1e6;
        let area = (m.width + 2. * self.z("xwd")) * 1e6 * lg;
        let coeff = 0.01
            * self.get("rd23", 0.005)
            * (1. + self.z("rd23s") / area.powf(self.get("rd23sp", 1.)))
            * (-self.z("rd23l") * lg.powf(self.get("rd23lp", 1.))).exp();
        let mut gain = if coeff > 0. {
            positive(c(coeff), 1e-8)
        } else {
            c(0.)
        };
        if self.z("rd20") > 0. {
            let low = lower(0.01 * self.z("rd24") * (gate - self.z("rd25")), gain, 1e-4);
            gain = upper(low, gain * (1. + self.z("rd20")), 1e-4);
        }
        let drive = external.maxf(0.) + 1e-12;
        let r = (gain * drive.powf(self.get("rd21", 1.))
            + body * 0.01 * self.z("rd22") * drive.powf(self.z("rd22d")))
            / m.width;
        id / (1. + id * r / (ds + 1e-12))
    }
    fn overlap(&self, m: &HiSim, n: f64, vg: D, b: D) -> (D, D, D) {
        let phi = 2. * m.vt * (n / self.ni).ln();
        let scale = (2. * SI * QE * n * m.vt).sqrt();
        let gate = b - vg - m.drift_flat;
        let b = self.body(m, b).0 + 1e-12;
        let x = gate - b;
        let surface = if x.v < 0. {
            b + accumulation(x, m.vt, c(m.cox), scale, c(m.gap - phi))
        } else {
            m.solve(gate, b, c(0.), c(m.cox), scale, phi)
        };
        let total = m.cox * (gate - surface);
        if x.v <= 0. {
            return (surface, total, c(0.));
        }
        let u = (surface - b) / m.vt;
        let major = depletion(u);
        let pref = ((b - phi) / m.vt).lexp();
        let minority = if u.v < 5. {
            pref * super::profile::inversion(u)
        } else {
            ((surface - phi) / m.vt).lexp() - pref
        };
        let bulk = scale * major;
        let inversion = scale * minority / ((major.sq() + minority).maxf(1e-50).sqrt() + major);
        (surface, bulk, (bulk + inversion) - bulk)
    }
    fn resistance(&self, m: &HiSim, drop: D, db: D, external: D, surface: D, bulk: D) -> D {
        let magnitude = if drop.v < 0. { -drop } else { drop };
        let vz = self.get("vzadd0", 0.01);
        if !self.drift {
            let u = if external.v < 0. { -external } else { external };
            let r = self.rd
                + self.slope
                    * if external.v < 0. {
                        c(2. * vz)
                    } else {
                        u + 2. * bias(u, vz)
                    };
            return self.sheet + upper(lower(r, r, 1e-4), r, 5e-7) / m.width;
        }
        let drive = magnitude + 2. * bias(magnitude, vz);
        let field = self.mu * drive / (self.velocity * self.length);
        let mu = self.mu / (1. + field.powf(self.power)).powf(1. / self.power);
        let signed = if drop.v < 0. { -drive } else { drive };
        let density = self.n[0]
            * (1.
                + self.get("rdrcar", 1e-8) * field / (1. + field) * signed
                    / (self.length - self.z("rdrdl2")))
            - bulk * self.get("rdrqover", 1e5) / QE;
        let k = 2. * SI / (QE * self.n[0]);
        let depth = self.get("rdrdjunc", 1e-6);
        let bulk_width = (k * positive(-surface, 0.01)).sqrt();
        let pn = upper(
            (k * (self.base / (self.base + self.n[0])) * positive(db + self.get("vbi", 1.1), 0.01))
                .sqrt(),
            c(self.depth),
            0.01 * self.depth,
        );
        let cx = self.z("rdrcx");
        let path = depth.hypot(self.depth)
            * positive(
                1. - cx * (bulk_width / depth + pn / self.depth),
                0.01 * (1. - cx),
            );
        let r = (self.length + self.z("rdrdl1")) / (m.width * QE * path * mu * density.maxf(1.));
        self.sheet
            + if r.v < 999000. {
                r
            } else {
                let x = r - 999000.;
                999000. + x / (1. + (x / 1000.).sq().sq()).powf(0.25)
            }
    }
    pub fn stamp(
        &self,
        m: &HiSim,
        v: &[D],
        i: &mut [D],
        q: &mut [D],
        [drain, source, gate, body, d, s]: [usize; 6],
        [ps, pd, id, qi, g, ds, ey]: [D; 7],
        apart: &mut [[f64; 2]; 2],
    ) -> Option<D> {
        let voltage = |a: usize, b: usize| m.sign * (v[a] - v[b]);
        let mut drift = None;
        let raw = voltage(body, s);
        let (b, slope) = self.body(m, raw);
        let vgs = voltage(gate, s);
        let vg = vgs - m.vfb;
        let vz = bias(ds * slope, self.get("vzadd0", 0.01)).maxf(1e-12);
        let span = pd - ps;
        let [ld, ls] = self
            .aux
            .leakage(m, [ds, b, vg, g, ps, span, vz], id, [d, s], d != drain);
        i[d] = i[d] + ld;
        i[s] = i[s] + ls;
        i[body] = i[body] - ld - ls;
        let tox = self.get("tox", 7e-9);
        if self.z("cogidl") != 0. {
            let drive = upper(100. * ds.sq(), ds, 1e-5);
            for (node, v, gate_bias, j) in
                [(d, drive, vgs, ds - raw), (s, -drive, vgs - drive, -raw)]
            {
                if j.v <= 0. {
                    continue;
                }
                let e = positive(
                    (self.get("gidl3", 0.9) * (v + self.z("gidl4")) - gate_bias
                        + self.get("gidl5", 0.2) * (g - vg))
                        / tox,
                    1.,
                );
                let barrier = self.get("gidl2", 3e7) * 100. * m.gap.powf(1.5) / (e + 1e-50);
                if barrier.v < 34. {
                    let cube = j.sq() * j;
                    let leak = self.get("gidl1", 2.) * 0.1 * QE * m.width / m.gap.sqrt()
                        * e.sq()
                        * (-barrier).exp()
                        * cube
                        / (0.5 + cube);
                    i[node] = i[node] + leak;
                    i[body] = i[body] - leak;
                }
            }
        }
        if self.z("coiigs") != 0. {
            let area = m.length * m.width;
            let vd = ds + 2. * vz;
            let mut ig = c(0.);
            if qi.v > 0. {
                let end = ps + bias((ds - span).maxf(0.), self.get("pzadd0", 0.005)) + vd;
                let potential = vg + vz + self.get("gleak4", 4.) * 100. * m.length * (g - vg)
                    - self.get("gleak3", 0.06) * end;
                let factor = (positive(vgs + vz, 1e-3) - self.get("vzadd0", 0.01)) / 0.1;
                let e = positive(
                    potential.sq() / tox * (1. + ey / (self.get("gleak5", 7500.) * 100.)),
                    0.01,
                ) * (1. - 1. / (1. + factor.sq()));
                let barrier = self.get("gleak2", 1e7) * 100. * m.gap.powf(1.5) / (e + 1e-20);
                if barrier.v < 34. {
                    let scale = self.get("gleak7", 1e-6) * 1e-4;
                    let v0 = self.get("gleak6", 0.25);
                    ig = self.get("gleak1", 50.) * QE * area / m.gap.sqrt() * scale
                        / (scale + area)
                        * v0
                        / (v0 + vd)
                        * e.sq()
                        * (-barrier).exp()
                        * ((qi + m.cox * 1e-12) / m.scale).sqrt();
                }
            }
            let side = |v: D| {
                v.v.signum()
                    * self.get("glksd1", 1e-15)
                    * 1e-8
                    * m.width
                    * (v / tox).sq()
                    * ((self.get("glksd3", -1e3) - self.get("glksd2", 1e3) * v) * 100. * tox).lexp()
            };
            let e = positive((raw - vg + self.z("glkb3")) / tox, 0.01) + 1e-20;
            let barrier = 100. * self.get("glkb2", 1.) / e;
            let mut bulk = if barrier.v < 34. {
                -self.get("glkb1", 5e-16) * area * e.sq() * (-barrier).exp()
            } else {
                c(0.)
            };
            let field =
                (vgs + vz - self.get("fvbs", 0.012) * (b + vz) - (g - vg) + self.z("fn3")) / tox;
            let barrier = 100. * self.get("fn2", 1.7e-4) * m.gap.powf(1.5);
            let fnscale = QE * self.get("fn1", 50.) * m.width * self.l / m.gap.sqrt();
            if field.v < -0.5 * barrier {
                bulk = bulk + fnscale * 0.25 * barrier.powi(2) * 2f64.exp();
            } else if field.v != 0. && -barrier / field.v >= -34. {
                bulk = bulk + fnscale * field.sq() * (-barrier / field).lexp();
            }
            let f = self.get("glpart1", 0.5);
            for (node, current) in [
                (d, side(vgs - ds) + ig * f),
                (s, side(vgs) + ig * (1. - f)),
                (body, bulk),
            ] {
                i[node] = i[node] - current;
                i[gate] = i[gate] + current;
            }
        }
        for (j, (pin, outer)) in [(drain, 0), (source, 2)].into_iter().enumerate() {
            let junction = if self.body_g.is_some() {
                body + 1 + j
            } else {
                body
            };
            let u = voltage(junction, outer);
            let nvt = m.ideality * m.vt;
            let threshold = self.get("vdiffj", 0.0006) * (m.temp / self.nominal).powi(2);
            let knee = nvt * (1. + threshold / (m.diode[j] + 1e-50)).ln();
            let current = if m.diode[j] == 0. {
                c(0.)
            } else if u.v < knee {
                m.diode[j] * ((u / nvt).exp() - 1.)
            } else {
                threshold + (m.diode[j] + threshold) * (u - knee) / nvt
            };
            let current = current / m.nf;
            i[junction] = i[junction] + current;
            i[outer] = i[outer] - current;
            let mut cap = c(0.);
            let (area, perimeter) = self.junction[j];
            let edge = perimeter.min(m.width * m.nf);
            for (extent, suffix, cj, grade) in [
                (area, "", 5e-4, 0.5),
                (perimeter - edge, "sw", 5e-10, 0.33),
                (edge, "swg", 5e-10, 0.33),
            ] {
                if extent == 0. {
                    continue;
                }
                let phi = self.get(&format!("pb{suffix}"), 1.);
                let n = self.get(&format!("mj{suffix}"), grade);
                cap = cap
                    + extent * self.get(&format!("cj{suffix}"), cj) / m.nf
                        * if u.v < 0. {
                            phi * (1. - (1. - u / phi).powf(1. - n)) / (1. - n)
                        } else {
                            u * (1. + 0.5 * n * u / phi)
                        };
            }
            apart[j][0] = cap.v;
            q[junction] = q[junction] + cap;
            q[outer] = q[outer] - cap;
            let add = self.get("coadov", 1.) != 0.;
            let vg = voltage(gate, outer);
            let mut linear = self.fringe;
            if !self.dynamic[j] {
                linear +=
                    m.width * self.get(if j == 0 { "cgdo" } else { "cgso" }, m.cox * self.ov[j]);
            }
            if add {
                apart[j][1] = linear * vg.v;
                q[outer] = q[outer] - linear * vg;
            }
            let mut potential = c(0.);
            let mut carriers = c(0.);
            if self.dynamic[j] && self.n[j] > 0. {
                let split = self.z("cvdsover");
                for (node, fraction) in [(pin, 1. - split), (outer, split)] {
                    if fraction == 0. {
                        continue;
                    }
                    let (surface, bulk, inversion) =
                        self.overlap(m, self.n[j], voltage(gate, node), voltage(body, node));
                    let extra = if node == pin {
                        self.z("qovadd") * (ds - pd + ps) * if pin == d { 1. } else { -1. }
                    } else {
                        c(0.)
                    };
                    if node == pin {
                        potential = surface;
                        carriers = bulk;
                    }
                    if add {
                        let area = m.width * self.ov[j] * fraction;
                        q[node] = q[node] + area * (bulk + extra);
                        q[body] = q[body] + area * inversion;
                    }
                }
            } else if add && self.dynamic[j] && self.ov[j] > 0. {
                let end = if pin == d { pd - ds } else { ps };
                let vg = voltage(gate, pin);
                q[pin] = q[pin]
                    - m.width
                        * m.cox
                        * (self.ov[j] * vg
                            - 0.01
                                * self.get("ovslp", 2.1e-7)
                                * (1.2 - end)
                                * (self.get("ovmag", 0.6) + vg));
            }
            if j == 0 && pin != outer {
                drift = Some(self.resistance(
                    m,
                    voltage(outer, pin),
                    voltage(pin, body),
                    voltage(0, 2),
                    potential,
                    carriers,
                ));
            }
        }
        q[body] = q[body] - self.z("cgbo") * self.l * voltage(gate, body);
        drift
    }
}

// Heat flow returns to the external source. That makes the temperature
// rise invariant under a common electrical potential shift. Integrate
// stored heat on the same internal node as the dissipated channel power.
impl Hv {
    // Update just the material properties affected by channel temperature.
    // Geometry, doping, contacts and layout corrections stay fixed.
    fn heated(m: &HiSim, t: f64) -> HiSim {
        let mut hot = m.clone();
        let h = hot.hv2.as_mut().expect("HiSIM-HV2 thermal mode");
        let tr = t / h.nominal;
        let tr0 = m.temp / h.nominal;
        let dt = t - h.nominal;
        let gap = h.get("eg0", 1.1785) - h.nominal * (90.25e-6 + h.nominal * 1e-7);
        let eg = gap - dt * (h.get("bgtmp1", 9.025e-5) + h.get("bgtmp2", 1e-7) * (t + h.nominal));
        hot.temp = t;
        hot.vt = t * 1.3806226e-23 / QE;
        hot.gap = gap
            + h.z("egig")
            + h.z("igtemp2") * (1. / t - 1. / h.nominal)
            + h.z("igtemp3") * (1. / t.powi(2) - 1. / h.nominal.powi(2));
        let activation = (gap * tr - eg) / hot.vt;
        h.ni = 1.04e16 * tr.powf(1.5) * (0.5 * activation).exp();
        hot.potential = 2. * hot.vt * (m.doping / h.ni).ln();
        hot.scale = (2. * SI * QE * m.doping * hot.vt).sqrt();
        let exponent = activation + h.get("xti", 2.) * tr.ln();
        let js = h.get("js0", 5e-7) * (exponent / m.ideality).exp();
        let side = h.z("js0sw") * (exponent / h.get("njsw", 1.)).exp();
        hot.diode = h.junction.map(|(a, p)| a * js + p * side);
        hot.phonon[0] *= (m.temp / t).powf(h.get("muetmp", 1.5));
        let ratio = |k: &str| {
            let den = |x: f64| 1.8 + 0.4 * x + 0.1 * x * x + h.z(k) * (x - 1.);
            den(tr0) / den(tr)
        };
        hot.vmax *= ratio("vtmp");
        h.velocity *= ratio("rdrvtmp");
        h.mu *= (m.temp / t).powf(h.z("rdrmuetmp"));
        h.power += h.z("rdrbbtmp") * (t - m.temp);
        hot
    }
}
impl Heat {
    pub fn evaluate(&self, m: &HiSim, v: &[D], lam: f64, noise: bool) -> super::Out {
        let last = v.len() - 1;
        // Normalize the private state to one volt at the thermal limit.
        let rise = self.limit * (v[last] - v[2]);
        let local = rise.maxf(2. - m.temp).minf(self.limit);
        let calculate = |delta: f64, noise: bool| {
            let hot = Hv::heated(m, m.temp + local.v + delta);
            let (out, channel, ds) = hot.electrical(&v[..last], lam, noise);
            let drop = v[0] - v[2] - ds;
            let voltage = if ds.v * drop.v >= 0. {
                ds + self.fraction * drop
            } else {
                ds
            };
            let power = upper(
                channel * voltage,
                c(self.limit / self.resistance),
                0.1 / self.resistance,
            );
            (out, power)
        };
        // Re-evaluate temperature-dependent geometry and material constants
        // for the thermal column of the coupled current and charge Jacobian.
        let step = 1e-3;
        let (mut out, power) = calculate(0., noise);
        let (lo, a) = calculate(-step, false);
        let (hi, b) = calculate(step, false);
        let adjust = (local - local.v) / (2. * step);
        for j in 0..last {
            out.i[j] = out.i[j] + adjust * (hi.i[j].v - lo.i[j].v);
            out.q[j] = out.q[j] + adjust * (hi.q[j].v - lo.q[j].v);
        }
        let flow = rise / self.resistance - power - adjust * (b.v - a.v);
        let stored = rise * self.capacity;
        out.i.push(flow);
        out.i[2] = out.i[2] - flow;
        out.q.push(stored);
        out.q[2] = out.q[2] - stored;
        out
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    // Values from ngspice 47, using the same four-terminal cards.
    fn check(model: &str, bias: &str, analysis: &str, trace: &str, expected: &[f64]) {
        let deck = format!("* HiSIM-HV2\n{bias}\nm1 d g 0 0 nn w=10u l=10u\n.model nn nmos level=73 version=2.2 {model}\n{analysis}\n.end");
        let (plots, _) = crate::run(&deck, &AtomicBool::new(false)).unwrap();
        let got = &plots[0]
            .traces
            .iter()
            .find(|t| t.name == trace)
            .unwrap()
            .values;
        assert_eq!(got.len(), expected.len());
        for (&x, &y) in got.iter().zip(expected) {
            assert!(
                (x / y - 1.).abs() < 0.002,
                "{model} {trace} got {x}, expected {y}"
            );
        }
    }

    #[test]
    fn drift_layer_and_reverse_conduction() {
        check(
            "rd=0.01 nover=1e17 rdrcx=0.1 rdrvmax=1e7 rdrqover=3e5",
            "vd d 0 12\nvg g 0 2",
            ".dc vg 2 4 2",
            "i(vd)",
            &[-0.00011079606752383009, -0.0005009385071831768],
        );
        check(
            "rd=0.01 nover=1e17 rdrcx=0.5",
            "vd d 0 -10\nvg g 0 1",
            ".dc vg 1 2 1",
            "i(vd)",
            &[0.001971183758185252, 0.002118341603850757],
        );
    }

    #[test]
    fn self_heating() {
        check(
            "coselfheat=1 powrat=0.5",
            "vd d 0 10\nvg g 0 2",
            ".dc vg 2 4 2",
            "i(vd)",
            &[-0.00011075295352139247, -0.0005001914254593835],
        );
    }

    #[test]
    fn gate_tunneling() {
        check(
            "coiigs=1 fn1=0",
            "vd d 0 10\nvg g 0 2",
            ".dc vg 2 4 2",
            "i(vg)",
            &[1.1044997328567594e-10, -5.802049866908857e-10],
        );
    }

    #[test]
    fn charge_relaxation_with_isolation_edges() {
        check(
            "conqs=1 coisti=1 wsti=1e-5 nsti=1e17",
            "vd d 0 10\nvg g 0 5 ac 1",
            ".ac dec 1 1meg 100meg",
            "i(vd)",
            &[
                0.00023332016507453742,
                0.00023340170233309755,
                0.00024139227857013324,
            ],
        );
    }

    #[test]
    fn unsupported_physics_is_reported() {
        for key in ["qme1", "codep", "subld1"] {
            let deck=format!("* HV2\nvd d 0 1\nm1 d d 0 0 nn w=10u l=10u\n.model nn nmos level=73 version=2.2 {key}=1\n.op\n.end");
            assert!(crate::run(&deck, &AtomicBool::new(false))
                .err()
                .is_some_and(|e| e.contains(key)));
        }
    }
}
