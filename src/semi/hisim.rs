//! Four-terminal surface-potential model for HiSIM2 (level 68) and
//! HiSIM-HV (level 73). Model concepts credit Hiroshima University and
//! STARC. Level 68 includes optional channel and bulk charge relaxation.
//! The channel transport integral is evaluated from the surface potentials
//! at the source and drain. Its derivatives use implicit differentiation.

use super::{need, Core, Kind, Out, Src, CTOK, D, KB};
use crate::Device;
const SI: f64 = 1.034943e-10;
const QE: f64 = 1.6021918e-19;

mod hv1;
mod hv2;
mod noise;
mod profile;
use profile::Profile;

#[derive(Clone)]
pub(super) struct HiSim {
    heat: Option<hv1::Heating>,
    hv1: Option<hv1::Drift>,
    hv2: Option<hv2::Hv>,
    profile: Option<Profile>,
    nf: f64,
    source_r: f64,
    overlap_length: f64,
    over_potential: f64,
    gap: f64,
    gmin: f64,
    sign: f64,
    length: f64,
    width: f64,
    m: f64,
    temp: f64,
    vt: f64,
    cox: f64,
    vfb: f64,
    doping: f64,
    potential: f64,
    short: [f64; 4],
    drift_flat: f64,
    drift_limit: f64,
    drift_charge: f64,
    scale: f64,
    vmax: f64,
    power: f64,
    saturation: f64,
    coulomb: [f64; 2],
    phonon: [f64; 2],
    rough: [f64; 2],
    field: [f64; 2],
    clm: [f64; 3],
    resistance: f64,
    drift_scale: f64,
    drift_field: f64,
    overlap: [f64; 3],
    diode: [f64; 2],
    cap: [f64; 2],
    phi: f64,
    grading: f64,
    ideality: f64,
    thermal: bool,
    induced: bool,
    scattering: f64,
    interface: f64,
    flicker: f64,
    exponent: f64,
}

pub(super) fn build(
    d: &Device,
    temp_c: f64,
    tnom_c: f64,
    label: &str,
    nmos: bool,
) -> Result<Core, String> {
    need(d.nodes.len() - d.internal == 4, || {
        format!("{label}: HiSIM requires four terminals")
    })?;
    let mut params = d.model.params.clone();
    let mut inst = d.params.clone();
    let mut param = |name: &str, default: f64| params.remove(name).unwrap_or(default);
    let mut instance = |name: &str, default: f64| inst.remove(name).unwrap_or(default);
    let hv = param("level", 68.0) == 73.0;
    let version = param("version", if hv { 2.2 } else { 280.0 });
    need(
        if hv {
            (1.1..1.3).contains(&version) || (2.0..2.3).contains(&version)
        } else {
            matches!(version, 270.0 | 280.0 | 2.7 | 2.8)
        },
        || format!("{label}: unsupported HiSIM version {version}"),
    )?;
    let first = hv && version < 2.0;
    let second = hv && !first;
    let nf = instance("nf", 1.0);
    let m = instance("m", 1.0) * nf;
    let l = instance("l", 5e-6) + param("xl", 0.0);
    let w = instance("w", 5e-6) / nf + param("xw", 0.0);
    let lateral = param("xld", 0.0);
    let correction = param("ll", 0.) / ((l + param("lld", 0.)) * 100.).powf(param("lln", 0.));
    let lateral = lateral + correction;
    let length = l
        - lateral
        - if hv {
            param("xldld", 1e-6) + if first { correction } else { 0. }
        } else {
            lateral
        };
    let width = w - 2.0
        * (param("xwd", 0.0)
            + param("wl", 0.) / ((w + param("wld", 0.)) * 100.).powf(param("wln", 0.)));
    let tox = param(
        "tox",
        if first {
            30e-9
        } else if second {
            7e-9
        } else {
            3e-9
        },
    );
    need(
        nf >= 1.0
            && nf.fract() == 0.0
            && m > 0.0
            && length > 0.0
            && width > 0.0
            && l > 0.0
            && tox > 0.0,
        || format!("{label}: invalid HiSIM effective dimensions or multiplicity"),
    )?;
    let cox = 8.8541878e-12 * param("kappa", 3.9) / tox;
    let temp = instance("temp", temp_c) + instance("dtemp", 0.0) + CTOK;
    let nominal = param("tnom", tnom_c) + CTOK;
    need(temp > 1.0 && nominal > 1.0, || {
        format!("{label}: invalid HiSIM temperature")
    })?;
    let tr = temp / nominal;
    let vt = temp * 1.3806226e-23 / QE;
    let gap = param("eg0", 1.1785) - nominal * (90.25e-6 + nominal * 1e-7);
    let dt = temp - nominal;
    let gap_t = gap - dt * (param("bgtmp1", 9.025e-5) + param("bgtmp2", 1e-7) * (temp + nominal));
    let ni = 1.04e16 * tr.powf(1.5) * ((gap * tr - gap_t) / (2.0 * vt)).exp();
    let heat = if first {
        hv1::Heating::build(d, &mut params, [width, w, m, nf, temp, nominal], label)?
    } else {
        None
    };
    let hv1 = if first {
        Some(hv1::Drift::build(
            &mut params,
            &mut inst,
            [l, w, width, nf, temp, nominal, tox, gap_t, gap],
            label,
        )?)
    } else {
        None
    };
    let profile = if second {
        None
    } else {
        let mut p = Profile::build(
            &mut params,
            &mut inst,
            [l, w, length, width, nf, tox],
            label,
        )?;
        if let Some(h) = &hv1 {
            h.geometry(&mut p, l);
        }
        Some(p)
    };
    let mut param = |name: &str, default: f64| params.remove(name).unwrap_or(default);
    let mut instance = |name: &str, default: f64| inst.remove(name).unwrap_or(default);
    let doping = if let Some(p) = &profile {
        p.doping
    } else {
        let base = param("nsubc", if second { 3e17 } else { 5e17 });
        let lp = param("lp", if first { 0.0 } else { 15e-9 });
        (base + (param("nsubp", 1e18) - base) * (lp / l).clamp(0.0, 1.0)) * 1e6
    };
    let potential = 2.0 * vt * (doping / ni).ln();
    let scale = (2.0 * SI * QE * doping * vt).sqrt();
    let channel = l - param("parl2", if second { 0.0 } else { 1e-8 });
    let reference = profile
        .as_ref()
        .map_or(potential, |_| 2. / 38.68283 * (doping / 1.04e16).ln());
    let short = [
        2.0 * (profile
            .as_ref()
            .map_or_else(|| param("vbi", 1.1), |p| p.scp[4])
            - reference)
            * SI
            / cox
            * (2.0 * SI / (QE * doping)).sqrt()
            / channel.powi(2),
        param("sc1", if second { 0.0 } else { 1.0 }),
        param("sc2", 0.0),
        param("sc3", 0.0) / l,
    ];
    let um = l * 1e6;
    let vmax =
        param("vmax", 1e7) * 0.01 * (1.0 + param("vover", 0.3) / um.powf(param("voverp", 0.3)))
            / (1.8 + 0.4 * tr + 0.1 * tr * tr + param("vtmp", 0.0) * (tr - 1.0));
    let slope = param("ddltslp", if hv { 0.0 } else { 10.0 }) * um;
    let limit = param("ddltmax", 10.0);
    let intercept = param("ddltict", if hv { 10.0 } else { 0.0 });
    let saturation = if first {
        let drive = (slope + intercept).max(0.);
        1. + drive * limit / (drive + limit)
    } else {
        slope * limit / (slope + limit) + intercept
    };
    let power = param("bb", if nmos { 2.0 } else { 1.0 });
    let coulomb = [param("muecb0", 1000.0), param("muecb1", 100.0)];
    let phonon = [
        param(
            "mueph1",
            if !nmos {
                9000.0
            } else if second {
                2e4
            } else {
                2.5e4
            },
        ) / tr.powf(param("muetmp", 1.5)),
        param("mueph0", 0.3),
    ];
    let rough = [
        param(
            "muesr1",
            if first {
                1e16
            } else if second {
                6e14
            } else {
                1e15
            },
        ),
        param("muesr0", 2.0),
    ];
    let field = [param("ndep", 1.0), param("ninv", 0.5)];
    let clm = [
        param("clm1", if second { 0.05 } else { 0.7 }),
        param("clm2", 2.0),
        param("clm3", 1.0),
    ];
    let (mut vfb, mut vmax, mut phonon, mut rough, mut field) =
        (param("vfbc", -1.), vmax, phonon, rough, field);
    if let Some(p) = &profile {
        vfb *= p.vfb;
        vmax *= p.vmax;
        phonon[0] *= p.phonon;
        rough[1] *= p.rough;
        field[0] *= p.field;
    }
    let overlap_len = instance("lover", param("lover", if first { 0.0 } else { 30e-9 }));
    let source_overlap = instance(
        "lovers",
        param("lovers", if first { 30e-9 } else { overlap_len }),
    );
    let drain_overlap = if hv {
        instance("loverld", param("loverld", 1e-6))
    } else {
        overlap_len
    };
    let add = profile.as_ref().is_none_or(|p| p.add_overlap);
    let dynamic = profile.as_ref().is_some_and(|p| p.overlap);
    let fringe = profile.as_ref().map_or(0., |p| p.fringe);
    let overlap = [
        (fringe + param("cgdo", if dynamic { 0. } else { cox * drain_overlap })) * width,
        (fringe + param("cgso", if dynamic { 0. } else { cox * source_overlap })) * width,
        param("cgbo", 0.0) * if hv { length } else { l },
    ];
    let overlap = if add { overlap } else { [0.; 3] };
    let areas = [instance("ad", 0.0), instance("as", 0.0)];
    let perimeters = [instance("pd", 0.0), instance("ps", 0.0)];
    let js = param("js0", 5e-7);
    let jsw = param("js0sw", 0.0);
    let cj = param("cj", 5e-4);
    let cjsw = param("cjsw", 5e-10);
    let diode = std::array::from_fn(|j| areas[j] * js + perimeters[j] * jsw);
    let cap = std::array::from_fn(|j| areas[j] * cj + perimeters[j] * cjsw);
    let phi = param("pb", 1.0);
    let grading = param("mj", 0.5);
    let ideality = param("nj", 1.0);
    let series = param("corsrd", if hv { 3.0 } else { 0.0 });
    let rd = param("rd", if first { 0.005 } else { 0.0 });
    let rs = param("rs", 0.0);
    let l1 = instance("ldrift1", param("ldrift1", 1e-6));
    let l2 = instance("ldrift2", param("ldrift2", 1e-6));
    let over = param("nover", if hv { 3e16 } else { 1e19 }) * 1e6;
    let drift = second && param("cordrift", 1.0) != 0.0 && over > 0.;
    need(
        (matches!(series, 0.0 | 1.0 | 3.0)
            || (!hv && series == -1.)
            || (second && matches!(series, -1. | 2.)))
            && l1 >= 0.0
            && l2 >= 0.0
            && (!drift || l1 + l2 > 0.0),
        || format!("{label}: unsupported HiSIM drift configuration"),
    )?;
    let factor = (l1 * 1e6 * param("rdslp1", if first { 1.0 } else { 0.0 }) + param("rdict1", 1.0))
        * (l2 * 1e6 * param("rdslp2", 1.0) + param("rdict2", 0.0));
    let depth = param("rdrdjunc", 1e-6).hypot(l - lateral - length);
    let mu = param("rdrmue", 1e3) * 1e-4;
    let over_potential = 2. * vt * (over.max(1.) / ni).ln();
    let resistance = if drift {
        (l1 + l2) / (mu * width * depth * QE * over)
    } else if series == 0.0 {
        0.0
    } else {
        (rd * factor + rs) / width
    };
    let (resistance, source_r) = if let Some(p) = &profile {
        if series == -1. {
            // RSH creates prime nodes even with zero squares. In that case
            // ngspice assigns zero conductance, leaving an open contact.
            let contact = |r: f64| {
                if p.sheet > 0. && r == 0. {
                    f64::INFINITY
                } else {
                    r
                }
            };
            (
                contact(rd / width + nf * p.rsh[0]),
                contact(rs / width + nf * p.rsh[1]),
            )
        } else {
            (resistance, 0.)
        }
    } else {
        (resistance, 0.)
    };
    let (resistance, source_r) = hv1
        .as_ref()
        .map_or((resistance, source_r), |h| h.contacts());
    let drift_field = if drift {
        mu * (1.8 + 0.4 * tr + 0.1 * tr * tr) / (param("rdrvmax", 3e7) * 0.01 * (l1 + l2))
    } else {
        0.0
    };

    let drift_flat = param("vfbover", if hv { -0.5 } else { 0.0 });
    let drift_limit = if hv {
        (gap_t - over_potential).max(0.01)
    } else {
        (gap_t - over_potential).abs().max(1e-10)
    };
    let drift_charge = (2.0 * SI * QE * over * vt).sqrt();
    let drift_scale = if drift {
        param("rdrqover", 1e5) / (QE * over)
    } else {
        0.0
    };

    let thermal = param("cothrml", 0.0) != 0.0;
    let induced = param("coign", 0.) != 0. && thermal;
    let scattering = param("nfalp", 1e-19) / 100.;
    let interface = param("cit", 0.) * 1e4;
    let gate_gap = gap
        + param("egig", 0.)
        + param("igtemp2", 0.) * (1. / temp - 1. / nominal)
        + param("igtemp3", 0.) * (1. / temp.powi(2) - 1. / nominal.powi(2));
    let trap = param("nftrp", 1e10);
    let flicker = if param("coflick", 0.0) != 0.0 {
        trap * 1e4
    } else {
        0.0
    };
    let exponent = param("falph", 1.0);
    if second {
        hv2::Hv::parameters(d, &mut params, &mut inst, label)?;
    }
    let mut param = |name: &str, default: f64| params.remove(name).unwrap_or(default);
    for key in [
        "coselfheat",
        "conqs",
        "corg",
        "corbnet",
        "codep",
        "coisub",
        "coiigs",
        "cogidl",
        "coisti",
        "cosubnode",
    ] {
        need(param(key, 0.0) == 0.0, || {
            format!("{label}: HiSIM {key} enabled is not supported")
        })?;
    }
    if !second {
        // Parameters of mechanisms disabled by the switches checked above.
        for key in "sub1 sub2 svgs svbs svbsl svds slg sub1l sub2l svgsl svgslp svgswp svgsw svbslp slgl slglp sub1lp ibpc1 ibpc2 gidl1 gidl2 gidl3 gidl4 gidl5 gidl6 gidl7 gleak1 gleak2 gleak3 gleak4 gleak5 gleak6 gleak7 glksd1 glksd2 glksd3 glkb1 glkb2 glkb3 egig igtemp2 igtemp3 dly1 dly2 dly3".split_whitespace(){param(key,0.);}
    }
    need(
        [
            channel, vmax, scale, vt, saturation, power, phonon[0], rough[0], coulomb[0], phi,
            ideality,
        ]
        .iter()
        .all(|x| x.is_finite() && *x > 0.0)
            && grading < 1.0
            && over >= 0.
            && source_r >= 0.
            && cox > 0.
            && gate_gap > 0.
            && resistance >= 0.0
            && (resistance.is_finite() || (series == -1. && resistance == f64::INFINITY))
            && drift_field.is_finite()
            && drift_field >= 0.0,
        || format!("{label}: invalid HiSIM model parameters"),
    )?;
    if first {
        hv1::check(&mut params, label)?;
    }
    if let Some(key) = params.keys().chain(inst.keys()).next() {
        return Err(format!("{label}: unsupported HiSIM parameter {key}"));
    }
    let mut dev = HiSim {
        heat,
        hv1,
        hv2: None,
        profile,
        nf,
        source_r,
        overlap_length: overlap_len,
        over_potential,
        gap: gate_gap,
        gmin: d.gmin,
        sign: if nmos { 1.0 } else { -1.0 },
        length,
        width,
        m,
        temp,
        vt,
        cox,
        vfb,
        doping,
        potential,
        short,
        drift_flat,
        drift_limit,
        drift_charge,
        scale,
        vmax,
        power,
        saturation,
        coulomb,
        phonon,
        rough,
        field,
        clm,
        resistance,
        drift_scale,
        drift_field,
        overlap,
        diode,
        cap,
        phi,
        grading,
        ideality,
        thermal,
        induced,
        scattering,
        interface,
        flicker,
        exponent,
    };
    if second {
        dev.hv2 = Some(hv2::Hv::build(
            d,
            &mut dev,
            [l, w, nominal, ni, l1, l2, source_overlap, drain_overlap],
            label,
        )?);
    }
    let mut owner = vec![0, 1, 2, 3];
    if dev.resistance > 0.0 {
        owner.push(0);
    }
    if dev.source_r > 0. {
        owner.push(2);
    }
    if let Some(h) = &dev.hv2 {
        h.allocate(&mut owner);
    }
    if let Some(p) = &dev.profile {
        if dev.hv1.is_none() {
            dev.short[3] = p.limit(&dev);
        }
        if p.gate_r > 0. {
            owner.push(1);
        }
        if p.body_g.is_some() {
            owner.extend([3, 3, 3]);
        }
        if p.delays.is_some() {
            owner.extend([1, 1]);
        }
        if dev.heat.is_some() {
            owner.push(2);
        }
        need(owner.len() <= super::ND, || {
            format!("{label}: HiSIM2 network exceeds local node limit")
        })?;
    }
    Ok(Core {
        gmin: d.gmin,
        kind: Kind::Hisim(Box::new(dev)),
        nt: 4,
        ni: owner.len() - 4,
        owner,
        label: label.into(),
    })
}

impl HiSim {
    // Solve Gauss' law with a monotone bracket, then differentiate the root.
    fn surface(&self, gate: D, body: D, channel: D, c: D) -> D {
        self.solve(gate, body, channel, c, self.scale, self.potential)
    }
    fn solve(&self, gate: D, body: D, channel: D, c: D, scale: f64, potential: f64) -> D {
        let bias = gate - body;
        let mut lo = bias.v.min(0.0);
        let mut hi = bias.v.max(0.0);
        let charge = |x: f64| {
            let u = x / self.vt;
            if u.abs() < 1e-8 {
                let slope = scale / (2.0_f64.sqrt() * self.vt);
                return (slope * x, slope, 0.0);
            }
            if (self.profile.is_some() || self.hv2.is_some()) && u > 0. {
                let pref = ((body.v - channel.v - potential) / self.vt).min(80.).exp();
                let (root, slope, minority) = if u < 5. {
                    let v = D::var(u, 0);
                    let x = profile::depletion(v);
                    let y = pref * profile::inversion(v);
                    let r = (x.sq() + y).sqrt();
                    (r.v, r.g[0], y.v)
                } else {
                    let total = ((body.v + x - channel.v - potential) / self.vt)
                        .min(80.)
                        .exp();
                    let r = (u - 1. + total - pref).sqrt();
                    (r, 0.5 * (1. + total) / r, total - pref)
                };
                return (
                    scale * root,
                    scale * slope / self.vt,
                    0.5 * scale * minority / (root * self.vt),
                );
            }
            let holes = (-u).min(80.0).exp();
            let electrons = ((body.v + x - channel.v - potential) / self.vt)
                .min(80.0)
                .exp();
            let root = (u - 1.0 + holes + electrons).max(1e-25).sqrt().copysign(x);
            (
                scale * root,
                scale * (1.0 - holes + electrons) / (2.0 * root * self.vt),
                scale * electrons / (2.0 * root * self.vt),
            )
        };
        // Resolve the difference of two surface potentials in weak
        // inversion. The low-field slope may depend on a single ULP.
        let rounds = if self.hv1.is_none() && self.hv2.is_none() {
            56
        } else {
            48
        };
        for _ in 0..rounds {
            let x = 0.5 * (lo + hi);
            if c.v * (bias.v - x) > charge(x).0 {
                lo = x;
            } else {
                hi = x;
            }
        }
        let x = 0.5 * (lo + hi);
        let (_, slope, minority) = charge(x);
        let mut psi = body
            + (c.v * bias - minority * (body - channel) + (bias - x) * (c - c.v)) / (c.v + slope);
        psi.v = x + body.v;
        psi
    }

    // Access resistors use private prime nodes. The remaining physical
    // nodes follow allocate() order. NQS and thermal equations use scaled,
    // relative states, so expose coulombs and kelvins at the output only.
    pub(super) fn label_nodes(
        &self,
        name: &str,
        labels: &mut [String],
        mut readback: impl FnMut(usize, usize, f64),
    ) {
        let mut next = usize::from(self.resistance > 0.) + usize::from(self.source_r > 0.);
        let (gate_r, body, nqs) = if let Some(h) = &self.hv2 {
            (h.gate_r, h.body_g.is_some(), h.aux.delays.is_some())
        } else if let Some(p) = &self.profile {
            (
                p.gate_r,
                p.body_g.is_some(),
                self.hv1.is_some() && p.delays.is_some(),
            )
        } else {
            return;
        };
        let gate = if gate_r > 0. {
            let gate = next + 4;
            labels[next] = format!("{name}#gate");
            next += 1;
            gate
        } else {
            1
        };
        if body {
            for suffix in ["body", "dbody", "sbody"] {
                labels[next] = format!("{name}#{suffix}");
                next += 1;
            }
        }
        if nqs {
            let scale = -self.width * self.length * self.cox * self.m;
            for suffix in ["qi_nqs", "qb_nqs"] {
                labels[next] = format!("{name}#{suffix}");
                readback(next, gate, scale);
                next += 1;
            }
        }
        if let Some(limit) = self
            .heat
            .as_ref()
            .map(|h| h.maximum)
            .or_else(|| self.hv2.as_ref()?.heat.as_ref().map(|h| h.limit))
        {
            labels[next] = format!("{name}#temp");
            readback(next, 2, limit);
        }
    }

    pub(super) fn eval(&self, v: &[D], lam: f64, noise: bool) -> Out {
        if let Some(h) = &self.heat {
            return h.eval(self, v, lam, noise);
        }
        if let Some(heat) = self.hv2.as_ref().and_then(|h| h.heat.as_ref()) {
            return heat.evaluate(self, v, lam, noise);
        }
        self.electrical(v, lam, noise).0
    }
    fn electrical(&self, v: &[D], lam: f64, noise: bool) -> (Out, D, D) {
        self.with_gate(v, lam, noise, None)
    }
    pub(super) fn noise(&self, v: &[D], gate: &mut Option<super::GateNoise>) -> Out {
        if self.hv1.is_some() || self.hv2.is_some() {
            self.eval(v, 1., true)
        } else {
            self.with_gate(v, 1., true, Some(gate)).0
        }
    }
    fn with_gate(
        &self,
        v: &[D],
        lam: f64,
        noise: bool,
        gate_noise: Option<&mut Option<super::GateNoise>>,
    ) -> (Out, D, D) {
        let k = self.sign;
        let drain = if self.resistance > 0.0 { 4 } else { 0 };
        let source = if self.source_r > 0. {
            4 + usize::from(drain != 0)
        } else {
            2
        };
        let network = self
            .profile
            .as_ref()
            .and_then(|p| p.body_g)
            .or_else(|| self.hv2.as_ref().and_then(|h| h.body_g));
        let gate_r = self
            .profile
            .as_ref()
            .map_or_else(|| self.hv2.as_ref().map_or(0., |h| h.gate_r), |p| p.gate_r);
        let delays = self
            .profile
            .as_ref()
            .and_then(|p| p.delays)
            .or_else(|| self.hv2.as_ref().and_then(|h| h.aux.delays));
        let first_state = v.len() - if delays.is_some() { 2 } else { 0 };
        let body = if network.is_some() {
            first_state - 3
        } else {
            3
        };
        let gate_node = if gate_r > 0. {
            4 + usize::from(drain != 0) + usize::from(source != 2)
        } else {
            1
        };
        let (d, s) = if (v[drain].v - v[source].v) * k >= 0.0 {
            (drain, source)
        } else {
            (source, drain)
        };
        let ds = (v[d] - v[s]) * k;
        let gate = (v[gate_node] - v[s]) * k - self.vfb;
        let b = (v[body] - v[s]) * k;
        let (b, vz) = if let Some(h) = &self.hv2 {
            h.body(self, b)
        } else if let Some(p) = &self.profile {
            let (body, slope) = if self.hv1.is_some() {
                hv1::body(p, self, b)
            } else {
                p.body(self, b)
            };
            let add = profile::bias(ds * slope.v, p.vadd);
            (
                body,
                if self.hv1.is_some() {
                    add.maxf(1e-12)
                } else {
                    add
                },
            )
        } else {
            (b, D::c(0.))
        };
        let vt = self.vt;
        let c = self
            .profile
            .as_ref()
            .map_or(D::c(self.cox), |p| p.oxide(self, gate, b));
        let depletion = (self.potential - b).maxf(1e-6);
        let short = self.short[0]
            * depletion.sqrt()
            * (self.short[1] + self.short[2] * ds + self.short[3] * depletion);
        let g = gate + short;
        let (g, ps, channel_end) = if let Some(p) = &self.profile {
            if let Some(h) = &self.hv1 {
                h.channel(p, self, gate, b, ds, c, vz)
            } else {
                p.channel(self, gate, b, ds, c, vz)
            }
        } else if let Some(h) = &self.hv2 {
            h.channel(self, gate, b, ds, vz)
        } else {
            (g, self.surface(g, b, D::c(0.), c), D::c(0.))
        };
        let mut pd = channel_end;
        let mut qb = c * (g - ps);
        let mut qi = D::c(0.0);
        let mut fraction = D::c(0.5);
        let mut id = D::c(0.0);
        let mut channel = None;
        let mut ey = D::c(0.);
        let mut charge_rate = D::c(0.);
        if (ps - b).v
            > (if self.profile.is_some() || self.hv2.is_some() {
                1e-7
            } else {
                5.
            }) * vt
        {
            let a = SI * QE * self.doping / (c * c);
            let sat = (g + a - (a * a + 2.0 * a * (g - b - vt)).maxf(1e-24).sqrt()).maxf(vt);
            let n = self.saturation;
            let end = ds / (1.0 + (ds / sat).maxf(1e-25).powf(n)).powf(1.0 / n);
            pd = if self.profile.is_some() || self.hv2.is_some() {
                channel_end
            } else {
                self.surface(g, b, end, c)
            };
            // Below the HiSIM2 potential convergence tolerance only
            // the drain derivative survives. Use oriented Vds for the
            // projection so the reverse-mode source has opposite slope.
            let mut span = pd - ps;
            let tiny_drop = self.hv1.is_none() && self.hv2.is_none() && span.v < 5e-13;
            if tiny_drop {
                span = ds.chain(span.v.max(0.), k * span.g[d]);
                pd = ps + span;
            }
            let u = (ps - b) / vt;
            let x = profile::depletion(u);
            let z = ((u - 3.) / 2.).maxf(0.).minf(1.);
            let blend = z * z * z * (10. + z * (-15. + 6. * z));
            let y = (x.sq() + span / vt).maxf(1e-15).sqrt();
            // Separate minority carriers from depletion without subtracting
            // nearly equal sheet charges close to cutoff.
            let mut minority = ((ps - self.potential) / vt).lexp();
            if self.profile.is_some() || self.hv2.is_some() {
                let pref = ((b - self.potential) / vt).lexp();
                minority = if u.v < 5. {
                    profile::inversion(u) * pref
                } else {
                    minority - pref
                };
            }
            let denom = (minority + x.sq()).sqrt() + x;
            let start = if self.hv1.is_none() && self.hv2.is_none() {
                // HiSIM2 regularizes the logarithmic minority derivative
                // separately from the charge itself.
                let carrier =
                    minority.chain(minority.v, minority.v / (minority.v + 10. * f64::EPSILON));
                (self.scale * carrier / denom).maxf(1e-50)
            } else {
                (self.scale * minority / denom).maxf(1e-24)
            };
            let avg = (2.0 / 3.0) * (x * x + x * y + y * y) / (x + y);
            let transport = c * (g + vt - 0.5 * (ps + pd)) + self.scale * (1.0 / (x + y) - avg);
            let flux = span * transport;
            // Integrate channel charge with a smooth pinch-off limit.
            let loss = (span + 2.0 * self.scale / c * (avg - x)) / start * c;
            let ratio = loss.maxf(0.0).minf(1e9);
            let alpha = 1.0 - ratio / (1.0 + ratio.sq().sq().sq()).powf(0.125);
            let norm = 1.0 + alpha + alpha * alpha;
            qi = start * (2.0 / 3.0) * norm / (1.0 + alpha);
            fraction = 0.6 - 0.4 * (0.5 + alpha) / ((1.0 + alpha) * norm);
            // Weighted mean of the depletion charge, using the first
            // and third moments of the square root of surface potential.
            let third = 0.4
                * (x.sq().sq() + x.sq() * x * y + x.sq() * y.sq() + x * y.sq() * y + y.sq().sq())
                / (x + y);
            // In weak inversion the depletion polynomial at the channel
            // endpoint differs from the continuation used for the moments.
            // Its derivative also enters the induced gate noise via Cgs.
            let endpoint = profile::depletion((pd - b) / vt);
            let weighted =
                (g - ps + vt) * avg + (2. / 3.) * vt * (third - endpoint.sq() * endpoint);
            qb = self.scale * (c * weighted + self.scale * (0.5 - 0.5 * (x.sq() + y.sq())))
                / transport.maxf(1e-18);
            qb = blend * qb + (1. - blend) * self.scale * x;
            qi = blend * qi + (1. - blend) * start;
            fraction = blend * fraction + (1. - blend) * 0.5;
            let vertical = ((self.field[0] * qb + self.field[1] * qi) / (SI * 100.0)).maxf(1.0);
            let vertical = if let Some(p) = &self.profile {
                if self.hv1.is_some() {
                    vertical / (1. + p.ninvd * span)
                } else {
                    vertical / (1. + p.ninvd * ((span.sq() + p.vadd).sqrt() - p.vadd.sqrt()))
                }
            } else {
                vertical
            };
            let inverse = 1.0 / (self.coulomb[0] + self.coulomb[1] * qi / (QE * 1e15))
                + vertical.powf(self.phonon[1]) / self.phonon[0]
                + vertical.powf(self.rough[1]) / self.rough[0];
            let low = 1e-4 / inverse;
            // Pinch-off shortens the conduction path. Suppress the
            // correction at small Vds to preserve drain/source symmetry.
            let mut length = D::c(self.length);
            if self.clm[1] > 0.0 {
                let wd = (2.0 * SI * (pd - b) / (QE * self.doping)).sqrt();
                let rho = self.clm[1] * QE * self.doping + self.clm[2] * start / wd;
                let scale = SI / rho;
                let field = 2.0 * QE * self.doping / SI * self.clm[0] * (ds - span)
                    + if self.profile.is_some() && self.hv1.is_none() {
                        1e9
                    } else {
                        1e5
                    };
                let a = (flux / start + 0.5 * field * scale) / self.length;
                let sat_old = if let Some(h) = &self.hv1 {
                    h.saturation(self, gate, b)
                } else if let Some(h) = &self.hv2 {
                    h.saturation(self, gate, b)
                } else if self.profile.is_some() {
                    let a = SI * QE * self.doping / self.cox.powi(2);
                    let z = gate
                        + a * (1. - profile::positive(1. + 2. * (gate - vt - b) / a, 1e-3).sqrt())
                        - self.potential
                        - 0.15;
                    0.1 + 0.5 * (z + (z.sq() + 0.02).sqrt())
                } else {
                    (sat - self.potential).maxf(0.1)
                };
                let r = ds / sat_old;
                let symmetry = 1.0 - 1.0 / (1.0 + r + r.sq() + r.sq() * r + r.sq().sq());
                let reduction = scale * symmetry.sq() * ((a.sq() + field).maxf(1e-30).sqrt() - a);
                length = (length - blend * reduction * self.profile.as_ref().map_or(1., |p| p.clm))
                    .maxf(1e-9);
            }
            let speed = (0.04 + (low * flux / (start * length * self.vmax)).sq()).sqrt();
            let mobility = low / (1.0 + speed.powf(self.power)).powf(1.0 / self.power);
            let extra = self
                .profile
                .as_ref()
                .map_or(D::c(0.), |p| p.parasitic(ds, ps, span, b, c, vz));
            id = self.width * mobility * (flux + extra) / length;
            if let Some(p) = &self.profile {
                ey = speed * self.vmax / low;
                if u.v >= 3. {
                    charge_rate = mobility * start / (c * length.sq());
                }
                if tiny_drop {
                    id = ds.chain(id.v, k * id.g[d]);
                }
                if self.hv1.is_none() {
                    id = id + p.isolation(self, [gate, ds, b, vz, c, mobility, length]);
                }
                // HiSIM2 only zeros minority charge at this threshold
                // with bypass enabled. Its default BYPTOL is zero.
                if self.hv1.is_some() && start.v / c.v <= 1e-12 {
                    id = D::c(0.);
                    qi = D::c(0.);
                    qb = self.scale * x;
                    fraction = D::c(0.5);
                }
            }
            if let Some(h) = &self.hv1 {
                let ext = if d == drain { [0, 2] } else { [2, 0] };
                id = h.access(
                    id,
                    self.width,
                    ds,
                    ext.map(|j| v[j] * k),
                    v[1] * k,
                    v[body] * k,
                );
                if let Some(p) = &self.profile {
                    id = id + p.isolation(self, [gate, ds, b, vz, c, mobility, length]);
                }
            } else if let Some(h) = &self.hv2 {
                let external = if d == drain { 2 } else { 0 };
                id = h.access(
                    self,
                    id,
                    ds,
                    k * (v[2 - external] - v[external]),
                    k * (v[gate_node] - v[external]),
                    k * (v[body] - v[external]),
                );
                ey = speed * self.vmax / low;
                if u.v >= 3. {
                    charge_rate = mobility * start / (c * length.sq());
                }
                id = id
                    + h.aux.isolation(
                        self,
                        [
                            gate,
                            ds,
                            b,
                            profile::bias(ds * vz, h.get("vzadd0", 0.01)),
                            c,
                            mobility,
                            length,
                        ],
                    );
                if start.v / c.v <= 1e-12 {
                    id = D::c(0.);
                    qi = D::c(0.);
                    qb = self.scale * x;
                    fraction = D::c(0.5);
                }
            }
            if noise && u.v >= 3. && qi.v > 0. && (self.thermal || self.flicker > 0.) {
                let drop = if self.clm[1] > 0. {
                    span.v + self.clm[0] * (ds.v - span.v)
                } else {
                    span.v
                };
                channel = Some(noise::Channel {
                    start: start.v,
                    potential: ps.v - b.v,
                    length: length.v,
                    oxide: c.v,
                    drop: drop.clamp(0., ds.v),
                    flux: flux.v,
                    low: low.v,
                    mobility: mobility.v,
                    alpha: alpha.v,
                    sheet: qi.v,
                    field: speed.v * self.vmax / low.v,
                });
            }
        }
        let mut src = Vec::new();
        let mut i = vec![D::c(0.0); v.len()];
        let mut q = i.clone();
        let area = self.width * self.length;
        i[d] = id;
        i[s] = -id;
        if let Some(p) = &self.profile {
            let biases = [ds, b, gate, g, ps, channel_end - ps, vz];
            let [ld, ls] = if let Some(h) = &self.hv1 {
                h.leakage(self, biases, id, k * (v[body] - v[s]))
            } else {
                p.leakage(self, biases, id, [d, s], d != drain)
            };
            i[d] = i[d] + ld;
            i[s] = i[s] + ls;
            i[body] = -(ld + ls);
            let state = [ds, b, gate, g, ps, channel_end - ps, vz, qi, ey];
            let tunnel = if let Some(h) = &self.hv1 {
                h.gate(self, state, k * (v[body] - v[s]))
            } else {
                p.gate_current(self, state)
            };
            for (node, current) in [d, s, body].into_iter().zip(tunnel) {
                if noise && current.v != 0. && self.hv1.is_none() {
                    src.push(Src {
                        p: gate_node,
                        q: node,
                        white: 2. * QE * self.m * current.v.abs(),
                        flick: None,
                    });
                }
                i[node] = i[node] - current;
                i[gate_node] = i[gate_node] + current;
            }
        }
        // Two internal, gate-referenced charge states solve
        // tau * dQ/dt + Q = Qeq. Their KCL returns to the gate, keeping
        // the extra state currents out of the physical terminal currents.
        if let Some([t1, t2, t3]) = delays {
            let tau = 1. / (1. / t1 + charge_rate / t2);
            for (index, target, delay) in [
                (first_state, &mut qi, tau),
                (first_state + 1, &mut qb, t3 * c),
            ] {
                let state = (v[index] - v[gate_node]) * self.cox;
                i[index] = k * area * (state - *target) / delay;
                i[gate_node] = i[gate_node] - i[index];
                q[index] = k * area * state;
                *target = state;
            }
        }
        q[d] = -area * fraction * qi;
        q[s] = -area * (1.0 - fraction) * qi;
        q[body] = -area * qb;
        // Junction and fringe charge at the drain and the source.
        let mut apart = [[0.; 2]; 2];
        let drift = if let Some(h) = &self.hv2 {
            h.stamp(
                self,
                v,
                &mut i,
                &mut q,
                [drain, source, gate_node, body, d, s],
                [ps, pd, id, qi, g, ds, ey],
                &mut apart,
            )
        } else {
            None
        };
        if self.hv2.is_none() {
            for (j, node) in [drain, source].into_iter().enumerate() {
                let junction = if network.is_some() {
                    body + 1 + j
                } else {
                    body
                };
                let node = if self.hv1.is_some() { 2 * j } else { node };
                let bias = k * (v[junction] - v[node]);
                if let Some(h) = &self.hv1 {
                    let (current, charge) = h.junction(self, j, bias);
                    i[junction] = i[junction] + current;
                    i[node] = i[node] - current;
                    apart[j][0] = charge.v;
                    q[junction] = q[junction] + charge;
                    q[node] = q[node] - charge;
                    continue;
                }
                let leak = if self.drift_field > 0.0 {
                    0.0
                } else {
                    self.gmin
                };
                let current =
                    self.diode[j] * ((bias / (vt * self.ideality)).lexp() - 1.0) + leak * bias;
                i[junction] = i[junction] + current;
                i[node] = i[node] - current;
                let charge = self.cap[j]
                    * if bias.v <= 0.0 {
                        self.phi * (1.0 - (1.0 - bias / self.phi).powf(1.0 - self.grading))
                            / (1.0 - self.grading)
                    } else {
                        bias * (1.0 + 0.5 * self.grading * bias / self.phi)
                    };
                q[junction] = q[junction] + charge;
                q[node] = q[node] - charge;
            }
            for (j, node) in [drain, source, body].into_iter().enumerate() {
                if let Some(h) = &self.hv1 {
                    if h.adds_overlap(self) && j < 2 {
                        apart[j][1] = self.overlap[j] * k * (v[gate_node].v - v[2 * j].v);
                    }
                    h.overlap(
                        self,
                        v,
                        &mut q,
                        j,
                        node,
                        body,
                        gate_node,
                        if node == s { ps } else { channel_end - ds },
                    );
                    continue;
                }
                q[node] = q[node] + k * self.overlap[j] * (v[node] - v[gate_node]);
                if let Some(p) = &self.profile {
                    if p.add_overlap && p.overlap && j < 2 {
                        let vg = k * (v[gate_node] - v[node]);
                        let (terminal, bulk) = p.overlap_charge(
                            self,
                            vg,
                            k * (v[body] - v[node]),
                            if node == s { ps } else { channel_end - ds },
                        );
                        q[node] = q[node] + terminal;
                        q[body] = q[body] + bulk;
                    }
                }
            }
        }
        q[gate_node] = -q.iter().copied().fold(D::c(0.), |a, b| a + b);
        let mut track = vec![q[body].v, q[gate_node].v, q[drain].v];
        if self.hv1.is_some() || self.hv2.is_some() {
            // The HV models control the junction and fringe charges apart
            // from the intrinsic ones, which exclude them.
            let [[bd, fd], [bs, fs]] = apart;
            if network.is_none() {
                track[0] -= bd + bs;
            }
            track[1] -= fd + fs;
            if drain == 0 {
                track[2] += bd + fd;
            }
            track.extend([bd, bs, fd, fs]);
        }
        for charge in &mut track {
            *charge *= self.m;
        }
        for z in i.iter_mut().chain(&mut q) {
            *z = *z * (k * self.m);
        }

        if let Some(h) = &self.hv1 {
            h.stamp(self, v, &mut i, [drain, source], lam, noise, &mut src);
        } else if drain != 0 && self.resistance.is_finite() {
            let drop = v[0] - v[drain];
            let field = (drop.sq() + 1e-12).sqrt() * self.drift_field;
            let drive = (k * (v[1] - v[drain]) + self.drift_flat).maxf(0.0);
            // Accumulated carriers in the gate overlap increase the
            // conductivity of the high-voltage drift region.
            let accumulation = 2.0 * vt * (1.0 + self.cox * drive / self.drift_charge).ln();
            let band = accumulation / (1.0 + (accumulation / self.drift_limit).sq()).sqrt();
            let carriers = 1.0 + self.drift_scale * self.cox * (drive - band).maxf(0.0);
            let conductance =
                self.m / lam / drift.unwrap_or(self.resistance * (1.0 + field) / carriers);
            i[0] = i[0] + drop * conductance;
            i[drain] = i[drain] - drop * conductance;
            if noise && (self.hv2.is_none() || self.thermal) {
                src.push(Src {
                    p: 0,
                    q: drain,
                    white: 4.0 * KB * self.temp * conductance.v,
                    flick: None,
                });
            }
        }
        for (outer, inner, r) in [
            (
                2,
                source,
                if self.hv1.is_some() {
                    0.
                } else {
                    self.source_r
                },
            ),
            (1, gate_node, gate_r),
        ] {
            if r > 0. {
                let conductance = self.m / lam / r;
                let current = (v[outer] - v[inner]) * conductance;
                i[outer] = i[outer] + current;
                i[inner] = i[inner] - current;
                if noise && (self.hv2.is_none() || self.thermal) {
                    src.push(Src {
                        p: outer,
                        q: inner,
                        white: 4. * KB * self.temp * conductance,
                        flick: None,
                    });
                }
            }
        }
        if let Some(g) = network {
            let db = body + 1;
            let sb = body + 2;
            for ((a, b), value) in [(3, body), (body, db), (body, sb), (3, db), (3, sb)]
                .into_iter()
                .zip(g)
            {
                let conductance = value * self.m / lam / self.nf;
                let current = conductance * (v[a] - v[b]);
                i[a] = i[a] + current;
                i[b] = i[b] - current;
                if noise {
                    src.push(Src {
                        p: a,
                        q: b,
                        white: 4. * KB * self.temp * conductance,
                        flick: None,
                    });
                }
            }
        }
        if let Some(ch) = channel {
            ch.stamp(
                self,
                [drain, source, gate_node],
                [ds.v, id.v, q[gate_node].g[s] / self.m, fraction.v],
                &mut src,
                gate_noise,
            );
        }
        (
            Out { i, q, track, src },
            if d == drain {
                k * self.m * id
            } else {
                -k * self.m * id
            },
            v[drain] - v[source],
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;
    #[test]
    fn hisim_gate_sweep_matches_ngspice_42() {
        for (card, gate, expected) in [
            (
                "68 version=280",
                1.5,
                [-1.74663180750301e-4, -3.94654836280380e-4],
            ),
            (
                "73 version=1.24",
                4.0,
                [-3.27568825980425e-6, -1.37410244681222e-4],
            ),
            (
                "73 version=2.20",
                2.0,
                [-1.08165689802153e-4, -2.67513343634498e-4],
            ),
        ] {
            let deck=format!("* HiSIM reference\nvd d 0 1\nvg g 0 0\nm1 d g 0 0 nn w=10u l=10u\n.model nn nmos level={card}\n.dc vg {gate} {} {gate}\n.end",2.0*gate);
            let (plots, _) = crate::run(&deck, &AtomicBool::new(false)).unwrap();
            let values = &plots[0]
                .traces
                .iter()
                .find(|t| t.name == "i(vd)")
                .unwrap()
                .values;
            assert_eq!(values.len(), expected.len());
            for (&actual, reference) in values.iter().zip(expected) {
                assert!(
                    (actual / reference - 1.0).abs() < 0.002,
                    "{card}: {actual} vs {reference}"
                );
            }
        }
    }
}

#[cfg(test)]
mod internal_tests {
    use std::sync::atomic::AtomicBool;

    // ngspice 47. A nonzero source, m=2 and a gate contact distinguish the
    // physical readouts from the corresponding local Newton coordinates.
    fn point(version: &str, options: &str, analysis: &str, signals: &[(&str, f64)]) {
        let save = signals
            .iter()
            .map(|(key, _)| *key)
            .collect::<Vec<_>>()
            .join(" ");
        let deck=format!("* Internal HiSIM signals\nvd d 0 11\nvg g 0 5 ac 1\nvs s 0 1\nm1 d g s s nn w=10u l=10u m=2\n.model nn nmos level=73 version={version} {options}\n.save {save}\n{analysis}\n.end");
        let (plots, _) = crate::run(&deck, &AtomicBool::new(false)).unwrap();
        for &(key, expected) in signals {
            let trace = plots[0].traces.iter().find(|t| t.name == key).unwrap();
            let value = *trace.values.last().unwrap();
            assert!(
                (value / expected - 1.).abs() < 0.002,
                "{key} got {value}, expected {expected}"
            );
        }
    }

    #[test]
    fn nonquasistatic_charge_in_coulombs() {
        point(
            "1.24",
            "conqs=1",
            ".op",
            &[
                ("v(m1#qi_nqs)", -7.791528552529968e-14),
                ("v(m1#qb_nqs)", -7.438391322599313e-13),
            ],
        );
        point(
            "2.20",
            "conqs=1 corg=1 rshg=10",
            ".ac lin 1 1meg 1meg",
            &[
                ("v(m1#qi_nqs)", 5.844249350795e-13),
                ("v(m1#qb_nqs)", 5.539866538175e-14),
            ],
        );
    }

    #[test]
    fn temperature_rise_in_kelvins() {
        for (version, expected) in [
            ("1.24", 0.0032898148831341364),
            ("2.20", 0.4952841766078684),
        ] {
            point(
                version,
                "coselfheat=1 powrat=.5",
                ".dc vg 3 5 2",
                &[("v(m1#temp)", expected)],
            );
        }
    }

    #[test]
    fn body_and_gate_network_nodes() {
        point(
            "2.20",
            "corbnet=1 corg=1 rshg=10",
            ".ac lin 1 1meg 1meg",
            &[
                ("v(m1#gate)", 0.99999999996),
                ("v(m1#dbody)", 8.7020020341e-6),
                ("v(m1#body)", 8.7020020341e-6),
                ("v(m1#sbody)", 8.7020020341e-6),
            ],
        );
    }
}
