//! Berkeley short-channel IGFET models, generations one and two.
//! Equations and parameter conventions follow the UC Berkeley SPICE3 models
//! by Park, Quarles and Jeng. Bias derivatives come from the same dual-number
//! expressions as the currents and the charge-conserving terminal partition.
//! These early models specify oxide thickness and geometry reductions in µm,
//! carrier mobility in cm²/(V·s), but drawn dimensions in metres.
use super::{depletion_charge, need, Core, Device, Kind, Out, Pm, Src, CTOK, D, KB, KOQ, REFTEMP};

const VT: f64 = KOQ * REFTEMP;

// Legacy transient and AC loads use different dimensions for overlap.
// The stored charge follows the former, the capacitance stamp the latter.
struct Overlap {
    transient: f64,
    ac: f64,
}

impl Overlap {
    fn charge(&self, voltage: D) -> D {
        voltage.chain(voltage.v * self.transient, self.ac)
    }
}

struct Junction {
    node: usize,
    conductance: f64,
    saturation: f64,
    bottom: f64,
    edge: f64,
    overlap: Overlap,
}

pub(super) struct Legacy {
    di: usize,
    si: usize,
    polarity: f64,
    mult: f64,
    thermal: f64,
    junctions: [Junction; 2],
    pb: f64,
    pbsw: f64,
    mj: f64,
    mjsw: f64,
    cgb: Overlap,
    capacitance: f64,
    strength: f64,
    flicker: f64,
    af: f64,
    vfb: f64,
    phi: f64,
    k1: f64,
    k2: f64,
    vdd: f64,
    n0: f64,
    nb: f64,
    nd: f64,
    partition: i64,
    model: Channel,
}

enum Channel {
    One(First),
    Two(Second),
}

struct First {
    length_um: f64,
    muz: f64,
    x2mz: f64,
    mus: f64,
    x2ms: f64,
    x3ms: f64,
    eta: f64,
    x2e: f64,
    x3e: f64,
    u0: f64,
    x2u0: f64,
    u1: f64,
    x2u1: f64,
    x3u1: f64,
}

struct Second {
    vgg: f64,
    vbb: f64,
    vt: f64,
    low: f64,
    high: f64,
    eta0: f64,
    etab: f64,
    mu0: f64,
    mu0b: f64,
    mus0: f64,
    musb: f64,
    mu2: [f64; 3],
    mu3: [f64; 3],
    mu4: [f64; 3],
    ua0: f64,
    uab: f64,
    ub0: f64,
    ubb: f64,
    u10: f64,
    u1b: f64,
    u1d: f64,
    vof0: f64,
    vofb: f64,
    vofd: f64,
    ai0: f64,
    aib: f64,
    bi0: f64,
    bib: f64,
}

pub(super) fn build(d: &Device, temp: f64, label: &str, nmos: bool) -> Result<Core, String> {
    need(d.nodes.len() == d.internal + 4, || {
        format!("{label}: expected 4 terminals")
    })?;
    let ip = Pm::parse(
        &d.params,
        &[
            ("w", &[]),
            ("l", &[]),
            ("ad", &[]),
            ("as", &[]),
            ("pd", &[]),
            ("ps", &[]),
            ("nrd", &[]),
            ("nrs", &[]),
            ("m", &[]),
            ("off", &[]),
            ("ic", &[]),
            ("vgs", &["icvgs"]),
            ("vbs", &["icvbs"]),
            ("vds", &["icvds"]),
            ("$noise", &[]),
        ],
        &[],
        label,
    )?;
    let mut raw = std::collections::BTreeMap::new();
    for (key, &val) in &d.model.params {
        need(
            val.is_finite() && raw.insert(key.to_ascii_lowercase(), val).is_none(),
            || format!("{label}: invalid model parameter {key}"),
        )?;
    }
    let mut take = |key: &str, default| raw.remove(key).unwrap_or(default);
    let two = take("level", 4.) == 5.;
    let default = |x| if two { x } else { 0. };
    let tox = take("tox", default(0.03));
    let vdd = take("vdd", default(5.));
    let mult = ip.or("m", 1.);
    let drawn = ip.or("l", 5e-6);
    let l = drawn - take("dl", 0.) * 1e-6;
    let width = ip.or("w", 5e-6);
    let w = width - take("dw", 0.) * 1e-6;
    need(l > 0. && w > 0. && mult > 0., || {
        format!("{label}: effective L, W and m must be positive")
    })?;
    need(tox > 0. && vdd > 0., || {
        format!(
            "{label}: BSIM level {} requires positive tox (µm) and vdd",
            if two { 5 } else { 4 }
        )
    })?;
    let oxide = 3.453e-9 / tox;
    let part = take("xpart", 0.);
    need(part.fract() == 0. && (!two || part >= -1.), || {
        format!("{label}: unsupported BSIM xpart {part}")
    })?;
    let mut owner = vec![0, 1, 2, 3];
    let rsh = take("rsh", 0.);
    let js = take("js", 0.);
    let cj = take("cj", 0.);
    let cjsw = take("cjsw", 0.);
    let mut junction = |terminal, area: &str, perim: &str, squares: &str, overlap: &str| {
        let coefficient = take(overlap, 0.) * mult;
        let r = rsh * ip.or(squares, 1.);
        let area = ip.or(area, 0.);
        let node = if r > 0. {
            owner.push(terminal);
            owner.len() - 1
        } else {
            terminal
        };
        Junction {
            node,
            conductance: if r > 0. { mult / r } else { 0. },
            saturation: (area * js).max(1e-15),
            bottom: cj * area,
            edge: cjsw * ip.or(perim, 0.),
            overlap: Overlap {
                transient: width * coefficient,
                ac: w * coefficient,
            },
        }
    };
    let junctions = [
        junction(0, "ad", "pd", "nrd", "cgdo"),
        junction(2, "as", "ps", "nrs", "cgso"),
    ];
    let vt = 8.625e-5 * (take("temp", 27.) + 273.);
    let vgg = if two { take("vgg", 5.) } else { 0. };
    let vbb = if two { take("vbb", 5.) } else { 0. };
    let mobility = if two {
        take("mu0", 400.)
    } else {
        take("muz", 0.)
    };
    // WDF and DELL are retained in SPICE3 model cards but have no effect
    // on the drawn dimensions or the electrical size corrections.
    take("wdf", 0.);
    take("dell", 0.);
    let pb = take("pb", 0.).max(0.1);
    let pbsw = take("pbsw", 0.).max(0.1);
    let mj = take("mj", 0.);
    let mjsw = take("mjsw", 0.);
    let cgbo = take("cgbo", 0.) * mult;
    let cgb = Overlap {
        transient: l * cgbo,
        ac: cgbo * if two { l } else { drawn },
    };
    let flicker = take("kf", 0.) / (l * w * oxide * oxide);
    let af = take("af", if two { 0. } else { 1. });
    // Resolve all size-dependent coefficients once at device construction.
    let mut size = |k: &str, x| {
        take(k, x)
            + take(&format!("l{k}"), 0.) * (1e-6 / l)
            + take(&format!("w{k}"), 0.) * (1e-6 / w)
    };
    let model = if two {
        let mu0b = size("mu0b", 0.);
        let mus0 = size("mus0", 500.).max(1.01 * mobility);
        let mut musb = size("musb", 0.);
        let margin = mus0 - mobility - mu0b * vbb;
        if -musb * vbb > margin && vbb != 0. {
            musb = -margin / vbb;
        }
        let low = size("vglow", -0.15);
        let high = size("vghigh", 0.2);
        need(vt > 0. && high > low, || {
            format!("{label}: invalid BSIM2 temperature or gate transition bounds")
        })?;
        Channel::Two(Second {
            vgg,
            vbb,
            vt,
            low,
            high,
            mu0: mobility,
            mu0b,
            mus0,
            musb,
            eta0: size("eta0", 0.),
            etab: size("etab", 0.),
            mu2: [size("mu20", 1.5), size("mu2b", 0.), size("mu2g", 0.)],
            mu3: [size("mu30", 10.), size("mu3b", 0.), size("mu3g", 0.)],
            mu4: [size("mu40", 0.), size("mu4b", 0.), size("mu4g", 0.)],
            ua0: size("ua0", 0.2),
            uab: size("uab", 0.),
            ub0: size("ub0", 0.),
            ubb: size("ubb", 0.),
            u10: size("u10", 0.1),
            u1b: size("u1b", 0.),
            u1d: size("u1d", 0.),
            vof0: size("vof0", 1.8),
            vofb: size("vofb", 0.),
            vofd: size("vofd", 0.),
            ai0: size("ai0", 0.),
            aib: size("aib", 0.),
            bi0: size("bi0", 0.),
            bib: size("bib", 0.),
        })
    } else {
        Channel::One(First {
            length_um: l * 1e6,
            muz: mobility,
            x2mz: size("x2mz", 0.),
            mus: size("mus", 0.),
            x2ms: size("x2ms", 0.),
            x3ms: size("x3ms", 0.).max(0.),
            eta: size("eta", 0.),
            x2e: size("x2e", 0.),
            x3e: size("x3e", 0.),
            u0: size("u0", 0.),
            x2u0: size("x2u0", 0.),
            u1: size("u1", 0.),
            x2u1: size("x2u1", 0.),
            x3u1: size("x3u1", 0.),
        })
    };
    let limited = |x: f64, min| if two { x } else { x.max(min) };
    let dev = Legacy {
        di: junctions[0].node,
        si: junctions[1].node,
        junctions,
        mult,
        polarity: if nmos { 1. } else { -1. },
        thermal: 4. * KB * (temp + CTOK),
        pb,
        pbsw,
        mj,
        mjsw,
        cgb,
        capacitance: l * w * oxide * 1e4,
        strength: oxide * w / l,
        flicker,
        af,
        model,
        vdd,
        partition: part as i64,
        phi: limited(size("phi", default(0.75)), 0.1),
        vfb: size("vfb", default(-1.)),
        k1: limited(size("k1", default(0.8)), 0.),
        k2: limited(size("k2", 0.), 0.),
        n0: size("n0", default(1.4)).max(if two { 0. } else { f64::NEG_INFINITY }),
        nb: size("nb", default(0.5)),
        nd: size("nd", 0.),
    };
    if let Some(key) = raw.keys().next() {
        return Err(format!("{label}: unknown BSIM parameter `{key}`"));
    }
    need(dev.phi > 0. && mj != 1. && mjsw != 1., || {
        format!("{label}: invalid BSIM junction grading or surface potential")
    })?;
    Ok(Core {
        kind: Kind::Bsim12(Box::new(dev)),
        nt: 4,
        ni: owner.len() - 4,
        owner,
        label: label.to_owned(),
        gmin: d.gmin,
    })
}

// Independent variables in the channel frame are Vgs, Vds and Vbs.
// Charges are expressed as voltages until scaled by the oxide capacitance.
struct Point {
    id: D,
    gate: D,
    bulk: D,
    drain: D,
}

fn body_factor(k1: f64, potential: D, root: D) -> D {
    1. + 0.5 * k1 * (1. - 1. / (1.744 + 0.8364 * potential)) / root
}

fn velocity_factor(field: D) -> D {
    // sqrt(K), in the short-channel saturation voltage.
    0.5 * (1. + (1. + 2. * field).sqrt())
}

impl First {
    fn point(&self, m: &Legacy, g: D, d: D, b: D) -> Point {
        let offset = d - m.vdd;
        let eta = (self.eta + self.x2e * b + self.x3e * offset)
            .maxf(0.)
            .minf(1.);
        // In forward bias SPICE3 freezes the surface potential but retains
        // the one-sided derivative at zero for the small-signal model.
        let p = D {
            v: m.phi - b.v.min(0.),
            ..-b
        };
        let root = p.sqrt();
        let a = body_factor(m.k1, p, root);
        let base = m.vfb + m.phi;
        let threshold = base + m.k1 * root;
        let x = g - threshold + m.k2 * p + eta * d;
        let mut id = D::c(0.);
        if x.v >= 0. {
            let mu0 = self.muz + self.x2mz * b;
            let mu1 = self.mus + self.x2ms * b;
            let mut mobility = mu1 + self.x3ms * offset;
            if d.v < m.vdd {
                mobility = mobility + (mu0 - mu1 + self.x3ms * m.vdd) * (offset / m.vdd).sq();
            }
            let vertical = (self.u0 + self.x2u0 * b).maxf(0.);
            let lateral = (self.u1 + self.x2u1 * b + self.x3u1 * offset).maxf(0.) / self.length_um;
            let pinch = x / (a * velocity_factor(lateral * x / a));
            let drop = if d.v < pinch.v { d } else { pinch };
            id = m.strength * mobility * drop * (x - 0.5 * a * drop)
                / ((1. + vertical * x) * (1. + lateral * drop));
        }
        if m.n0 < 200. && self.muz > 0. {
            let mut slope = m.n0 + m.nb * b + m.nd * d;
            slope.v = slope.v.max(0.5);
            let thermal = m.strength * self.muz * VT * VT;
            let ceiling = 4.5 * thermal;
            let injected = 6.04965 * thermal * (x / (slope * VT)).lexp();
            let collection = 1. - (-d / VT).exp();
            let weak = injected * collection;
            let mut sub = ceiling * weak / (ceiling + weak);
            // SPICE3 limits gds separately at low Vds, before applying
            // the drain collection factor to the exponential current.
            sub.g[1] = weak.g[1] * (ceiling / (ceiling + injected.v)).powi(2);
            id = id + sub;
        }
        id.v = id.v.max(0.);
        for slope in &mut id.g[..3] {
            *slope = slope.max(0.);
        }
        let flat = g - b - m.vfb;
        let inversion = g - threshold;
        let (gate, bulk, drain) = if flat.v < 0. || inversion.v < 0. {
            let gate = if flat.v < 0. {
                flat
            } else {
                m.k1 * ((flat + 0.25 * m.k1 * m.k1).sqrt() - 0.5 * m.k1)
            };
            (gate, -gate, D::c(0.))
        } else {
            let drop = a * d;
            let (mean, drain) = if drop.v >= inversion.v {
                (
                    inversion / (3. * a),
                    if m.partition == 0 {
                        -4. / 15. * inversion
                    } else {
                        D::c(0.)
                    },
                )
            } else {
                let center = (inversion - 0.5 * drop).maxf(1e-8);
                let mean = d * (0.5 - drop / (12. * center));
                let drain = if m.partition != 0 {
                    -0.5 * inversion + 0.75 * drop - drop.sq() / (8. * center)
                } else {
                    let moment = inversion.sq() / 6. - drop * inversion / 8. + drop.sq() / 40.;
                    0.5 * (drop - inversion) - drop * moment / center.sq()
                };
                (mean, drain)
            };
            (g - base - mean, base - threshold + (1. - a) * mean, drain)
        };
        Point {
            id,
            gate,
            bulk,
            drain,
        }
    }
}

impl Second {
    fn point(&self, m: &Legacy, mut g: D, mut d: D, mut b: D) -> Point {
        g.v = g.v.min(2. * self.vgg);
        d.v = d.v.min(2. * m.vdd);
        b.v = b.v.max(2. * self.vbb);
        let phi = m.phi;
        let (p, root) = if b.v <= 0. {
            (phi - b, (phi - b).sqrt())
        } else {
            (phi * phi / (phi + b), phi * phi.sqrt() / (phi + 0.5 * b))
        };
        let a = body_factor(m.k1, p, root);
        let mut threshold = m.vfb + phi + m.k1 * root - m.k2 * p - (self.eta0 + self.etab * b) * d;
        threshold.g[2] = m.k1 * root.g[2] + m.k2 - self.etab * d.v;
        let x = g - threshold;
        let mut decay = -d / self.vt;
        decay.v = decay.v.max(-30.);
        let mut collection = 1. - decay.exp();
        let weak = |overdrive: D| {
            let n = m.n0 + m.nb / root + m.nd * d;
            let slope = 0.5 / (self.vt * n);
            let offset = self.vof0 + self.vofb * b + self.vofd * d;
            let mut power = overdrive * slope;
            power.v = power.v.max(-30.);
            ((0.5 * offset + power).lexp() * self.vt, slope)
        };
        let effective = if x.v >= self.high || m.n0 == 0. {
            x
        } else if x.v <= self.low {
            collection.v = collection.v.max(1e-18);
            (2. * a * collection).sqrt() * weak(x).0
        } else {
            // Cubic Hermite interpolation between diffusion and inversion,
            // including the bias dependence of both lower end conditions.
            let (start, slope) = weak(D::c(self.low));
            let y = if collection.v > 0. {
                start * (2. * a * collection).sqrt()
            } else {
                D::c(0.)
            };
            let width = self.high - self.low;
            let t = (x - self.low) / width;
            x + (1. - t).sq() * ((1. + 2. * t) * (y - self.low) + t * width * (y * slope - 1.))
        };
        let ua = self.ua0 + self.uab * b;
        let ub = self.ub0 + self.ubb * b;
        let u1 = self.u10 + self.u1b * b;
        let saturation = |overdrive: D| {
            let mut loss = 1. + overdrive * (ua + ub * overdrive);
            loss.v = loss.v.max(0.2);
            let k = velocity_factor(u1 * overdrive / (a * loss));
            (loss, k, overdrive / (a * k))
        };
        let mut id = D::c(0.);
        if effective.v > 0. {
            let (loss, k, mut sat) = saturation(effective);
            sat.v = sat.v.max(1e-18);
            let mu = |[base, body, gate]: [f64; 3]| base + body * b + gate * g;
            let mu0 = self.mu0 + self.mu0b * b;
            let delta = |v: D| v * (mu(self.mu3) - v * mu(self.mu4));
            let rise = self.mus0 + self.musb * b - mu0 - delta(D::c(m.vdd));
            let arg = mu(self.mu2) * d / sat;
            let t = arg.v.tanh();
            let beta = m.strength * (mu0 + rise * arg.chain(t, 1. - t * t) + delta(d));
            id = if x.v <= self.low {
                beta * weak(x).0.sq() * collection
            } else if d.v <= sat.v {
                let mut total = loss + d * u1 * (1. - self.u1d * (d / sat - 1.).sq());
                total.v = total.v.max(0.5);
                beta * d * (effective - 0.5 * a * d) / total
            } else {
                0.5 * beta * (effective / k).sq() / (loss * a)
            };
            if d.v > sat.v && self.ai0 != 0. {
                let energy = (self.bi0 + self.bib * b) / (d - sat);
                id = id * (1. + (self.ai0 + self.aib * b) * (-energy.minf(30.)).lexp());
            }
        }
        id.g[1] = id.g[1].max(1e-20);
        id.v = id.v.max(1e-50);
        let flat = g - (phi - p) - m.vfb;
        let depletion = flat - x;
        let (gate, bulk, drain) = if m.partition > 1 {
            (D::c(0.), D::c(0.), D::c(0.))
        } else if flat.v <= 0. {
            (flat, -flat, D::c(0.))
        } else if x.v <= 0. {
            let t = flat / depletion;
            let gate = flat * (1. - t + t.sq() / 3.);
            (gate, -gate, D::c(0.))
        } else {
            let sat = saturation(x).2;
            let bulk = -depletion / 3.;
            let end = if d.v >= sat.v {
                D::c(0.)
            } else {
                x * (1. - d / sat)
            };
            let r = end / (x + end);
            let gate = 2. / 3. * (x + end * r) - bulk;
            let drain = -(0.8 * x + end * (0.2 + r) + 0.2 * r * (1. - r) * (end - x)) / 3.;
            (gate, bulk, drain)
        };
        Point {
            id,
            gate,
            bulk,
            drain,
        }
    }
}

impl Legacy {
    pub(super) fn eval(&self, v: &[D], lam: f64, noise: bool, gmin: f64) -> Out {
        let mut i = vec![D::c(0.); v.len()];
        let mut q = i.clone();
        let mut src = Vec::new();
        let s = self.polarity;
        let scale = s * self.mult;
        let (drain, source) = if s * v[self.di].v >= s * v[self.si].v {
            (self.di, self.si)
        } else {
            (self.si, self.di)
        };
        let [g, d, b] = [1, drain, 3].map(|j| s * (v[j] - v[source]));
        let [vg, vd, vb] = [D::var(g.v, 0), D::var(d.v, 1), D::var(b.v, 2)];
        let pt = match &self.model {
            Channel::One(m) => m.point(self, vg, vd, vb),
            Channel::Two(m) => m.point(self, vg, vd, vb),
        };
        let map = |value: D| {
            let slope = value.g[0] * g + value.g[1] * d + value.g[2] * b;
            scale
                * D {
                    v: value.v,
                    ..slope
                }
        };
        i[drain] = map(pt.id);
        i[source] = -i[drain];
        q[1] = self.capacitance * map(pt.gate);
        q[3] = self.capacitance * map(pt.bulk);
        q[drain] = self.capacitance * map(pt.drain);
        q[source] = -(q[1] + q[3] + q[drain]);
        // In reverse mode the legacy AC stamp leaves the intrinsic
        // drain row empty and recovers the source row by conservation.
        // Retain both integrated charges for transient operation.
        if source == self.di {
            q[source] = D::c(q[source].v);
            q[drain] = -(q[1] + q[3] + q[source]);
        }
        let gb = self.cgb.charge(v[1] - v[3]);
        q[1] = q[1] + gb;
        q[3] = q[3] - gb;
        for (pin, j) in [0, 2].into_iter().zip(&self.junctions) {
            let n = j.node;
            let junction = s * (v[3] - v[n]);
            let u = junction / VT;
            let current = scale * j.saturation * if u.v <= 0. { u } else { u.lexp() - 1. };
            // SPICE3 includes gmin in the junction current and again
            // in its Norton offset, but only once in the AC conductance.
            let shunt = gmin * (v[3] - v[n]);
            let current = current + shunt + shunt.v;
            i[3] = i[3] + current;
            i[n] = i[n] - current;
            let charge = |cap, potential, grade| {
                depletion_charge(junction, cap, potential, grade, 0., 0., 1., 1.)
            };
            let stored =
                scale * (charge(j.bottom, self.pb, self.mj) + charge(j.edge, self.pbsw, self.mjsw));
            let overlap = j.overlap.charge(v[1] - v[n]);
            q[3] = q[3] + stored;
            q[n] = q[n] - stored - overlap;
            q[1] = q[1] + overlap;
            if n != pin {
                let series = (v[pin] - v[n]) * (j.conductance / lam);
                i[pin] = series;
                i[n] = i[n] - series;
                if noise {
                    src.push(Src {
                        p: pin,
                        q: n,
                        white: self.thermal * j.conductance,
                        flick: None,
                    });
                }
            }
        }
        if noise {
            // Use the evaluated channel gm and current, independent of the
            // simulator's allocation order for device state variables.
            src.push(Src {
                p: drain,
                q: source,
                white: self.thermal * self.mult * (2. / 3.) * pt.id.g[0].abs(),
                flick: None,
            });
            if self.flicker > 0. {
                let psd = self.mult * self.flicker * pt.id.v.abs().max(1e-38).powf(self.af);
                src.push(Src {
                    p: drain,
                    q: source,
                    white: 0.,
                    flick: Some((psd, 1.)),
                });
            }
        }
        let track = [3, 1, self.di].map(|pin| q[pin].v / self.mult).to_vec();
        Out { i, q, track, src }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    const ONE: &str = "level=4 tox=0.025 muz=400 mus=440 vdd=5 k1=0.75 phi=0.7 vfb=-0.85 n0=1.3";
    const TWO: &str = "level=5 vbb=-5";

    // ngspice-42 branch currents at DC and with 1 V gate excitation at 1 GHz.
    fn check(card: &str, kind: &str, bias: [f64; 4], expected: [f64; 3]) {
        let [d, g, s, b] = bias;
        for (analysis, index) in [(".op", 0), (".ac dec 1 100meg 1g", 1)] {
            let deck=format!("Legacy BSIM\n.options reltol=1e-9 abstol=1e-15 vntol=1e-12\nvd d 0 {d}\nvg g 0 {g} ac 1\nvs s 0 {s}\nvb b 0 {b}\nm1 d g s b mm w=10u l=1u\n.model mm {kind}({card})\n{analysis}\n.end");
            let (plots, _) = crate::run(&deck, &AtomicBool::new(false)).unwrap();
            for (offset, name) in ["i(vd)", "i(vg)"].iter().take(1 + index).enumerate() {
                let trace = plots[0].traces.iter().find(|t| t.name == *name).unwrap();
                let got = *trace.values.last().unwrap();
                let reference = expected[index + offset];
                assert!(
                    (got / reference - 1.).abs() < 1e-8,
                    "{card} {name} {analysis}: {got} vs {reference}"
                );
            }
        }
    }

    #[test]
    fn weak_inversion_and_depletion() {
        let bias = [3., 0., 0., -0.1];
        check(
            ONE,
            "nmos",
            bias,
            [
                -6.739152907243129e-12,
                1.2470094099677913e-11,
                3.116233424309464e-5,
            ],
        );
        check(
            TWO,
            "nmos",
            bias,
            [
                -1.4328121172372477e-10,
                2.7251821762575087e-9,
                6.8211158085446875e-6,
            ],
        );
    }

    #[test]
    fn reverse_channel_partition() {
        let bias = [0., 2., 3., -0.2];
        check(
            ONE,
            "nmos",
            bias,
            [
                5.025855775457323e-4,
                6.964569977634847e-4,
                6.339726926235935e-5,
            ],
        );
        check(
            TWO,
            "nmos",
            bias,
            [
                3.3928127075031006e-4,
                3.946615278363741e-4,
                4.821297525709136e-5,
            ],
        );
    }

    #[test]
    fn pmos_with_size_corrections_and_sheet_resistance() {
        let bias = [-0.2, -2., 0., 0.2];
        let extra = "rsh=12 dl=0.05 dw=0.1 wk1=0.015 xpart=1";
        check(
            &format!("{ONE} {extra}"),
            "pmos",
            bias,
            [
                1.5132448206413296e-4,
                1.1181771341731271e-4_f64.hypot(4.065379984436772e-5),
                8.142475230465398e-5_f64.hypot(3.972620714621544e-8),
            ],
        );
        check(
            &format!("{TWO} {extra}"),
            "pmos",
            bias,
            [
                1.00600597349048e-4,
                6.615815061200002e-5,
                6.764768301851438e-5,
            ],
        );
    }
}
