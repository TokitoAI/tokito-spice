//! HiSIM-HV 1.x. The lateral drift and access resistances depend on the
//! external biases, while surface potentials use the intrinsic terminals.
use super::{
    profile::{self, bias, positive},
    HiSim, Profile, Src, D, KB, QE, SI,
};
use crate::Params;

#[derive(Clone)]
pub(super) struct Drift {
    junctions: [[f64; 3]; 2],
    grades: [f64; 3],
    potentials: [f64; 3],
    limit: f64,
    tr: f64,
    xti: f64,
    gate: Option<Gate>,
    impact: Option<[f64; 7]>,
    leakage: Option<[f64; 6]>,
    gap: f64,
    reference_gap: f64,
    base: f64,
    contact: [f64; 2],
    slope: [f64; 2],
    sheet: [f64; 2],
    sym: bool,
    access: [f64; 7],
    vadd: f64,
    overlap: [f64; 2],
    density: [f64; 2],
    fraction: f64,
    scp2: f64,
    sc4: f64,
    width_shift: [f64; 2],
    bs: [f64; 2],
    vmax: f64,
}
fn lower(x: D, y: D, d: f64) -> D {
    let z = x - y - d;
    y + 0.5 * (z + (z.sq() + 4. * d * y).sqrt())
}
fn upper(x: D, y: D, d: f64) -> D {
    let z = y - x - d;
    y - 0.5 * (z + (z.sq() + 4. * d * y).sqrt())
}
fn geometry_factor(x: f64) -> f64 {
    let y = D::c(x);
    upper(lower(y, y, 0.01), y, 5e-5).v
}
pub(super) fn body(p: &Profile, m: &HiSim, v: D) -> (D, D) {
    let reference = |n: f64| 2. / 38.68283 * (n / 1.04e16).ln();
    let top = upper(D::c(m.potential - p.vadd), D::c(0.8), 0.1)
        .v
        .min(reference(m.doping) - p.vadd)
        .min(reference(p.base * 1e6) - p.vadd);
    let bound = top * 0.5;
    if v.v <= bound {
        return (v, D::c(1.));
    }
    let t = (v - bound) / bound;
    let den = 1. + t + t.sq() + t.sq() * t + t.sq().sq();
    (
        top - bound / den,
        (1. + 2. * t + 3. * t.sq() + 4. * t.sq() * t) / den.sq(),
    )
}
impl Drift {
    pub(super) fn build(
        model: &mut Params,
        inst: &mut Params,
        dim: [f64; 9],
        label: &str,
    ) -> Result<Self, String> {
        let [l, w, width, nf, temp, tnom, tox, gap, reference_gap] = dim;
        let lg = l * 1e6;
        let wg = w * 1e6;
        let area = lg * wg;
        let dt = temp - tnom;
        let dt2 = dt * (temp + tnom);
        let read = |key: &str, d: f64| model.get(key).copied().unwrap_or(d);
        let base = if read("codfm", 0.) == 1. {
            inst.get("nsubcdfm").copied()
        } else {
            None
        }
        .unwrap_or(read("nsubc", 5e17))
            * (1. + read("nsubcw", 0.) / wg.powf(read("nsubcwp", 1.)));
        let vadd = read("vzadd0", 0.01);
        let d = read("nover", 3e16);
        let drain_model = read("coovlp", 1.);
        let areas = ["ad", "as"].map(|k| inst.get(k).copied().unwrap_or(0.));
        let edges = ["pd", "ps"].map(|k| inst.get(k).copied().unwrap_or(0.));
        let cj = read("cj", 5e-4);
        let sw = read("cjsw", 5e-10);
        let grades = [read("mj", 0.5), read("mjsw", 0.33), read("mjswg", 0.33)];
        let potentials = [read("pb", 1.), read("pbsw", 1.), read("pbswg", 1.)];

        for k in ["xqy", "xqy1", "ptl", "gdl", "pt4"] {
            if read(k, 0.) != 0. {
                return Err(format!("{label}: unsupported HiSIM-HV {k}"));
            }
        }
        let scaled = |v: &str, e: &str| read(v, 0.) / (l * 100.).powf(read(e, 1.));
        let impact = (read("coisub", 0.) == 1.).then(|| {
            [
                read("svgs", 0.8) * (1. + scaled("svgsl", "svgslp"))
                    / (1. + read("svgsw", 0.) / (width * 100.).powf(read("svgswp", 1.))),
                read("svbs", 0.5) * (1. + scaled("svbsl", "svbslp")),
                read("svds", 0.8),
                l / (l + 0.01 * read("slg", 30e-9) * (1. + scaled("slgl", "slglp"))),
                read("sub1", 10.)
                    * (1. + read("sub1l", 0.0025) / (l * 100.).powf(read("sub1lp", 1.))),
                read("sub2", 25.) * (1. + read("sub2l", 2e-6) / (l * 100.)),
                read("pzadd0", 0.005),
            ]
        });
        let leakage = (read("cogidl", 0.) == 1.).then(|| {
            [
                0.1 * read("gidl1", 2.),
                100. * read("gidl2", 3e7),
                read("gidl3", 0.9),
                read("gidl4", 0.),
                read("gidl5", 0.2),
                tox,
            ]
        });
        let gate = if read("coiigs", 0.) == 1. {
            Some(Gate {
                tox,
                l,
                pz: read("pzadd0", 0.005),
                channel: [
                    read("gleak1", 50.),
                    100. * read("gleak2", 1e7),
                    read("gleak3", 0.06),
                    100. * read("gleak4", 4.),
                    100. * read("gleak5", 7500.),
                    read("gleak6", 0.25),
                    1e-4 * read("gleak7", 1e-6),
                    read("glpart1", 0.5),
                ],
                side: [
                    1e-8 * read("glksd1", 1e-15),
                    100. * read("glksd2", 5e6),
                    100. * read("glksd3", -5e6),
                ],
                bulk: [
                    read("glkb1", 5e-16),
                    100. * read("glkb2", 1.),
                    read("glkb3", 0.),
                ],
                fowler_nordheim: [
                    read("fn1", 50.),
                    100. * read("fn2", 170e-6),
                    read("fn3", 0.),
                    read("fvbs", 0.012),
                ],
            })
        } else {
            None
        };
        let mut i = |k: &str, d: f64| inst.remove(k).unwrap_or(d);
        let mut p = |k: &str, d: f64| model.remove(k).unwrap_or(d);
        let edge = p("cjswg", 5e-10);
        let coeff = [
            ["tcjbd", "tcjbdsw", "tcjbdswg"],
            ["tcjbs", "tcjbssw", "tcjbsswg"],
        ];
        let junctions = std::array::from_fn(|j| {
            let side = edges[j].min(width * nf);
            let cap = [cj * areas[j], sw * (edges[j] - side), edge * side];
            std::array::from_fn(|k| cap[k] * (1. + dt * p(coeff[j][k], 0.)))
        });
        let tr = temp / tnom;
        let limit = p("vdiffj", 0.0006) * tr * tr;
        let xti = p("xti", 2.);
        let symmetry = p("cosym", 0.);
        if !matches!(symmetry, 0. | 1.) {
            return Err(format!("{label}: invalid HiSIM-HV cosym"));
        }
        let sym = symmetry == 1.;
        let ld = i("loverld", p("loverld", 1e-6));
        let ls = p("lovers", if sym { ld } else { 30e-9 });
        let ls = i("lovers", p("lover", ls));
        let ls = i("lover", ls);
        let source_model = p("coovlps", if sym { drain_model } else { 0. });
        let density = [d, p("novers", if sym { d } else { 0. })];
        let overlap = [ld, ls];
        let fraction = p("cvdsover", 0.);
        let mode = p("corsrd", 3.);
        let rd = p("rd", 0.005);
        let rs = p("rs", if sym { rd } else { 0. });
        let l1 = i("ldrift1", p("ldrift1", 1e-6));
        let l2 = i("ldrift2", p("ldrift2", 1e-6));
        let a = i("ldrift1s", p("ldrift1s", if sym { l1 } else { 0. }));
        let b = i("ldrift2s", p("ldrift2s", if sym { l2 } else { 1e-6 }));
        let s1 = p("rdslp1", 1.);
        let s2 = p("rdslp2", 1.);
        let t1 = p("rdict1", 1.);
        let t2 = p("rdict2", 0.);
        let geo = [(l1, l2), (a, b)].map(|(x, y)| (x * 1e6 * s1 + t1) * (y * 1e6 * s2 + t2));
        let sheet = [i("nrd", 1.), i("nrs", 1.)];
        let size = 1. + p("rds", 0.) / area.powf(p("rdsp", 1.));
        let rdvd = p("rdvd", 0.07) * 0.01;
        let voltage = (1. + p("rdvds", 0.) / area.powf(p("rdvdsp", 1.)))
            * (-p("rdvdl", 0.) * lg.powf(p("rdvdlp", 1.))).exp();
        let adjust = |x: f64, scale: f64, delta: f64| {
            if x > 0. {
                lower(D::c((x + delta) * scale), D::c(0.005 * x), 0.01 * x).v
            } else {
                0.
            }
        };
        let rt = (dt * p("rdtemp1", 0.) + dt2 * p("rdtemp2", 0.)) * 0.01;
        let vt = (dt * p("rdvdtemp1", 0.) + dt2 * p("rdvdtemp2", 0.)) * 0.01;
        let mut contact = [0.; 2];
        let mut slope = [0.; 2];
        let rsh = p("rsh", 0.);
        let sheet = sheet.map(|n| n * rsh * nf);
        let mut active = rd > 0. || rs > 0.;
        for j in 0..2 {
            let r = [rd, rs][j];
            if matches!(mode, 1. | 3.)
                && (r + if j == 0 { rdvd } else { 0. }) * geo[j] + sheet[j] > 0.
            {
                contact[j] = adjust(r, size * geo[j], rt).max(1e-50);
                slope[j] = adjust(rdvd, geometry_factor(voltage * geo[j]), vt);
                active = true;
            }
        }
        let ra = p("rd23", 0.005)
            * 0.01
            * (1. + p("rd23s", 0.) / area.powf(p("rd23sp", 1.)))
            * (-p("rd23l", 0.) * lg.powf(p("rd23lp", 1.))).exp();
        let ra = if active && matches!(mode, 2. | 3.) && ra > 0. {
            0.5 * (ra + ra.hypot(2e-8))
        } else {
            0.
        };
        let access = [
            ra,
            p("rd20", 0.),
            p("rd21", 1.),
            p("rd22", 0.) * 0.01,
            p("rd22d", 0.),
            p("rd24", 0.) * 0.01,
            p("rd25", 0.),
        ];
        let width_shift = [1e4 * p("wfc", 0.) / width, p("wvth0", 0.) / wg];
        let bs = [p("bs1", 0.), p("bs2", 0.9)];
        let scp2 = p("scp2", 0.);
        let sc4 = p("sc4", 0.);
        let vmax = 1. + dt * p("vmaxt1", 0.) + dt2 * p("vmaxt2", 0.);
        if !matches!(mode, -1. | 0. | 1. | 2. | 3.)
            || ![drain_model, source_model]
                .iter()
                .all(|x| matches!(*x, 0. | 1.))
            || overlap
                .iter()
                .chain(&density)
                .chain(&geo)
                .chain(&[rd, rs, rdvd])
                .any(|x| *x < 0.)
            || !(0.0..=1.).contains(&fraction)
        {
            return Err(format!(
                "{label}: invalid HiSIM-HV drift or overlap parameters"
            ));
        }
        for (key, value) in [
            ("lp", 0.),
            ("npext", 1e17),
            ("ovslp", 2.1e-7),
            ("ovmag", 0.6),
            ("vzadd0", 0.01),
            ("pzadd0", 0.005),
            ("nsti", 1e17),
        ] {
            model.entry(key.into()).or_insert(value);
        }
        for (key, flag) in [("cgdo", drain_model), ("cgso", source_model)] {
            if flag == 1. {
                model.entry(key.into()).or_insert(0.);
            }
        }
        model.insert("loverld".into(), ld);
        model.insert("lovers".into(), ls);
        // Drift::stamp owns both contacts. Disable the generic fixed
        // resistance stamp when constructing the shared channel profile.
        model.insert("corsrd".into(), 0.);
        for k in ["mjsw", "mjswg", "pbsw", "pbswg"] {
            model.remove(k);
        }
        if potentials.iter().any(|x| *x <= 0.) || grades.iter().any(|x| *x >= 1.) || limit <= 0. {
            return Err(format!("{label}: invalid HiSIM-HV junction"));
        }
        Ok(Self {
            gate,
            impact,
            leakage,
            gap,
            reference_gap,
            junctions,
            grades,
            potentials,
            limit,
            tr,
            xti,
            base,
            contact,
            slope,
            sheet,
            sym,
            access,
            vadd,
            overlap,
            density: [
                if drain_model != 0. { density[0] } else { -1. },
                if source_model != 0. { density[1] } else { -1. },
            ],
            fraction,
            scp2,
            sc4,
            width_shift,
            bs,
            vmax,
        })
    }
    pub(super) fn junction(&self, m: &HiSim, j: usize, v: D) -> (D, D) {
        let thermal = m.vt * m.ideality;

        let gap = self.gap;
        let sat = m.diode[j]
            * (((self.reference_gap * self.tr - gap) / m.vt + self.xti * self.tr.ln())
                / m.ideality)
                .exp();
        let limit = (self.limit / (sat + 1e-50)).ln_1p();
        let x = v / thermal;
        let current = if x.v <= limit {
            sat * (x.lexp() - 1.)
        } else {
            sat * limit.exp() * (1. + x - limit) - sat
        };
        let mut charge = D::c(0.);
        for k in 0..3 {
            let a = self.grades[k];
            let b = self.potentials[k];
            charge = charge
                + self.junctions[j][k]
                    * if v.v < 0. {
                        b * (1. - (1. - v / b).powf(1. - a)) / (1. - a)
                    } else {
                        v * (1. + 0.5 * a * v / b)
                    };
        }
        ((current + v * m.gmin) / m.nf, charge / m.nf)
    }
    pub(super) fn contacts(&self) -> (f64, f64) {
        (self.contact[0], self.contact[1])
    }
    pub(super) fn geometry(&self, p: &mut Profile, l: f64) {
        // The HV doping law does not apply HiSIM2's width-dependent ceiling.
        p.doping += (self.base - p.base) * 1e6 * (1. - p.depth / l);
        p.base = self.base;
        p.vmax *= self.vmax;
        p.overlap = false;
        // HV1 connects each junction to the intrinsic body only.
        if let Some(g) = &mut p.body_g {
            g[3] = 0.;
            g[4] = 0.;
        }
    }
    pub(super) fn access(&self, id: D, width: f64, ds: D, [d, s]: [D; 2], gate: D, bulk: D) -> D {
        let [r, a, p, b, n, g, offset] = self.access;
        if r == 0. && b == 0. {
            return id;
        }
        let v = (d - s).maxf(0.);
        let r = if a > 0. {
            upper(
                lower(g * (gate - s - offset), D::c(r), 1e-4),
                D::c(r * (1. + a)),
                1e-4,
            )
        } else {
            D::c(r)
        };
        let drive = if v.v < 2e-11 {
            21f64.powf(p - 1.) * 1e-12f64.powf(p) * (21. - 10. * p + 0.025 * p * (v * 1e12).sq())
        } else {
            (v + 1e-12).powf(p)
        };
        let ra = (r * drive + b * (bulk - s) * (v + 1e-12).powf(n)) / width;
        id / (1. + ra * id / (ds + 1e-12))
    }
    pub(super) fn stamp(
        &self,
        m: &HiSim,
        v: &[D],
        i: &mut [D],
        nodes: [usize; 2],
        lam: f64,
        noise: bool,
        src: &mut Vec<Src>,
    ) {
        let drop = m.sign * (v[0] - v[2]);
        let forward = drop.v >= 0.;
        let ds = if forward { drop } else { -drop };
        for j in 0..2 {
            let inner = nodes[j];
            let outer = 2 * j;
            if inner == outer {
                continue;
            }
            let mut r = D::c(self.contact[j]);
            if (j == 0 || self.sym) && self.slope[j] > 0. {
                let drive = if forward == (j == 0) {
                    ds + 2. * bias(ds, self.vadd).maxf(1e-12)
                } else {
                    D::c(2. * self.vadd)
                };
                r = r + self.slope[j] * drive;
                r = upper(lower(r, r, 1e-4), r, 5e-7);
            }
            let g = m.m / lam / (r / m.width + self.sheet[j]).maxf(1e-4 * m.m);
            let current = (v[outer] - v[inner]) * g;
            i[outer] = i[outer] + current;
            i[inner] = i[inner] - current;
            if noise && m.thermal {
                src.push(Src {
                    p: outer,
                    q: inner,
                    white: 4. * KB * m.temp * g.v,
                    flick: None,
                });
            }
        }
    }
    // Only the channel-length symmetry factor uses the nominal thermal
    // voltage and the base doping reference, even under self-heating.
    pub(super) fn saturation(&self, m: &HiSim, gate: D, body: D) -> D {
        let a = SI * QE * m.doping / m.cox.powi(2);
        let depletion = positive(1. + 2. * (gate - m.vt / self.tr - body) / a, 1e-3);
        let reference = 2. / 38.68283 * (self.base * 1e6 / 1.04e16).ln();
        lower(
            gate + a * (1. - depletion.sqrt()) - reference,
            D::c(0.1),
            0.05,
        )
    }
    pub(super) fn channel(
        &self,
        p: &Profile,
        m: &HiSim,
        gate: D,
        b: D,
        ds: D,
        c: D,
        vz: D,
    ) -> (D, D, D) {
        let pb = 2. / 38.68283 * (m.doping / 1.04e16).ln();
        let pc = 2. / 38.68283 * (p.base * 1e6 / 1.04e16).ln();
        let bz = b + vz;
        let dz = ds + 2. * vz;
        let depth = pb - upper(bz, D::c(0.95 * pb), 1e-3);
        let q = (2. * SI * QE * m.doping * (pb - bz)).sqrt();
        let mut shift = m.short[0] * m.cox / c
            * depth.sqrt()
            * (m.short[1] + m.short[2] * dz * (1. + self.sc4 * depth) + m.short[3] * depth);
        let [w, n] = self.width_shift;
        shift = shift + q * (1. / c - 1. / (c + w)) + n;
        if p.depth > 0. {
            let [a, b3, d, e, built] = p.scp;
            let [x, y] = self.bs;
            let bound = upper(
                bz + x / positive(y - bz, 1e-3f64.sqrt()),
                D::c(0.93 * pb),
                1e-3,
            );
            let reduction = (q - (2. * SI * QE * m.doping * (pb - bound)).sqrt()) / c;
            let delta = pb - pc + (q - (2. * SI * QE * p.base * 1e6 * (pc - bz)).sqrt()) / c;
            let shape =
                2. * (built - pb) * SI * (2. * SI / (QE * p.pocket)).sqrt() / (p.depth * p.depth);
            shift = shift
                + reduction
                + delta * shape * depth.sqrt() / c * (a + b3 * depth / p.depth + self.scp2 * dz)
                - e / (d + dz).sq();
        }
        let g = gate + shift;
        if g.v < b.v {
            let ps =
                b + profile::accumulation(g - b, m.vt, c, m.scale, D::c(self.gap - m.potential));
            return (g, ps, ps);
        }
        let ps = m.surface(g, b, D::c(0.), c);
        let a = SI * QE * m.doping / c.sq();
        let sat = positive(
            g + a * (1. - positive(1. + 2. * (g - bz - m.vt) / a, 1e-3).sqrt()),
            0.01,
        ) + 1e-10;
        let end = ds / (1. + (ds / sat).maxf(1e-25).powf(m.saturation)).powf(1. / m.saturation);
        (g, ps, m.surface(g, b, end, c))
    }
    pub(super) fn adds_overlap(&self, m: &HiSim) -> bool {
        m.profile.as_ref().is_some_and(|p| p.add_overlap)
    }
    pub(super) fn overlap(
        &self,
        m: &HiSim,
        v: &[D],
        q: &mut [D],
        j: usize,
        node: usize,
        bulk: usize,
        gate: usize,
        psi: D,
    ) {
        let p = m.profile.as_ref().unwrap();
        if !self.adds_overlap(m) {
            return;
        }
        let outer = if j == 2 { bulk } else { 2 * j };
        q[outer] = q[outer] + m.sign * m.overlap[j] * (v[outer] - v[gate]);
        if j == 2 || self.density[j] < 0. || self.overlap[j] == 0. {
            return;
        }
        let area = m.width * self.overlap[j];
        if self.density[j] == 0. {
            let vg = m.sign * (v[gate] - v[node]);
            q[node] = q[node]
                - m.cox * (area * vg - m.width * (1.2 - psi) * p.slope * (p.magnitude + vg));
            return;
        }
        let scale = (2. * SI * QE * m.vt * self.density[j] * 1e6).sqrt();
        let phi = m.potential + 2. * m.vt * (self.density[j] * 1e6 / m.doping).ln();
        let g = m.sign * (v[bulk] - v[gate]) - m.drift_flat;
        for (n, part) in [(node, 1. - self.fraction), (outer, self.fraction)] {
            if part == 0. {
                continue;
            }
            let b = body(p, m, m.sign * (v[bulk] - v[n])).0 + 1e-12;
            let (terminal, total) = if g.v < b.v {
                let x = g - b;
                let drop = profile::accumulation(x, m.vt, D::c(m.cox), scale, D::c(self.gap - phi));
                let charge = m.cox * (x - drop);
                (charge, charge)
            } else {
                let surface = m.solve(g, b, D::c(0.), D::c(m.cox), scale, phi);
                (
                    scale * profile::depletion((surface - b) / m.vt),
                    m.cox * (g - surface),
                )
            };
            q[n] = q[n] + area * part * terminal;
            q[bulk] = q[bulk] + area * part * (total - terminal);
        }
    }
}
pub(super) fn check(params: &mut Params, label: &str) -> Result<(), String> {
    // Simulation controls, parameters belonging to disabled submodels, and
    // names not exposed by the HV1 parameter table.
    for k in "coiprv copprv coerrrep info subld1l subld1lp xpdv xpvdth xpvdthg ibpc1l ibpc1lp ptp pt2 ptlp gdlp gdld pt4p dlyov qovadd rth0 cth0 powrat rth0w rth0wp rth0nf rthtemp1 rthtemp2 prattemp1 prattemp2 shemax rdvsub rdvdsub ddrift nsubsub vbisub rbpb rbdb rbsb rbpd rbps gbmin fn1 fn2 fn3 fvbs glpart1".split_whitespace(){params.remove(k);}
    for (name, default) in [
        ("coqovsm", 1.),
        ("cotemp", 0.),
        ("rdov12", 1.),
        ("rdov13", 1.),
        ("njsw", 1.),
        ("rdvg12", 100.),
        ("qdftvd", 1.),
        ("ninvdwp", 1.),
        ("nsubwp", 1.),
    ] {
        if params.remove(name).is_some_and(|v| v != default) {
            return Err(format!("{label}: unsupported HiSIM-HV {name}"));
        }
    }
    for k in "rdov11 nsubp0 subld1 subld2 xti2 cisb cvb ctemp cisbk divx rdvg11 rdvb ninvdw ninvdt1 ninvdt2".split_whitespace(){
        if params.remove(k).is_some_and(|v|v!=0.){return Err(format!("{label}: unsupported HiSIM-HV {k}"))}
    }
    Ok(())
}

// Thermal state is the temperature rise in kelvins referred to the
// external source. Normalize it by the maximum rise for Newton scaling.
#[derive(Clone)]
pub(super) struct Heating {
    device: Box<crate::Device>,
    conductance: f64,
    capacity: f64,
    pub(super) maximum: f64,
    ratio: f64,
    nominal: f64,
}
impl Heating {
    pub(super) fn build(
        d: &crate::Device,
        model: &mut Params,
        [width, w, m, nf, temp, nominal]: [f64; 6],
        label: &str,
    ) -> Result<Option<Self>, String> {
        let mode = model.remove("coselfheat").unwrap_or(0.);
        if mode == 0. {
            return Ok(None);
        }
        let mut read = |k: &str, default: f64| model.remove(k).unwrap_or(default);
        let r = read("rth0", 0.1);
        if r == 0. {
            return Ok(None);
        }
        let dt = temp - nominal;
        let dt2 = dt * (temp + nominal);
        let area = m * width;
        let factor = 1. + read("rth0w", 0.) / (w * 1e6).powf(read("rth0wp", 1.));
        let resistance =
            0.01 * (r + dt * read("rthtemp1", 0.) + dt2 * read("rthtemp2", 0.)) * factor
                / (area * nf.powf(read("rth0nf", 0.)));
        let capacity = read("cth0", 1e-7) * 100. * area;
        let maximum = read("shemax", 500.);
        let power = read("powrat", 1.);
        let ratio = if power == 1. {
            1.
        } else {
            let x = power + dt * read("prattemp1", 0.) + dt2 * read("prattemp2", 0.);
            upper(D::c((x - 0.05).max(0.)), D::c(1.), 0.05).v
        };
        if mode != 1.
            || resistance <= 0.
            || capacity < 0.
            || maximum <= 0.
            || !resistance.is_finite()
        {
            return Err(format!("{label}: invalid HiSIM-HV thermal network"));
        }
        let mut device = Box::new(d.clone());
        device.model.params.remove("coselfheat");
        device.params.remove("temp");
        device.params.remove("dtemp");
        device.model.params.insert(
            "vmax".into(),
            d.model.params.get("vmax").copied().unwrap_or(1e7)
                * (1. + dt * read("vmaxt1", 0.) + dt2 * read("vmaxt2", 0.)),
        );
        device.model.params.remove("vmaxt1");
        device.model.params.remove("vmaxt2");
        Ok(Some(Self {
            device,
            capacity,
            maximum,
            ratio,
            nominal,
            conductance: 1. / resistance.max(1e-4),
        }))
    }

    pub(super) fn eval(&self, m: &HiSim, v: &[D], lam: f64, noise: bool) -> super::Out {
        let n = v.len() - 1;
        let rise = (v[n] - v[2]) * self.maximum;
        let temperature = (m.temp + rise.v).max(2.);
        // Differentiate the temperature-dependent model coefficients while
        // retaining analytic voltage derivatives of the electrical equations.
        let run = |t: f64, noisy: bool| {
            let result = super::build(
                &self.device,
                t - super::CTOK,
                self.nominal - super::CTOK,
                &self.device.name,
                m.sign > 0.,
            );
            if let Ok(super::Core {
                kind: super::Kind::Hisim(dev),
                ..
            }) = result
            {
                let (out, current, _) = dev.electrical(&v[..n], lam, noisy);
                (out, current)
            } else {
                let failed = vec![D::c(f64::NAN); n];
                (
                    super::Out {
                        i: failed.clone(),
                        q: failed,
                        track: vec![],
                        src: vec![],
                    },
                    D::c(f64::NAN),
                )
            }
        };
        let h = temperature * 1e-5;
        let (mut out, id) = run(temperature, noise);
        let (lo, a) = run(temperature - h, false);
        let (hi, b) = run(temperature + h, false);
        let derivative = (rise - rise.v) / (2. * h);
        for j in 0..n {
            out.i[j] = out.i[j] + derivative * (hi.i[j].v - lo.i[j].v);
            out.q[j] = out.q[j] + derivative * (hi.q[j].v - lo.q[j].v);
        }
        let id = id + derivative * (b.v - a.v);
        let di = if m.resistance > 0. { 4 } else { 0 };
        let si = if m.source_r > 0. {
            4 + usize::from(di != 0)
        } else {
            2
        };
        let inner = v[di] - v[si];
        let loss = v[0] - v[2] - inner;
        let voltage = if inner.v * loss.v >= 0. {
            inner + self.ratio * loss
        } else {
            inner
        };
        let power = upper(
            id * voltage,
            D::c(self.maximum * self.conductance),
            0.1 * self.conductance,
        );
        let net = self.conductance * rise - power;
        out.i.push(net);
        out.i[2] = out.i[2] - net;
        out.q.push(self.capacity * rise);
        out.q[2] = out.q[2] - self.capacity * rise;
        out
    }
}

#[derive(Clone)]
struct Gate {
    tox: f64,
    l: f64,
    pz: f64,
    channel: [f64; 8],
    side: [f64; 3],
    bulk: [f64; 3],
    fowler_nordheim: [f64; 4],
}

impl Drift {
    pub(super) fn gate(&self, m: &HiSim, state: [D; 9], body: D) -> [D; 3] {
        let Some(p) = &self.gate else {
            return [D::c(0.); 3];
        };
        let [ds, b, gate, g, ps, span, vz, qi, ey] = state;
        let vg = gate + m.vfb;
        let vd = ds + 2. * vz;
        let area = m.width * m.length;
        let [a, barrier, k, feedback, field, v0, scale, partition] = p.channel;
        let mut channel = D::c(0.);
        if qi.v > 0. {
            let end = ps + bias((ds - span).maxf(0.), p.pz).maxf(1e-10) + vd - 1e-10;
            let voltage = gate + vz + feedback * m.length * (g - gate) - k * end;
            let drive = (positive(vg + vz, 1e-3) - self.vadd) / 0.1;
            let e = positive(voltage.sq() * (1. + ey / field) / p.tox, 1.)
                * (1. - 1. / (1. + drive.sq()));
            let action = barrier * m.gap.powf(1.5) / (e + 1e-50);
            if action.v < 34. {
                channel = a * QE * area / m.gap.sqrt() * scale / (scale + area) * v0 / (v0 + vd)
                    * e.sq()
                    * (-action).exp()
                    * ((qi + m.cox * 1e-12) / m.scale).sqrt();
            }
        }
        let [s0, s1, s2] = p.side;
        let side =
            |v: D| v.v.signum() * s0 * m.width * (v / p.tox).sq() * ((s2 - s1 * v) * p.tox).lexp();
        let [b0, b1, b2] = p.bulk;
        let e = positive((body - gate + b2) / p.tox, 1.) + 1e-50;
        let bulk = if b1 / e.v < 34. {
            -b0 * area * e.sq() * (-b1 / e).exp()
        } else {
            D::c(0.)
        };
        let [f0, f1, f2, coupling] = p.fowler_nordheim;
        let e = (vg + vz - coupling * (b + vz) - (g - gate) + f2) / p.tox;
        let barrier = f1 * self.gap.powf(1.5);
        let prefactor = QE * f0 * m.width * p.l / self.gap.sqrt();
        let fn_current = if e.v < -0.5 * barrier {
            D::c(0.25 * prefactor * barrier * barrier * 2f64.exp())
        } else if e.v.abs() < 1e-30 {
            D::c(0.)
        } else {
            prefactor * e.sq() * (-barrier / e).lexp()
        };
        [
            partition * channel + side(vg - ds),
            (1. - partition) * channel + side(vg),
            bulk + fn_current,
        ]
    }
}
impl Drift {
    pub(super) fn leakage(
        &self,
        m: &HiSim,
        [ds, b, gate, g, ps, span, vz]: [D; 7],
        id: D,
        body: D,
    ) -> [D; 2] {
        let mut currents = [D::c(0.); 2];
        if let Some([vg, vb, vd, ratio, gain, barrier, pz]) = self.impact {
            if id.v > 0. && gain > 0. {
                let a = QE * SI * m.doping / m.cox.powi(2);
                let drive = vg * g;
                let sat = drive
                    + a * (1.
                        - positive((1. + 2. / a) * (drive - m.vt - vb * (b + vz)), 1e-3).sqrt());
                let start = ps + bias((ds - span).maxf(0.), pz).maxf(1e-10);
                let excess = positive(vd * (ds + 2. * vz) + start - ratio * sat, 1e-3);
                currents[0] = gain * id * excess * (-barrier / excess).lexp();
            }
        }
        if let Some([gain, barrier, factor, offset, shift, tox]) = self.leakage {
            let vd = upper(100. * ds.sq(), ds, 1e-5);
            let [w, n] = self.width_shift;
            let depth = 2. / 38.68283 * (m.doping / 1.04e16).ln() - b - vz;
            let narrow = m.scale * (depth / m.vt).sqrt() * (1. / m.cox - 1. / (m.cox + w)) + n;
            let common = factor * offset - gate - m.vfb + shift * (g - gate - narrow);
            for (j, (v, x)) in [(ds - body, factor * vd), (-body, (1. - factor) * vd)]
                .into_iter()
                .enumerate()
            {
                if v.v <= 0. {
                    continue;
                }
                let field = positive((common + x) / tox, 1.) + 1e-50;
                let action = barrier * m.gap.powf(1.5) / field;
                if action.v < 34. {
                    let cube = v.sq() * v;
                    currents[j] = currents[j]
                        + gain * QE * m.width / m.gap.sqrt() * field.sq() * (-action).exp() * cube
                            / (0.5 + cube);
                }
            }
        }
        currents
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    // Reference values from separate ngspice-47 sweeps.
    const CARD:&str="level=73 version=1.24 tox=7n nsubc=3e17 rd=.01 rdslp1=0 nover=1e17 lp=15n mueph1=2e4 muesr1=6e14 clm1=.05";

    fn run(deck: &str, key: &str) -> Vec<f64> {
        crate::run(deck, &AtomicBool::new(false))
            .unwrap()
            .0
            .remove(0)
            .traces
            .into_iter()
            .find(|t| t.name == key)
            .unwrap()
            .values
    }
    fn check(got: f64, want: f64) {
        assert!(
            (got / want - 1.).abs() < 2e-4,
            "got {got:e}, expected {want:e}"
        );
    }
    #[test]
    fn drift_impact_and_ambient_temperature() {
        for (temp, options, want) in [
            (27, "", -0.019011190914965007),
            (85, "", -0.01738650847192566),
            (-40, "", -0.0210786597073815),
            (27, "coisub=1", -0.01935398921157247),
        ] {
            let deck=format!("HV1\nvd d 0 1\nvg g 0 10\nm1 d g 0 0 nn w=50u l=5u\n.model nn nmos {CARD} {options}\n.temp {temp}\n.options reltol=1e-10 abstol=1e-16 vntol=1e-10\n.dc vd 1 20 1\n.end");
            check(run(&deck, "i(vd)")[19], want);
        }
    }
    #[test]
    fn ac_symmetry_at_non_nominal_temperature() {
        for (vd, vg, temp, tnom, want) in [
            (1, 1, 150, 27, 1.5918079210581415e-7),
            (8, 5, 150, 27, 2.570965405312535e-6),
            (1, 1, 85, 55, 7.141994437557767e-8),
            (1, 1, -20, 27, 1.0275923045413297e-7),
        ] {
            let deck = format!(
                "HV1 symmetry
vd d 0 {vd} ac 1
vg g 0 {vg}
vs s 0 0
vb b 0 0
m1 d g s b nn w=50u l=5u
.model nn nmos {CARD} tnom={tnom}
.temp {temp}
.ac lin 1 1meg 1meg
.end"
            );
            check(run(&deck, "i(vs)")[0], want);
        }
    }
    #[test]
    fn p_channel_polarity() {
        let deck=format!("HV1\nvd d 0 -1\nvg g 0 -5\nm1 d g 0 0 nn w=50u l=5u\n.model nn pmos {CARD}\n.dc vd -1 -20 -1\n.end");
        check(run(&deck, "i(vd)")[19], 0.006662395464256045);
    }
    #[test]
    fn self_heating_with_drift_power() {
        let deck=format!("HV1\nvd d 0 1\nvg g 0 5\nm1 d g 0 0 nn w=20u l=2u\n.model nn nmos {CARD} coselfheat=1 powrat=.5\n.dc vd 1 20 1\n.end");
        let values = run(&deck, "i(vd)");
        check(values[7], -0.007988397958185484);
        check(values[19], -0.01047553332335463);
    }
    #[test]
    fn junction_overlap_and_gate_tunneling() {
        for (v, g, device, options, f, key, re, im) in [
            (
                11,
                5,
                "w=50u l=5u ad=25p as=25p pd=10u ps=10u",
                "",
                "1meg",
                "i(vd)",
                -2.83071149338e-6,
                -1.915780331e-7,
            ),
            (
                -10,
                -5,
                "w=100u l=8u",
                "coiigs=1 fn1=0 glksd2=1000 glksd3=-1000",
                "1k",
                "i(vg)",
                1.63809684886e-9,
                1.22427393952e-8,
            ),
        ] {
            let deck=format!("HV1\nvd d 0 {v} ac 1\nvg g 0 {g}\nm1 d g 0 0 nn {device}\n.model nn nmos {CARD} {options}\n.ac lin 1 {f} {f}\n.end");
            let mag = run(&deck, key)[0];
            let phase = run(&deck, &format!("phase({key})"))[0].to_radians();
            check(mag * phase.cos(), re);
            check(mag * phase.sin(), im);
        }
    }
    #[test]
    fn refuse_unimplemented_drift_options() {
        let deck=format!("HV1\nvd d 0 1\nvg g 0 5\nm1 d g 0 0 nn w=20u l=2u\n.model nn nmos {CARD} rdov11=.1\n.op\n.end");
        assert!(crate::run(&deck, &AtomicBool::new(false))
            .unwrap_err()
            .contains("rdov11"));
    }
}
