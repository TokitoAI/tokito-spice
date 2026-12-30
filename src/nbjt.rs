//! CIDER NBJT. The one-dimensional slice runs from emitter to collector.
//! Majority carriers enter through a lateral base path at an interior node.
use super::*;
#[derive(Debug, Default)]
pub(super) struct Base {
    pub(super) depth: Option<f64>,
    pub(super) length: f64,
    pub(super) area: f64,
}
#[derive(Debug)]
pub(super) struct Contact {
    pub(super) index: usize,
    holes: bool,
    conductance_per_carrier: f64,
}
impl Base {
    pub(super) fn locate(
        &self,
        axis: &[f64],
        points: &[Point],
        edges: &[Edge],
        area: f64,
    ) -> Result<Contact, String> {
        let junctions: Vec<_> = points
            .windows(2)
            .enumerate()
            .filter_map(|(k, p)| (p[0].dop * p[1].dop < 0.).then_some(k))
            .collect();
        let &[left, right] = junctions.as_slice() else {
            return Err("NBJT needs two junctions".into());
        };
        let holes = points[0].dop > 0.;
        let index = if let Some(depth) = self.depth {
            axis.windows(2)
                .position(|v| depth <= 0.5 * (v[0] + v[1]))
                .unwrap_or(axis.len() - 1)
        } else {
            let majority = |i: usize| if holes { points[i].p } else { points[i].n };
            let mid = (left + right) / 2;
            let mut peak = majority(mid);
            let mut best = mid;
            for i in left + 1..=right {
                if majority(i) > peak {
                    peak = majority(i);
                    best = i - 1;
                }
            }
            best.clamp(left + 1, right)
        };
        if index <= left || index > right {
            return Err("NBJT base.depth is outside the base region".into());
        }
        let e = &edges[index - 1];
        let length = if self.length > 0. { self.length } else { e.dx };
        Ok(Contact {
            index,
            holes,
            conductance_per_carrier: Q * area * self.area * e.mobility[holes as usize] / length,
        })
    }
}
impl Contact {
    pub(super) fn damping(&self, m: &Mesh, d: &Device, x: &[f64], delta: &[f64]) -> f64 {
        let vt = m.vt;
        let [_, n, p] = m.pins(d, self.index);
        let point = m.points[self.index];
        let (row, eq) = if self.holes {
            (p, point.p)
        } else {
            (n, point.n)
        };
        let concentration = eq / m.density + x[row];
        let limit = if delta[row] < 0. {
            (-0.75 * concentration / delta[row]).clamp(1e-8, 1.)
        } else {
            1.
        };
        let [c, b, e] = [0, 1, 2].map(|k| delta[d.nodes[k]]);
        let polarity = if self.holes { 1. } else { -1. };
        [b - e, b - c]
            .into_iter()
            .map(|dv| {
                let limit = if dv * polarity > 0. { 1.5 * vt } else { 0.25 };
                limit / dv.abs()
            })
            .fold(limit, f64::min)
    }
    pub(super) fn inject(&self, m: &Mesh, d: &Device, x: &[f64], y: &mut Load) {
        let [psi, n, p] = m.pins(d, self.index);
        let point = m.points[self.index];
        let (row, eq, sign) = if self.holes {
            (p, point.p, 1.)
        } else {
            (n, point.n, -1.)
        };
        let b = d.nodes[1];
        // The majority quasi-Fermi potential is measured from equilibrium.
        // Keep trial Newton iterates in the logarithm's physical domain.
        let c = (eq + m.density * x[row]).max(eq * 1e-10);
        let v = x[b] - x[psi] - sign * m.vt * (c / eq).ln();
        let g = -sign * self.conductance_per_carrier;
        y.f[row] += g * c * v;
        y.stamp(row, b, g * c, 0.);
        y.stamp(row, psi, -g * c, 0.);
        y.stamp(row, row, g * m.density * (v - sign * m.vt), 0.);
    }
}
impl Mesh {
    pub(super) fn collector_charge(&self, d: &Device, x: &[f64]) -> f64 {
        let i = self.edges.len() - 1;
        self.area * self.spec.medium.eps / self.edges[i].dx
            * (x[d.nodes[0]] - x[self.pins(d, i)[0]])
    }
    pub(crate) fn power(&self, d: &Device, x: &[f64], current: f64) -> f64 {
        if let Some(g) = &self.spec.layout {
            return g.power(self, d, x);
        }
        let mut power = (x[d.nodes[0]] - x[d.nodes[1]]) * current;
        if self.contact.is_some() {
            let (f, _, _) = self.transport(0, self.pins(d, 0), self.pins(d, 1), x);
            power += (x[d.nodes[2]] - x[d.nodes[1]]) * (f[0].current + f[1].current);
        }
        power
    }
}
pub(crate) fn carrier_control(d: &Device) -> bool {
    d.cider
        .as_ref()
        .is_some_and(|m| m.contact.is_some() || m.spec.layout.is_some())
}

// The local error is the difference from a variable-step polynomial
// prediction of each carrier concentration. Use CIDER's RMS over the mesh
// equations, with the material density of states setting the absolute scale.
pub(crate) fn carrier_limit(
    c: &crate::Circuit,
    order: usize,
    trap: bool,
    steps: &[f64; 7],
    q: &[f64],
    history: &[Vec<f64>],
) -> f64 {
    let h = steps[0];
    let t = h + steps[1];
    let u = t + steps[2];
    let coeff = match (order, trap) {
        (1, _) => h / t,
        (2, true) => 0.5 * (h / t) * (h / u),
        (2, false) => h / u,
        _ => return f64::INFINITY,
    };
    let rel = 10. * c.options.get("reltol").copied().unwrap_or(1e-3);
    let mut limit = f64::INFINITY;
    for d in c.devices.iter().filter(|d| carrier_control(d)) {
        let m = d.cider.as_ref().unwrap();
        let mut error = 0.;
        let mut carrier = |j: usize, eq: f64, scale: f64, floor: f64| {
            if j == 0 {
                return;
            }
            let a = history[0][j];
            let b = history[1][j];
            let slope = (a - b) / steps[1];
            let mut pred = a + h * slope;
            if order == 2 {
                let old = (b - history[2][j]) / steps[2];
                pred += h * t * (slope - old) / (steps[1] + steps[2]);
            }
            let tol = floor * scale + rel * (eq * scale + q[j]).abs();
            error += ((q[j] - pred) * coeff / tol).powi(2);
        };
        if let Some(g) = &m.spec.layout {
            // Two-dimensional CIDER uses an absolute tolerance of 1e-8
            // in normalized concentration, compared with 1e-12 for 1D.
            g.carriers(m, d, |j, eq, vol| {
                carrier(j, eq, vol, 1e4 * m.carrier_floor)
            });
        } else {
            for (i, edges) in m.edges.windows(2).enumerate() {
                let scale = Q * m.area * 0.5 * (edges[0].dx + edges[1].dx);
                let pt = m.points[i + 1];
                let [_, n, p] = m.pins(d, i + 1);
                carrier(n, pt.n, scale, m.carrier_floor);
                carrier(p, pt.p, scale, m.carrier_floor);
            }
        }
        let rms = (error / m.unknowns() as f64).sqrt();
        limit = limit.min(h / rms.powf(1. / (order + 1) as f64));
    }
    limit
}

#[cfg(test)]
mod tests {
    use super::Spec;
    use std::sync::atomic::AtomicBool;

    const DEVICE: &str = "* collector, base and emitter bias
vc c 0 1
vb b 0 .7 ac 1
ve e 0 0
q1 c b e model area=100p
.model model nbjt level=1
+ region num=1 material=1
+ x.mesh node=1 loc=0
+ x.mesh node=61 loc=3
+ material silicon num=1 nbgnp=1e17 nbgnn=1e17
+ mobility material=1 fieldmod=sg concmod=sg
+ mobility material=1 hole minor
+ models srh conctau auger concmob fieldmob bgnw
+ options base.depth=1.25 base.length=1
+ doping n.type unif x.h=3 conc=1e15
+ doping p.type unif x.h=1.5 conc=1e16
+ doping n.type unif x.h=1 conc=1e17
";
    fn simulate(deck: &str) -> crate::Plot {
        crate::run(deck, &AtomicBool::new(false))
            .unwrap()
            .0
            .remove(0)
    }
    fn value(p: &crate::Plot, name: &str) -> f64 {
        p.traces.iter().find(|t| t.name == name).unwrap().values[0]
    }
    fn bias(model: &str, ic: f64, ib: f64) {
        let p = simulate(&format!("{model}.op\n.end"));
        let c = -value(&p, "i(vc)");
        let b = -value(&p, "i(vb)");
        let e = -value(&p, "i(ve)");
        assert!((c / ic - 1.).abs() < 1e-6, "Ic={c}");
        assert!((b / ib - 1.).abs() < 1e-6, "Ib={b}");
        assert!((c + b + e).abs() < 1e-12);
    }
    #[test]
    fn ngspice47_interior_contact() {
        bias(DEVICE, 0.0006394959902073589, 1.6070603368308983e-5);
        bias(
            &DEVICE.replace("base.length=1", "base.length=3 base.area=.1"),
            0.00033931319738445806,
            6.655995564925695e-6,
        );
        bias(
            &DEVICE.replace("base.depth=1.25", "base.depth=1.1"),
            0.0006433524813313739,
            1.6322169326381906e-5,
        );
        bias(
            &DEVICE.replace("+ options base.depth=1.25 base.length=1", ""),
            0.0006661158491520981,
            1.7055131173812838e-5,
        );
    }
    #[test]
    fn ngspice47_reversed_and_complementary() {
        bias(
            &DEVICE
                .replace("vc c 0 1", "vc c 0 0")
                .replace("ve e 0 0", "ve e 0 1"),
            -8.00625489021504e-5,
            2.0104830101587277e-5,
        );
        let pnp = DEVICE
            .replace("n.type", "_")
            .replace("p.type", "n.type")
            .replace("_", "p.type")
            .replace("c 0 1", "c 0 -1")
            .replace("b 0 .7", "b 0 -.7");
        bias(&pnp, -0.00026824946541889843, -2.9317556654449502e-5);
    }
    #[test]
    fn ngspice47_common_emitter_ac() {
        let p = simulate(&format!(
            "{DEVICE}.options savecurrents\n.save i(q1) i(vb)\n.ac lin 1 1g 1g\n.end"
        ));
        for (id, g, b) in [
            ("i(q1)", 0.009198123061270125f64, -0.007058672248364657),
            ("i(vb)", -0.0027093436259039653, -0.002938825543698717),
        ] {
            assert!((value(&p, id) / g.hypot(b) - 1.).abs() < 1e-5);
            assert!((value(&p, &format!("phase({id})")) - b.atan2(g).to_degrees()).abs() < 1e-3);
        }
    }
    #[test]
    fn invalid_base_contacts() {
        for bad in [
            DEVICE.replace("1.25", "0.5"),
            DEVICE.replace("base.length=1", "base.area=0"),
            DEVICE.replace("p.type", "n.type"),
            DEVICE.replace("level=1", "level=2"),
        ] {
            assert!(crate::run(&(bad + ".op\n.end"), &AtomicBool::new(false)).is_err());
        }
    }
    // Common-emitter bias point and complex load response from ngspice 47.
    const GRADED: &str = "level=1
+ options defa=10p base.length=1 base.depth=.15 base.area=.1
+ x.mesh n=1 loc=-.2
+ x.mesh n=51 loc=0
+ x.mesh wid=.15 h.e=.0001 h.m=.004 r=1.2
+ x.mesh wid=1.15 h.s=.0001 h.m=.004 r=1.2
+ region num=1 material=7 x.l=0
+ region num=2 material=3 x.h=0
+ material silicon num=7
+ material polysilicon num=3
+ mobility mat=7 fieldmod=ct concmod=ct
+ mobility mat=3 fieldmod=ct concmod=ct
+ doping n.type unif x.l=0 x.h=1.3 conc=1e16
+ doping n.type gauss char.len=.047 x.l=-.2 x.h=0 conc=3e20
+ doping p.type gauss char.len=.1 x.l=-.2 x.h=0 conc=5e18
+ doping n.type gauss char.len=.1 x.l=1.3 x.h=1.3 conc=5e19
+ models auger bgn srh conctau fieldmob concmob ^aval
+ method ac=direct devtol=1e-12 itlim=15";

    #[test]
    fn emitter_domains_follow_graded_intervals() {
        let body = GRADED.replace("\n+", " ");
        let spec = Spec::parse(&body, "nbjt").unwrap();
        assert_eq!(spec.points.len(), 407);
        assert!((spec.points[103] - 0.15).abs() < 1e-13);
        assert!(spec.poly[..50].iter().all(|&p| p));
        assert!(spec.poly[50..].iter().all(|&p| !p));
        for bad in [
            body.replace("material=3 x.h=0", "material=4 x.h=0"),
            body.replace("material=3 x.h=0", "material=3 x.h=.004"),
            body.replace("material=3 x.h=0", "material=3 x.h=-.004"),
            body.replace("num=2 material=3", "num=1 material=3"),
            body.replace("h.m=.004", "h.m=0"),
            body.replace("itlim=15", "itlim=0"),
            body.replace("devtol=1e-12", "devtol=-1"),
            body.replace("mat=3", "mat=2"),
        ] {
            assert!(Spec::parse(&bad, "nbjt").is_err());
        }
    }
    #[test]
    fn polysilicon_emitter_bias_and_ac() {
        let deck = format!(
            r#"Graded emitter
VCC supply 0 5
VE e 0 0
Vin input 0 .7838 ac 1
Rin input b 1k
Rload supply c 2.5k
Cload c 0 .1p
Q1 c b e bipolar area=4 save
.model bipolar nbjt {GRADED}
+ output rootfile="state-" psi n.conc p.conc
.op
.ac lin 1 1g 1g
.end"#
        );
        let (plots, log) = crate::run(&deck, &AtomicBool::new(false)).unwrap();
        assert!(log.contains("checkpoint input and output are disabled"));
        let (dc, ac) = (&plots[0], &plots[1]);
        let (g, b) = (3.249668419008383f64, 7.616686583580302);
        assert!((value(dc, "v(c)") - 2.8590484253).abs() < 1e-6);
        assert!((value(dc, "v(b)") - 0.7781863704).abs() < 1e-8);
        assert!((value(ac, "v(c)") / g.hypot(b) - 1.).abs() < 1e-6);
        assert!((value(ac, "phase(v(c))") - b.atan2(g).to_degrees()).abs() < 1e-4);
    }
}
