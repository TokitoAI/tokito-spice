//! Rectangular finite volumes for Berkeley CIDER NUMD level 2.
//! Contacts fix potential and carrier densities. Uncovered boundary faces
//! have zero normal displacement and zero electron and hole current.
use super::*;

#[derive(Debug)]
pub(super) struct Rect {
    pub(super) x: [f64; 2],
    pub(super) y: [f64; 2],
}
impl Rect {
    pub(super) fn parse(
        args: &mut std::collections::BTreeMap<&str, &str>,
        plane: bool,
    ) -> Result<Self, String> {
        let mut bounds = |lo: &str, hi: &str| -> Result<[f64; 2], String> {
            let a = args.remove(lo).map_or(Ok(f64::NEG_INFINITY), num)?;
            let b = args.remove(hi).map_or(Ok(f64::INFINITY), num)?;
            if a > b {
                return Err("CIDER reversed coordinate limits".into());
            }
            Ok([a, b])
        };
        Ok(Self {
            x: bounds("x.l", "x.h")?,
            y: if plane {
                bounds("y.l", "y.h")?
            } else {
                [0., 0.]
            },
        })
    }
    pub(super) fn distance(&self, x: f64, y: f64, ratio: f64) -> f64 {
        let dx = (self.x[0] - x).max(x - self.x[1]).max(0.) / ratio;
        let dy = (self.y[0] - y).max(y - self.y[1]).max(0.);
        if dy == 0. {
            dx
        } else {
            dx.hypot(dy)
        }
    }
}
#[derive(Debug)]
pub(super) struct Plane {
    pub(super) y: Vec<f64>,
    pub(super) unknowns: usize,
    // Index in the diode's terminal list. 0/1 are the two contacts.
    pub(super) pins: Vec<usize>,
    pub(super) area: Vec<f64>,
}
impl Plane {
    pub(super) fn new(
        x: &[f64],
        y: Vec<f64>,
        contacts: Vec<(usize, Rect)>,
        limits: Limits,
    ) -> Result<Self, String> {
        let n = grid_size(x.len(), y.len())?;
        if y.len() < 2 || limits.exceeds(n, MAX) || contacts.len() > n {
            return Err("CIDER invalid two-dimensional mesh size".into());
        }
        let mut pins = filled(n, usize::MAX)?;
        let mut seen = [false; 2];
        for (pin, region) in contacts {
            let mut hit = false;
            for (j, &v) in y.iter().enumerate() {
                for (i, &u) in x.iter().enumerate() {
                    if region.distance(u, v, 1.) > 1e-12 {
                        continue;
                    }
                    let slot = &mut pins[j * x.len() + i];
                    if *slot != usize::MAX && *slot != pin {
                        return Err("CIDER overlapping electrodes".into());
                    }
                    *slot = pin;
                    hit = true;
                }
            }
            if !hit {
                return Err("CIDER electrode misses grid".into());
            }
            seen[pin] = true;
        }
        if !seen[0] || !seen[1] {
            return Err("CIDER requires two contacts".into());
        }
        let mut unknowns = 0;
        for p in &mut pins {
            if *p == usize::MAX {
                *p = 2 + unknowns;
                unknowns += 3;
            }
        }
        let mut area = Vec::new();
        reserve(&mut area, n)?;
        let dual =
            |v: &[f64], i: usize| (v[(i + 1).min(v.len() - 1)] - v[i.saturating_sub(1)]) * 5e-5;
        for j in 0..y.len() {
            for i in 0..x.len() {
                area.push(dual(x, i) * dual(&y, j));
            }
        }
        Ok(Self {
            y,
            pins,
            area,
            unknowns,
        })
    }
    pub(super) fn polarity(&self, points: &[Point]) -> f64 {
        let mut sums = [0., 0.];
        for (&pin, p) in self.pins.iter().zip(points) {
            if pin < 2 {
                sums[pin] += p.dop;
            }
        }
        sums[0] - sums[1]
    }
    pub(super) fn edges(
        &self,
        x: &[f64],
        points: &[Point],
        width: f64,
        concmob: bool,
        transport: &Transport,
    ) -> Vec<Edge> {
        // The two half-faces at an interior link can have different impurity
        // scattering. Integrate each separately, using its own cell mobility.
        let nx = x.len();
        let mut links = Vec::new();
        for (j, ys) in self.y.windows(2).enumerate() {
            for (i, xs) in x.windows(2).enumerate() {
                let dx = (xs[1] - xs[0]) * 1e-4;
                let dy = (ys[1] - ys[0]) * 1e-4;
                let a = j * nx + i;
                let b = a + 1;
                let c = a + nx;
                let d = c + 1;
                let impurity = if concmob {
                    0.25 * [a, b, c, d].iter().map(|&k| points[k].total).sum::<f64>()
                } else {
                    0.
                };
                let mobility = transport.mobility(impurity);
                for (l, r, len, face) in [
                    (a, b, dx, dy),
                    (c, d, dx, dy),
                    (a, c, dy, dx),
                    (b, d, dy, dx),
                ] {
                    if self.pins[l] < 2 && self.pins[l] == self.pins[r] {
                        continue;
                    }
                    links.push(Edge {
                        dx: len,
                        area: width * face * 0.5,
                        mobility,
                        offset: (points[r].ni / points[l].ni).ln(),
                        ends: [l, r],
                    });
                }
            }
        }
        links
    }
    // Newton at equilibrium. The Jacobian is symmetric positive definite,
    // with a bandwidth of one grid row. Store its lower triangle only.
    pub(super) fn equilibrium(
        &self,
        pts: &mut [Point],
        edges: &[Edge],
        width: f64,
        vt: f64,
        eps: f64,
    ) -> Result<(), String> {
        let n = pts.len();
        let stride = n / self.y.len() + 1;
        let mut band = vec![0.; n * stride];
        let mut rhs = vec![0.; n];
        for _ in 0..100 {
            band.fill(0.);
            for (i, p) in pts.iter_mut().enumerate() {
                p.n = p.ni * p.psi.exp();
                p.p = p.ni * (-p.psi).exp();
                let scale = Q * self.area[i];
                let fixed = self.pins[i] < 2;
                rhs[i] = if fixed {
                    0.
                } else {
                    scale * (p.dop - p.n + p.p)
                };
                band[i * stride] = if fixed { 1. } else { scale * (p.n + p.p) };
            }
            for e in edges {
                let [l, r] = e.ends;
                let g = eps * vt * e.area / (width * e.dx);
                let f = g * (pts[r].psi - pts[l].psi);
                if self.pins[l] >= 2 {
                    band[l * stride] += g;
                    rhs[l] += f;
                }
                if self.pins[r] >= 2 {
                    band[r * stride] += g;
                    rhs[r] -= f;
                }
                if self.pins[l] >= 2 && self.pins[r] >= 2 {
                    band[r * stride + r - l] -= g;
                }
            }
            for i in 0..n {
                let a = i * stride;
                let diag = band[a];
                if !diag.is_finite() || diag <= 0. {
                    return Err("CIDER invalid planar Poisson pivot".into());
                }
                for k in i + 1..(i + stride).min(n) {
                    let f = band[k * stride + k - i] / diag;
                    if f == 0. {
                        continue;
                    }
                    rhs[k] -= f * rhs[i];
                    for j in i + 1..=k {
                        band[k * stride + k - j] -= f * band[j * stride + j - i];
                    }
                }
            }
            let mut norm = 0f64;
            for i in (0..n).rev() {
                for k in i + 1..(i + stride).min(n) {
                    rhs[i] -= band[k * stride + k - i] * rhs[k];
                }
                rhs[i] /= band[i * stride];
                norm = norm.max(rhs[i].abs());
                pts[i].psi += rhs[i].clamp(-2., 2.);
            }
            if norm < 1e-12 {
                return Ok(());
            }
        }
        Err("CIDER planar equilibrium did not converge".into())
    }
    fn nodes(&self, d: &Device, i: usize) -> [usize; 3] {
        let k = self.pins[i];
        if k < 2 {
            [d.nodes[k], 0, 0]
        } else {
            [d.nodes[k], d.nodes[k + 1], d.nodes[k + 2]]
        }
    }
    fn sign(&self, [l, r]: [usize; 2]) -> f64 {
        if self.pins[l] == 0 {
            1.
        } else if self.pins[r] == 0 {
            -1.
        } else {
            0.
        }
    }
    pub(super) fn charge(&self, m: &Mesh, d: &Device, x: &[f64]) -> f64 {
        let mut q = 0.;
        for e in &m.edges {
            let sign = self.sign(e.ends);
            if sign != 0. {
                let [l, r] = e.ends.map(|i| d.nodes[self.pins[i]]);
                q += sign * e.area * m.spec.medium.eps / e.dx * (x[l] - x[r]);
            }
        }
        q
    }
    pub(super) fn probe(&self, m: &Mesh, d: &Device, x: &[f64]) -> Vec<(usize, f64, f64)> {
        let mut terms = vec![];
        for (k, e) in m.edges.iter().enumerate() {
            let sign = self.sign(e.ends);
            if sign == 0. {
                continue;
            }
            let [left, right] = e.ends.map(|i| self.nodes(d, i));
            let (flow, col, _) = m.transport(k, left, right, x);
            let cap = sign * e.area * m.spec.medium.eps / e.dx;
            for (j, node) in col.into_iter().enumerate() {
                if node != 0 {
                    terms.push((
                        node,
                        sign * (flow[0].d[j] + flow[1].d[j]),
                        match j {
                            0 => cap,
                            3 => -cap,
                            _ => 0.,
                        },
                    ));
                }
            }
        }
        terms
    }
    pub(super) fn load(
        &self,
        m: &Mesh,
        d: &Device,
        x: &[f64],
        tr: f64,
        y: &mut Load,
    ) -> (f64, f64) {
        let mut current = 0.;
        for (i, &p) in m.points.iter().enumerate() {
            if self.pins[i] >= 2 {
                m.storage(p, self.nodes(d, i), Q * m.area * self.area[i], x, tr, y);
            }
        }
        for (k, e) in m.edges.iter().enumerate() {
            let [left, right] = e.ends.map(|i| self.nodes(d, i));
            let (flow, col, _) = m.transport(k, left, right, x);
            let cap = m.spec.medium.eps * e.area / e.dx;
            for (i, rows, sign) in [(e.ends[0], left, 1.), (e.ends[1], right, -1.)] {
                if self.pins[i] == 1 {
                    continue;
                }
                if self.pins[i] == 0 {
                    current += sign * (flow[0].current + flow[1].current);
                    for (pin, s) in [(d.nodes[0], sign), (d.nodes[1], -sign)] {
                        y.stamp(pin, left[0], 0., s * cap);
                        y.stamp(pin, right[0], 0., -s * cap);
                        for (j, &node) in col.iter().enumerate() {
                            y.stamp(pin, node, s * (flow[0].d[j] + flow[1].d[j]), 0.);
                        }
                    }
                } else {
                    y.f[rows[0]] += sign * cap * (x[left[0]] - x[right[0]]);
                    y.stamp(rows[0], left[0], sign * cap, 0.);
                    y.stamp(rows[0], right[0], -sign * cap, 0.);
                    for (row, flux, s) in [(rows[1], flow[0], -sign), (rows[2], flow[1], sign)] {
                        y.f[row] += s * flux.current;
                        for (node, g) in col.into_iter().zip(flux.d) {
                            y.stamp(row, node, s * g, 0.);
                        }
                    }
                }
            }
        }
        let charge = self.charge(m, d, x);
        for (pin, s) in [(d.nodes[0], 1.), (d.nodes[1], -1.)] {
            y.f[pin] += s * current;
            y.q[pin] += s * charge;
        }
        (current, charge)
    }
}

// Eliminate each mesh before solving the circuit rows. The interior stencil
// couples adjacent rows. A single band LU gives the residual response and
// each contact sensitivity. Use standard sparse LU if verification fails.
pub(crate) fn planar_delta(
    c: &crate::Circuit,
    rows: &[std::collections::BTreeMap<usize, f64>],
    rhs: &[f64],
    budget: &mut crate::Budget<'_>,
    fill: &mut crate::sparse::Fill,
) -> Result<Option<Vec<f64>>, String> {
    let meshes = || {
        c.devices
            .iter()
            .filter_map(|d| d.cider.as_ref().map(|m| (d, m)))
    };
    let size = rows.len() - meshes().map(|(_, m)| m.unknowns()).sum::<usize>();
    if size > 128 || size == rows.len() {
        return Ok(None);
    }
    let mut interior = vec![false; rows.len()];
    let mut src = vec![[0.; 5]; rows.len()];
    let mut terminals = vec![[0usize; 4]; rows.len()];
    for (d, m) in meshes() {
        let n = m.unknowns();
        let (bw, pins, k) = if let Some(g) = &m.spec.layout {
            let mut pins = [0; 4];
            pins[..g.count].copy_from_slice(&d.nodes[..g.count]);
            (g.band, pins, g.count)
        } else if m.contact.is_some() {
            (5, [d.nodes[0], d.nodes[1], d.nodes[2], 0], 3)
        } else if m.spec.plane.is_none() {
            // A 1D diode has the same three equations per point as a
            // 1D bipolar mesh, but only two external sensitivities.
            (5, [d.nodes[0], d.nodes[1], 0, 0], 2)
        } else {
            (
                3 * m.spec.points.len() + 2,
                [d.nodes[0], d.nodes[1], 0, 0],
                2,
            )
        };
        if bw > 100 || n == 0 {
            return Ok(None);
        }
        let base = d.nodes[k];
        let end = base + n;
        terminals[base..end].fill(pins);
        interior[base..end].fill(true);
        let src = &mut src[base..end];
        let stride = 2 * bw + 1;
        let mut a = vec![0.; n * stride];
        for i in 0..n {
            src[i][0] = rhs[base + i];
            for (&j, &v) in &rows[base + i] {
                if (base..end).contains(&j) {
                    if (base + i).abs_diff(j) > bw {
                        return Ok(None);
                    }
                    a[i * stride + bw + j - base - i] = v;
                } else if let Some(p) = pins.iter().position(|&node| node == j) {
                    src[i][p + 1] = -v;
                } else {
                    return Ok(None);
                }
            }
        }
        let mut work = 0;
        for k in 0..n {
            let diag = k * stride + bw;
            let piv = a[diag];
            if !piv.is_finite() || piv == 0. {
                return Ok(None);
            }
            let span = bw.min(n - 1 - k);
            let (top, lower) = a.split_at_mut((k + 1) * stride);
            let pivot = &top[diag + 1..diag + span + 1];
            for i in 1..=span {
                let start = (i - 1) * stride + bw - i;
                let f = lower[start] / piv;
                if f == 0. {
                    continue;
                }
                for (v, &p) in lower[start + 1..start + span + 1].iter_mut().zip(pivot) {
                    *v -= f * p;
                }
                let rhs = src[k];
                for (v, p) in src[k + i].iter_mut().zip(rhs) {
                    *v -= f * p;
                }
                work += span + 4;
            }
        }
        budget.tick(work + n * (bw + 3))?;
        for k in (0..n).rev() {
            let diag = k * stride + bw;
            let mut b = src[k];
            for i in 1..=bw.min(n - 1 - k) {
                let u = a[diag + i];
                for (v, p) in b.iter_mut().zip(src[k + i]) {
                    *v -= u * p;
                }
            }
            src[k] = b.map(|v| v / a[diag]);
        }
    }
    let mut ext = vec![0; rows.len()];
    let external = || (0..rows.len()).filter(|&i| !interior[i]);
    for (r, i) in external().enumerate() {
        ext[i] = r;
    }
    let mut reduced = vec![std::collections::BTreeMap::new(); size];
    let mut b = vec![0.; size];
    for i in external() {
        let r = ext[i];
        b[r] = rhs[i];
        for (&j, &v) in &rows[i] {
            if interior[j] {
                b[r] -= v * src[j][0];
                for (l, &pin) in terminals[j].iter().enumerate() {
                    if pin != 0 {
                        *reduced[r].entry(ext[pin]).or_default() += v * src[j][1 + l];
                    }
                }
            } else {
                *reduced[r].entry(ext[j]).or_default() += v;
            }
        }
        reduced[r].retain(|_, v| *v != 0.);
    }
    let Ok(solution) = fill.attempt(reduced, b, budget, None) else {
        budget.poll()?;
        return Ok(None);
    };
    let mut delta = vec![0.; rows.len()];
    for (k, value) in delta.iter_mut().enumerate() {
        *value = if interior[k] {
            let [a, b, c, d, e] = src[k];
            let [p, q, r, s] = terminals[k].map(|i| solution[ext[i]]);
            a + b * p + c * q + d * r + e * s
        } else {
            solution[ext[k]]
        };
    }
    Ok(crate::sparse::verify(rows, rhs, &delta)
        .is_ok()
        .then_some(delta))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    const PIN: &str = "* Six by thirteen grid with a partial contact
vin a 0 0.75 ac 1
d1 a 0 m area=200
.model m numd level=2
+ options defw=1m
+ x.mesh n=1 l=0 x.mesh n=2 l=.2 x.mesh n=4 l=.4
+ x.mesh n=5 l=.6 x.mesh n=6 l=1
+ y.mesh n=1 l=0 y.mesh n=4 l=4 y.mesh n=8 l=10
+ y.mesh n=10 l=15 y.mesh n=13 l=20
+ domain num=1 material=1
+ material num=1 silicon tn=20n tp=20n
+ electrode num=1 x.l=.6 x.h=1 y.h=0
+ electrode num=2 y.l=20
+ doping n.type unif conc=1e14
+ doping p.type gauss char.len=1.076 conc=1e20 x.l=.75 x.h=1.1 y.h=0
+ + lat.rotate ratio=.1
+ doping n.type gauss char.len=1.614 conc=1e20 x.l=-.1 x.h=1.1 y.l=20
+ models srh auger bgn concmob conctau fieldmob
+ method ac=direct
";
    fn simulate(deck: &str) -> (crate::Plot, String) {
        let (mut plots, log) = crate::run(deck, &AtomicBool::new(false)).unwrap();
        (plots.remove(0), log)
    }
    fn current(plot: &crate::Plot) -> &[f64] {
        &plot
            .traces
            .iter()
            .find(|s| s.name == "i(vin)")
            .unwrap()
            .values
    }
    #[test]
    fn failed_planar_reduction_allows_full_solve() {
        use crate::{expand, new_budget, parse, sparse};
        let deck = format!("{PIN}r1 b c 1k\nr2 c d 1k\n.op\n.end");
        let flag = AtomicBool::new(false);
        let mut b = new_budget(&flag);
        b.context.running = true;
        let mut c = parse::parse(
            &expand::expand(&deck, &mut b, None).unwrap(),
            crate::Limits::Bounded,
        )
        .unwrap();
        c.allocate_internal_nodes().unwrap();
        let (mut rows, mut rhs) = sparse::tests::fill_case();
        for i in rows.len()..c.size() {
            rows.push(sparse::Row::from([(i, 1.)]));
            rhs.push(0.);
        }
        let mut fill = sparse::Fill::limited(9);
        assert!(super::planar_delta(&c, &rows, &rhs, &mut b, &mut fill)
            .unwrap()
            .is_none());
        assert!(fill.overflowed());
        b.poll().unwrap();
    }

    #[test]
    fn partial_contact_current_and_width() {
        let (p, _) = simulate(&format!("{PIN}.op\n.end"));
        let expected = -0.1574023626137908;
        assert!((current(&p)[0] / expected - 1.).abs() < 1e-7);
        let scaled = PIN.replace("area=200", "area=50 w=2 ic.file=\"missing\"");
        let (p, log) = simulate(&format!(
            "{scaled}+ output rootfile=\"disabled\"\n.op\n.end"
        ));
        assert!(log.contains("checkpoint"));
        assert!((current(&p)[0] / expected - 0.5).abs() < 1e-7);
    }
    #[test]
    fn ngspice47_carrier_and_displacement_response() {
        let (p, _) = simulate(&format!("{PIN}.ac dec 1 100meg 1g\n.end"));
        for (v, (g, b)) in current(&p).iter().zip([
            (3.431898308050587f64, 0.2917145515689151),
            (3.6562097686878645, 0.06826691520370626),
        ]) {
            assert!((v / g.hypot(b) - 1.).abs() < 1e-6);
        }
        let pulse = PIN.replace("0.75 ac 1", "(pulse 0.75 0 1n 1n 1n 1n 4n)");
        let (p, _) = simulate(&format!("{pulse}.tran .05n 2n\n.end"));
        assert!((current(&p).last().unwrap() / 1.4420381974571026 - 1.).abs() < 0.001);
    }
    #[test]
    fn invalid_electrodes_and_lateral_spread() {
        for s in [
            PIN.replace("y.l=20", "y.h=0"),
            PIN.replace("y.l=20", "y.l=21"),
            PIN.replace("ratio=.1", "ratio=0"),
            PIN.replace("num=2 y.l", "num=3 y.l"),
        ] {
            assert!(crate::run(&(s + ".op\n.end"), &AtomicBool::new(false)).is_err());
        }
    }
}
