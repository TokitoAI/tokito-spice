//! Rectangular semiconductor and dielectric regions for CIDER transistors.
//! Lengths on cards are in micrometres, element dimensions in centimetres.
use super::*;
use std::collections::BTreeMap;
type Args<'a> = BTreeMap<&'a str, &'a str>;

fn take(args: &mut Args<'_>, key: &str, default: f64) -> Result<f64, String> {
    args.remove(key).map_or(Ok(default), num)
}
fn id(args: &mut Args<'_>, key: &str, limits: Limits) -> Result<usize, String> {
    let x = take(args, key, 0.)?;
    whole(x, limits).ok_or_else(|| format!("CIDER invalid identifier {key}"))
}

// Fit a geometric progression followed by equal maximum-size intervals.
// The nearest feasible pair of integer counts fixes the actual ratio.
pub(super) fn grade(
    limits: Limits,
    axis: &mut Vec<f64>,
    args: &mut Args<'_>,
) -> Result<(), String> {
    let width = take(args, if args.contains_key("wid") { "wid" } else { "w" }, 0.)?;
    let reverse = args.contains_key("h.e");
    let h = take(args, if reverse { "h.e" } else { "h.s" }, 0.)?;
    let capped = args.contains_key("h.m");
    let max = take(args, "h.m", width)?;
    let r = take(args, "r", 1.5)?;
    let fail = "CIDER invalid graded mesh interval";
    if !(width > 0. && h > 0. && h <= max && r > 1. && !limits.exceeds_f64(width / max, MAX as f64))
    {
        return Err(fail.into());
    }
    let ramp = ((max / h).ln() / r.ln()).min(((r - 1.) * width / h).ln_1p() / r.ln());
    let total = ramp + (width - h * (r.powf(ramp) - 1.) / (r - 1.)) / max;
    // Interval counts also feed `powi` exponents, so they must fit an `i32`
    // with room for the one-interval slack of the candidate search.
    if !total.is_finite() || limits.exceeds_f64(total, MAX as f64) || total >= i32::MAX as f64 - 2.
    {
        return Err(fail.into());
    }
    let mut best = None;
    let mut err = if capped { r } else { f64::INFINITY };
    for n in [total.floor() as usize, total.floor() as usize + 1] {
        // A ramp needs space for the mandatory first interval even
        // after reserving the target number of maximum-pitch cells.
        let seed = (ramp as usize).max(3).min(n);
        if capped && width - max * ((n - seed) as f64) < h {
            continue;
        }
        for k in 1..=n {
            let flat = n - k;
            let target = width - max * flat as f64;
            if target < h * k as f64 - 1e-10 * h {
                continue;
            }
            let ratio = match k {
                1 if (target - h).abs() < 1e-3 * h => {
                    if flat > 0 {
                        max / h
                    } else {
                        1.
                    }
                }
                1 => continue,
                2 => target / h - 1.,
                _ => {
                    let span = |x: f64| {
                        if (x - 1.).abs() < 1e-10 {
                            h * k as f64
                        } else {
                            h * (x.powi(k as i32) - 1.) / (x - 1.)
                        }
                    };
                    let (mut lo, mut hi) = (0., r + 0.2);
                    while span(hi) < target && hi < r + 100. {
                        hi += 0.2;
                    }
                    if span(hi) < target {
                        continue;
                    }
                    while hi - lo >= 1e-6 && hi - lo > 2. * f64::EPSILON * hi {
                        let m = 0.5 * (lo + hi);
                        if span(m) < target {
                            lo = m
                        } else {
                            hi = m
                        }
                    }
                    0.5 * (lo + hi)
                }
            };
            let jump = max / (h * ratio.powi(k as i32 - 1));
            if ratio < 1. - 1e-6 || jump < 1. - 1e-6 || flat > 0 && jump > ratio + 1e-6 {
                continue;
            }
            // With no maximum pitch CIDER favors the finer of the
            // two possible ramps unless its ratio error is fourfold.
            let distance = (ratio - r).abs()
                * if !capped && n == total.floor() as usize {
                    4.
                } else {
                    1.
                };
            if distance <= err {
                best = Some((n, k, ratio));
                err = distance;
            }
        }
    }
    let (n, k, ratio) = best.ok_or(fail)?;
    if axis.is_empty() {
        axis.push(0.);
    }
    if axis
        .len()
        .checked_add(n)
        .is_none_or(|len| limits.exceeds(len, MAX))
    {
        return Err(fail.into());
    }
    reserve(axis, n)?;
    let mut x = *axis.last().unwrap();
    let end = x + width;
    for j in 0..n {
        let power = if reverse { n - 1 - j } else { j };
        x += if power < k {
            h * ratio.powi(power as i32)
        } else {
            max
        };
        let next = if j + 1 == n { end } else { x };
        if !next.is_finite() || next <= *axis.last().unwrap() {
            return Err(fail.into());
        }
        axis.push(next);
    }
    Ok(())
}
#[derive(Debug, Clone, Copy, PartialEq)]
enum Material {
    Gaas,
    Silicon,
    Poly,
    Insulator(f64),
}

#[derive(Debug)]
struct Region {
    bounds: Rect,
    indices: [Option<usize>; 4],
}
impl Region {
    fn parse(args: &mut Args<'_>, limits: Limits) -> Result<Self, String> {
        let bounds = Rect::parse(args, true)?;
        let mut indices = [None; 4];
        for (target, key) in indices.iter_mut().zip(["ix.l", "ix.h", "iy.l", "iy.h"]) {
            if args.contains_key(key) {
                *target = Some(id(args, key, limits)? - 1);
            }
        }
        Ok(Self { bounds, indices })
    }
    fn resolve(&self, x: &[f64], y: &[f64]) -> Result<[usize; 4], String> {
        let mut idx = [0; 4];
        for (j, bound) in [
            self.bounds.x[0],
            self.bounds.x[1],
            self.bounds.y[0],
            self.bounds.y[1],
        ]
        .into_iter()
        .enumerate()
        {
            let axis = if j < 2 { x } else { y };
            idx[j] = self.indices[j].unwrap_or_else(|| {
                axis.windows(2)
                    .position(|p| bound <= 0.5 * (p[0] + p[1]))
                    .unwrap_or(axis.len() - 1)
            });
            if idx[j] >= axis.len() {
                return Err("CIDER coordinate index outside the grid".into());
            }
        }
        if idx[1] < idx[0] || idx[3] < idx[2] {
            return Err("CIDER reversed region".into());
        }
        Ok(idx)
    }
}

#[derive(Default)]
pub(super) struct Builder {
    pub(super) limits: Limits,
    pub(super) one: bool,
    custom: Option<Medium>,
    materials: BTreeMap<usize, Material>,
    domains: Vec<(usize, usize, Region)>,
    electrodes: Vec<(usize, Region)>,
    work: BTreeMap<usize, f64>,
}
impl Builder {
    pub(super) fn new(limits: Limits) -> Self {
        Self {
            limits,
            ..Self::default()
        }
    }
    pub(super) fn card(&mut self, card: &str, args: &mut Args<'_>) -> Result<(), String> {
        let n = id(args, "num", self.limits)?;
        match card {
            "material" => {
                let kind = [
                    "oxide",
                    "sio2",
                    "nitride",
                    "si3n4",
                    "insulator",
                    "silicon",
                    "semiconductor",
                    "gaas",
                    "polysilicon",
                ]
                .into_iter()
                .find(|k| args.get(k) == Some(&"1"))
                .ok_or("Unsupported CIDER material")?;
                args.remove(kind);
                let m = match kind {
                    "silicon" | "semiconductor" | "gaas" => {
                        let gaas = kind == "gaas";
                        if !args.is_empty() {
                            if self.custom.is_some() {
                                return Err(
                                    "CIDER requires a single bulk material for custom parameters"
                                        .into(),
                                );
                            }
                            let mut medium = Medium::new(gaas);
                            medium.read(args)?;
                            self.custom = Some(medium);
                        }
                        if gaas {
                            Material::Gaas
                        } else {
                            Material::Silicon
                        }
                    }
                    "polysilicon" => Material::Poly,
                    _ => {
                        let default = if matches!(kind, "nitride" | "si3n4") {
                            7.5
                        } else {
                            3.9
                        };
                        let key = if args.contains_key("epsilon") {
                            "epsilon"
                        } else {
                            "permittivity"
                        };
                        let value = take(args, key, default)?;
                        if value <= 0. {
                            return Err("Invalid dielectric permittivity".into());
                        }
                        Material::Insulator(if value > 0.1 {
                            value * material::VACUUM
                        } else {
                            value
                        })
                    }
                };
                if self.materials.insert(n, m).is_some() {
                    return Err("Invalid CIDER material".into());
                }
            }
            "region" | "domain" => {
                if self.domains.iter().any(|(number, _, _)| *number == n) {
                    return Err("Duplicate CIDER domain".into());
                }
                let key = if args.contains_key("mat") {
                    "mat"
                } else {
                    "material"
                };
                self.domains.push((
                    n,
                    id(args, key, self.limits)?,
                    Region::parse(args, self.limits)?,
                ));
            }
            "contact" => {
                let phi = take(args, "workfunction", 4.1)?;
                if phi <= 0. {
                    return Err("Invalid work function".into());
                }
                self.work.insert(n, phi);
            }
            _ => self
                .electrodes
                .push((n - 1, Region::parse(args, self.limits)?)),
        }
        Ok(())
    }
    pub(super) fn medium(&mut self) -> Result<Medium, String> {
        let gaas = self.materials.values().any(|m| *m == Material::Gaas);
        if gaas
            && self
                .materials
                .values()
                .any(|m| matches!(m, Material::Silicon | Material::Poly))
        {
            return Err("CIDER does not support heterojunctions".into());
        }
        if self.custom.is_some()
            && self
                .materials
                .values()
                .filter(|m| !matches!(m, Material::Insulator(_)))
                .count()
                != 1
        {
            return Err("CIDER requires a single bulk material for custom parameters".into());
        }
        Ok(self.custom.take().unwrap_or_else(|| Medium::new(gaas)))
    }
    pub(super) fn build(
        self,
        x: &[f64],
        y: Vec<f64>,
        count: usize,
        mob: Option<f64>,
    ) -> Result<Layout, String> {
        let nx = x.len();
        let ny = y.len();
        let n = grid_size(nx, ny)?;
        if ny < 2
            || self.limits.exceeds(n, MAX)
            || self.domains.len() > n
            || self.electrodes.len() > n
        {
            return Err("CIDER invalid plane size".into());
        }
        if self.one && count != 4 {
            return Err("CIDER one-carrier mode requires NUMOS".into());
        }
        if let Some(mat) = mob {
            if mat.fract() != 0.
                || !matches!(
                    self.materials.get(&(mat as usize)),
                    Some(Material::Silicon | Material::Gaas)
                )
            {
                return Err("CIDER mobility requires a semiconductor".into());
            }
        }
        let mut layer = filled(n, None)?;
        // Later domain cards replace complete cells of earlier domains.
        // Identifiers need not be in declaration order.
        for (_, mat, region) in &self.domains {
            let kind = *self.materials.get(mat).ok_or("Undefined CIDER material")?;
            let [l, r, t, b] = region.resolve(x, &y)?;
            for j in t..b {
                for i in l..r {
                    layer[j * nx + i] = Some(kind);
                }
            }
        }
        let mut area = filled(n, 0.)?;
        let mut pins = filled(n, None)?;
        let mut cells = Vec::new();
        reserve(&mut cells, layer.iter().flatten().count())?;
        for (k, kind) in layer.into_iter().enumerate() {
            let Some(kind) = kind else {
                continue;
            };
            let (i, j) = (k % nx, k / nx);
            let dx = (x[i + 1] - x[i]) * 1e-4;
            let dy = (y[j + 1] - y[j]) * 1e-4;
            let nodes = [k, k + 1, k + nx, k + nx + 1];
            for v in nodes {
                pins[v] = Some(usize::MAX);
                if !matches!(kind, Material::Insulator(_)) {
                    area[v] += 0.25 * dx * dy;
                }
            }
            cells.push(Cell {
                kind,
                nodes,
                dx,
                dy,
            });
        }
        let mut seen = vec![false; count];
        for (pin, region) in self.electrodes {
            if pin >= count {
                return Err("CIDER invalid electrode number".into());
            }
            let [l, r, t, b] = region.resolve(x, &y)?;
            for j in t..=b {
                for i in l..=r {
                    let Some(p) = &mut pins[j * nx + i] else {
                        continue;
                    };
                    if *p != usize::MAX && *p != pin {
                        return Err("CIDER overlapping electrodes".into());
                    }
                    *p = pin;
                    seen[pin] = true;
                }
            }
        }
        if seen.contains(&false) {
            return Err("CIDER missing transistor electrode".into());
        }
        let mut work = [4.1; 4];
        for (n, v) in self.work {
            if n > count {
                return Err("CIDER contact does not exist".into());
            }
            work[n - 1] = v;
        }
        let stride = if self.one { 2 } else { 3 };
        let mut unknowns = 0;
        // Number the unknowns along the shorter axis to keep the band narrow.
        for i in 0..n {
            let idx = if nx <= ny { i } else { (i % ny) * nx + i / ny };
            if pins[idx] == Some(usize::MAX) {
                pins[idx] = Some(count + unknowns);
                unknowns += if area[idx] > 0. { stride } else { 1 };
            }
        }
        if unknowns == 0 {
            return Err("CIDER transistor requires interior mesh nodes".into());
        }
        let band = nx
            .min(ny)
            .checked_add(1)
            .and_then(|w| w.checked_mul(stride))
            .ok_or("CIDER mesh size overflows")?
            - 1;
        let pins = pins.into_iter().map(|p| p.unwrap_or(0)).collect();
        Ok(Layout {
            pins,
            area,
            unknowns,
            band,
            count,
            y,
            work,
            cells,
            one: self.one,
        })
    }
}

#[derive(Debug)]
struct Cell {
    nodes: [usize; 4],
    kind: Material,
    dx: f64,
    dy: f64,
}
#[derive(Debug)]
pub(super) struct Layout {
    pub(super) y: Vec<f64>,
    pub(super) count: usize,
    pub(super) unknowns: usize,
    pub(super) band: usize,
    pins: Vec<usize>,
    area: Vec<f64>,
    work: [f64; 4],
    cells: Vec<Cell>,
    one: bool,
}
impl Layout {
    pub(super) fn surface(
        &self,
        pts: &mut [Point],
        intrinsic: f64,
        vt: f64,
    ) -> Result<Option<usize>, String> {
        let mut carrier = None;
        for (k, p) in pts.iter_mut().enumerate() {
            let idx = self.pins[k];
            if self.area[k] == 0. {
                p.ni = 0.;
                p.dop = 0.;
                p.total = 0.;
                p.psi = if idx < self.count {
                    (intrinsic - self.work[idx]) / vt
                } else {
                    0.
                };
            } else if idx == 0 && self.one {
                let species = usize::from(p.dop < 0.);
                if carrier.is_some_and(|v| v != species) {
                    return Err("CIDER inconsistent drain doping".into());
                }
                carrier = Some(species);
            }
        }
        if self.one && carrier.is_none() {
            return Err("CIDER missing drain semiconductor".into());
        }
        Ok(carrier)
    }
    pub(super) fn edges(
        &self,
        spec: &Spec,
        pts: &[Point],
        width: f64,
        transport: &Transport,
    ) -> Vec<Edge> {
        let mut edges = Vec::new();
        for cell in &self.cells {
            let Cell {
                nodes: [a, b, c, d],
                dx,
                dy,
                kind,
            } = *cell;
            let total = if spec.concmob {
                0.25 * cell.nodes.iter().map(|&v| pts[v].total).sum::<f64>()
            } else {
                0.
            };
            let insulator = matches!(kind, Material::Insulator(_));
            let mobility = match kind {
                Material::Insulator(_) => [0.; 2],
                Material::Poly => Transport::new(false, [None; 2], None)
                    .mobility(total)
                    .map(|v| v * 0.07),
                Material::Silicon | Material::Gaas => transport.mobility(total),
            };
            for (l, r, len, face) in [
                (a, b, dx, dy),
                (c, d, dx, dy),
                (a, c, dy, dx),
                (b, d, dy, dx),
            ] {
                if self.pins[l] < self.count && self.pins[l] == self.pins[r] {
                    continue;
                }
                // Insulating half-faces carry displacement only. Fold their
                // permittivity into the face weight used by Poisson and charge.
                let area = 0.5
                    * width
                    * face
                    * if let Material::Insulator(eps) = kind {
                        eps / spec.medium.eps
                    } else {
                        1.
                    };
                let offset = if insulator {
                    0.
                } else {
                    (pts[r].ni / pts[l].ni).ln()
                };
                edges.push(Edge {
                    ends: [l, r],
                    dx: len,
                    area,
                    mobility,
                    offset,
                });
            }
        }
        edges
    }
    pub(super) fn equilibrium(
        &self,
        pts: &mut [Point],
        edges: &[Edge],
        width: f64,
        vt: f64,
        eps: f64,
    ) -> Result<(), String> {
        let pins = self
            .pins
            .iter()
            .map(|&i| if i < self.count { 0 } else { 2 })
            .collect();
        Plane {
            pins,
            area: self.area.clone(),
            unknowns: self.unknowns,
            y: self.y.clone(),
        }
        .equilibrium(pts, edges, width, vt, eps)
    }
    pub(super) fn damping(&self, m: &Mesh, d: &Device, x: &[f64], step: &[f64]) -> f64 {
        let v = |i: usize| step[d.nodes[i]];
        let mut limit = 1f64;
        if self.count == 3 {
            let sign = self
                .pins
                .iter()
                .enumerate()
                .find(|(k, p)| **p == 2 && self.area[*k] > 0.)
                .map_or(1., |(i, _)| m.points[i].dop.signum());
            for change in [v(1) - v(2), v(1) - v(0)] {
                let cap = if sign * change > 0. { 1.5 * m.vt } else { 0.25 };
                limit = limit.min(cap / change.abs());
            }
        } else {
            for k in 0..3 {
                limit = limit.min(0.25 / (v(k) - v(3)).abs());
            }
            if let Some(carrier) = m.single {
                let sign = if carrier == 0 { -1. } else { 1. };
                for (i, &k) in self.pins.iter().enumerate() {
                    if k < self.count || self.area[i] == 0. {
                        continue;
                    }
                    let u = sign * (step[d.nodes[k]] - v(3));
                    if u > 0. {
                        let available =
                            (sign * (x[d.nodes[3]] - x[d.nodes[k]]) + 2. * m.vt).max(2. * m.vt);
                        limit = limit.min(available / u);
                    }
                }
            }
        }
        limit
    }
    fn nodes(&self, m: &Mesh, d: &Device, i: usize) -> [usize; 3] {
        let k = self.pins[i];
        let mut rows = [d.nodes[k], 0, 0];
        if k >= self.count && self.area[i] > 0. {
            if let Some(j) = m.single {
                rows[1 + j] = d.nodes[k + 1];
            } else {
                rows[1] = d.nodes[k + 1];
                rows[2] = d.nodes[k + 2];
            }
        }
        rows
    }
    // In one-carrier mode the substrate sets the quasi-Fermi potential
    // of the complementary population. Include its response in both
    // Poisson and recombination derivatives.
    fn storage(&self, m: &Mesh, d: &Device, i: usize, x: &[f64], tr: f64, y: &mut Load) {
        let a = m.points[i];
        let rows = self.nodes(m, d, i);
        let vol = Q * m.area * self.area[i];
        let Some(active) = m.single else {
            m.storage(a, rows, vol, x, tr, y);
            return;
        };
        let node = rows[0];
        let body = d.nodes[self.count - 1];
        let row = rows[1 + active];
        let sign = if active == 0 { 1. } else { -1. };
        let fixed = 1 - active;
        let base = [a.n, a.p];
        let mut dc = [0.; 2];
        dc[active] = m.density * x[row];
        dc[fixed] = base[fixed] * (sign * (x[body] - x[node]) / m.vt).exp_m1();
        let [n, p] = [a.n + dc[0], a.p + dc[1]];
        let slope = -sign * [n, p][fixed] / m.vt;
        y.f[node] += vol * (dc[0] - dc[1]);
        y.stamp(node, row, vol * sign * m.density, 0.);
        y.stamp(node, node, -vol * sign * slope, 0.);
        y.stamp(node, body, vol * sign * slope, 0.);
        y.q[row] += vol * dc[active];
        y.stamp(row, row, 0., vol * m.density);
        if m.spec.srh {
            let (rate, grad) = m.recombination(a, dc[0], dc[1], tr);
            y.f[row] += vol * rate;
            y.stamp(row, row, vol * grad[active] * m.density, 0.);
            y.stamp(row, node, vol * grad[fixed] * slope, 0.);
            y.stamp(row, body, -vol * grad[fixed] * slope, 0.);
        }
    }
    fn flow(&self, m: &Mesh, d: &Device, x: &[f64], k: usize) -> ([Flux; 2], [usize; 6]) {
        let e = &m.edges[k];
        let [l, r] = e.ends.map(|i| self.nodes(m, d, i));
        let zero = Flux {
            current: 0.,
            d: [0.; 6],
        };
        if e.mobility == [0.; 2] {
            return ([zero; 2], [l[0], l[1], l[2], r[0], r[1], r[2]]);
        }
        let (mut flow, index, _) = m.transport(k, l, r, x);
        if let Some(active) = m.single {
            flow[1 - active] = zero;
        }
        (flow, index)
    }
    pub(super) fn charge(&self, m: &Mesh, d: &Device, x: &[f64]) -> f64 {
        let mut q = 0.;
        for e in &m.edges {
            let [l, r] = e.ends.map(|i| self.pins[i]);
            if l == 0 || r == 0 {
                let s = if l == 0 { 1. } else { -1. };
                q += s * m.spec.medium.eps * e.area / e.dx * (x[d.nodes[l]] - x[d.nodes[r]]);
            }
        }
        q
    }
    pub(super) fn probe(&self, m: &Mesh, d: &Device, x: &[f64]) -> Vec<(usize, f64, f64)> {
        let mut terms = vec![];
        for (k, e) in m.edges.iter().enumerate() {
            let [l, r] = e.ends.map(|i| self.pins[i]);
            let s = if l == 0 {
                1.
            } else if r == 0 {
                -1.
            } else {
                continue;
            };
            let (flow, index) = self.flow(m, d, x, k);
            let cap = s * m.spec.medium.eps * e.area / e.dx;
            for (j, node) in index.into_iter().enumerate() {
                if node != 0 {
                    terms.push((
                        node,
                        s * (flow[0].d[j] + flow[1].d[j]),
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
        for (i, &pin) in self.pins.iter().enumerate() {
            if pin >= self.count && self.area[i] > 0. {
                self.storage(m, d, i, x, tr, y);
            }
        }
        let mut terminal = [(0., 0.); 4];
        let last = self.count - 1;
        for (k, edge) in m.edges.iter().enumerate() {
            let (flow, col) = self.flow(m, d, x, k);
            let cap = m.spec.medium.eps * edge.area / edge.dx;
            let charge = cap * (x[col[0]] - x[col[3]]);
            for (i, sign, j) in [(edge.ends[0], 1., 0), (edge.ends[1], -1., 3)] {
                let p = self.pins[i];
                if p == last {
                    continue;
                }
                if p < last {
                    terminal[p].0 += sign * (flow[0].current + flow[1].current);
                    terminal[p].1 += sign * charge;
                    for (node, s) in [(d.nodes[p], sign), (d.nodes[last], -sign)] {
                        y.stamp(node, col[0], 0., s * cap);
                        y.stamp(node, col[3], 0., -s * cap);
                        for (t, &v) in col.iter().enumerate() {
                            y.stamp(node, v, s * (flow[0].d[t] + flow[1].d[t]), 0.);
                        }
                    }
                } else {
                    let node = col[j];
                    y.f[node] += sign * charge;
                    y.stamp(node, col[0], sign * cap, 0.);
                    y.stamp(node, col[3], -sign * cap, 0.);
                    for (row, f, s) in [(col[j + 1], flow[0], -sign), (col[j + 2], flow[1], sign)] {
                        if row == 0 {
                            continue;
                        }
                        y.f[row] += s * f.current;
                        for (v, g) in col.into_iter().zip(f.d) {
                            y.stamp(row, v, s * g, 0.);
                        }
                    }
                }
            }
        }
        for (pin, &(current, q)) in terminal[..last].iter().enumerate() {
            y.f[d.nodes[pin]] += current;
            y.f[d.nodes[last]] -= current;
            y.q[d.nodes[pin]] += q;
            y.q[d.nodes[last]] -= q;
        }
        terminal[0]
    }

    pub(super) fn carriers(&self, m: &Mesh, d: &Device, mut add: impl FnMut(usize, f64, f64)) {
        for (i, &pin) in self.pins.iter().enumerate() {
            if pin < self.count || self.area[i] == 0. {
                continue;
            }
            let [_, n, p] = self.nodes(m, d, i);
            let vol = Q * m.area * self.area[i];
            add(n, m.points[i].n, vol);
            add(p, m.points[i].p, vol);
        }
    }
    pub(super) fn power(&self, m: &Mesh, d: &Device, x: &[f64]) -> f64 {
        let last = self.count - 1;
        let mut power = 0.;
        for (k, e) in m.edges.iter().enumerate() {
            let [l, r] = e.ends.map(|i| self.pins[i]);
            if l >= last && r >= last {
                continue;
            }
            let ([a, b], _) = self.flow(m, d, x, k);
            let voltage = |i: usize| x[d.nodes[i.min(last)]];
            power += (a.current + b.current) * (voltage(l) - voltage(r));
        }
        power
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;
    const MOS: &str = "* planar test
vd d 0 1
vg g 0 3 ac 1
vs s 0 0
vb b 0 0
m1 d g s b nt w=10u
.model nt numos
+ x.mesh n=1 l=0
+ x.mesh n=11 l=2
+ y.mesh n=1 l=-.04
+ y.mesh n=3 l=0
+ y.mesh n=6 l=.15
+ y.mesh n=11 l=1.2
+ domain num=1 material=1 y.l=0
+ material num=1 silicon
+ mobility mat=1 concmod=sg fieldmod=sg
+ domain num=2 material=2 y.h=0 x.l=.4 x.h=1.6
+ material num=2 oxide
+ elec num=1 ix.l=10 ix.h=11 iy.l=3 iy.h=3
+ elec num=2 ix.l=3 ix.h=9 iy.l=1 iy.h=1
+ elec num=3 ix.h=2 iy.l=3 iy.h=3
+ elec num=4 y.l=1.2
+ doping unif p.type conc=2e16 y.l=0 y.h=1.2
+ doping unif n.type conc=1e19 x.h=.5 y.l=0 y.h=.13
+ doping unif n.type conc=1e19 x.l=1.5 y.l=0 y.h=.13
+ models concmob fieldmob
+ method onec ac=direct
.op
.end
";
    const BJT: &str = "* bipolar test
vc c 0 1
vb b 0 0.62 ac 1
ve e 0 0
q1 c b e np area=4
.model np nbjt level=2
+ x.mesh n=1 l=0
+ x.mesh n=9 l=1.6
+ y.mesh n=1 l=0
+ y.mesh n=9 l=.4
+ y.mesh n=13 l=1.2
+ domain num=1 material=1
+ material num=1 silicon
+ elec num=1 y.l=1.2
+ elec num=2 y.h=0 x.h=.4
+ elec num=3 y.h=0 x.l=1.2
+ doping unif n.type conc=2e16 y.l=0 y.h=1.2
+ doping unif p.type conc=1e18 y.l=0 y.h=.32
+ doping unif n.type conc=1e19 x.l=1 y.l=0 y.h=.13
+ models bgn srh concmob
+ method ac=direct
.op
.end
";
    fn currents(deck: &str, expected: &[(&str, f64)]) {
        let plot = crate::run(deck, &AtomicBool::new(false))
            .unwrap()
            .0
            .remove(0);
        let mut total = 0.;
        for &(name, reference) in expected {
            let measured = plot.traces.iter().find(|t| t.name == name).unwrap().values[0];
            assert!(
                (measured - reference).abs() < 1e-13 + 1e-7 * reference.abs(),
                "{name}={measured}"
            );
            total += measured;
        }
        assert!(total.abs() < 1e-12);
    }
    #[test]
    fn ngspice47_insulated_gate() {
        currents(
            MOS,
            &[
                ("i(vd)", -0.0006737603091711386),
                ("i(vg)", 0.),
                ("i(vs)", 0.0006737603091710811),
                ("i(vb)", 5.735429492468513e-17),
            ],
        );
    }
    #[test]
    fn ngspice47_capacitive_load() {
        let inverter = MOS
            .replace("vd d 0 1", "vd vdd 0 5\nrd vdd d 2500\ncl d 0 2p")
            .replace("vg g 0 3 ac 1", "vg g 0 pwl 0 0 2n 5")
            .replace(".op", ".tran .2n 3n 0 .2n");
        let p = crate::run(&inverter, &AtomicBool::new(false))
            .unwrap()
            .0
            .remove(0);
        // A discontinuity in applied slope causes the gate displacement
        // current to change abruptly. Check the first post-corner sample.
        let j = p.x.iter().position(|t| *t > 2.0001e-9).unwrap();
        assert!((p.x[j] - 2.02e-9).abs() < 1e-14, "{}", p.x[j]);
        for (name, reference) in [
            ("i(vg)", -3.196086557528846e-6),
            ("i(vb)", -2.0375851071476633e-6),
        ] {
            let observed = p.traces.iter().find(|a| a.name == name).unwrap().values[j];
            assert!((observed - reference).abs() < 1e-8, "{name} = {observed}");
        }
    }

    #[test]
    fn depleted_carrier_retry() {
        let lines: Vec<_> = MOS
            .replace("\n+", " ")
            .lines()
            .skip(1)
            .map(str::to_owned)
            .collect();
        let mut c = crate::parse::parse(&lines, crate::Limits::Bounded).unwrap();
        c.allocate_internal_nodes().unwrap();
        let d = c.device("m1").unwrap();
        let m = d.cider.as_ref().unwrap();
        let mut x = vec![0.; c.size()];
        let mut row = 0;
        m.spec.layout.as_ref().unwrap().carriers(m, d, |j, eq, _| {
            if j != 0 {
                x[j] = -eq / m.density;
                row = j;
            }
        });
        assert!(row > 0);
        crate::cider::check_carriers(&c, &x).unwrap();
        x[row] -= 1e-6;
        assert!(crate::cider::check_carriers(&c, &x).is_err());
    }
    #[test]
    fn ngspice47_gate_stack() {
        let stack = MOS.replace(
            "num=2 oxide",
            "num=2 sio2\n+ domain num=3 mat=3 iy.h=2 x.l=.4 x.h=1.6\n+ material num=3 si3n4",
        );
        for (deck, id) in [
            (stack, 0.0009433870492210731),
            (MOS.replace("oxide", "nitride"), 0.00143592255003734),
            (
                MOS.replace("oxide", "insulator permittivity=5.5"),
                0.0010227970814809494,
            ),
            (
                MOS.replace("silicon", "silicon epsilon=12.5"),
                0.000669382767323192,
            ),
        ] {
            currents(
                &deck,
                &[("i(vd)", -id), ("i(vs)", id), ("i(vg)", 0.), ("i(vb)", 0.)],
            );
        }
    }
    #[test]
    fn invalid_dielectrics() {
        for bad in [
            "oxide epsilon=0",
            "nitride epsilon=-2",
            "oxide nitride",
            "oxide=2 si3n4",
        ] {
            assert!(crate::run(&MOS.replace("oxide", bad), &AtomicBool::new(false)).is_err());
        }
    }
    #[test]
    fn ngspice47_planar_bipolar() {
        currents(
            BJT,
            &[
                ("i(vc)", -0.046489763649586624),
                ("i(vb)", -0.004795733979482513),
                ("i(ve)", 0.05128549762906912),
            ],
        );
    }
    #[test]
    fn graded_mesh() {
        let mut x = vec![];
        for (width, end, max) in [("2", "h.e", ".2"), (".5", "h.s", ".1")] {
            let mut args =
                super::Args::from([("w", width), (end, ".05"), ("h.m", max), ("r", "1.5")]);
            super::grade(crate::Limits::Bounded, &mut x, &mut args).unwrap();
            assert!(args.is_empty());
        }
        let mut y = vec![];
        for h in ["0.001", "0.01"] {
            let mut a = super::Args::from([("w", ".2"), ("h.e", h), ("r", "1.8")]);
            super::grade(crate::Limits::Bounded, &mut y, &mut a).unwrap();
        }
        assert_eq!(y.len(), 15);
        assert_eq!(x.len(), 19);
        assert_eq!(x.last(), Some(&2.5));
        assert!(x.windows(2).all(|w| w[0] < w[1]));
    }
    #[test]
    fn rejects_invalid_electrodes() {
        for deck in [
            BJT.replace("x.h=.4", "x.h=1.6"),
            BJT.replace("elec num=3", "elec num=4"),
            MOS.replace("+ elec num=4 y.l=1.2", ""),
        ] {
            assert!(crate::run(&deck, &AtomicBool::new(false)).is_err());
        }
    }
}
