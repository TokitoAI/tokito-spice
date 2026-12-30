//! CIDER devices contribute frequency-dependent terminal admittances.
//! Remove the mesh at each trial s. Forming the full determinant would
//! introduce internal transport modes into a terminal root search.
use super::*;

const TRIAL_LIMIT: usize = 200;
const BAND: usize = 5; // adjacent points each carry potential, n and p
const WIDTH: usize = 3 * BAND + 1;
type Entry = (usize, usize, f64, f64);

// A contact's direct conductance can exceed the reduced admittance by
// eight orders of magnitude. Preserve the low part of real-axis trial
// entries through the last subtraction of the Schur complement.
trait Coefficient:
    Copy + PartialEq + std::ops::Mul<Output = Self> + std::ops::Div<Output = Self> + std::ops::SubAssign
{
    const ZERO: Self;
    fn entry(g: f64, c: f64, s: Z) -> Self;
    fn norm(self) -> f64;
    fn scale(self, f: f64) -> Self;
}
impl Coefficient for Z {
    const ZERO: Self = Z::ZERO;
    fn entry(g: f64, c: f64, s: Z) -> Self {
        Z::from(g) + s * c
    }
    fn norm(self) -> f64 {
        cabs1(self)
    }
    fn scale(self, f: f64) -> Self {
        self * f
    }
}

#[derive(Clone, Copy, PartialEq)]
struct Real(f64, f64);
impl Real {
    // Error-free addition of the leading terms followed by renormalization.
    fn sum(a: f64, b: f64) -> Self {
        let s = a + b;
        let x = s - a;
        Self(s, (a - (s - x)) + (b - x))
    }
    fn difference(self, b: Self) -> Self {
        let Self(s, r) = Self::sum(self.0, -b.0);
        Self::sum(s, r + (self.1 - b.1))
    }
}
impl std::ops::SubAssign for Real {
    fn sub_assign(&mut self, b: Self) {
        *self = self.difference(b)
    }
}
impl std::ops::Mul for Real {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        let p = self.0 * b.0;
        let e = self.0.mul_add(b.0, -p);
        Self::sum(p, e + self.1 * b.0 + self.0 * b.1)
    }
}
impl std::ops::Div for Real {
    type Output = Self;
    fn div(self, b: Self) -> Self {
        let q = self.0 / b.0;
        let residual = self.difference(std::ops::Mul::mul(b, Self(q, 0.)));
        Self::sum(q, residual.0 / b.0)
    }
}
impl Coefficient for Real {
    const ZERO: Self = Real(0., 0.);
    fn entry(g: f64, c: f64, s: Z) -> Self {
        debug_assert_eq!(s.im, 0.);
        Self(g, 0.).difference(Self(-c, 0.) * Self(s.re, 0.))
    }
    fn norm(self) -> f64 {
        self.0.abs()
    }
    fn scale(self, f: f64) -> Self {
        Self(self.0 * f, self.1 * f)
    }
}

struct DeviceBlock {
    size: usize,
    ports: Vec<usize>,
    diagonal: Vec<Entry>,
    drive: Vec<Entry>,
    measure: Vec<Entry>,
}
struct Terminal {
    size: usize,
    circuit: Vec<Entry>,
    devices: Vec<DeviceBlock>,
    b: Vec<f64>,
    out: Vec<f64>,
}

impl Terminal {
    fn new(c: &Circuit, system: System, budget: &mut Budget<'_>) -> Result<Self, String> {
        let System { rows, b, out } = system;
        let mut address = vec![None; rows.len()];
        let mut devices = vec![];
        for d in &c.devices {
            if d.cider.is_none() {
                continue;
            }
            let (terminals, private) = d.nodes.split_at(d.nodes.len() - d.internal);
            if !(2..=3).contains(&terminals.len()) || private.is_empty() {
                return Err("CIDER pole-zero requires one-dimensional device meshes".into());
            }
            let id = devices.len();
            for (i, &node) in private.iter().enumerate() {
                address[node] = Some((id, i))
            }
            devices.push(DeviceBlock {
                size: private.len(),
                ports: vec![],
                diagonal: vec![],
                drive: vec![],
                measure: vec![],
            });
        }
        let mut index = vec![0; rows.len()];
        let mut input = vec![];
        let mut output = vec![];
        for k in 1..rows.len() {
            if address[k].is_none() {
                index[k] = input.len();
                input.push(b[k]);
                output.push(out[k]);
            }
        }
        let size = input.len();
        let dim = size.checked_add(1).ok_or_else(|| {
            budget.resource(usize::MAX, "CIDER pole-zero terminal matrix size overflow")
        })?;
        if c.limits.exceeds(dim, matrix::MAX_DIM) {
            return Err(budget.resource(
                dim,
                "CIDER pole-zero terminal matrix exceeds the dense limit",
            ));
        }
        let mut circuit = vec![];
        for (i, row) in rows.iter().enumerate().skip(1) {
            for (&j, &(g, c)) in row {
                if j == 0 || (g == 0. && c == 0.) {
                    continue;
                }
                match (address[i], address[j]) {
                    (None, None) => circuit.push((index[i], index[j], g, c)),
                    (Some((a, k)), Some((b, l))) if a == b && k.abs_diff(l) <= BAND => {
                        devices[a].diagonal.push((k, l, g, c))
                    }
                    (Some((a, k)), None) => {
                        let d = &mut devices[a];
                        if !d.ports.contains(&index[j]) {
                            d.ports.push(index[j])
                        }
                        if d.ports.len() > 3 {
                            return Err("CIDER mesh has too many external drives".into());
                        }
                        let l = d.ports.iter().position(|&x| x == index[j]).unwrap();
                        d.drive.push((k, l, g, c));
                    }
                    (None, Some((a, k))) => devices[a].measure.push((index[i], k, g, c)),
                    _ => {
                        return Err(
                            "CIDER pole-zero requires uncoupled one-dimensional device meshes"
                                .into(),
                        )
                    }
                }
            }
        }
        Ok(Self {
            size,
            circuit,
            devices,
            b: input,
            out: output,
        })
    }

    fn sample(&self, s: Z, numerator: bool, budget: &mut Budget<'_>) -> Result<Big, String> {
        let n = self.size;
        let dim = n
            .checked_add(usize::from(numerator))
            .ok_or_else(|| budget.resource(usize::MAX, "CIDER pole-zero matrix size overflow"))?;
        budget.tick(cube(dim).saturating_add(self.circuit.len()))?;
        let mut a = if s.im == 0. {
            let wide = self.reduce::<Real>(s, dim, budget)?;
            let mut out = Vec::new();
            out.try_reserve_exact(dim).map_err(|_| {
                budget.resource(
                    dim.saturating_mul(dim),
                    "Not enough memory for CIDER terminal matrix",
                )
            })?;
            for row in wide {
                budget.poll()?;
                let mut zrow = Vec::new();
                zrow.try_reserve_exact(row.len()).map_err(|_| {
                    budget.resource(
                        dim.saturating_mul(dim),
                        "Not enough memory for CIDER terminal matrix",
                    )
                })?;
                zrow.extend(row.into_iter().map(|v| Z::from(v.0)));
                out.push(zrow);
            }
            out
        } else {
            self.reduce::<Z>(s, dim, budget)?
        };
        if numerator {
            for i in 0..n {
                a[i][n] = Z::from(self.b[i]);
                a[n][i] = Z::from(self.out[i]);
            }
        }
        if a.iter().flatten().any(|x| !x.abs().is_finite()) {
            return Err("Non-finite CIDER terminal admittance".into());
        }
        let det = factor(a, budget)?.det;
        if !det.finite() {
            return Err("Non-finite CIDER pole-zero determinant".into());
        }
        Ok(det)
    }
    fn reduce<T: Coefficient>(
        &self,
        s: Z,
        dim: usize,
        budget: &mut Budget<'_>,
    ) -> Result<Vec<Vec<T>>, String> {
        let mut a = matrix::alloc_square(dim, T::ZERO, "CIDER terminal matrix")
            .map_err(|e| budget.resource(dim.saturating_mul(dim), &e))?;
        for &(i, j, g, c) in &self.circuit {
            a[i][j] = T::entry(g, c, s);
        }
        for d in &self.devices {
            d.reduce(&mut a, s, budget)?;
        }
        Ok(a)
    }
}

impl DeviceBlock {
    // Solve D(s) X = B(s) for every external voltage at once and subtract
    // C(s) X from the terminal matrix. A pivot may increase the upper
    // bandwidth to twice the original, so 3B+1 cyclic slots suffice.
    fn reduce<T: Coefficient>(
        &self,
        a: &mut [Vec<T>],
        s: Z,
        budget: &mut Budget<'_>,
    ) -> Result<(), String> {
        let n = self.size;
        budget.tick(n.saturating_mul(BAND + 2).saturating_mul(WIDTH + 3))?;
        let mut band = matrix::alloc_vec(n, [T::ZERO; WIDTH], "CIDER mesh band")
            .map_err(|e| budget.resource(n, &e))?;
        let mut rhs = matrix::alloc_vec(n, [T::ZERO; 3], "CIDER mesh rhs")
            .map_err(|e| budget.resource(n, &e))?;
        for &(i, j, g, c) in &self.diagonal {
            band[i][j % WIDTH] = T::entry(g, c, s);
        }
        for &(i, j, g, c) in &self.drive {
            rhs[i][j] = T::entry(g, c, s);
        }
        for i in 0..n {
            if i % 64 == 0 {
                budget.poll()?;
            }
            let peak = band[i].iter().map(|&z| z.norm()).fold(0., f64::max);
            if peak == 0. || !peak.is_finite() {
                return Err("Invalid CIDER mesh equation".into());
            }
            let scale = pow2(-(peak.log2().floor() as i64));
            for x in band[i].iter_mut().chain(&mut rhs[i]) {
                *x = x.scale(scale);
            }
        }
        for k in 0..n {
            if k % 64 == 0 {
                budget.poll()?;
            }
            let k0 = k % WIDTH;
            let end = (k + BAND + 1).min(n);
            let p = (k..end)
                .max_by(|&i, &j| band[i][k0].norm().total_cmp(&band[j][k0].norm()))
                .unwrap();
            band.swap(k, p);
            rhs.swap(k, p);
            let pivot = band[k][k0];
            if pivot == T::ZERO {
                return Err("Singular CIDER mesh at a pole-zero trial".into());
            }
            let top = band[k];
            let b = rhs[k];
            for i in k + 1..end {
                if band[i][k0] == T::ZERO {
                    continue;
                }
                let gain = band[i][k0] / pivot;
                band[i][k0] = T::ZERO;
                for j in k + 1..(k + 2 * BAND + 1).min(n) {
                    band[i][j % WIDTH] -= gain * top[j % WIDTH];
                }
                for j in 0..self.ports.len() {
                    rhs[i][j] -= gain * b[j];
                }
            }
        }
        for i in (0..n).rev() {
            if i % 64 == 0 {
                budget.poll()?;
            }
            let mut result = rhs[i];
            for j in i + 1..(i + 2 * BAND + 1).min(n) {
                let z = band[i][j % WIDTH];
                if z != T::ZERO {
                    for l in 0..self.ports.len() {
                        result[l] -= z * rhs[j][l];
                    }
                }
            }
            for l in 0..self.ports.len() {
                rhs[i][l] = result[l] / band[i][i % WIDTH];
            }
        }
        for &(i, k, g, c) in &self.measure {
            let y = T::entry(g, c, s);
            for (l, &j) in self.ports.iter().enumerate() {
                a[i][j] -= y * rhs[k][l];
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Trial {
    s: Z,
    value: Big,
}

struct Search<'a, 'b> {
    terminal: &'a Terminal,
    numerator: bool,
    budget: &'a mut Budget<'b>,
    trials: usize,
    roots: Vec<Z>,
}

impl Search<'_, '_> {
    fn eval(&mut self, s: Z) -> Result<Trial, String> {
        self.trials += 1;
        let mut value = self.terminal.sample(s, self.numerator, self.budget)?;
        for &r in &self.roots {
            let delta = s - r;
            if delta.abs() == 0. {
                return Err("Repeated CIDER pole-zero trial".into());
            }
            value = value.mul(one() / delta);
        }
        if !value.finite() {
            return Err("CIDER pole-zero deflation overflow".into());
        }
        Ok(Trial { s, value })
    }

    // Fit the local quadratic in the complex plane (Muller's method).
    // An admittance singularity also changes sign. Accept only if the
    // residual implies a small step using an independent local slope.
    fn refine(&mut self, mut t: [Trial; 3]) -> Result<Option<Z>, String> {
        while self.trials < TRIAL_LIMIT - 2 {
            let [u, v, w] = t.map(|p| p.s);
            let top = t.iter().map(|p| p.value.e).max().unwrap();
            let [a, b, c] = t.map(|p| scale(p.value.m, p.value.e.saturating_sub(top)));
            let left = (b - a) / (v - u);
            let right = (c - b) / (w - v);
            let curvature = (right - left) / (w - u);
            let slope = right + curvature * (w - v);
            let disc = slope * slope - 4. * c * curvature;
            let delta = Z::from_polar(disc.abs().sqrt(), 0.5 * disc.im.atan2(disc.re));
            let den = if (slope + delta).abs() > (slope - delta).abs() {
                slope + delta
            } else {
                slope - delta
            };
            let step = -2. * c / den;
            let s = w + step;
            if !s.abs().is_finite() || s.abs() > 1e35 || self.roots.contains(&s) {
                return Ok(None);
            }
            let next = self.eval(s)?;
            let tol = 1e-12 * s.abs() + 1e-20;
            if step.abs() <= tol || next.value.is_zero() {
                if self.verified(next)? {
                    return Ok(Some(if s.im.abs() <= tol { Z::from(s.re) } else { s }));
                }
                return Ok(None);
            }
            t = [t[1], t[2], next];
        }
        Ok(None)
    }

    // Check the implied correction against ngspice's tight repeat-trial
    // tolerance. Comparing only consecutive trial positions would accept
    // discontinuities and noise from the elimination of the device mesh.
    fn verified(&mut self, t: Trial) -> Result<bool, String> {
        let h = 1e-4 * t.s.abs().max(1.);
        let lo = self.eval(t.s - Z::from(h))?.value;
        let hi = self.eval(t.s + Z::from(h))?.value;
        let e = lo.e.max(hi.e);
        let diff = scale(hi.m, hi.e.saturating_sub(e)) - scale(lo.m, lo.e.saturating_sub(e));
        let residual = scale(t.value.m, t.value.e.saturating_sub(e));
        let correction = residual.abs() * 2. * h / diff.abs();
        Ok(correction <= 1e-12 * t.s.abs() + 1e-20)
    }

    // Safeguard interpolation on a sign-changing real bracket. A sign
    // change across a singularity is not proof of a root.
    fn real(&mut self, mut a: Trial, mut b: Trial) -> Result<Option<Z>, String> {
        let mut iter = 0usize;
        while self.trials < TRIAL_LIMIT - 2 {
            let common = a.value.e.max(b.value.e);
            let y = scale(a.value.m, a.value.e.saturating_sub(common)).re;
            let z = scale(b.value.m, b.value.e.saturating_sub(common)).re;
            let mut w = y / (y - z);
            if iter % 4 == 3 || !(0. ..=1.).contains(&w) {
                w = 0.5;
            }
            let mut s = a.s.re + (b.s.re - a.s.re) * w;
            if s == a.s.re || s == b.s.re {
                s = (a.s.re + b.s.re) * 0.5;
            }
            if s == a.s.re || s == b.s.re || self.roots.contains(&Z::from(s)) {
                break;
            }
            let t = self.eval(Z::from(s))?;
            let tol = 1e-12 * s.abs() + 1e-20;
            if (t.value.is_zero() || (a.s.re - s).abs().min((b.s.re - s).abs()) <= tol)
                && self.verified(t)?
            {
                return Ok(Some(t.s));
            }
            if t.value.m.re.signum() == a.value.m.re.signum() {
                a = t
            } else {
                b = t
            }
            iter += 1;
        }
        Ok(None)
    }
    fn find(&mut self, report: &mut String) -> Result<(), String> {
        let label = if self.numerator { "zero" } else { "pole" };
        let max_roots = if self.budget.limits.bounded() {
            self.terminal.size.min(MAX_DEGREE)
        } else {
            self.terminal.size
        };
        'deflate: loop {
            self.trials = 0;
            let dc = self.eval(if self.roots.contains(&Z::ZERO) {
                Z::from(1e-5)
            } else {
                Z::ZERO
            })?;
            if dc.value.is_zero() {
                if dc.s == Z::ZERO && self.verified(dc)? {
                    self.roots.push(Z::ZERO);
                    if self.roots.len() >= max_roots {
                        break;
                    }
                    continue;
                }
                return Err(format!(
                    "CIDER {label} determinant vanishes or has an unresolved repeated root at DC"
                ));
            }
            // Use the same decade scale and 200-trial bound as the
            // terminal root finder. Evaluating a candidate's local slope
            // consumes two additional determinant samples.
            let mut sides = [[dc; 2]; 2];
            let mut direction = None;
            for decade in 0..=22 {
                let r = 10f64.powi(decade);
                let mut pair = [dc; 2];
                for (k, s) in [-r, r].into_iter().enumerate() {
                    if direction.is_none_or(|d| k == d) {
                        let mut s = Z::from(s);
                        while self.roots.contains(&s) {
                            s = s * 1.000001
                        }
                        pair[k] = self.eval(s)?;
                    }
                }
                let mag = |p: Trial| p.value.e as f64 + p.value.m.abs().log2();
                // First expand on both sides of DC. Once the slope can
                // be distinguished from a flat response, follow it.
                if direction.is_none() {
                    for k in 0..2 {
                        let p = pair[k];
                        if p.value.m.re.signum() != dc.value.m.re.signum()
                            || (mag(p) < mag(dc) - 1. / 1024. && mag(pair[1 - k]) > mag(dc))
                        {
                            direction = Some(k);
                            break;
                        }
                    }
                }
                for (k, p) in pair.into_iter().enumerate() {
                    if direction.is_some_and(|d| d != k) {
                        continue;
                    }
                    let [a, b] = sides[k];
                    let crossing = p.value.m.re.signum() != b.value.m.re.signum();
                    let minimum = mag(b) + 1. / 1024. < mag(a).min(mag(p));
                    if crossing || minimum || p.value.is_zero() {
                        let candidate = if p.value.is_zero() {
                            self.verified(p)?.then_some(p.s)
                        } else if crossing {
                            self.real(b, p)?
                        } else {
                            self.refine([a, b, p])?.filter(|s| s.abs() <= 2. * r)
                        };
                        if let Some(root) = candidate {
                            if self
                                .roots
                                .iter()
                                .all(|&z| (z - root).abs() > 1e-6 * root.abs() + 1e-5)
                            {
                                self.roots.push(root);
                                if root.im != 0. {
                                    self.roots.push(root.conj());
                                }
                                if self.roots.len() >= max_roots {
                                    break 'deflate;
                                }
                                continue 'deflate;
                            }
                        }
                        report.push_str(&format!("Warning: CIDER {label} search incomplete after {} trials. A candidate did not converge reliably.\n",self.trials));
                        break 'deflate;
                    }
                    sides[k] = [b, p];
                }
            }
            break;
        }
        self.roots
            .sort_by(|x, y| x.re.total_cmp(&y.re).then(y.im.total_cmp(&x.im)));
        Ok(())
    }
}
pub(super) fn search(
    c: &Circuit,
    system: System,
    poles: bool,
    zeros: bool,
    budget: &mut Budget<'_>,
    report: &mut String,
) -> Result<(Vec<Z>, Vec<Z>), String> {
    let terminal = Terminal::new(c, system, budget)?;
    report.push_str("Warning: CIDER pole-zero analysis uses a bounded terminal-admittance search. The root set may be incomplete.\n");
    let mut find = |enabled: bool, numerator: bool| -> Result<Vec<Z>, String> {
        if !enabled {
            return Ok(vec![]);
        }
        let mut search = Search {
            terminal: &terminal,
            numerator,
            budget,
            trials: 0,
            roots: vec![],
        };
        search.find(report)?;
        Ok(search.roots)
    };
    Ok((find(poles, false)?, find(zeros, true)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_at_a_mesh_contact() {
        // One internal equation with a contact conductance so large that
        // adding the capacitive term in binary64 alone loses it entirely.
        let gain = 2_f64.powi(55);
        let terminal = Terminal {
            size: 1,
            circuit: vec![(0, 0, gain, 1.)],
            devices: vec![DeviceBlock {
                size: 1,
                ports: vec![0],
                diagonal: vec![(0, 0, gain, 1.)],
                drive: vec![(0, 0, gain, 0.)],
                measure: vec![(0, 0, gain, 0.)],
            }],
            b: vec![1.],
            out: vec![1.],
        };
        let cancel = AtomicBool::new(false);
        let mut budget = new_budget(&cancel);
        for s in [-1., 1.] {
            let value = terminal.sample(Z::from(s), false, &mut budget).unwrap();
            let det = scale(value.m, value.e);
            assert!((det.re - 2. * s).abs() < 1e-13);
        }
    }

    #[test]
    fn complex_schur_with_row_interchange() {
        // Matrix [[0,2],[1,s+3]], two drives and identity readback.
        let d = DeviceBlock {
            size: 2,
            ports: vec![0, 1],
            diagonal: vec![(0, 1, 2., 0.), (1, 0, 1., 0.), (1, 1, 3., 1.)],
            drive: vec![(0, 0, 1., 0.), (1, 1, 1., 0.)],
            measure: vec![(0, 0, 1., 0.), (1, 1, 1., 0.)],
        };
        let mut a = vec![vec![Z::ZERO; 2]; 2];
        d.reduce(
            &mut a,
            Z::new(-2., 4.),
            &mut new_budget(&AtomicBool::new(false)),
        )
        .unwrap();
        assert_eq!(
            a,
            vec![vec![Z::new(0.5, 2.), -one()], vec![Z::from(-0.5), Z::ZERO]]
        );
    }

    #[test]
    fn real_and_conjugate_modes() {
        let cancel = AtomicBool::new(false);
        let mut budget = new_budget(&cancel);
        for cross in [0., 1.] {
            let terminal = Terminal {
                size: 2,
                circuit: vec![
                    (0, 0, 2., 1.),
                    (1, 1, if cross == 0. { 5. } else { 2. }, 1.),
                    (0, 1, cross, 0.),
                    (1, 0, -cross, 0.),
                ],
                devices: vec![],
                b: vec![1., 0.],
                out: vec![0., 1.],
            };
            let mut search = Search {
                terminal: &terminal,
                numerator: false,
                budget: &mut budget,
                trials: 0,
                roots: vec![],
            };
            let mut log = String::new();
            search.find(&mut log).unwrap();
            let expected = if cross == 0. {
                [Z::from(-5.), Z::from(-2.)]
            } else {
                [Z::new(-2., 1.), Z::new(-2., -1.)]
            };
            assert_eq!(search.roots.len(), 2, "{log}");
            for (a, b) in search.roots.iter().zip(expected) {
                assert!((*a - b).abs() < 1e-10, "{a:?} {b:?}")
            }
        }
    }

    #[test]
    fn graded_emitter_terminal_zero() {
        // ngspice 47 reports a single zero and an incomplete pole search
        // in examples/cider/bjt/pz.cir. Exercise the original mesh spacing.
        let deck = "Numerical common emitter
Vcc v 0 5
Vee e 0 0
Vin i 0 .7838 ac 1
Rs i b 1k
Q1 c b e device area=4
Rl v c 2.5k
Cl c 0 .1p
.model device nbjt level=1
+ options defa=10p base.depth=.15 base.area=.1 base.length=1
+ x.mesh n=1 loc=-.2
+ x.mesh n=51 loc=0
+ x.mesh wid=.15 h.e=.0001 h.m=.004 r=1.2
+ x.mesh wid=1.15 h.s=.0001 h.m=.004 r=1.2
+ domain num=1 material=1 x.l=0
+ domain num=2 material=2 x.h=0
+ material silicon num=1
+ material polysilicon num=2
+ mobility mat=1 fieldmod=ct concmod=ct
+ mobility mat=2 fieldmod=ct concmod=ct
+ doping gauss n.type conc=3e20 x.l=-.2 x.h=0 char.len=.047
+ doping gauss p.type conc=5e18 x.l=-.2 x.h=0 char.len=.1
+ doping unif n.type conc=1e16 x.l=0 x.h=1.3
+ doping gauss n.type conc=5e19 x.l=1.3 x.h=1.3 char.len=.1
+ models bgn srh auger conctau concmob fieldmob ^aval
+ method devtol=1e-12 ac=direct itlim=15
.pz i 0 c 0 vol pz
.end";
        let (p, log) = crate::run(deck, &AtomicBool::new(false)).unwrap();
        let value = |name: &str| p[0].traces.iter().find(|t| t.name == name).unwrap().values[0];
        assert_eq!(value("count(zeros)"), 1.);
        assert!((value("real(zero(1))") / 7.131636000928727e11 - 1.).abs() < 1e-6);
        assert_eq!(value("imag(zero(1))"), 0.);
        assert!(log.contains("root set may be incomplete"));
        // The reference's base search stalls. A higher load produces
        // two well-resolved poles in ngspice 47 with the same bias.
        let loaded = deck.replace(".1p\n.model", ".3p\n.model");
        let (p, _) = crate::run(&loaded, &AtomicBool::new(false)).unwrap();
        let sample = |name: &str| p[0].traces.iter().find(|t| t.name == name).unwrap().values[0];
        assert_eq!(sample("count(poles)"), 2.);
        for (i, expected) in [(1, -4.813635333629284e9), (2, -7.763586621902466e8)] {
            assert!((sample(&format!("real(pole({i}))")) / expected - 1.).abs() < 1e-6);
            assert_eq!(sample(&format!("imag(pole({i}))")), 0.);
        }
        assert!((sample("real(zero(1))") / value("real(zero(1))") - 1.).abs() < 1e-9);
    }

    #[test]
    fn terminal_matrix_limit_is_only_enforced_when_bounded() {
        let n = matrix::MAX_DIM + 2; // rows 0..n -> n - 1 = MAX_DIM + 1 non-ground terminals
        let make_system = || System {
            rows: vec![Equation::new(); n],
            b: vec![0.; n],
            out: vec![0.; n],
        };
        let flag = AtomicBool::new(false);
        let mut bounded_c = Circuit {
            limits: Limits::Bounded,
            ..Default::default()
        };
        let mut bounded_b = new_budget(&flag);
        bounded_b.context.running = true;
        let err = Terminal::new(&bounded_c, make_system(), &mut bounded_b)
            .err()
            .unwrap();
        assert!(err.contains("exceeds the dense limit"), "{err}");
        assert!(matches!(
            bounded_b.context.fatal,
            Some(crate::Stop::Resource { .. })
        ));

        bounded_c.limits = Limits::Unbounded;
        let mut open_b = crate::budget_with(&flag, Limits::Unbounded);
        let terminal = Terminal::new(&bounded_c, make_system(), &mut open_b).unwrap();
        assert_eq!(terminal.size, matrix::MAX_DIM + 1);
    }

    #[test]
    fn mesh_search_honors_cancellation_when_unbounded() {
        let cancel = AtomicBool::new(true);
        let mut budget = crate::budget_with(&cancel, Limits::Unbounded);
        budget.context.running = true;
        let terminal = Terminal {
            size: 2,
            circuit: vec![(0, 0, 2., 1.), (1, 1, 5., 1.)],
            devices: vec![],
            b: vec![1., 0.],
            out: vec![0., 1.],
        };
        let mut search = Search {
            terminal: &terminal,
            numerator: false,
            budget: &mut budget,
            trials: 0,
            roots: vec![],
        };
        let mut log = String::new();
        assert_eq!(search.find(&mut log).unwrap_err(), "Simulation cancelled.");
        assert!(matches!(budget.context.fatal, Some(crate::Stop::Cancelled)));
    }
}
