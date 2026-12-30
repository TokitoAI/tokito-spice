//! Multiconductor propagation kernels of ngspice CPL.
//!
//! Every entry of the terminal equations is a sum of exponentials fitted in
//! `y = 1 / s`: the characteristic admittance `H1`, and per propagation mode
//! the delayed current and voltage transfers `H2` and `H3`. The fit works in
//! picoseconds for the delay clock and in `1 / s` for its poles, as CPL does.
use super::Matrix;
use std::collections::VecDeque;

/// CPL raises every resistance per unit length to this, mutual terms included.
pub(super) const MIN_RESISTANCE: f64 = 1e-4;
/// Samples of the frequency fit, and coefficients the Pade fit reads.
const POINTS: usize = 8;
type Poly = [f64; POINTS];

/// `direct + sum residue / (s - pole)`. With `pair` set, the last two slots
/// hold the real and imaginary part of one conjugate pair.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Fit {
    pub(crate) direct: f64,
    pub(crate) residue: [f64; 3],
    pub(crate) pole: [f64; 3],
    pub(crate) pair: bool,
}

/// Convolution of one fit with the port signals at the near and far end.
pub(crate) type State = [[f64; 3]; 2];

fn complex_mul(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

impl Fit {
    pub(crate) fn sum(&self, v: &[f64; 3]) -> f64 {
        v[0] + if self.pair { 2. * v[1] } else { v[1] + v[2] }
    }
    pub(crate) fn decay(&self, h: f64) -> [f64; 3] {
        let e = self.pole.map(|p| (p * h).exp());
        if !self.pair {
            return e;
        }
        let (sin, cos) = (self.pole[2] * h).sin_cos();
        [e[0], e[1] * cos, e[1] * sin]
    }
    /// Trapezoidal update over a step that starts at `a` and ends at `b`.
    pub(crate) fn advance(
        &self,
        state: &[f64; 3],
        e: &[f64; 3],
        half: f64,
        a: f64,
        b: f64,
    ) -> [f64; 3] {
        let real = |k: usize| state[k] * e[k] + half * self.residue[k] * (a * e[k] + b);
        if !self.pair {
            return [real(0), real(1), real(2)];
        }
        let old = complex_mul([state[1], state[2]], [e[1], e[2]]);
        let drive = complex_mul(
            [half * self.residue[1], half * self.residue[2]],
            [a * e[1] + b, a * e[2]],
        );
        [real(0), old[0] + drive[0], old[1] + drive[1]]
    }
    /// Convolution with a signal that has always been one.
    fn settled(&self) -> [f64; 3] {
        let real = |k: usize| -self.residue[k] / self.pole[k];
        if !self.pair {
            return [real(0), real(1), real(2)];
        }
        let [r, i] = [self.pole[1], self.pole[2]];
        let q = complex_mul([self.residue[1], self.residue[2]], [r, -i]);
        let d = r * r + i * i;
        [real(0), -q[0] / d, -q[1] / d]
    }
    /// Convolution after an accepted step of `h` seconds, in which the signal
    /// went from `old` to `v` and the clock advanced by `elapsed` picoseconds.
    pub(crate) fn follow(&self, s: &[f64; 3], h: f64, elapsed: f64, old: f64, v: f64) -> [f64; 3] {
        // The slope of one real pole carries into the next. For a pole near
        // zero the rounding of `e - 1` is visible, and ngspice has it too.
        let e = self.decay(h);
        let mut slope = (v - old) / elapsed;
        let mut ramp = |k: usize| {
            let gain = self.residue[k] / self.pole[k];
            slope *= gain;
            (s[k] - slope * elapsed) * e[k] + (e[k] - 1.) * (v * gain + 1e12 * slope / self.pole[k])
        };
        if self.pair {
            let next = self.advance(s, &e, 0.5e-12 * elapsed, old, v);
            [ramp(0), next[1], next[2]]
        } else {
            [ramp(0), ramp(1), ramp(2)]
        }
    }
    fn at(&self, s: [f64; 2]) -> [f64; 2] {
        let mut sum = [self.direct, 0.];
        let mut add = |r: [f64; 2], p: [f64; 2]| {
            let d = [s[0] - p[0], s[1] - p[1]];
            let q = complex_mul(r, [d[0], -d[1]]);
            let size = d[0] * d[0] + d[1] * d[1];
            sum = [sum[0] + q[0] / size, sum[1] + q[1] / size];
        };
        let ([a, b, c], [x, y, z]) = (self.residue, self.pole);
        add([a, 0.], [x, 0.]);
        if self.pair {
            add([b, c], [y, z]);
            add([b, -c], [y, -z]);
        } else {
            add([b, 0.], [y, 0.]);
            add([c, 0.], [z, 0.]);
        }
        sum
    }
    /// The terms of `self * other` at the poles of `self`.
    pub(crate) fn times(&self, other: &Fit) -> Fit {
        let ([a, b, c], [x, y, z]) = (self.residue, self.pole);
        let real = |r: f64, p: f64| r * other.at([p, 0.])[0];
        let residue = if self.pair {
            let [b, c] = complex_mul([b, c], other.at([y, z]));
            [real(a, x), b, c]
        } else {
            [real(a, x), real(b, y), real(c, z)]
        };
        Fit { residue, ..*self }
    }
}

/// Pade approximation of a series in `y` whose constant term is one, and
/// whose value falls by `gap` towards zero frequency. `rate` is the frequency
/// unit of the series.
pub(crate) fn pade(gap: f64, b: &[f64], direct: f64, rate: f64) -> Option<Fit> {
    let system = vec![
        vec![gap, b[1], b[2]],
        vec![b[1], b[2], b[3]],
        vec![b[2], b[3], b[4]],
    ];
    let p = solve(system, vec![-b[3], -b[4], -b[5]])?;
    let (p3, p2, p1) = (p[0] * rate * rate * rate, p[1] * rate * rate, p[2] * rate);
    let first = b[1] * rate;
    // CPL subtracts in this order. Its nearly flat fits depend on the rounding.
    let settled = p3 * (1. - gap) - p3;
    let q = [first, first * p1 + b[2] * rate * rate, settled];
    let (pole, pair) = roots(p1, p2, p3);
    let real = |x: f64| ((q[0] * x + q[1]) * x + q[2]) / ((3. * x + 2. * p1) * x + p2);
    let residue = if pair {
        let (a, b) = (pole[1], pole[2]);
        let square = a * a - b * b;
        let num = [
            q[0] * square + q[1] * a + q[2],
            2. * q[0] * a * b + q[1] * b,
        ];
        let den = [3. * square + 2. * p1 * a + p2, 6. * a * b + 2. * p1 * b];
        let d = den[0] * den[0] + den[1] * den[1];
        let r = complex_mul(num, [den[0], -den[1]]);
        [real(pole[0]), r[0] / d, r[1] / d]
    } else {
        pole.map(real)
    };
    let fit = Fit {
        direct,
        residue: residue.map(|r| r * direct),
        pole,
        pair,
    };
    let finite = fit.residue.iter().chain(&fit.pole).all(|v| v.is_finite());
    // A pole at zero has no settled value.
    let [real, x, y] = fit.pole;
    let moving = real != 0.
        && if pair {
            x != 0. || y != 0.
        } else {
            x * y != 0.
        };
    (finite && moving).then_some(fit)
}

/// Roots of `x^3 + a x^2 + b x + c`, in the order CPL lists them. Its slope
/// update depends on that order.
fn roots(a: f64, b: f64, c: f64) -> ([f64; 3], bool) {
    let q = (a * a - 3. * b) / 9.;
    let p = (2. * a * a * a - 9. * a * b + 27. * c) / 54.;
    let t = q * q * q - p * p;
    let start = if t >= 0. {
        -2. * q.sqrt() * ((p / (q * q.sqrt())).acos() / 3.).cos() - a / 3.
    } else if p == 0. {
        -a / 3.
    } else {
        let t = ((-t).sqrt() + p.abs()).powf(1. / 3.);
        -p.signum() * (t + q / t) - a / 3.
    };
    let newton = |x: f64| {
        let f = x * (x * (x + a) + b) + c;
        x - f / (x * (2. * a + 3. * x) + b)
    };
    let mut x = start;
    for i in 0.. {
        let next = newton(x);
        if (next - x).abs() <= 5e-4 || next.is_nan() {
            break;
        }
        if i == 31 {
            x = start;
            break;
        }
        x = next;
    }
    let sum = a + x;
    let product = -c / x;
    let t = sum * sum - 4. * product;
    if t < 0. {
        return ([x, -0.5 * sum, 0.5 * (-t).sqrt()], true);
    }
    let first = -0.5 * (sum + if sum >= 0. { t.sqrt() } else { -t.sqrt() });
    ([x, first, product / first], false)
}

fn solve(mut a: Matrix, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for i in 0..n {
        let pivot = (i..n).fold(i, |m, j| if a[j][i].abs() > a[m][i].abs() { j } else { m });
        let size = a[pivot][i].abs();
        if size.is_nan() || size < 1e-28 {
            return None;
        }
        a.swap(i, pivot);
        b.swap(i, pivot);
        let f = 1. / a[i][i];
        a[i].iter_mut().for_each(|v| *v *= f);
        b[i] *= f;
        let (row, rhs) = (a[i].clone(), b[i]);
        for j in (0..n).filter(|&j| j != i) {
            let f = a[j][i];
            for (v, r) in a[j].iter_mut().zip(&row) {
                *v -= f * r;
            }
            b[j] -= f * rhs;
        }
    }
    Some(b)
}

fn multiply(a: &Matrix, b: &Matrix) -> Matrix {
    let n = a.len();
    (0..n)
        .map(|i| {
            (0..n)
                .map(|j| (0..n).map(|k| a[i][k] * b[k][j]).sum())
                .collect()
        })
        .collect()
}

/// Jacobi rotations in the pivot order of CPL. Modes keep their index and
/// sign from one frequency to the next, which the polynomial fit relies on.
fn diagonalize(mut a: Matrix) -> Option<(Vec<f64>, Matrix)> {
    let n = a.len();
    let mut vectors: Matrix = (0..n)
        .map(|i| (0..n).map(|j| f64::from(i == j)).collect())
        .collect();
    let upper = || (0..n).flat_map(|i| (i..n).map(move |j| (i, j)));
    let (mut low, mut high) = (a[0][0].abs(), a[0][0].abs());
    for (i, j) in upper() {
        let v = a[i][j].abs();
        if v > high {
            high = v;
        } else if v < low {
            low = v;
        }
    }
    let scale = 2. / (low + high);
    if !scale.is_finite() {
        return None;
    }
    for (i, j) in upper() {
        a[i][j] *= scale;
        a[j][i] = a[i][j];
    }
    // The largest entry of each row, largest row first.
    let largest = |a: &Matrix, i: usize| {
        let mut best = i + 1;
        for j in i + 2..n {
            if (a[i][j].abs() * 1e7) as i32 > (a[i][best].abs() * 1e7) as i32 {
                best = j;
            }
        }
        (a[i][best].abs(), i, best)
    };
    let insert = |list: &mut Vec<(f64, usize, usize)>, e: (f64, usize, usize)| {
        let at = list.iter().position(|x| x.0 < e.0).unwrap_or(list.len());
        list.insert(at, e);
    };
    let mut rows = Vec::new();
    for i in 0..n - 1 {
        insert(&mut rows, largest(&a, i));
    }
    let mut budget = 64 * n * n;
    while let Some(&(value, p, q)) = rows.first() {
        if value <= 1e-8 {
            break;
        }
        budget = budget.checked_sub(1)?;
        let ld = -a[p][q];
        let mu = 0.5 * (a[p][p] - a[q][q]);
        let ve = ld.hypot(mu);
        let co = ((ve + mu.abs()) / (2. * ve)).sqrt();
        let si = if mu >= 0. { 1. } else { -1. } * ld / (2. * ve * co);
        let (pp, qq, pq) = (a[p][p], a[q][q], a[p][q]);
        for j in (0..n).filter(|&j| j != p && j != q) {
            let (u, v) = (a[p][j], a[q][j]);
            a[p][j] = u * co - v * si;
            a[q][j] = u * si + v * co;
            a[j][p] = a[p][j];
            a[j][q] = a[q][j];
        }
        a[p][p] = pp * co * co + qq * si * si - 2. * pq * si * co;
        a[q][q] = pp * si * si + qq * co * co + 2. * pq * si * co;
        a[p][q] = 0.;
        a[q][p] = 0.;
        for row in &mut vectors {
            let (u, v) = (row[p], row[q]);
            row[p] = u * co - v * si;
            row[q] = u * si + v * co;
        }
        for i in [p, q] {
            if i + 1 < n {
                rows.retain(|r| r.1 != i);
                insert(&mut rows, largest(&a, i));
            }
        }
    }
    let values = (0..n).map(|i| a[i][i] / scale).collect();
    Some((values, vectors))
}

/// Modal decomposition of the line at one frequency point.
struct Modes {
    square: Vec<f64>,
    voltage_inverse: Matrix,
}

fn modes(l: &Matrix, c: &Matrix, r: &Matrix, g: &Matrix, scale: f64, y: f64) -> Option<Modes> {
    let n = l.len();
    let mix = |a: &Matrix, b: &Matrix| -> Matrix {
        (0..n)
            .map(|i| (0..n).map(|j| scale * a[i][j] + y * b[i][j]).collect())
            .collect()
    };
    let (d, q) = diagonalize(mix(c, g))?;
    let least = d.iter().copied().fold(f64::INFINITY, f64::min);
    if least.is_nan() || least <= 0. {
        return None;
    }
    let root: Matrix = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| (0..n).map(|k| q[i][k] * d[k].sqrt() * q[j][k]).sum())
                .collect()
        })
        .collect();
    let (square, vectors) = diagonalize(multiply(&multiply(&root, &mix(l, r)), &root))?;
    let voltage_inverse = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| (0..n).map(|k| vectors[k][i] * root[k][j]).sum::<f64>() / least.sqrt())
                .collect()
        })
        .collect();
    Some(Modes {
        square,
        voltage_inverse,
    })
}

/// Coefficients of the polynomial through equally spaced samples.
fn polynomial(mut sample: Poly, spacing: f64) -> Poly {
    let mut out = [0.; POINTS];
    let mut basis = [0.; POINTS];
    basis[0] = 1.;
    for k in 0..POINTS {
        for (o, b) in out.iter_mut().zip(basis) {
            *o += b * sample[0];
        }
        for i in 0..POINTS - 1 - k {
            sample[i] = sample[i + 1] - sample[i];
        }
        for i in (1..POINTS).rev() {
            basis[i] = (basis[i - 1] - k as f64 * basis[i]) / (k + 1) as f64;
        }
        basis[0] *= -(k as f64) / (k + 1) as f64;
    }
    let mut unit = 1.;
    for o in &mut out {
        *o /= unit;
        unit *= spacing;
    }
    out
}

fn poly_mul(a: &Poly, b: &Poly) -> Poly {
    let mut out = [0.; POINTS];
    for i in 0..POINTS {
        for j in 0..POINTS - i {
            out[i + j] += a[i] * b[j];
        }
    }
    out
}

/// Delay in seconds and the series of the remaining attenuation.
fn mode_series(x: &Poly, length: f64, scale: f64) -> (f64, Poly) {
    let w: [f64; 6] = std::array::from_fn(|i| if i == 0 { x[0] } else { x[i] / x[0] });
    let y1 = 0.5 * w[1];
    let y2 = w[2] - y1 * y1;
    let y3 = 3. * w[3] - 3. * y1 * y2;
    let y4 = 12. * w[4] - 3. * y2 * y2 - 4. * y1 * y3;
    let y5 = 60. * w[5] - 5. * y1 * y4 - 10. * y2 * y3;
    let y6 = -10. * y3 * y3 - 15. * y2 * y4 - 6. * y1 * y5;
    let delay = w[0].sqrt() * length / scale;
    let a = [0., y2 / 2., y3 / 6., y4 / 24., y5 / 120., y6 / 720.].map(|v| -delay * v);
    // CPL leaves the two highest fitted coefficients in place.
    let mut b = *x;
    b[0] = 1.;
    for i in 1..6 {
        b[i] = (1..=i).map(|j| j as f64 * a[j] * b[i - j]).sum::<f64>() / i as f64;
    }
    let loss = (-delay * y1).exp();
    b[..6].iter_mut().for_each(|v| *v *= loss);
    (delay, b)
}

#[derive(Debug, Clone)]
pub(super) struct Kernel {
    n: usize,
    /// Mode delays in picoseconds.
    delay: Vec<f64>,
    admittance: Vec<Fit>,
    /// Current and voltage transfers by row, column and mode.
    transfer: [Vec<Fit>; 2],
}

impl Kernel {
    pub(super) fn new(l: &Matrix, c: &Matrix, r: &Matrix, g: &Matrix, length: f64) -> Option<Self> {
        let n = l.len();
        let all = || (0..n).flat_map(|i| (0..n).map(move |j| (i, j)));
        let r: Matrix = r
            .iter()
            .map(|row| row.iter().map(|v| v.max(MIN_RESISTANCE)).collect())
            .collect();
        let first = modes(l, c, &r, g, 1., 0.)?;
        let least = first.square.iter().copied().fold(f64::INFINITY, f64::min);
        if least.is_nan() || least <= 0. {
            return None;
        }
        let scale = (1. / least).sqrt();
        let spacing = 8. * length;
        let zero = || vec![[0.; POINTS]; n * n];
        let (mut si, mut sinv, mut vinv, mut admit) = (zero(), zero(), zero(), zero());
        let mut square = vec![[0.; POINTS]; n];
        for k in 0..POINTS {
            let y = k as f64 * spacing;
            let m = if k == 0 {
                Modes {
                    square: first.square.iter().map(|v| v * scale * scale).collect(),
                    voltage_inverse: first.voltage_inverse.clone(),
                }
            } else {
                modes(l, c, &r, g, scale, y)?
            };
            let v = &m.voltage_inverse;
            let inverse: Matrix = (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| {
                            let z = |a: usize| y * r[a][j] + scale * l[a][j];
                            (0..n).map(|a| v[i][a] * z(a)).sum::<f64>() / m.square[i].sqrt()
                        })
                        .collect()
                })
                .collect();
            let mut current = vec![vec![]; n];
            for j in 0..n {
                let unit = (0..n).map(|i| f64::from(i == j)).collect();
                for (row, v) in current.iter_mut().zip(solve(inverse.clone(), unit)?) {
                    row.push(v);
                }
            }
            let product = multiply(&current, v);
            for (i, j) in all() {
                si[i * n + j][k] = current[i][j];
                sinv[i * n + j][k] = inverse[i][j];
                vinv[i * n + j][k] = v[i][j];
                admit[i * n + j][k] = product[i][j];
            }
            for (row, &v) in square.iter_mut().zip(&m.square) {
                row[k] = v;
            }
        }
        for p in [&mut si, &mut sinv, &mut vinv, &mut admit, &mut square] {
            p.iter_mut().for_each(|p| *p = polynomial(*p, spacing));
        }
        let waves: Vec<_> = square
            .iter()
            .map(|x| mode_series(x, length, scale))
            .collect();
        let fit = |p: Poly, limit: f64| -> Option<Fit> {
            // A term that vanishes at high frequency has no direct path to
            // scale the fit by. Symmetric decoupled wires have such terms.
            if p[0] == 0. {
                return Some(Fit::default());
            }
            let mut b = p.map(|v| v / p[0]);
            b[0] = 1.;
            pade(1. - limit / p[0], &b, p[0], 1.)
        };
        let mut admittance = Vec::new();
        let mut transfer = [Vec::new(), Vec::new()];
        for (i, j) in all() {
            let dc = (g[i][i] / r[i][i]).sqrt();
            let through = (-(g[i][i] * r[i][i]).sqrt() * length).exp();
            let own = |ok: bool, v: f64| if ok { v } else { 0. };
            admittance.push(fit(admit[i * n + j], own(i == j, dc))?);
            for k in 0..n {
                let left = |right: &Vec<Poly>| {
                    poly_mul(&si[i * n + k], &poly_mul(&right[k * n + j], &waves[k].1))
                };
                let own = |v| own(i == j && k == i, v);
                transfer[0].push(fit(left(&sinv), own(through))?);
                transfer[1].push(fit(left(&vinv), own(dc * through))?);
            }
        }
        Some(Self {
            n,
            delay: waves.iter().map(|w| w.0 * 1e12).collect(),
            admittance,
            transfer,
        })
    }
}

/// Port currents and voltages, near end then far end.
#[derive(Debug, Clone, Default)]
struct Sample {
    ps: f64,
    ports: [[Vec<f64>; 2]; 2],
}

/// Port equations of one trial step:
/// `i[end] = near * v[end] - far[0] * i[other] - far[1] * v[other] - rhs[end]`.
#[derive(Debug, Clone, Default)]
pub(super) struct Stamp {
    pub(super) near: Vec<f64>,
    pub(super) far: [Vec<f64>; 2],
    pub(super) rhs: [Vec<f64>; 2],
}

/// What a trial step leaves behind if it is accepted.
#[derive(Debug, Clone, Default)]
pub(super) struct Step {
    h: f64,
    /// Part of the step in which each delayed mode still needs the end point.
    ratio: Vec<f64>,
    states: [Vec<State>; 2],
}

#[derive(Debug, Clone)]
pub(super) struct History {
    kernel: Kernel,
    samples: VecDeque<Sample>,
    bias: [Vec<f64>; 2],
    admittance: Vec<State>,
    transfer: [Vec<State>; 2],
}

impl History {
    /// CPL starts with the bias voltages and no line current.
    pub(super) fn new(kernel: Kernel, bias: [Vec<f64>; 2]) -> Self {
        let n = kernel.n;
        let start = |f: &Fit, j: usize| {
            let unit = f.settled();
            [0, 1].map(|end| unit.map(|u| if f.direct == 0. { 0. } else { u * bias[end][j] }))
        };
        let admittance = kernel.admittance.iter().enumerate();
        let admittance = admittance.map(|(k, f)| start(f, k % n)).collect();
        let voltage = kernel.transfer[1].iter().enumerate();
        let voltage = voltage.map(|(k, f)| start(f, k / n % n)).collect();
        Self {
            samples: VecDeque::from([Sample {
                ps: 0.,
                ports: [[vec![0.; n], vec![0.; n]], bias.clone()],
            }]),
            admittance,
            transfer: [vec![State::default(); n * n * n], voltage],
            bias,
            kernel,
        }
    }

    pub(super) fn shortest_delay(&self) -> f64 {
        self.kernel
            .delay
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            * 1e-12
    }

    pub(super) fn work(&self) -> usize {
        3 * (self.kernel.admittance.len() + 2 * self.kernel.transfer[0].len())
    }

    /// Port signal `kind` (0 current, 1 voltage) of one end at a past time.
    fn at(&self, ps: f64, kind: usize, end: usize, j: usize) -> f64 {
        if ps <= 0. {
            return if kind == 0 { 0. } else { self.bias[end][j] };
        }
        let i = self.samples.partition_point(|s| s.ps < ps).max(1);
        let value = |i: usize| self.samples[i].ports[kind][end][j];
        if i >= self.samples.len() {
            return value(self.samples.len() - 1);
        }
        let (a, b) = (self.samples[i - 1].ps, self.samples[i].ps);
        value(i - 1) + (ps - a) / (b - a) * (value(i) - value(i - 1))
    }

    pub(super) fn step(&self, t: f64, h: f64) -> (Step, Stamp) {
        let k = &self.kernel;
        let n = k.n;
        let half = 0.5 * h;
        let from = self.samples.back().map_or(0., |s| s.ps);
        let to = (t * 1e12).floor();
        let mut step = Step {
            h,
            ratio: k
                .delay
                .iter()
                .map(|d| ((to - d - from) / (to - from)).max(0.))
                .map(|r| if r.is_finite() { r } else { 0. })
                .collect(),
            states: [vec![], vec![]],
        };
        let mut out = Stamp {
            near: Vec::with_capacity(n * n),
            far: [vec![0.; n * n], vec![0.; n * n]],
            rhs: [vec![0.; n], vec![0.; n]],
        };
        for (idx, f) in k.admittance.iter().enumerate() {
            let (i, j) = (idx / n, idx % n);
            out.near.push(f.direct + half * f.sum(&f.residue));
            let e = f.decay(h);
            for end in 0..2 {
                let v = self.at(from, 1, end, j);
                let next = f.advance(&self.admittance[idx][end], &e, half, v, 0.);
                out.rhs[end][i] -= f.sum(&next);
            }
        }
        for kind in 0..2 {
            for (idx, f) in k.transfer[kind].iter().enumerate() {
                let (i, j, m) = (idx / n / n, idx / n % n, idx % n);
                let e = f.decay(h);
                let ratio = step.ratio[m];
                let mut state = State::default();
                for (end, next) in state.iter_mut().enumerate() {
                    let a = self.at(from - k.delay[m], kind, end, j);
                    let b = if ratio > 0. {
                        self.at(from, kind, end, j) * (1. - ratio)
                    } else {
                        self.at(to - k.delay[m], kind, end, j)
                    };
                    *next = f.advance(&self.transfer[kind][idx][end], &e, half, a, b);
                    // A wave that enters one end leaves at the other.
                    out.rhs[1 - end][i] += f.direct * b + f.sum(next);
                }
                out.far[kind][i * n + j] += ratio * (f.direct + half * f.sum(&f.residue));
                step.states[kind].push(state);
            }
        }
        (step, out)
    }

    /// Accept a step with its port currents and voltages.
    pub(super) fn accept(&mut self, t: f64, step: Step, ports: [[Vec<f64>; 2]; 2]) {
        let ps = (t * 1e12).floor();
        let Some(last) = self.samples.back() else {
            return;
        };
        // The delay clock counts whole picoseconds. Shorter steps leave the
        // history alone until the clock advances.
        let elapsed = ps - last.ps;
        if elapsed <= 0. {
            return;
        }
        let n = self.kernel.n;
        self.transfer = step.states;
        for (idx, (f, state)) in self
            .kernel
            .admittance
            .iter()
            .zip(&mut self.admittance)
            .enumerate()
        {
            for (end, s) in state.iter_mut().enumerate() {
                if f.direct == 0. {
                    continue;
                }
                let at = |ports: &[[Vec<f64>; 2]; 2]| ports[1][end][idx % n];
                *s = f.follow(s, step.h, elapsed, at(&last.ports), at(&ports));
            }
        }
        let half = 0.5e-12 * elapsed;
        for (kind, signal) in ports.iter().enumerate() {
            let fits = self.kernel.transfer[kind].iter();
            for (idx, (f, state)) in fits.zip(&mut self.transfer[kind]).enumerate() {
                let ratio = step.ratio[idx % n];
                for (end, s) in state.iter_mut().enumerate() {
                    let v = half * ratio * signal[end][idx / n % n];
                    for (s, r) in s.iter_mut().zip(f.residue) {
                        *s += v * r;
                    }
                }
            }
        }
        self.samples.push_back(Sample { ps, ports });
        let longest = self.kernel.delay.iter().copied().fold(0., f64::max);
        while self.samples.get(1).is_some_and(|s| s.ps < ps - longest) {
            self.samples.pop_front();
        }
    }
}
