//! Small-signal distortion analysis (`.disto dec|oct|lin n fstart fstop [f2/f1]`).
//!
//! The circuit equations are `F(x) + dQ(x)/dt = 0` (see `system`). About the
//! DC operating point `x0` write `x = x0 + d1 + d2 + d3` by order in the input
//! amplitude and expand `F` and `Q` in Taylor series. A frequency component
//! with phasor coefficient `xi` (the coefficient of `exp(j w t)`, i.e. half
//! the peak phasor) of order `k` then obeys
//!
//! ```text
//!   (G + j w C) xi_s = -( [F_nl]_s + j w_s [Q_nl]_s ),
//! ```
//!
//! where `[.]_s` is the coefficient of `exp(j w_s t)` in the nonlinear part
//! of `F` or `Q` evaluated on the lower-order waveforms (Volterra series,
//! the quantities ngspice evaluates device by device with analytic
//! derivatives). Here we sample the circuit equations to find this forcing.
//!
//! * the lower-order waveform is `y(e, th) = e y1(th) + e^2 y2(th)` with one
//!   phase `th_t` per tone,
//! * `F(x0 + y)` and `Q(x0 + y)` are sampled on a uniform `16^tones` phase
//!   grid; the Fourier coefficient at the target harmonic vector `m` is
//!   `c(e) = e^k c_k + e^(k+2) c_(k+2) + ...` (parity of `k` and of `m`
//!   agree and the grid is even, so aliases keep the parity),
//! * `c(e)/e^k` is extrapolated to `e -> 0` by Richardson/Ridders
//!   extrapolation in `e^2` over five halvings with an error estimate; the
//!   result is the exact third-order Taylor forcing including the
//!   second-order cross terms `F2[y1, y2]` and the charge terms.
//!
//! A Gummel-Poon transistor with excess phase (`PTF`) carries its forward
//! transport from the base-emitter voltage delayed by the nominal `PTF * TF`.
//! The delayed waveform is the same waveform with every tone angle moved back
//! by that tone's angular frequency times the delay, so each harmonic, second
//! order included, is rotated by its own frequency. See `semi::phase::disto`.
//!
//! Current-dependent BJT spreading resistance has a distortion-specific
//! expansion in its branch voltage. See `spread` for the local replacement.
//! For level-1 MOS IM3, ngspice 42 and 47 use the first kernel in the
//! second-harmonic slot. Only these devices see that modified waveform.
//! With AC-overridden resistors, level-1 MOS nonlinear current is projected
//! from its phase derivative to resolve small changes around a large DC current.
//!
//! Acceptance criteria:
//!
//! * the extraction amplitude is tried from large (little rounding noise) to
//!   small (little truncation) on a ladder of node-swing levels, and an
//!   attempt only counts when every element of every target converges to
//!   its error estimate relative to the dominant element of its vector;
//! * a second extrapolation from the levels shifted by one, and the same
//!   amplitude on a grid shifted by half a phase step, must agree (a kink or
//!   threshold inside the swing otherwise fakes convergence);
//! * elements below the rounding noise of the equation row (known from the
//!   terms summed in it) are zero, so linear circuits give exactly zero;
//! * the first-order forcing is compared against the small-signal matrix, so
//!   a disagreement between `system` and `linearize` is reported;
//! * otherwise the analysis fails with an explicit error.
//!
//! Conventions follow ngspice: the stimulus is the `DISTOF1`/`DISTOF2`
//! amplitude and phase of independent sources (their `AC` values are not
//! used), results are peak amplitudes of the physical sinusoid at the
//! product frequency, `f1` is swept and `f2 = ratio * fstart` is held fixed.
//! A product at negative frequency (`f1 < f2`) is reported as the phasor of
//! its positive-frequency mirror. Products are identified by tone indices,
//! so a coincidence of two products at one frequency is not summed.
//! Outputs: magnitude `name` and `phase(name)` in degrees per variable.

use super::*;
use matrix::Z;

/// Keep the phase grid even to preserve parity. With eight points the
/// fifth harmonic aliases onto the third, forcing the swing down into
/// roundoff before the ordinary and shifted grids agree.
const GRID: usize = 16;
/// Halvings of the extraction amplitude.
const LEVELS: usize = 5;
/// Largest peak node-voltage swing (V) at the extraction amplitude, per
/// attempt, from the largest (least rounding noise) down (least truncation
/// error). Nodes with gain see far more than the devices that distort, so
/// the ladder spans the useful range instead of guessing it.
const SWING: [f64; 11] = [
    1.0, 0.3, 0.1, 0.03, 0.01, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5,
];
/// Relative error accepted for an extrapolated coefficient.
const ACCURACY: f64 = 2e-3;
/// A coefficient this small against its own sequence is zero.
const ZERO_FLOOR: f64 = 1e-7;
/// Elements below this fraction of the vector's largest are accepted with
/// a proportionally looser relative error.
const RELEVANT: f64 = 5e-2;
/// A noise-limited element is zero if it could hide at most this fraction
/// of the vector's largest element.
const HIDDEN: f64 = 1e-6;
/// ... or at most this fraction of the row's own terms at unit amplitude.
const NEGLIGIBLE: f64 = 1e-9;

fn jz(re: f64, im: f64) -> Z {
    Z::new(re, im)
}
fn zero() -> Z {
    Z::new(0.0, 0.0)
}
fn scale(z: Z, s: f64) -> Z {
    Z::new(z.re * s, z.im * s)
}
fn cube(n: usize) -> usize {
    n.saturating_pow(3).max(1)
}

/// Complex dense solve: the shared solver first, then, if it refuses because
/// its componentwise backward-error test is degenerate on rows whose
/// right-hand side is exactly zero (the usual case for distortion forcing,
/// which only drives nonlinear nodes), a pivoted LU with refinement and a
/// normwise residual test. A singular matrix is refused either way.
fn dense(a: &[Vec<Z>], b: &[Z], budget: &mut Budget<'_>) -> Result<Vec<Z>, String> {
    match matrix::complex_in(a, b, budget) {
        Ok(x) => Ok(x),
        Err(first) => {
            budget.poll()?;
            if budget.limits.exceeds(a.len(), matrix::MAX_DIM) {
                return Err(first);
            }
            solve_checked(a, b, budget).map_err(|second| {
                if budget.poll().is_err() {
                    second
                } else {
                    format!("{first}; fallback: {second}")
                }
            })
        }
    }
}

fn solve_checked(a: &[Vec<Z>], b: &[Z], budget: &mut Budget<'_>) -> Result<Vec<Z>, String> {
    let n = a.len();
    if b.len() != n || a.iter().any(|r| r.len() != n) {
        return Err("matrix dimensions do not match".into());
    }
    let cells = n
        .checked_mul(n)
        .ok_or_else(|| budget.resource(usize::MAX, "distortion matrix size overflow"))?;
    let norm = |v: &[Z]| v.iter().fold(0.0_f64, |m, z| m.max(z.abs()));
    let amax = a
        .iter()
        .map(|r| r.iter().map(|z| z.abs()).sum::<f64>())
        .fold(0.0, f64::max);
    if !amax.is_finite() || amax == 0.0 {
        return Err("matrix is singular or non-finite".into());
    }
    let mut lu = Vec::new();
    lu.try_reserve_exact(n).map_err(|_| {
        budget.resource(
            cells,
            &format!("Not enough memory for {n}x{n} distortion matrix"),
        )
    })?;
    for row in a {
        budget.poll()?;
        let mut dst = Vec::new();
        dst.try_reserve_exact(n).map_err(|_| {
            budget.resource(
                cells,
                &format!("Not enough memory for {n}x{n} distortion matrix"),
            )
        })?;
        dst.extend_from_slice(row);
        lu.push(dst);
    }
    let mut perm: Vec<usize> = (0..n).collect();
    for k in 0..n {
        budget.poll()?;
        let p = (k..n)
            .max_by(|&i, &j| lu[i][k].abs().total_cmp(&lu[j][k].abs()))
            .unwrap_or(k);
        if lu[p][k].abs() <= 1e-14 * amax || !lu[p][k].is_finite() {
            return Err("matrix is singular to working precision".into());
        }
        lu.swap(p, k);
        perm.swap(p, k);
        let piv = lu[k][k];
        let tail: Vec<Z> = lu[k][k + 1..].to_vec();
        for row in lu.iter_mut().skip(k + 1) {
            let l = row[k] / piv;
            row[k] = l;
            for (x, &u) in row[k + 1..].iter_mut().zip(&tail) {
                *x -= l * u;
            }
        }
    }
    let solve = |rhs: &[Z], budget: &mut Budget<'_>| -> Result<Vec<Z>, String> {
        let mut y: Vec<Z> = perm.iter().map(|&p| rhs[p]).collect();
        for i in 0..n {
            if i % 64 == 0 {
                budget.poll()?;
            }
            for j in 0..i {
                y[i] = y[i] - lu[i][j] * y[j];
            }
        }
        for i in (0..n).rev() {
            if i % 64 == 0 {
                budget.poll()?;
            }
            for j in i + 1..n {
                y[i] = y[i] - lu[i][j] * y[j];
            }
            y[i] /= lu[i][i];
        }
        Ok(y)
    };
    let residual = |x: &[Z], budget: &mut Budget<'_>| -> Result<Vec<Z>, String> {
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            if i % 64 == 0 {
                budget.poll()?;
            }
            let mut r = b[i];
            for j in 0..n {
                r -= a[i][j] * x[j];
            }
            out.push(r);
        }
        Ok(out)
    };
    let mut x = solve(b, budget)?;
    for _ in 0..3 {
        let r = residual(&x, budget)?;
        let dx = solve(&r, budget)?;
        for (xi, d) in x.iter_mut().zip(dx) {
            *xi += d;
        }
    }
    let r = residual(&x, budget)?;
    if !x.iter().all(|z| z.re.is_finite() && z.im.is_finite())
        || norm(&r) > 1e-9 * (amax * norm(&x) + norm(b))
    {
        return Err("residual check failed".into());
    }
    Ok(x)
}

/// Waveform `x0 + e*sum_t Re(X_t e^{j th_t}) + e^2*sum 2 Re(xi_a e^{j m_a.th})`.
struct Wave {
    tones: usize,
    /// Angular frequency of each tone (rad/s), to delay the waveform in time.
    omega: Vec<f64>,
    /// Peak phasors of the first-order response, one per tone.
    first: Vec<Vec<Z>>,
    /// Second-order coefficients by harmonic vector (conjugates implied).
    second: Vec<(Vec<i32>, Vec<Z>)>,
}

impl Wave {
    fn point(&self, x0: &[f64], eps: f64, theta: &[f64], mos1_im3: bool) -> Vec<f64> {
        self.sample(x0.to_vec(), eps, theta, mos1_im3, false)
    }

    fn sample(
        &self,
        mut x: Vec<f64>,
        eps: f64,
        theta: &[f64],
        mos1_im3: bool,
        derivative: bool,
    ) -> Vec<f64> {
        for (t, phasor) in self.first.iter().enumerate() {
            let (s, c) = theta[t].sin_cos();
            let e = if derivative {
                if t != 0 {
                    continue;
                }
                jz(-s, c)
            } else {
                jz(c, s)
            };
            for (xi, p) in x.iter_mut().zip(phasor) {
                *xi += eps * (*p * e).re;
            }
        }
        for (m, xi) in &self.second {
            let angle: f64 = m.iter().zip(theta).map(|(&k, &t)| k as f64 * t).sum();
            let (s, c) = angle.sin_cos();
            let e = if derivative {
                scale(jz(-s, c), f64::from(m[0]))
            } else {
                jz(c, s)
            };
            // In the level-1 MOS IM3 load ngspice uses the first kernel
            // of tone 1 in its 2f1 slot. Our first vector is already a
            // peak phasor, twice the corresponding kernel coefficient.
            let (coeff, peak) = if mos1_im3 && m.as_slice() == [2, 0] {
                (&self.first[0], 1.)
            } else {
                (xi, 2.)
            };
            for (v, p) in x.iter_mut().zip(coeff) {
                *v += eps * eps * peak * (*p * e).re;
            }
        }
        x
    }
}

/// Fourier coefficient of `F` and `Q` along the waveform at harmonic vector
/// `m`, divided by `e^order` and extrapolated to `e = 0`.
type Forcing = (Vec<Z>, Vec<Z>);

struct Level {
    forcing: Vec<Forcing>,
    /// Largest excursion of the sampled residual from the phase offset.
    f_swing: Vec<f64>,
    q_swing: Vec<f64>,
}

fn ridders(r: &[f64]) -> (f64, f64) {
    let l = r.len();
    let mut t = vec![vec![0.0; l]; l];
    let (mut best, mut value) = (f64::INFINITY, r[l - 1]);
    for i in 0..l {
        t[i][0] = r[i];
        for j in 1..=i {
            let f = 4f64.powi(j as i32);
            t[i][j] = (f * t[i][j - 1] - t[i - 1][j - 1]) / (f - 1.0);
            let err = (t[i][j] - t[i][j - 1])
                .abs()
                .max((t[i][j] - t[i - 1][j - 1]).abs());
            if err <= best {
                best = err;
                value = t[i][j];
            }
        }
    }
    (value, best)
}

/// With IRB, SPICE uses a Taylor series in the voltage across the base
/// spreading resistor for distortion. The ordinary DC equations instead
/// control its conductance by the instantaneous junction currents.
struct Spread {
    b: usize,
    prime: usize,
    quadratic: f64,
    cubic: f64,
}

fn spread(c: &mut Circuit, bias: &[f64]) -> Result<Vec<Spread>, String> {
    let mut out = Vec::new();
    let tnom = c.options.get("tnom").copied().unwrap_or(27.);
    for d in &mut c.devices {
        let mp = &d.model.params;
        if !d.name.starts_with('q')
            || mp.get("level").copied().unwrap_or(1.) != 1.
            || mp.get("irb").copied().unwrap_or(0.) == 0.
            || mp.get("rb").copied().unwrap_or(0.) == 0.
            || d.internal == 0
        {
            continue;
        }
        let bp = d.nodes.len() - d.internal + usize::from(mp.get("rc").copied().unwrap_or(0.) > 0.);
        let mut v: Vec<_> = d.nodes.iter().map(|&n| bias[n]).collect();
        let base = v[bp];
        // Recover g(Ib) from the external-base diagonal. Adding the
        // two base currents cancels the current in the spreading resistor.
        let mut at = |dv: f64| -> Result<(f64, f64), String> {
            v[bp] = base + dv;
            let r = semi::evaluate_full(d, &v, c.temp, tnom)?;
            Ok((r.currents[1] + r.currents[bp], r.g[1][1]))
        };
        let (ib, g) = at(0.)?;
        let (il, gl) = at(-1e-5)?;
        let (ih, gh) = at(1e-5)?;
        if g <= 0. || il >= ib || ih <= ib || g == gl || g == gh {
            continue;
        }
        // Divided differences in physical base current. Using g=1/R
        // reduces the SPICE series to g' and g² g''/2.
        let dl = (g - gl) / (ib - il);
        let dh = (gh - g) / (ih - ib);
        let half_second = (dh - dl) / (ih - il);
        let quadratic = dl + half_second * (ib - il);
        out.push(Spread {
            b: d.nodes[1],
            prime: d.nodes[bp],
            quadratic,
            cubic: g * g * half_second,
        });
        let rb = d.params.get("area").copied().unwrap_or(1.)
            * d.params.get("m").copied().unwrap_or(1.)
            / g;
        let mp = &mut d.model.params;
        for name in ["irb", "trb", "trb1", "trb2", "trm1", "trm2"] {
            mp.remove(name);
        }
        mp.insert("rb".into(), rb);
        mp.insert("rbm".into(), rb);
    }
    Ok(out)
}

/// Device corrections and magnitudes of the terms in each equation row.
/// The latter set the roundoff estimates for F and Q.
struct Sampling {
    mos1: Option<(Circuit, Vec<Device>)>,
    /// Resistors whose current is evaluated directly in phasors.
    resistors: Vec<(usize, usize, f64)>,
    /// Voltage sources evaluated the same way: nodes and branch row.
    sources: Vec<(usize, usize, usize)>,
    mos1_bias_g: Vec<Vec<Vec<f64>>>,
    /// Transistors whose forward transport is delayed by excess phase.
    delayed: Vec<semi::phase::disto::Delayed>,
    spread: Vec<Spread>,
    f: Vec<f64>,
    /// Current terms without the projected MOS1 devices, whose DC current
    /// never enters a product extracted from the phase derivative.
    projected_f: Option<Vec<f64>>,
    q: Vec<f64>,
}

impl Sampling {
    fn current_scale(&self, order: i32) -> &[f64] {
        match &self.projected_f {
            Some(f) if order > 1 => f,
            _ => &self.f,
        }
    }
}

fn sampling(c: &Circuit, lin: &Linear, x0: &[f64], spread: Vec<Spread>) -> Sampling {
    let sum = |m: &[Vec<f64>]| -> Vec<f64> {
        m.iter()
            .map(|row| row.iter().zip(x0).map(|(a, x)| (a * x).abs()).sum())
            .collect()
    };
    let (mut f, q) = (sum(&lin.g), sum(&lin.c));
    for d in &c.devices {
        if d.name.starts_with('v') {
            if let Some(b) = d.branch {
                f[b] += d.value.abs();
            }
        } else if d.name.starts_with('i') {
            for &n in d.nodes.iter().take(2) {
                f[n] += d.value.abs();
            }
        }
    }
    Sampling {
        f,
        projected_f: None,
        q,
        spread,
        resistors: Vec::new(),
        sources: Vec::new(),
        mos1_bias_g: Vec::new(),
        mos1: None,
        delayed: Vec::new(),
    }
}

#[derive(Clone, Copy)]
enum Kind {
    /// The sequence is exactly zero.
    Exact,
    /// Every level is within rounding noise (zero only at large amplitude,
    /// where the noise cannot hide a real coefficient).
    Noise,
    /// Extrapolated value.
    Fit,
}

#[derive(Clone, Copy)]
struct Est {
    value: f64,
    /// Estimated error of `value`.
    total: f64,
    /// Largest level magnitude.
    scale: f64,
    /// Noise bound at the largest amplitude relative to the row's terms:
    /// the most a noise-limited coefficient can contribute at unit amplitude.
    hidden: f64,
    kind: Kind,
}

/// Extrapolate `seq` (levels with decreasing amplitude) to zero amplitude.
/// `noise` is the rounding noise expected at each level; the extrapolation
/// uses the prefix of levels with the smallest combined error.
fn estimate(seq: &[f64], noise: &[f64], hidden: f64) -> Est {
    let scale = seq.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let flat = |kind, total| Est {
        value: 0.0,
        total,
        scale,
        hidden,
        kind,
    };
    if scale == 0.0 {
        return flat(Kind::Exact, 0.0);
    }
    if seq.iter().zip(noise).all(|(r, n)| r.abs() <= 8.0 * n) {
        return flat(Kind::Noise, 8.0 * noise[0]);
    }
    let mut best = (0.0, f64::INFINITY, 2);
    for used in 2..=seq.len() {
        let (v, err) = ridders(&seq[..used]);
        // The tableau error already contains the noise actually present; the
        // a-priori estimate only guards against a lucky quiet sequence.
        let total = 3.0 * err + 0.05 * noise[used - 1];
        if total < best.1 {
            best = (v, total, used);
        }
    }
    // A second extrapolation from the levels shifted one step towards small
    // amplitude must agree: non-smooth behaviour at large amplitude (a kink
    // crossed by the larger levels) otherwise looks converged by accident.
    let (from, to) = if best.2 < seq.len() {
        (1, best.2 + 1)
    } else {
        (1, best.2)
    };
    if to - from >= 2 {
        let (alt, _) = ridders(&seq[from..to]);
        best.1 = best.1.max((best.0 - alt).abs());
    }
    Est {
        value: best.0,
        total: best.1,
        scale,
        hidden,
        kind: Kind::Fit,
    }
}

/// Final value of one real component, or `None` if it is not trustworthy.
/// `vmax` is the largest element of the same vector: an element is only
/// as accurate as it needs to be to matter next to the dominant ones.
fn settle(e: &Est, vmax: f64) -> Option<f64> {
    match e.kind {
        Kind::Exact => Some(0.0),
        // Noise hides at most `e.total` (the largest-amplitude noise bound):
        // negligible next to the dominant element, or next to the terms of
        // its own equation at unit amplitude.
        Kind::Noise => (e.total <= HIDDEN * vmax || e.hidden <= NEGLIGIBLE).then_some(0.0),
        Kind::Fit => {
            // Not converged enough for its importance: no verdict, in
            // particular not "zero".
            if e.total > ACCURACY * e.value.abs().max(RELEVANT * vmax) {
                None
            } else if e.value.abs() <= (4.0 * e.total).max(ZERO_FLOOR * e.scale) {
                Some(0.0)
            } else {
                Some(e.value)
            }
        }
    }
}

/// Fourier coefficients of `F` and `Q` on the phase grid shifted by `phase`
/// per tone, divided by `eps^order`, at one amplitude.
#[allow(clippy::too_many_arguments)]
fn level(
    sample: &Sampling,
    c: &Circuit,
    x0: &[f64],
    wave: &Wave,
    targets: &[(Vec<i32>, i32, bool)],
    eps: f64,
    phase: f64,
    budget: &mut Budget<'_>,
) -> Result<Level, String> {
    let n = x0.len();
    let points = GRID.pow(wave.tones as u32);
    let tau = std::f64::consts::TAU;
    let twiddle: Vec<Z> = (0..GRID)
        .map(|p| {
            let (s, c) = (tau * p as f64 / GRID as f64).sin_cos();
            jz(c, -s)
        })
        .collect();
    // exp(-j m.phase) per target
    let shift: Vec<Z> = targets
        .iter()
        .map(|(m, _, _)| {
            let a = phase * m.iter().map(|&k| k as f64).sum::<f64>();
            jz(a.cos(), -a.sin())
        })
        .collect();
    let mut acc: Vec<Forcing> = targets
        .iter()
        .map(|_| (vec![zero(); n], vec![zero(); n]))
        .collect();
    let mut f_swing = vec![0.0_f64; n];
    let mut q_swing = vec![0.0_f64; n];
    let mos1_im3 = wave.tones == 2 && !wave.second.is_empty();
    let mos1_derivative = !sample.mos1_bias_g.is_empty();
    let mos_rows = if mos1_derivative { n } else { 0 };
    let split = sample.mos1.as_ref().filter(|_| mos1_im3 || mos1_derivative);
    let ordinary = split.map_or(c, |(other, _)| other);
    // All targets have nonzero harmonic index. Subtract a constant before
    // projection so a large DC charge cannot swamp a small mixing product.
    let mut offset = None;
    for k in 0..points {
        budget.tick(
            c.devices
                .len()
                .saturating_mul(64)
                .saturating_add(n.saturating_mul(4))
                .saturating_add(64),
        )?;
        let idx: Vec<usize> = (0..wave.tones)
            .map(|t| (k / GRID.pow(t as u32)) % GRID)
            .collect();
        let theta: Vec<f64> = idx
            .iter()
            .map(|&i| phase + tau * i as f64 / GRID as f64)
            .collect();
        let point = wave.point(x0, eps, &theta, false);
        let (mut f, mut q) = system(ordinary, &point)?;
        semi::phase::disto::load(
            &sample.delayed,
            &point,
            |td| {
                let late: Vec<f64> = theta
                    .iter()
                    .zip(&wave.omega)
                    .map(|(t, w)| t - w * td)
                    .collect();
                wave.point(x0, eps, &late, false)
            },
            &mut f,
        );
        let mut mos_current = vec![0.0; mos_rows];
        let mut mos_derivative = vec![0.0; mos_rows];
        // Terms cancelled in each derivative, which set its rounding noise.
        let mut mos_terms = vec![0.0; mos_rows];
        if let Some((_, devices)) = split {
            let local = wave.point(x0, eps, &theta, mos1_im3);
            let tnom = c.options.get("tnom").copied().unwrap_or(27.);
            let slope =
                mos1_derivative.then(|| wave.sample(vec![0.0; n], eps, &theta, mos1_im3, true));
            for (index, d) in devices.iter().enumerate() {
                let v: Vec<_> = d.nodes.iter().map(|&i| local[i]).collect();
                if let Some(slope) = &slope {
                    let r = semi::evaluate_full(d, &v, c.temp, tnom)?;
                    for (j, &row) in d.nodes.iter().enumerate().filter(|(_, row)| **row != 0) {
                        mos_current[row] += r.currents[j];
                        q[row] += r.charges[j];
                        for (i, &col) in d.nodes.iter().enumerate() {
                            let (g, g0) = (r.g[j][i], sample.mos1_bias_g[index][j][i]);
                            mos_derivative[row] += (g - g0) * slope[col];
                            mos_terms[row] += (g.abs() + g0.abs()) * slope[col].abs();
                        }
                    }
                } else {
                    let r = semi::evaluate(d, &v, c.temp, tnom)?;
                    for (j, &row) in d.nodes.iter().enumerate().filter(|(_, row)| **row != 0) {
                        f[row] += r.currents[j];
                        q[row] += r.charges[j];
                    }
                }
            }
        }
        for s in &sample.spread {
            let dv = (point[s.b] - x0[s.b]) - (point[s.prime] - x0[s.prime]);
            let i = dv * dv * (s.quadratic + s.cubic * dv);
            if s.b != 0 {
                f[s.b] += i;
            }
            f[s.prime] -= i;
        }
        for ((acc_t, (m, order, _)), sh) in acc.iter_mut().zip(targets).zip(&shift) {
            let p: i64 = m.iter().zip(&idx).map(|(&a, &b)| a as i64 * b as i64).sum();
            let (f0, q0, mos0) =
                offset.get_or_insert_with(|| (f.clone(), q.clone(), mos_current.clone()));
            let w = twiddle[p.rem_euclid(GRID as i64) as usize] * *sh;
            for i in 0..n {
                let mut current = jz(f[i] - f0[i], 0.0);
                let mut excursion = current.re.abs();
                if mos1_derivative {
                    if *order == 1 {
                        current.re += mos_current[i] - mos0[i];
                        excursion = current.re.abs();
                    } else {
                        // The nonlinear current's Fourier coefficient follows
                        // from its phase derivative by division by j*m[0].
                        let harmonic = f64::from(m[0]);
                        current.im = -mos_derivative[i] / harmonic;
                        excursion += mos_terms[i] / harmonic.abs();
                    }
                }
                acc_t.0[i] += w * current;
                let charge = q[i] - q0[i];
                acc_t.1[i] += w * jz(charge, 0.0);
                f_swing[i] = f_swing[i].max(excursion);
                q_swing[i] = q_swing[i].max(charge.abs());
            }
        }
    }
    for (acc_t, (_, order, _)) in acc.iter_mut().zip(targets) {
        let s = 1.0 / (points as f64 * eps.powi(*order));
        for v in acc_t.0.iter_mut().chain(acc_t.1.iter_mut()) {
            *v = scale(*v, s);
        }
    }
    // These elements are linear, so only the fundamental sees them
    // (Fourier factor 1/2 of the peak phasor). Their current must take part in
    // the acceptance tests: where it cancels a device current, the error that
    // matters is that of the remaining KCL sum.
    for ((f, _), (tones, order, _)) in acc.iter_mut().zip(targets) {
        if *order != 1 {
            continue;
        }
        let x = &wave.first[tones.iter().position(|&n| n == 1).ok_or("missing tone")?];
        for &(p, n, g) in &sample.resistors {
            let i = scale(x[p] - x[n], 0.5 * g);
            if p != 0 {
                f[p] += i;
            }
            if n != 0 {
                f[n] -= i;
            }
        }
        for &(p, n, branch) in &sample.sources {
            let i = scale(x[branch], 0.5);
            if p != 0 {
                f[p] += i;
            }
            if n != 0 {
                f[n] -= i;
            }
            f[branch] += scale(x[p] - x[n], 0.5);
        }
    }
    Ok(Level {
        forcing: acc,
        f_swing,
        q_swing,
    })
}

/// Whether two grids agree (to the extraction accuracy plus the rounding
/// noise of the first level) on every target.
fn agree(
    a: &Level,
    b: &Level,
    targets: &[(Vec<i32>, i32, bool)],
    sample: &Sampling,
    eps: f64,
) -> bool {
    a.forcing
        .iter()
        .zip(&b.forcing)
        .zip(targets)
        .all(|((x, y), (_, order, _))| {
            [
                (
                    &x.0,
                    &y.0,
                    sample.current_scale(*order),
                    &a.f_swing,
                    &b.f_swing,
                ),
                (&x.1, &y.1, &sample.q[..], &a.q_swing, &b.q_swing),
            ]
            .into_iter()
            .all(|(u, v, dc, swing_a, swing_b)| {
                let vmax = u.iter().fold(0.0_f64, |m, z| m.max(z.abs()));
                u.iter().zip(v).enumerate().all(|(i, (p, q))| {
                    let size = dc[i] + swing_a[i].max(swing_b[i]);
                    let nz = 32.0 * f64::EPSILON * size * eps.powi(-*order);
                    (*p - *q).abs() <= ACCURACY * RELEVANT * vmax + nz
                })
            })
        })
}

fn extract(
    c: &Circuit,
    x0: &[f64],
    sample: &Sampling,
    wave: &Wave,
    targets: &[(Vec<i32>, i32, bool)],
    budget: &mut Budget<'_>,
) -> Result<Vec<Forcing>, String> {
    let n = x0.len();
    let nodes = c.nodes.len();
    // Filter states include derivatives with units V/s, V/s^2, etc.
    // Only physical voltages belong in the extraction swing.
    let mut filter_state = vec![false; n];
    for a in c.devices.iter().filter_map(|d| d.analog.as_ref()) {
        for &j in a.state_rows() {
            filter_state[j] = true;
        }
    }
    let swing = |range: std::ops::Range<usize>| {
        range
            .filter(|&i| !filter_state[i])
            .map(|i| wave.first.iter().map(|p| p[i].abs()).sum::<f64>())
            .fold(0.0, f64::max)
    };
    let mut ymax = swing(1..nodes);
    if ymax == 0.0 {
        ymax = swing(1..n);
    }
    if !ymax.is_finite() {
        return Err("Distortion: the first-order response is not finite".into());
    }
    if ymax == 0.0 {
        return Ok(targets
            .iter()
            .map(|_| (vec![zero(); n], vec![zero(); n]))
            .collect());
    }
    let sample_grid = |eps, phase, budget: &mut Budget<'_>| {
        level(sample, c, x0, wave, targets, eps, phase, budget)
    };
    // The first kernel in the level-1 MOS IM3 waveform grows as e^2 with a
    // first-order phasor, so at low gain it outruns the swing of order one.
    // (Filter states never reach the MOS terminals.)
    let kernel = if wave.tones == 2 && !wave.second.is_empty() && !sample.mos1_bias_g.is_empty() {
        wave.first[0][1..nodes]
            .iter()
            .fold(0.0_f64, |m, z| m.max(z.abs()))
    } else {
        0.0
    };
    for swing_v in SWING {
        let mut eps0 = swing_v / ymax;
        if kernel > 0.0 {
            eps0 = eps0.min((swing_v / kernel).sqrt());
        }
        if !eps0.is_finite() || eps0 <= 0.0 {
            return Err("Distortion: invalid extraction amplitude".into());
        }
        // levels[l][t] = (F coefficients, Q coefficients) / e^order
        let mut levels = Vec::with_capacity(LEVELS);
        levels.push(sample_grid(eps0, 0.0, budget)?);
        // The same amplitude on a grid shifted by half a step: a smooth
        // function gives the same Fourier coefficients, a kink or switching
        // threshold inside the swing does not (and can fake convergence).
        let shifted = sample_grid(eps0, std::f64::consts::PI / GRID as f64, budget)?;
        if !agree(&levels[0], &shifted, targets, sample, eps0) {
            continue;
        }
        // Do the remaining halvings only after the alias check succeeds.
        for l in 1..LEVELS {
            let eps = eps0 / (1u64 << l) as f64;
            levels.push(sample_grid(eps, 0.0, budget)?);
        }
        let mut result = Vec::with_capacity(targets.len());
        let mut accepted = true;
        'targets: for (t, (_, order, strict)) in targets.iter().enumerate() {
            let mut out = (vec![zero(); n], vec![zero(); n]);
            for (which, dest) in [&mut out.0, &mut out.1].into_iter().enumerate() {
                let mut ests: Vec<[Est; 2]> = Vec::with_capacity(n);
                for i in 0..n {
                    let nz: Vec<f64> = levels
                        .iter()
                        .enumerate()
                        .map(|(l, level)| {
                            // Even a row with zero DC bias incurs rounding
                            // when its varying terms are projected.
                            let size = if which == 0 {
                                sample.current_scale(*order)[i] + level.f_swing[i]
                            } else {
                                sample.q[i] + level.q_swing[i]
                            };
                            4.0 * f64::EPSILON * size * (eps0 / (1u64 << l) as f64).powi(-*order)
                        })
                        .collect();
                    let mut pair = [None; 2];
                    for (part, slot) in pair.iter_mut().enumerate() {
                        let seq: Vec<f64> = levels
                            .iter()
                            .map(|lv| {
                                let z = if which == 0 {
                                    lv.forcing[t].0[i]
                                } else {
                                    lv.forcing[t].1[i]
                                };
                                if part == 0 {
                                    z.re
                                } else {
                                    z.im
                                }
                            })
                            .collect();
                        if seq.iter().any(|v| !v.is_finite()) {
                            return Err("Distortion: non-finite device response".into());
                        }
                        *slot = Some(estimate(
                            &seq,
                            &nz,
                            32.0 * f64::EPSILON * eps0.powi(-*order),
                        ));
                    }
                    ests.push([pair[0].ok_or("internal")?, pair[1].ok_or("internal")?]);
                }
                if !*strict {
                    // Diagnostic target: the best extrapolation, no verdict.
                    for (d, e) in dest.iter_mut().zip(&ests) {
                        *d = jz(e[0].value, e[1].value);
                    }
                    continue;
                }
                let vmax = ests
                    .iter()
                    .map(|e| e[0].value.hypot(e[1].value))
                    .fold(0.0, f64::max);
                for (d, e) in dest.iter_mut().zip(&ests) {
                    match (settle(&e[0], vmax), settle(&e[1], vmax)) {
                        (Some(re), Some(im)) => *d = jz(re, im),
                        _ => {
                            accepted = false;
                            break 'targets;
                        }
                    }
                }
            }
            result.push(out);
        }
        if accepted {
            // The internal state and voltage-output equations of each linear
            // filter are homogeneous at the fundamental. Restore only the
            // terminal KCL contribution of its peak phasor (Fourier factor 1/2).
            // Higher-order forcing from these blocks is exactly zero.
            for ((f, q), (tones, order, _)) in result.iter_mut().zip(targets) {
                if *order != 1 {
                    continue;
                }
                let x = &wave.first[tones.iter().position(|&n| n == 1).ok_or("missing tone")?];
                for d in &c.devices {
                    let Some(a) = d.analog.as_ref().filter(|a| a.linear_dynamic()) else {
                        continue;
                    };
                    let (i, charge) = if let Some(j) = d.branch {
                        (x[j], zero())
                    } else {
                        a.ac_terms(x0)
                            .into_iter()
                            .fold((zero(), zero()), |(i, q), (j, g, c)| {
                                (i + scale(x[j], g), q + scale(x[j], c))
                            })
                    };
                    for (j, s) in [(d.nodes[0], 0.5), (d.nodes[1], -0.5)] {
                        if j != 0 {
                            f[j] += scale(i, s);
                            q[j] += scale(charge, s);
                        }
                    }
                }
            }
            return Ok(result);
        }
    }
    Err("Distortion: the circuit equations are not smooth enough near the operating point to extract Taylor coefficients (check switches, limiting and behavioural sources)".into())
}

/// Solve `(G + j w C) xi = -(F + j w Q)` for the harmonic at `f` Hz.
fn respond(
    c: &Circuit,
    lin: &Linear,
    f: f64,
    forcing: &Forcing,
    budget: &mut Budget<'_>,
) -> Result<Vec<Z>, String> {
    budget.tick(cube(c.size()))?;
    let w = std::f64::consts::TAU * f;
    let mut rhs: Vec<Z> = forcing
        .0
        .iter()
        .zip(&forcing.1)
        .map(|(&a, &q)| zero() - (a + jz(0.0, w) * q))
        .collect();
    rhs[0] = zero();
    if rhs.iter().all(|z| z.re == 0.0 && z.im == 0.0) {
        return Ok(vec![zero(); rhs.len()]);
    }
    let y = try_ac_matrix(lin, f, budget)?;
    let x = dense(&y, &rhs, budget)
        .map_err(|e| budget.numerical(format!("Distortion at {f:.6e} Hz: {e}")))?;
    if x.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return Err(format!("Distortion at {f:.6e} Hz: non-finite response"));
    }
    Ok(x)
}

/// First-order peak phasor of one tone.
fn fundamental(
    c: &Circuit,
    lin: &Linear,
    f: f64,
    rhs: &[Z],
    budget: &mut Budget<'_>,
) -> Result<Vec<Z>, String> {
    budget.tick(cube(c.size()))?;
    let y = try_ac_matrix(lin, f, budget)?;
    dense(&y, rhs, budget).map_err(|e| budget.numerical(format!("Distortion at {f:.6e} Hz: {e}")))
}

/// The sampled first-order forcing must reproduce the source excitation.
fn check_first_order(f: f64, forcing: &Forcing, rhs: &[Z]) -> Result<(), String> {
    let w = std::f64::consts::TAU * f;
    let parts: Vec<(Z, f64)> = forcing
        .0
        .iter()
        .zip(&forcing.1)
        .zip(rhs)
        .map(|((&a, &q), &r)| {
            let half = scale(r, 0.5);
            let res = a + jz(0.0, w) * q - half;
            (res, a.abs() + w * q.abs() + half.abs())
        })
        .collect();
    let global = parts.iter().fold(0.0_f64, |m, p| m.max(p.1));
    if parts
        .iter()
        .any(|(res, mag)| res.abs() > 1e-3 * mag + 1e-6 * global)
    {
        return Err(
            "Distortion: the circuit equations disagree with the small-signal matrix at the operating point"
                .into(),
        );
    }
    Ok(())
}

/// Peak phasor of the physical component at `f` from its `exp(j w t)` coefficient.
fn peak(xi: &[Z], f: f64, tiny: f64) -> Vec<Z> {
    xi.iter()
        .map(|&z| {
            if f.abs() <= tiny {
                jz(2.0 * z.re, 0.0)
            } else if f > 0.0 {
                scale(z, 2.0)
            } else {
                scale(z.conj(), 2.0)
            }
        })
        .collect()
}

fn excitation(c: &Circuit, tone: usize) -> Result<Vec<Z>, String> {
    let n = c.size();
    let (mut re, mut im) = (vec![0.0; n], vec![0.0; n]);
    let mut any = false;
    for d in &c.devices {
        if !d.name.starts_with(['v', 'i']) {
            continue;
        }
        let (a, deg) = d.source.distortion[tone];
        if !a.is_finite() || !deg.is_finite() {
            return Err(format!(
                "Source {} has a non-finite DISTOF{} value",
                d.name,
                tone + 1
            ));
        }
        if a == 0.0 {
            continue;
        }
        if d.nodes.len() < 2 || (d.name.starts_with('v') && d.branch.is_none()) {
            return Err(format!("Source {} is malformed", d.name));
        }
        any = true;
        let (s, co) = deg.to_radians().sin_cos();
        drive(d, &mut re, a * co);
        drive(d, &mut im, a * s);
    }
    if !any {
        return Err(if tone == 0 {
            "No source has a DISTOF1 distortion input".into()
        } else {
            "No source with f2 distortion input (DISTOF2)".into()
        });
    }
    Ok(re.into_iter().zip(im).map(|(a, b)| jz(a, b)).collect())
}

fn signal_names(c: &Circuit) -> Result<Vec<(String, usize, usize, &'static str)>, String> {
    let mut names: Vec<String> = Vec::new();
    if c.save.is_empty() || c.save.iter().any(|s| s == "all") {
        names.extend(
            c.nodes
                .iter()
                .skip(1)
                .filter(|n| !n.is_empty())
                .map(|n| format!("v({n})")),
        );
        names.extend(
            c.devices
                .iter()
                .filter(|d| d.branch.is_some())
                .map(|d| format!("i({})", d.name)),
        );
    }
    for s in &c.save {
        if s != "all" && !names.contains(s) {
            names.push(s.clone());
        }
    }
    names
        .into_iter()
        .map(|name| {
            if name.starts_with('@') {
                return Err(format!(
                    "Distortion analysis cannot save device quantity {name}"
                ));
            }
            let (i, j) = output(c, &name)?;
            let unit = if name.starts_with('v') { "V" } else { "A" };
            Ok((name, i, j, unit))
        })
        .collect()
}

pub(crate) fn run(
    c: &Circuit,
    args: &[String],
    budget: &mut Budget<'_>,
) -> Result<Vec<Plot>, String> {
    if !(4..=5).contains(&args.len()) {
        return Err("Expected `dec|oct|lin <points> <fstart> <fstop> [<f2/f1>]`".into());
    }
    let grid = frequency_grid(&args[..4], c.limits)?;
    let ratio = match args.get(4) {
        Some(r) => {
            let v = number(r)?;
            if !v.is_finite() || v <= 0.0 || v == 1.0 {
                return Err("The f2/f1 ratio must be positive and different from 1".into());
            }
            Some(v)
        }
        None => None,
    };
    let signals = signal_names(c)?;
    let titles: &[&str] = if ratio.is_some() {
        &[
            "Distortion - IM: f1+f2",
            "Distortion - IM: f1-f2",
            "Distortion - IM: 2f1-f2",
        ]
    } else {
        &["Distortion - 2nd harmonic", "Distortion - 3rd harmonic"]
    };
    let columns = 2 * signals.len();
    budget.output(
        (columns + 1)
            .saturating_mul(grid.len())
            .saturating_mul(titles.len()),
    )?;
    let rhs1 = excitation(c, 0)?;
    let rhs2 = match ratio {
        Some(_) => Some(excitation(c, 1)?),
        None => None,
    };
    let bias = solve(c, budget)?;
    let mut local = c.clone();
    let spread = spread(&mut local, &bias)?;
    crate::analog::distortion(&mut local);
    let lin = linearize_ac(&local, &bias)?;
    let mos1 = |d: &Device| {
        d.name.starts_with('m')
            && matches!(d.model.kind.as_str(), "nmos" | "pmos")
            && d.model.params.get("level").copied().unwrap_or(1.) == 1.
    };
    let any_mos1 = c.devices.iter().any(mos1);
    let ac_override = c
        .devices
        .iter()
        .any(|d| passive::ac_conductance(c, d).is_some());
    // Large AC load resistance can make the drain swing exhaust the
    // sampling range while the gate swing barely changes the DC
    // channel current. Project the nonlinear phase derivative to
    // retain small current changes in that case. The DC current of every other
    // resistor would hide them in the same way, so extract those directly too.
    let project = ac_override && any_mos1;
    // An AC-overridden resistor has only a linear incremental current.
    // Extract it directly at the fundamental, keeping its DC drop out of
    // the sampled residual and its AC conductance out of the noise estimate.
    let mut resistors = Vec::new();
    for (d, original) in local.devices.iter_mut().zip(&c.devices) {
        let g = match passive::ac_conductance(c, original) {
            Some(g) => g.recip().recip(),
            None if project && d.name.starts_with('r') => d.value.recip(),
            None => continue,
        };
        resistors.push((d.nodes[0], d.nodes[1], g));
        d.value = f64::INFINITY;
    }
    let c = &local;
    let mut sample = if resistors.is_empty() {
        sampling(c, &lin, &bias, spread)
    } else {
        sampling(c, &linearize(c, &bias)?, &bias, spread)
    };
    sample.resistors = resistors;
    let nominal = c.options.get("tnom").copied().unwrap_or(27.);
    sample.delayed = semi::phase::disto::prepare(&c.devices, &bias, c.temp, nominal)?;
    if (ratio.is_some() || project) && any_mos1 {
        // A MOS contributes no branch-current unknowns. Keeping all
        // nodes preserves the numbering in this reduced device list.
        let mut other = c.clone();
        let (devices, rest): (Vec<_>, Vec<_>) = other.devices.into_iter().partition(mos1);
        other.devices = rest;
        if project {
            // A constant current has no harmonics, only rounding noise.
            other
                .devices
                .retain(|d| !d.name.starts_with('i') || d.analog.is_some());
            // The DC branch current of a source in series with a MOS would
            // hide its products too. Grounding both terminals keeps the
            // branch unknown for controlled sources that read it.
            for d in &mut other.devices {
                if let (true, None, Some(branch)) = (d.name.starts_with('v'), &d.analog, d.branch) {
                    sample.sources.push((d.nodes[0], d.nodes[1], branch));
                    d.nodes[..2].fill(0);
                }
            }
            for d in &devices {
                let v: Vec<_> = d.nodes.iter().map(|&i| bias[i]).collect();
                sample
                    .mos1_bias_g
                    .push(semi::evaluate_full(d, &v, c.temp, nominal)?.g);
            }
            sample.projected_f =
                Some(sampling(&other, &linearize(&other, &bias)?, &bias, Vec::new()).f);
        }
        sample.mos1 = Some((other, devices));
    }
    let mut plots: Vec<Plot> = titles
        .iter()
        .map(|t| Plot {
            name: (*t).into(),
            axis: "Hz".into(),
            x: Vec::new(),
            traces: signals
                .iter()
                .flat_map(|(name, _, _, unit)| {
                    [
                        Trace {
                            name: name.clone(),
                            unit: (*unit).into(),
                            values: Vec::new(),
                        },
                        Trace {
                            name: format!("phase({name})"),
                            unit: "deg".into(),
                            values: Vec::new(),
                        },
                    ]
                })
                .collect(),
        })
        .collect();
    let f2 = ratio.map(|r| r * grid[0]);
    for &f1 in &grid {
        budget.tick(1)?;
        let tiny = 1e-12 * f1.max(f2.unwrap_or(0.0));
        let results: Vec<(Vec<Z>, f64)> = match (f2, &rhs2) {
            (Some(f2), Some(rhs2)) => {
                two_tone(c, &lin, &bias, &sample, f1, f2, &rhs1, rhs2, budget)?
            }
            _ => one_tone(c, &lin, &bias, &sample, f1, &rhs1, budget)?,
        };
        for (plot, (xi, f)) in plots.iter_mut().zip(&results) {
            let p = peak(xi, *f, tiny);
            plot.x.push(f1);
            for (k, (_, i, j, _)) in signals.iter().enumerate() {
                let z = p[*i] - p[*j];
                if !z.re.is_finite() || !z.im.is_finite() {
                    return Err("Distortion produced a non-finite value".into());
                }
                plot.traces[2 * k].values.push(z.abs());
                plot.traces[2 * k + 1].values.push(z.arg().to_degrees());
            }
        }
    }
    Ok(plots)
}

fn one_tone(
    c: &Circuit,
    lin: &Linear,
    x0: &[f64],
    sample: &Sampling,
    f1: f64,
    rhs: &[Z],
    budget: &mut Budget<'_>,
) -> Result<Vec<(Vec<Z>, f64)>, String> {
    let x1 = fundamental(c, lin, f1, rhs, budget)?;
    let wave = Wave {
        tones: 1,
        omega: vec![std::f64::consts::TAU * f1],
        first: vec![x1.clone()],
        second: Vec::new(),
    };
    let t2 = extract(
        c,
        x0,
        sample,
        &wave,
        &[(vec![1], 1, true), (vec![2], 2, true)],
        budget,
    )?;
    check_first_order(f1, &t2[0], rhs)?;
    let xi2 = respond(c, lin, 2.0 * f1, &t2[1], budget)?;
    let wave3 = Wave {
        tones: 1,
        omega: vec![std::f64::consts::TAU * f1],
        first: vec![x1],
        second: vec![(vec![2], xi2.clone())],
    };
    let t3 = extract(c, x0, sample, &wave3, &[(vec![3], 3, true)], budget)?;
    let xi3 = respond(c, lin, 3.0 * f1, &t3[0], budget)?;
    Ok(vec![(xi2, 2.0 * f1), (xi3, 3.0 * f1)])
}

#[allow(clippy::too_many_arguments)]
fn two_tone(
    c: &Circuit,
    lin: &Linear,
    x0: &[f64],
    sample: &Sampling,
    f1: f64,
    f2: f64,
    rhs1: &[Z],
    rhs2: &[Z],
    budget: &mut Budget<'_>,
) -> Result<Vec<(Vec<Z>, f64)>, String> {
    let x1 = fundamental(c, lin, f1, rhs1, budget)?;
    let x2 = fundamental(c, lin, f2, rhs2, budget)?;
    let wave = Wave {
        tones: 2,
        omega: vec![std::f64::consts::TAU * f1, std::f64::consts::TAU * f2],
        first: vec![x1.clone(), x2.clone()],
        second: Vec::new(),
    };
    let t2 = extract(
        c,
        x0,
        sample,
        &wave,
        &[
            (vec![1, 0], 1, true),
            (vec![0, 1], 1, true),
            (vec![1, 1], 2, true),
            (vec![1, -1], 2, true),
            (vec![2, 0], 2, true),
        ],
        budget,
    )?;
    check_first_order(f1, &t2[0], rhs1)?;
    check_first_order(f2, &t2[1], rhs2)?;
    let sum = respond(c, lin, f1 + f2, &t2[2], budget)?;
    let diff = respond(c, lin, f1 - f2, &t2[3], budget)?;
    let twice = respond(c, lin, 2.0 * f1, &t2[4], budget)?;
    let wave3 = Wave {
        tones: 2,
        omega: vec![std::f64::consts::TAU * f1, std::f64::consts::TAU * f2],
        first: vec![x1, x2],
        second: vec![(vec![2, 0], twice), (vec![1, -1], diff.clone())],
    };
    let t3 = extract(c, x0, sample, &wave3, &[(vec![2, -1], 3, true)], budget)?;
    let third = respond(c, lin, 2.0 * f1 - f2, &t3[0], budget)?;
    Ok(vec![
        (sum, f1 + f2),
        (diff, f1 - f2),
        (third, 2.0 * f1 - f2),
    ])
}

#[cfg(test)]
mod tests;
