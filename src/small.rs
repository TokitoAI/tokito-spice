//! Small-signal analyses on the DC linearization: `.tf`, `.noise` and `.sens`.
//!
//! Every analysis starts from the unperturbed operating point and the
//! Jacobian pair `G + jwC` from `linearize`, so nonlinear
//! devices are represented only through their bias-point derivatives.
//!
//! * `.tf` solves `G x = b` twice: once for the unit stimulus on the input
//!   source (gain and input impedance) and once for a unit probe at the
//!   output (output impedance).
//! * `.noise` solves the AC system once for the gain from the input source
//!   and once for the transposed (adjoint) system driven at the output, so the
//!   transfer from every noise current source to the output is read from a
//!   single vector. Thermal (resistors) and bias dependent (semiconductor
//!   shot) sources are integrated one by one with the power-law rule used by
//!   the reference simulator, which keeps strongly sloped spectra accurate.
//! * `.sens` differentiates the solved system. With `F(x, p) = 0` the DC
//!   partials are `-y^T dF/dp` with `J^T y = e_out`. The AC partials are
//!   `y^T (db/dp - dY/dp X)` with `Y^T y = e_out`, where `dY/dp` is a central
//!   difference along the parameter and bias shift `dx0/dp`. Diode series
//!   resistance uses the exact contact derivative and a bias-only difference.
use super::*;
use matrix::Z;

pub(crate) const BOLTZMANN: f64 = 1.380649e-23;
#[cfg(test)]
const KELVIN: f64 = 273.15;
const MAX_POINTS: usize = 1_000_000;
const MAX_PARAMETERS: usize = 4096;
const MAX_AC_WORKSET: usize = 2_000_000;
const MIN_LOG: f64 = 1e-38;
const MIN_GAIN: f64 = 1e-20;
const OPEN_CIRCUIT: f64 = 1e20;
const FLAT_SLOPE: f64 = 1e-10;

pub(crate) fn run(c: &Circuit, args: &[String], b: &mut Budget<'_>) -> Result<Vec<Plot>, String> {
    let (command, rest) = args.split_first().ok_or("Missing small-signal analysis")?;
    b.tick(1)?;
    match command.to_ascii_lowercase().as_str() {
        ".tf" => transfer(c, rest, b),
        ".noise" => noise(c, rest, b),
        ".sens" => sensitivity(c, rest, b),
        other => Err(format!("Unsupported small-signal analysis {other}")),
    }
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

struct Probe {
    spec: String,
    plus: usize,
    minus: usize,
    voltage: bool,
}

fn probe(c: &Circuit, spec: &str, current_allowed: bool) -> Result<Probe, String> {
    let spec: String = spec
        .chars()
        .filter(|ch| !ch.is_whitespace())
        .collect::<String>()
        .to_ascii_lowercase();
    let voltage = spec.starts_with("v(");
    let current = current_allowed && spec.starts_with("i(");
    if !(voltage || current) {
        return Err(if current_allowed {
            format!("Expected an output v(node[,ref]) or i(vsource), got `{spec}`")
        } else {
            format!("Expected a node voltage output v(node[,ref]), got `{spec}`")
        });
    }
    let (plus, minus) = output(c, &spec)?;
    if plus == minus {
        return Err(format!("Output {spec} has identical terminals"));
    }
    Ok(Probe {
        spec,
        plus,
        minus,
        voltage,
    })
}

fn source<'a>(c: &'a Circuit, name: &str) -> Result<&'a Device, String> {
    let name = name.trim().to_ascii_lowercase();
    let d = c.device(&name)?;
    if d.name.starts_with(['v', 'i']) {
        Ok(d)
    } else {
        Err(format!(
            "{name} is not an independent voltage or current source"
        ))
    }
}

fn dense_cost(c: &Circuit, solves: usize) -> usize {
    c.size()
        .saturating_pow(3)
        .saturating_mul(solves)
        .saturating_add(c.devices.len())
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn finite_all(v: &[f64], what: &str) -> Result<(), String> {
    if v.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(format!("Non-finite {what}"))
    }
}

/// Linearization with the dimensions every analysis below relies on.
fn linear(c: &Circuit, x: &[f64]) -> Result<Linear, String> {
    checked(c, x, linearize(c, x)?)
}

/// Like `linear` for the AC analyses: resistors with `ac=` use it.
fn linear_ac(c: &Circuit, x: &[f64]) -> Result<Linear, String> {
    checked(c, x, linearize_ac(c, x)?)
}

fn checked(c: &Circuit, x: &[f64], l: Linear) -> Result<Linear, String> {
    let size = c.size();
    let square = |m: &Vec<Vec<f64>>| m.len() == size && m.iter().all(|row| row.len() == size);
    if x.len() != size || !square(&l.g) || !square(&l.c) {
        return Err("Linearization has the wrong dimension".into());
    }
    let finite =
        l.g.iter()
            .chain(&l.c)
            .all(|row| row.iter().all(|v| v.is_finite()));
    if !finite {
        return Err("Non-finite small-signal matrix".into());
    }
    Ok(l)
}

/// Unit excitation of the input source as a real vector without the ground
/// entry, which is pinned by the identity row.
fn unit_drive(d: &Device, size: usize) -> Vec<f64> {
    let mut rhs = vec![0.; size];
    drive(d, &mut rhs, 1.);
    rhs[0] = 0.;
    rhs
}

fn unit_probe(size: usize, plus: usize, minus: usize) -> Vec<f64> {
    let mut e = vec![0.; size];
    e[plus] += 1.;
    e[minus] -= 1.;
    e[0] = 0.;
    e
}

fn complex_vec(v: &[f64]) -> Vec<Z> {
    v.iter().map(|&x| Z::new(x, 0.)).collect()
}

fn count(text: &str, what: &str, min: usize, limits: Limits) -> Result<usize, String> {
    let n: usize = text
        .parse()
        .map_err(|_| format!("Expected an integer {what}, got `{text}`"))?;
    if n < min {
        return Err(format!("{what} must be at least {min}"));
    }
    if limits.exceeds(n, MAX_POINTS) {
        return Err(format!("{what} must be between {min} and {MAX_POINTS}"));
    }
    Ok(n)
}

/// `n` points of `f`, refusing a size the allocator cannot supply instead of aborting.
fn grid_points(n: usize, f: impl FnMut(usize) -> f64) -> Result<Vec<f64>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| format!("Not enough memory for {n} frequency points"))?;
    out.extend((0..n).map(f));
    Ok(out)
}

fn single_plot(name: &str, traces: Vec<(String, &str, f64)>) -> Plot {
    Plot {
        name: name.into(),
        axis: name.into(),
        x: vec![0.],
        traces: traces
            .into_iter()
            .map(|(name, unit, v)| Trace {
                name,
                unit: unit.into(),
                values: vec![v],
            })
            .collect(),
    }
}

// ---------------------------------------------------------------------------
// .tf
// ---------------------------------------------------------------------------

fn transfer(c: &Circuit, args: &[String], b: &mut Budget<'_>) -> Result<Vec<Plot>, String> {
    let [out, src] = args else {
        return Err("Expected .tf v(<out>[,<ref>])|i(<vsource>) <input source>".into());
    };
    let out = probe(c, out, true)?;
    let input = source(c, src)?;
    let size = c.size();
    let x0 = solve(c, b)?;
    let stamps = (sparse::selected(c))
        .then(|| sparse_linearize(c, &x0))
        .transpose()?;
    let lu = if stamps.is_none() {
        b.tick(dense_cost(c, 2))?;
        Some(matrix::Lu::factor_in(&linear(c, &x0)?.g, b).map_err(|e| b.numerical(e))?)
    } else {
        None
    };
    let solve_port = |rhs: Vec<f64>, b: &mut Budget<'_>| {
        if let Some(s) = &stamps {
            sparse::solve(
                s.newton_rows(0., b)?,
                rhs,
                b,
                sparse::Pivot::from_circuit(c),
            )
        } else {
            Ok(lu
                .as_ref()
                .ok_or("Missing transfer matrix")?
                .solve_in(&rhs, b)?
                .0)
        }
    };
    let x = solve_port(unit_drive(input, size), b).map_err(|e| b.numerical(e))?;
    let gain = x[out.plus] - x[out.minus];
    let series = |current: f64| {
        if current.abs() < MIN_GAIN {
            OPEN_CIRCUIT
        } else {
            -1. / current
        }
    };
    let input_resistance = match input.branch {
        Some(branch) => series(x[branch]),
        None => x[input.nodes[1]] - x[input.nodes[0]],
    };
    let same_source = !out.voltage && input.branch == Some(out.plus);
    let output_resistance = if same_source {
        input_resistance
    } else {
        let mut rhs = vec![0.; size];
        if out.voltage {
            rhs[out.plus] -= 1.;
            rhs[out.minus] += 1.;
        } else {
            rhs[out.plus] += 1.;
        }
        rhs[0] = 0.;
        let y = solve_port(rhs, b).map_err(|e| b.numerical(e))?;
        if out.voltage {
            y[out.minus] - y[out.plus]
        } else {
            series(y[out.plus])
        }
    };
    let values = [gain, input_resistance, output_resistance];
    finite_all(&values, "transfer function result")?;
    let output_name = if out.voltage {
        format!("v(output_impedance_at_{})", out.spec)
    } else {
        format!(
            "v({}#output_impedance)",
            branch_owner(c, out.plus, &input.name)
        )
    };
    b.output(4)?;
    Ok(vec![single_plot(
        "Transfer Function",
        vec![
            ("v(transfer_function)".into(), "", gain),
            (
                format!("v({}#input_impedance)", input.name),
                "Ohms",
                input_resistance,
            ),
            (output_name, "Ohms", output_resistance),
        ],
    )])
}

/// Name of the branch device behind an `i(...)` probe.
fn branch_owner(c: &Circuit, branch: usize, fallback: &str) -> String {
    c.devices
        .iter()
        .find(|d| d.branch == Some(branch))
        .map_or_else(|| fallback.to_string(), |d| d.name.clone())
}

// ---------------------------------------------------------------------------
// .noise
// ---------------------------------------------------------------------------

/// A resistor's two-terminal thermal source or a correlated device source.
pub(super) struct Generator {
    device: usize,
    spectrum: Spectrum,
    /// Name of one noise source of a device that reports its sources apart.
    label: Option<&'static str>,
}
enum Spectrum {
    Thermal(f64),
    GainNoise(usize, usize, f64, Option<(f64, f64)>),
    Port(usize, usize, f64, f64),
    /// Resistor flicker noise `coefficient / f^exponent`.
    Flicker {
        coefficient: f64,
        exponent: f64,
    },
    Terminals(semi::NoiseMatrix),
    Induced(semi::InducedGate),
    Branch(semi::Src, Option<semi::GateNoise>),
}
impl Generator {
    fn density(&self, c: &Circuit, adjoint: &[Z], frequency: f64) -> f64 {
        self.cross(c, adjoint, adjoint, frequency).re
    }

    /// Project this generator onto a pair of adjoint observations. The
    /// diagonal gives ordinary noise power, off-diagonals retain phase.
    pub(super) fn cross(&self, c: &Circuit, left: &[Z], right: &[Z], frequency: f64) -> Z {
        let nodes = &c.devices[self.device].nodes;
        let gain = |a: &[Z], p: usize, q: usize| a[nodes[p]] - a[nodes[q]];
        let two_terminal = || gain(left, 0, 1) * gain(right, 0, 1).conj();
        // A zero source contributes nothing even at DC.
        let flicker = |power: f64, exponent: f64| {
            if power == 0. {
                0.
            } else {
                power / frequency.powf(exponent)
            }
        };
        match &self.spectrum {
            Spectrum::Port(a, b, white, knee) => {
                let power = if frequency > 0. {
                    white * (1. + knee / frequency)
                } else {
                    *white
                };
                power * (left[*a] - left[*b]) * (right[*a] - right[*b]).conj()
            }
            Spectrum::GainNoise(a, b, power, corner) => {
                let weight = match corner {
                    None => 1.,
                    Some((fc, e)) if frequency > 0. && *fc > 0. => (*fc / frequency).powf(*e),
                    _ => 0.,
                };
                (*power * weight) * (left[*a] - left[*b]) * (right[*a] - right[*b]).conj()
            }
            Spectrum::Thermal(psd) => *psd * two_terminal(),
            Spectrum::Flicker {
                coefficient,
                exponent,
            } => flicker(*coefficient, *exponent) * two_terminal(),
            Spectrum::Branch(src, gate) => {
                let dl = gain(left, src.p, src.q);
                let dr = gain(right, src.p, src.q);
                let psd = src.flick.map_or(src.white, |(a, e)| flicker(a, e));
                let mut power = psd * (dl * dr.conj());
                if let Some(g) = gate {
                    let gl = gain(left, g.gate, src.q) - dl * g.partition;
                    let gr = gain(right, g.gate, src.q) - dr * g.partition;
                    let scale = std::f64::consts::TAU * frequency * g.density.sqrt();
                    power += scale * scale * (gl * gr.conj())
                        + Z::new(0., scale * g.correlation * psd.sqrt())
                            * (gl * dr.conj() - dl * gr.conj());
                }
                power
            }
            Spectrum::Induced(pair) => {
                let x = std::f64::consts::TAU * frequency * pair.tau;
                let coupled = |a: &[Z]| {
                    gain(a, pair.drain, pair.source) * pair.rho
                        + gain(a, pair.gate, pair.source) * Z::new(0., x / x.hypot(1.))
                };
                pair.density * (coupled(left) * coupled(right).conj())
            }
            Spectrum::Terminals(matrix) => {
                let project = |s: &[Vec<f64>]| {
                    let mut power = Z::ZERO;
                    for (row, &i) in s.iter().zip(nodes) {
                        for (&entry, &j) in row.iter().zip(nodes) {
                            power += entry * (left[i] * right[j].conj());
                        }
                    }
                    power
                };
                let mut power = project(&matrix.white);
                for (e, s) in &matrix.flicker {
                    let p = project(s);
                    power += Z::new(flicker(p.re, *e), flicker(p.im, *e));
                }
                power
            }
        }
    }
}

pub(super) fn generators(c: &Circuit, x: &[f64]) -> Result<Vec<Generator>, String> {
    let tnom = c.options.get("tnom").copied().unwrap_or(27.);
    let mut list = Vec::new();
    for (index, d) in c.devices.iter().enumerate() {
        if let Some((p, n, [ev, ei, fc, e])) = d.analog.as_ref().and_then(|a| a.gain_noise()) {
            for (pair, amplitude, white, pink) in [
                (d.branch.map(|v| (v, 0)), ev, "nv_white", "nv_flicker"),
                (Some((p, n)), ei, "nc_white", "nc_flicker"),
            ] {
                if amplitude == 0. {
                    continue;
                }
                let Some((a, b)) = pair else { continue };
                for (label, corner) in [(white, None), (pink, Some((fc, e)))] {
                    list.push(Generator {
                        device: index,
                        spectrum: Spectrum::GainNoise(a, b, amplitude.powi(2), corner),
                        label: Some(label),
                    });
                }
            }
        }
        if let Some(ports) = d.analog.as_ref().and_then(|a| a.ota_noise()) {
            for (a, b, power, knee) in ports {
                if power > 0. {
                    list.push(Generator {
                        device: index,
                        spectrum: Spectrum::Port(a, b, power, knee),
                        label: None,
                    });
                }
            }
        }
        match d.name.as_bytes().first().copied() {
            Some(b'r') => {
                let Some(noise) = passive::resistor_noise(c, d, x)? else {
                    continue;
                };
                let labelled = passive::is_passive(d);
                list.push(Generator {
                    device: index,
                    spectrum: Spectrum::Thermal(noise.thermal),
                    label: labelled.then_some("thermal"),
                });
                if labelled {
                    list.push(Generator {
                        device: index,
                        spectrum: Spectrum::Flicker {
                            coefficient: noise.flicker,
                            exponent: noise.exponent,
                        },
                        label: Some("1overf"),
                    });
                }
            }
            Some(b'd' | b'q' | b'j' | b'z' | b'm') => {
                semi::check_noise(d, c.temp, tnom)?;
                let volts: Vec<_> = d.nodes.iter().map(|&n| x[n]).collect();
                if matches!(
                    (d.name.as_bytes()[0], d.model.params.get("level")),
                    (b'q', Some(8.)) | (b'm', Some(68. | 73.))
                ) || (d.name.starts_with('m')
                    && matches!(d.model.params.get("level"), Some(14. | 54.))
                    && d.model.params.get("tnoimod") == Some(&2.))
                {
                    let semi::BranchNoise {
                        sources,
                        mut gate,
                        induced,
                    } = semi::branch_noise(d, &volts, c.temp, tnom)?;
                    if let Some(pair) = induced {
                        list.push(Generator {
                            device: index,
                            spectrum: Spectrum::Induced(pair),
                            label: None,
                        });
                    }
                    // HiSIM places the thermal channel first when gate coupling is active.
                    for src in sources {
                        list.push(Generator {
                            device: index,
                            spectrum: Spectrum::Branch(src, gate.take()),
                            label: None,
                        });
                    }
                    continue;
                }
                let lin = semi::linearize(d, &volts, c.temp, tnom)?;
                list.push(Generator {
                    device: index,
                    spectrum: Spectrum::Terminals(lin.noise_matrix),
                    label: None,
                });
            }
            _ => {}
        }
    }
    Ok(list)
}

/// `limexp` of the reference simulator: exponential with a linear tail.
fn limexp(x: f64) -> f64 {
    if x > 700. {
        700_f64.exp() * (1. + x - 700.)
    } else {
        x.exp()
    }
}

/// Frequency bookkeeping shared by every generator at one sweep step.
struct Segment {
    freq: f64,
    delta: f64,
    ln_freq: f64,
    ln_last: f64,
}

impl Segment {
    fn new(freq: f64, last: f64) -> Self {
        let ln_freq = freq.max(MIN_LOG).ln();
        let ln_last = last.max(MIN_LOG).ln();
        Self {
            freq,
            delta: freq - last,
            ln_freq,
            ln_last,
        }
    }

    /// Integral of the power law `a f^k` fitted through two spectral points.
    fn integrate(&self, density: f64, ln_density: f64, ln_last_density: f64) -> f64 {
        let width = self.ln_freq - self.ln_last;
        if width <= 0. {
            return 0.;
        }
        let k = (ln_density - ln_last_density) / width;
        if k.abs() < FLAT_SLOPE {
            return density * self.delta;
        }
        let a = limexp(ln_density - k * self.ln_freq);
        let e = k + 1.;
        if e.abs() < FLAT_SLOPE {
            a * width
        } else {
            a * (limexp(e * self.ln_freq) - limexp(e * self.ln_last)) / e
        }
    }
}

fn noise_grid(
    kind: &str,
    steps: usize,
    lo: f64,
    hi: f64,
    reltol: f64,
    limits: Limits,
) -> Result<Vec<f64>, String> {
    if !(lo >= 0. && hi >= lo) {
        return Err("Noise sweep needs 0 <= start <= stop".into());
    }
    if lo == hi {
        return Ok(vec![lo]);
    }
    match kind {
        "lin" => {
            if steps == 1 {
                return Ok(vec![lo]);
            }
            grid_points(steps, |i| lo + (hi - lo) * i as f64 / (steps - 1) as f64)
        }
        "dec" | "oct" => {
            if lo <= 0. {
                return Err("A logarithmic noise sweep needs a positive start frequency".into());
            }
            let base = if kind == "dec" { 10_f64 } else { 2. };
            let step_ln = base.ln() / steps as f64;
            let n_max = (hi / lo).ln() / step_ln;
            if !n_max.is_finite() || limits.exceeds_f64(n_max + 2., MAX_POINTS as f64) {
                return Err("Too many noise frequency points".into());
            }
            let ratio = step_ln.exp();
            let limit = hi + ratio * hi * reltol.clamp(1e-9, 1e-2);
            let mut freqs = Vec::new();
            freqs
                .try_reserve(n_max as usize + 3)
                .map_err(|_| "Not enough memory for the noise frequency points".to_string())?;
            for k in 0..=(n_max as usize + 2) {
                let f = lo * (step_ln * k as f64).exp();
                if f > limit {
                    break;
                }
                freqs.push(f);
            }
            Ok(freqs)
        }
        _ => Err("Use dec, oct or lin".into()),
    }
}

/// Reported noise columns: one per device, preceded by one per labelled source.
struct Groups {
    names: Vec<String>,
    members: Vec<Vec<usize>>,
}

impl Groups {
    fn new(c: &Circuit, sources: &[Generator]) -> Self {
        let mut devices: Vec<(usize, Vec<usize>)> = Vec::new();
        for (i, s) in sources.iter().enumerate() {
            match devices.iter().position(|(o, _)| *o == s.device) {
                Some(g) => devices[g].1.push(i),
                None => devices.push((s.device, vec![i])),
            }
        }
        let mut names: Vec<String> = Vec::new();
        let mut members: Vec<Vec<usize>> = Vec::new();
        for (device, all) in devices {
            let name = &c.devices[device].name;
            if matches!(sources[all[0]].spectrum, Spectrum::GainNoise(..)) {
                let id = name[1..].split('#').next().unwrap_or(name);
                for pair in all.chunks_exact(2) {
                    for &i in pair {
                        names.push(format!("{id}_{}", sources[i].label.unwrap()));
                        members.push(vec![i]);
                    }
                    names.push(format!(
                        "{id}_{}_total",
                        &sources[pair[0]].label.unwrap()[..2]
                    ));
                    members.push(pair.to_vec());
                }
                continue;
            }
            for &i in &all {
                if let Some(label) = sources[i].label {
                    names.push(format!("{name}_{label}"));
                    members.push(vec![i]);
                }
            }
            names.push(name.clone());
            members.push(all);
        }
        Self { names, members }
    }
}

/// What a noise analysis needs of the operating point.
struct NoiseBias {
    /// The sparse matrix and its transpose, or else `lin`.
    stamps: Option<(sparse::Stamps, sparse::Stamps)>,
    lin: Option<Linear>,
    sources: Vec<Generator>,
}

impl NoiseBias {
    fn solve(c: &Circuit, b: &mut Budget<'_>) -> Result<Self, String> {
        let x0 = solve(c, b)?;
        let stamps = (sparse::selected(c))
            .then(|| sparse_ac(c, &x0))
            .transpose()?
            .map(|s| {
                let t = s.transpose();
                (s, t)
            });
        Ok(Self {
            lin: stamps.is_none().then(|| linear_ac(c, &x0)).transpose()?,
            stamps,
            sources: generators(c, &x0)?,
        })
    }
}

fn noise(c: &Circuit, args: &[String], b: &mut Budget<'_>) -> Result<Vec<Plot>, String> {
    let usage = ".noise v(<out>[,<ref>]) <source> dec|oct|lin <points> <fstart> <fstop> [<points per summary>]";
    let (out, src, kind, steps, lo, hi, summary) = match args {
        [o, s, k, n, a, z] => (o, s, k, n, a, z, None),
        [o, s, k, n, a, z, p] => (o, s, k, n, a, z, Some(p)),
        _ => return Err(format!("Expected {usage}")),
    };
    let out = probe(c, out, false)?;
    let input = source(c, src)?;
    if !(input.source.ac.0.is_finite() && input.source.ac.0 != 0.) {
        return Err(format!("Noise input source {} has no AC value", input.name));
    }
    let steps = count(steps, "number of noise points", 1, c.limits)?;
    let summary = summary.map_or(Ok(0), |p| count(p, "points per summary", 0, c.limits))?;
    let (lo, hi) = (number(lo)?, number(hi)?);
    let reltol = c.options.get("reltol").copied().unwrap_or(1e-3);
    let freqs = noise_grid(&kind.to_ascii_lowercase(), steps, lo, hi, reltol, c.limits)?;
    let size = c.size();
    let mut c = std::borrow::Cow::Borrowed(c);
    let moving = follows_frequency(&c);
    let NoiseBias {
        mut stamps,
        mut lin,
        mut sources,
    } = NoiseBias::solve(&c, b)?;
    let groups = if summary > 0 {
        Some(Groups::new(&c, &sources))
    } else {
        None
    };
    let source_unit = if input.branch.is_some() {
        ("V/sqrt(Hz)", "V")
    } else {
        ("A/sqrt(Hz)", "A")
    };

    let mut density = Plot {
        name: "Noise Spectral Density Curves".into(),
        axis: "Hz".into(),
        ..Default::default()
    };
    for (name, unit) in [
        ("onoise_spectrum".to_string(), "V/sqrt(Hz)"),
        ("inoise_spectrum".to_string(), source_unit.0),
    ]
    .into_iter()
    .chain(
        groups
            .iter()
            .flat_map(|g| g.names.iter())
            .map(|n| (format!("onoise_{n}"), "V/sqrt(Hz)")),
    ) {
        density.traces.push(Trace {
            name,
            unit: unit.into(),
            values: Vec::new(),
        });
    }

    let stimulus = complex_vec(&unit_drive(input, size));
    let observe = complex_vec(&unit_probe(size, out.plus, out.minus));
    let mut last_freq = 0.;
    let mut last_out = vec![0.; sources.len()];
    let mut last_in = vec![0.; sources.len()];
    let mut total_out = vec![0.; sources.len()];
    let mut total_in = vec![0.; sources.len()];
    let mut endpoint_in = 0.;
    for (step, &f) in freqs.iter().enumerate() {
        b.tick(sources.len())?;
        if moving && step > 0 {
            // ngspice sets `hertz` after this solution, so it is one point late.
            c.to_mut().frequency = freqs[step - 1];
            let next = NoiseBias::solve(&c, b)?;
            let device = |s: &Generator| (s.device, s.label);
            if !next
                .sources
                .iter()
                .map(device)
                .eq(sources.iter().map(device))
            {
                return Err(format!("The noise sources change at {f} Hz"));
            }
            NoiseBias {
                stamps,
                lin,
                sources,
            } = next;
        }
        let (forward, adjoint) = if let Some((s, t)) = &stamps {
            (
                s.ac(f, stimulus.clone(), b).map_err(|e| b.numerical(e))?,
                t.ac(f, observe.clone(), b).map_err(|e| b.numerical(e))?,
            )
        } else {
            b.tick(dense_cost(&c, 2))?;
            let y = try_ac_matrix(lin.as_ref().ok_or("Missing noise matrix")?, f, b)?;
            let lu = matrix::Lu::factor_in(&y, b).map_err(|e| b.numerical(e))?;
            (
                lu.solve_in(&stimulus, b).map_err(|e| b.numerical(e))?.0,
                lu.solve_transpose_in(&observe, b)
                    .map_err(|e| b.numerical(e))?
                    .0,
            )
        };
        let h = forward[out.plus] - forward[out.minus];
        let gain_inv = 1. / (h.re * h.re + h.im * h.im).max(MIN_GAIN);

        let spectrum: Vec<f64> = sources.iter().map(|s| s.density(&c, &adjoint, f)).collect();
        // As in ngspice, the noise of a negative resistance counts negatively.
        // Only a sum has a root.
        let output_density: f64 = spectrum.iter().sum();
        let parts = groups.iter().flat_map(|g| &g.members);
        let mut sums = parts.map(|m| m.iter().map(|&i| spectrum[i]).sum::<f64>());
        if spectrum.iter().any(|p| !p.is_finite())
            || output_density < 0.
            || sums.any(|part| part < 0.)
        {
            return Err(format!("Invalid noise density at {f} Hz"));
        }
        if !(output_density.is_finite() && gain_inv.is_finite()) {
            return Err(format!("Non-finite noise at {f} Hz"));
        }
        if summary == 0 || step % summary == 0 {
            b.output(density.traces.len() + 1)?;
            density.x.push(f);
            let mut row = vec![output_density.sqrt(), (output_density * gain_inv).sqrt()];
            if let Some(g) = &groups {
                row.extend(
                    g.members
                        .iter()
                        .map(|m| m.iter().map(|&i| spectrum[i]).sum::<f64>().sqrt()),
                );
            }
            for (t, v) in density.traces.iter_mut().zip(row) {
                t.values.push(v);
            }
        }
        let segment = Segment::new(f, last_freq);
        for (i, &d) in spectrum.iter().enumerate() {
            let ln_out = d.max(MIN_LOG).ln();
            let referred = d * gain_inv;
            let ln_in = referred.max(MIN_LOG).ln();
            if step > 0 {
                let output_power = segment.integrate(d, ln_out, last_out[i]);
                total_out[i] += output_power;
                // ngspice 47 uses the current inverse gain at both ends
                // of each output-noise interval. Also retain the integral
                // of the displayed input spectrum using each endpoint gain.
                total_in[i] += output_power * gain_inv;
                endpoint_in += segment.integrate(referred, ln_in, last_in[i]);
            }
            last_out[i] = ln_out;
            last_in[i] = ln_in;
        }
        last_freq = segment.freq;
    }
    let mut plots = vec![density];
    if freqs.len() > 1 {
        let sum = |v: &[f64], idx: &[usize]| idx.iter().map(|&i| v[i]).sum::<f64>().sqrt();
        let mut traces = vec![
            (
                "v(onoise_total)".to_string(),
                "V",
                total_out.iter().sum::<f64>().sqrt(),
            ),
            (
                format!(
                    "{}(inoise_total)",
                    if input.branch.is_some() { "v" } else { "i" }
                ),
                source_unit.1,
                total_in.iter().sum::<f64>().sqrt(),
            ),
            (
                format!(
                    "{}(inoise_integral)",
                    if input.branch.is_some() { "v" } else { "i" }
                ),
                source_unit.1,
                endpoint_in.sqrt(),
            ),
        ];
        if let Some(g) = &groups {
            for (name, members) in g.names.iter().zip(&g.members) {
                traces.push((
                    format!("v(onoise_total_{name})"),
                    "V",
                    sum(&total_out, members),
                ));
                traces.push((
                    format!(
                        "{}(inoise_total_{name})",
                        if input.branch.is_some() { "v" } else { "i" }
                    ),
                    source_unit.1,
                    sum(&total_in, members),
                ));
            }
        }
        if traces.iter().any(|t| !t.2.is_finite()) {
            return Err("Non-finite integrated noise".into());
        }
        b.output(traces.len() + 1)?;
        plots.push(single_plot("Integrated Noise", traces));
    }
    Ok(plots)
}

// ---------------------------------------------------------------------------
// .sens
// ---------------------------------------------------------------------------

#[derive(Clone)]
enum Knob {
    Value,
    Instance(String),
    Model(String),
    AcMag,
}

struct Param {
    device: usize,
    knob: Knob,
    name: String,
    unit: &'static str,
    value: f64,
}

fn read(c: &Circuit, p: &Param) -> f64 {
    let d = &c.devices[p.device];
    match &p.knob {
        Knob::Value => passive::nominal_value(d),
        Knob::Instance(k) => d.params.get(k).copied().unwrap_or(0.),
        Knob::Model(k) => d.model.params.get(k).copied().unwrap_or(0.),
        Knob::AcMag => d.source.ac.0,
    }
}

fn write(c: &mut Circuit, p: &Param, v: f64) {
    let (temp, tnom) = (c.temp, c.options.get("tnom").copied().unwrap_or(27.));
    let d = &mut c.devices[p.device];
    match &p.knob {
        Knob::Value => {
            // A value the device cannot take keeps its previous effective value.
            let _ = passive::set_nominal(d, v, temp, tnom);
        }
        Knob::Instance(k) => {
            d.params.insert(k.clone(), v);
        }
        Knob::Model(k) => {
            d.model.params.insert(k.clone(), v);
        }
        Knob::AcMag => d.source.ac.0 = v,
    }
}

/// Integer selectors have no infinitesimal derivative. Keep model and
/// instance namespaces distinct: NF is a continuous BJT emission factor
/// but an integer finger count on a MOS instance.
fn continuous(d: &Device, key: &str, instance: bool) -> bool {
    if key.ends_with("mod")
        || matches!(
            key,
            "level"
                | "off"
                | "subs"
                | "tlev"
                | "tlevc"
                | "version"
                | "wnflag"
                | "paramchk"
                | "binunit"
                | "xpart"
                | "nlev"
                | "tpg"
                | "selft"
                | "flcomp"
                | "flsh"
                | "flcono"
                | "flnqs"
                | "tunode"
                | "cfbe"
                | "tnodeout"
                | "bjtoff"
                | "ngcon"
        )
    {
        return false;
    }
    if instance {
        return !(key.starts_with("ic")
            || key.starts_with('$')
            || d.name.starts_with('m') && matches!(key, "nf" | "min"));
    }
    // HiSIM names its option switches CO*. Other model families can
    // use that prefix for continuous quantities.
    !(d.name.starts_with('m')
        && matches!(d.model.params.get("level"), Some(68. | 73.))
        && key.starts_with("co"))
}

/// Parameters differentiated by `.sens`. DC lists the quantities that move
/// the operating point; AC lists those that move the small-signal system plus
/// the source AC magnitudes. The working copy includes resolved Gummel-Poon
/// defaults and canonical names for aliased model parameters.
fn parameters(c: &Circuit, ac: bool) -> Result<Vec<Param>, String> {
    let mut list = Vec::new();
    for (device, d) in c.devices.iter().enumerate() {
        let mut add = |knob: Knob, name: String, unit: &'static str| {
            let p = Param {
                device,
                knob,
                name,
                unit,
                value: 0.,
            };
            let value = read(c, &p);
            list.push(Param { value, ..p });
        };
        match d.name.as_bytes().first().copied() {
            Some(b'r') => add(Knob::Value, d.name.clone(), "ohm"),
            Some(b'e' | b'f') => add(Knob::Value, d.name.clone(), ""),
            Some(b'g') => add(Knob::Value, d.name.clone(), "S"),
            Some(b'h') => add(Knob::Value, d.name.clone(), "ohm"),
            Some(b'c') if ac => add(Knob::Value, d.name.clone(), "F"),
            Some(b'l') if ac => add(Knob::Value, d.name.clone(), "H"),
            Some(b'k') if ac => add(Knob::Value, d.name.clone(), ""),
            Some(b'v') if ac => {
                if d.source.ac.0 != 0. {
                    add(Knob::AcMag, format!("{}.acmag", d.name), "V")
                }
            }
            Some(b'i') if ac => {
                if d.source.ac.0 != 0. {
                    add(Knob::AcMag, format!("{}.acmag", d.name), "A")
                }
            }
            Some(b'v') => add(Knob::Value, d.name.clone(), "V"),
            Some(b'i') => add(Knob::Value, d.name.clone(), "A"),
            Some(b'd' | b'q' | b'j' | b'z' | b'm') => {
                for k in d.params.keys().filter(|k| continuous(d, k, true)) {
                    add(Knob::Instance(k.clone()), format!("{}_{k}", d.name), "");
                }
                for k in d.model.params.keys().filter(|k| continuous(d, k, false)) {
                    add(Knob::Model(k.clone()), format!("{}:{k}", d.name), "");
                }
            }
            _ => {}
        }
        if c.limits.exceeds(list.len(), MAX_PARAMETERS) {
            return Err(format!("More than {MAX_PARAMETERS} sensitivity parameters"));
        }
    }
    if let Some(p) = list.iter().find(|p| !p.value.is_finite()) {
        return Err(format!(
            "Non-finite value for sensitivity parameter {}",
            p.name
        ));
    }
    if list.is_empty() {
        return Err("The circuit has no parameters to differentiate".into());
    }
    Ok(list)
}

/// Step for the perturbation of `value`; zero parameters use an absolute step
/// and one-sided differences so no unphysical negative value is evaluated.
fn step(value: f64, rel: f64) -> f64 {
    if value == 0. {
        1e-6
    } else {
        rel * value.abs()
    }
}

// GP leakage currents may be many orders smaller than the terminal
// currents into which they are summed. Use a pilot difference to choose
// a resolvable current increment without amplifying forward diode current.
fn junction_leakage(d: &Device, p: &Param) -> bool {
    d.name.starts_with('q')
        && d.model.params.get("level").copied().unwrap_or(1.) == 1.
        && matches!(&p.knob,Knob::Model(k) if matches!(k.as_str(),"ise"|"isc"|"iss"))
}

/// `dF/dp` and `dQ/dp` of the static residual and charge at the fixed state.
fn partial(
    work: &mut Circuit,
    x: &[f64],
    p: &Param,
    rel: f64,
    budget: &mut Budget<'_>,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let v0 = p.value;
    let d = &work.devices[p.device];
    if d.name.starts_with('j') && v0 > 0. && matches!(&p.knob,Knob::Model(k) if k=="is") {
        let df = semi::jfet_is_partial(
            d,
            x,
            work.temp,
            work.options.get("tnom").copied().unwrap_or(27.),
        )?;
        return Ok((df, vec![0.; x.len()]));
    }
    let mut h = step(v0, rel);
    if junction_leakage(d, p) {
        budget.tick(
            work.devices
                .len()
                .saturating_mul(2)
                .saturating_add(work.size()),
        )?;
        let pilot = v0.abs().max(1e-16);
        let base = system(work, x)?.0;
        write(work, p, v0 + pilot);
        let trial = system(work, x)?.0;
        write(work, p, v0);
        let delta = trial
            .iter()
            .zip(base)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max);
        // Aim for a residual change of order eps^(2/3) A. The lower
        // bound retains the usual relative step under forward bias.
        let resolution = f64::EPSILON.powf(2. / 3.);
        h = (pilot * resolution / delta.max(pilot)).max(rel * pilot);
    }
    write(work, p, v0 + h);
    let hi = system(work, x)?;
    let (lo, scale) = if v0.abs() < h {
        write(work, p, v0);
        (system(work, x)?, h)
    } else {
        write(work, p, v0 - h);
        (system(work, x)?, 2. * h)
    };
    write(work, p, v0);
    let diff = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| (a - b) / scale).collect();
    Ok((diff(&hi.0, &lo.0), diff(&hi.1, &lo.1)))
}

fn ratio(numerator: &str, per: &str) -> String {
    if per.is_empty() {
        numerator.to_string()
    } else {
        format!("{numerator}/{per}")
    }
}

/// Logarithmic and linear sweeps of the reference `.sens ... ac` analysis;
/// linear sweeps include both end points.
fn sens_grid(
    kind: &str,
    steps: &str,
    lo: &str,
    hi: &str,
    limits: Limits,
) -> Result<Vec<f64>, String> {
    let steps = count(steps, "number of sensitivity points", 1, limits)?;
    let (lo, hi) = (number(lo)?, number(hi)?);
    if !(lo > 0. && hi >= lo) {
        return Err("AC sensitivity needs 0 < start <= stop".into());
    }
    match kind {
        "lin" => grid_points(steps, |i| {
            if steps == 1 {
                lo
            } else {
                lo + (hi - lo) * i as f64 / (steps - 1) as f64
            }
        }),
        "dec" | "oct" => {
            let base = if kind == "dec" { 10_f64 } else { 2. };
            let points = (steps as f64 * (hi / lo).ln() / base.ln() + 1.01).floor();
            if !(1. ..usize::MAX as f64).contains(&points)
                || limits.exceeds_f64(points, MAX_POINTS as f64)
            {
                return Err("Too many sensitivity frequency points".into());
            }
            let step_ln = base.ln() / steps as f64;
            grid_points(points as usize, |i| lo * (step_ln * i as f64).exp())
        }
        _ => Err("Use dec, oct or lin".into()),
    }
}

fn sensitivity(c: &Circuit, args: &[String], b: &mut Budget<'_>) -> Result<Vec<Plot>, String> {
    let usage = ".sens v(<out>[,<ref>])|i(<vsource>) [ac dec|oct|lin <points> <fstart> <fstop>]";
    let (spec, rest) = args
        .split_first()
        .ok_or_else(|| format!("Expected {usage}"))?;
    let out = probe(c, spec, true)?;
    let freqs = match rest {
        [] => None,
        [ac, kind, n, lo, hi] if ac.eq_ignore_ascii_case("ac") => {
            Some(sens_grid(&kind.to_ascii_lowercase(), n, lo, hi, c.limits)?)
        }
        _ => return Err(format!("Expected {usage}")),
    };
    match freqs {
        None => sensitivity_plots(c, &out, None, b),
        Some(freqs) => over_frequencies(c, freqs, |c, freqs| {
            Ok(sensitivity_plots(c, &out, Some(freqs), b)?.swap_remove(0))
        })
        .map(|plot| vec![plot]),
    }
}

fn sensitivity_plots(
    c: &Circuit,
    out: &Probe,
    freqs: Option<Vec<f64>>,
    b: &mut Budget<'_>,
) -> Result<Vec<Plot>, String> {
    let ac = freqs.is_some();
    let size = c.size();
    let x0 = sensitivity_bias(c, b)?;
    let out_unit = if out.voltage { "V" } else { "A" };
    let probe_vec = unit_probe(size, out.plus, out.minus);
    let mut work = c.clone();
    let tnom = c.options.get("tnom").copied().unwrap_or(27.);
    for d in &mut work.devices {
        semi::prepare_sensitivity(d, c.temp, tnom, ac);
        // MOS6 setup uses LAMBDA only to initialize an omitted LAMBDA0.
        // Device partials hold every other resolved coefficient fixed.
        if d.name.starts_with('m') && d.model.params.get("level") == Some(&6.) {
            if let Some(&value) = d.model.params.get("lambda") {
                d.model.params.entry("lambda0".into()).or_insert(value);
            }
        }
    }
    let params = parameters(&work, ac)?;
    let finish = |mut plots: Vec<Plot>, b: &mut Budget<'_>| {
        shared_totals(c, &params, out, &mut plots[0], ac, b)?;
        Ok(plots)
    };
    if freqs.is_none() && sparse::selected(c) {
        let rows = sparse_linearize(c, &x0)?.transpose().newton_rows(0., b)?;
        let adjoint = sparse::solve(rows, probe_vec, b, sparse::Pivot::from_circuit(c))
            .map_err(|e| b.numerical(e))?;
        let plots = dc_sensitivity(&mut work, &x0, &adjoint, &params, out, out_unit, b)?;
        return finish(plots, b);
    }
    let lin = if freqs.is_some() {
        linear_ac(c, &x0)?
    } else {
        linear(c, &x0)?
    };
    b.tick(dense_cost(c, 1))?;
    let plots = match freqs {
        None => {
            let (adjoint, _) = matrix::Lu::factor_in(&lin.g, b)
                .map_err(|e| b.numerical(e))?
                .solve_transpose_in(&probe_vec, b)
                .map_err(|e| b.numerical(e))?;
            dc_sensitivity(&mut work, &x0, &adjoint, &params, out, out_unit, b)
        }
        Some(freqs) => ac_sensitivity(
            c, &mut work, &x0, &lin, &probe_vec, &params, out, out_unit, &freqs, b,
        ),
    }?;
    finish(plots, b)
}

/// Device probes differentiate one resolved parameter at a time. A shared
/// model card moves all its instances together, so its derivative is their
/// sum. Add complex sensitivities before taking magnitudes or phase.
fn shared_totals(
    c: &Circuit,
    params: &[Param],
    out: &Probe,
    plot: &mut Plot,
    ac: bool,
    budget: &mut Budget<'_>,
) -> Result<(), String> {
    let mut groups = std::collections::BTreeMap::<(&str, &str), Vec<usize>>::new();
    for (i, p) in params.iter().enumerate() {
        let Knob::Model(key) = &p.knob else { continue };
        let name = c.devices[p.device].model_name.as_str();
        if !name.is_empty() {
            groups.entry((name, key)).or_default().push(i);
        }
    }
    let stride = if ac { 2 } else { 1 };
    for (&(model, key), indices) in &groups {
        let mut terms = indices.clone();
        // Preserve the derivative of a LAMBDA card edit, including on
        // single-device models whose only active coefficient is LAMBDA0.
        if key == "lambda" {
            if let Some(members) = groups.get(&(model, "lambda0")) {
                terms.extend(members.iter().copied().filter(|&i| {
                    let mp = &c.devices[params[i].device].model.params;
                    mp.get("level") == Some(&6.) && !mp.contains_key("lambda0")
                }));
            }
        }
        if terms.len() < 2 {
            continue;
        }
        // If RBM is omitted, a card edit to RB also changes RBM.
        if key == "rb" {
            if let Some(members) = groups.get(&(model, "rbm")) {
                terms.extend(
                    members
                        .iter()
                        .copied()
                        .filter(|&i| !c.devices[params[i].device].model.params.contains_key("rbm")),
                );
            }
        }
        budget.output(stride * plot.x.len())?;
        budget.tick(plot.x.len().saturating_mul(terms.len()))?;
        let name = format!("d({})/d(@{model}[{key}])", out.spec);
        let mut sum = Trace {
            name: name.clone(),
            unit: plot.traces[stride * terms[0]].unit.clone(),
            values: Vec::with_capacity(plot.x.len()),
        };
        let mut phase = Vec::new();
        for k in 0..plot.x.len() {
            let mut z = Z::default();
            for &i in &terms {
                let v = plot.traces[stride * i].values[k];
                if ac {
                    z += Z::from_polar(v, plot.traces[stride * i + 1].values[k].to_radians());
                } else {
                    z.re += v;
                }
            }
            let result = if ac { z.abs() } else { z.re };
            if !result.is_finite() {
                return Err(format!("Non-finite sensitivity {name}"));
            }
            sum.values.push(result);
            if ac {
                phase.push(z.arg().to_degrees())
            }
        }
        plot.traces.push(sum);
        if ac {
            plot.traces.push(Trace {
                name: format!("phase({name})"),
                unit: "deg".into(),
                values: phase,
            });
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dc_sensitivity(
    work: &mut Circuit,
    x0: &[f64],
    adjoint: &[f64],
    params: &[Param],
    out: &Probe,
    out_unit: &str,
    b: &mut Budget<'_>,
) -> Result<Vec<Plot>, String> {
    finite_all(adjoint, "adjoint solution")?;
    b.output(params.len() + 1)?;
    let mut plot = single_plot("Sensitivity Analysis", Vec::new());
    for p in params {
        b.tick(
            work.devices
                .len()
                .saturating_mul(2)
                .saturating_add(work.size()),
        )?;
        let (df, _) = partial(work, x0, p, 1e-5, b)?;
        let value = -dot(adjoint, &df);
        if !value.is_finite() {
            return Err(format!("Non-finite sensitivity to {}", p.name));
        }
        plot.traces.push(Trace {
            name: format!("d({})/d({})", out.spec, p.name),
            unit: ratio(out_unit, p.unit),
            values: vec![value],
        });
    }
    Ok(vec![plot])
}

enum Change {
    Excitation(Vec<Z>),
    Matrices {
        g: Vec<Vec<f64>>,
        c: Vec<Vec<f64>>,
        dispersion: [Vec<semi::hfet::Dispersion>; 2],
        scale: f64,
        diode_contact: Option<semi::DiodeContact>,
    },
}

/// Total derivative of the AC system with respect to one parameter.
fn ac_change(
    work: &mut Circuit,
    x0: &[f64],
    lin: &Linear,
    p: &Param,
    nonlinear: bool,
    b: &mut Budget<'_>,
) -> Result<Change, String> {
    if let Knob::AcMag = p.knob {
        let d = &work.devices[p.device];
        let (sin, cos) = d.source.ac.1.to_radians().sin_cos();
        return Ok(Change::Excitation(
            unit_drive(d, work.size())
                .iter()
                .map(|&v| Z::new(v * cos, v * sin))
                .collect(),
        ));
    }
    let mut h = step(p.value, 1e-4);
    let d = &work.devices[p.device];
    let diode_contact = (d.name.starts_with('d')
        && d.cider.is_none()
        && matches!(&p.knob, Knob::Model(key) if key == "rs"))
    .then(|| {
        semi::diode_contact(
            d,
            x0,
            work.temp,
            work.options.get("tnom").copied().unwrap_or(27.),
        )
    })
    .transpose()?;
    let shift = if nonlinear {
        let df = if let Some(contact) = &diode_contact {
            // An RS increment inserts a series voltage of I_dc * dR.
            // Refer that voltage to the junction: the equivalent RHS uses
            // its conductance, and the physical junction bias is corrected
            // by subtracting the inserted voltage after the solve.
            let mut df = vec![0.; work.size()];
            let current = contact.conductance * contact.current * contact.scale;
            df[contact.anode] -= current;
            df[contact.cathode] += current;
            df[0] = 0.;
            df
        } else {
            partial(work, x0, p, 1e-5, b)?.0
        };
        if df.iter().all(|v| *v == 0.) {
            None
        } else {
            b.tick(work.size().saturating_pow(3))?;
            let rhs: Vec<f64> = df.iter().map(|v| -v).collect();
            Some(matrix::real_in(&lin.g, &rhs, b).map_err(|e| b.numerical(e))?)
        }
    } else {
        None
    };
    if junction_leakage(&work.devices[p.device], p) {
        // Resolve the bias change in Y while keeping it well below a
        // thermal voltage. Use forward differences across the zero bound.
        let slope = shift
            .as_ref()
            .map_or(0., |s| s.iter().map(|x| x.abs()).fold(0., f64::max));
        let vt = (work.temp + 273.15) * 8.617333262e-5;
        let dh = (vt * f64::EPSILON.cbrt() / slope).min(f64::EPSILON.powf(2. / 3.));
        h = dh.max(1e-4 * p.value.abs());
    }
    let at = |sign: f64| -> Vec<f64> {
        match &shift {
            Some(s) => x0.iter().zip(s).map(|(x, d)| x + sign * h * d).collect(),
            None => x0.to_vec(),
        }
    };
    let (hi, lo, scale) = if let Some(contact) = &diode_contact {
        let mut sample = |sign| {
            let mut x = at(sign);
            let offset = sign * h * (contact.current * contact.scale);
            if work.devices[p.device].internal > 0 {
                x[contact.anode] -= offset;
                linear_ac(work, &x)
            } else {
                // With zero RS, the intrinsic anode shares a circuit node
                // with other elements. Only this junction sees the offset.
                let d = &mut work.devices[p.device];
                let mut local = d.local(&x);
                local[0] -= offset;
                let initial = d.initial.replace(local);
                let result = linear_ac(work, &x);
                work.devices[p.device].initial = initial;
                result
            }
        };
        let hi = sample(1.)?;
        if p.value.abs() < h {
            (hi, linear_ac(work, x0)?, h)
        } else {
            (hi, sample(-1.)?, 2. * h)
        }
    } else {
        write(work, p, p.value + h);
        let hi = linear_ac(work, &at(1.))?;
        let (lo, scale) = if p.value.abs() < h {
            write(work, p, p.value);
            (linear_ac(work, x0)?, h)
        } else {
            write(work, p, p.value - h);
            (linear_ac(work, &at(-1.))?, 2. * h)
        };
        write(work, p, p.value);
        (hi, lo, scale)
    };
    let mut diff = |a: &[Vec<f64>], c: &[Vec<f64>]| -> Result<Vec<Vec<f64>>, String> {
        let n = a.len();
        let cells = n
            .checked_mul(n)
            .ok_or_else(|| b.resource(usize::MAX, "Sensitivity matrix size overflow"))?;
        let mut out = Vec::new();
        out.try_reserve_exact(n).map_err(|_| {
            b.resource(
                cells,
                &format!("Not enough memory for {n}x{n} sensitivity derivative matrix"),
            )
        })?;
        for (ra, rb) in a.iter().zip(c) {
            b.poll()?;
            let mut row = Vec::new();
            row.try_reserve_exact(ra.len()).map_err(|_| {
                b.resource(
                    cells,
                    &format!("Not enough memory for {n}x{n} sensitivity derivative matrix"),
                )
            })?;
            row.extend(ra.iter().zip(rb).map(|(a, b)| (a - b) / scale));
            out.push(row);
        }
        Ok(out)
    };
    Ok(Change::Matrices {
        g: diff(&hi.g, &lo.g)?,
        c: diff(&hi.c, &lo.c)?,
        dispersion: [hi.hfet, lo.hfet],
        scale,
        diode_contact,
    })
}

#[allow(clippy::too_many_arguments)]
fn ac_sensitivity(
    c: &Circuit,
    work: &mut Circuit,
    x0: &[f64],
    lin: &Linear,
    probe_vec: &[f64],
    params: &[Param],
    out: &Probe,
    out_unit: &str,
    freqs: &[f64],
    b: &mut Budget<'_>,
) -> Result<Vec<Plot>, String> {
    let size = c.size();
    if c.limits
        .exceeds(freqs.len().saturating_mul(size), MAX_AC_WORKSET)
    {
        return Err("Too many sensitivity frequencies for this circuit size".into());
    }
    let mut excitation = ac_rhs(c);
    excitation[0] = Z::default();
    if excitation.iter().all(|z| z.re == 0. && z.im == 0.) {
        return Err("AC sensitivity requires a source with an AC value".into());
    }
    b.output(
        freqs
            .len()
            .saturating_mul(2 * params.len() + 1)
            .saturating_add(1),
    )?;
    let observe = complex_vec(probe_vec);
    let nonlinear = c.devices.iter().any(|d| {
        d.analog.is_some()
            || matches!(
                d.name.as_bytes().first(),
                Some(b'd' | b'q' | b'j' | b'z' | b'm' | b'b')
            )
    });
    // A bias shift solves the DC equations, even if AC uses different
    // model conductances (for example Gummel-Poon base resistance).
    let bias = nonlinear.then(|| linear(c, x0)).transpose()?;
    let mut states = Vec::new();
    let mut adjoints = Vec::new();
    states.try_reserve_exact(freqs.len()).map_err(|_| {
        b.resource(
            freqs.len().saturating_mul(size),
            "Not enough memory for AC sensitivity states",
        )
    })?;
    adjoints.try_reserve_exact(freqs.len()).map_err(|_| {
        b.resource(
            freqs.len().saturating_mul(size),
            "Not enough memory for AC sensitivity adjoints",
        )
    })?;
    for &f in freqs {
        b.tick(dense_cost(c, 2))?;
        let y = try_ac_matrix(lin, f, b)?;
        let lu = matrix::Lu::factor_in(&y, b).map_err(|e| b.numerical(e))?;
        states.push(lu.solve_in(&excitation, b).map_err(|e| b.numerical(e))?.0);
        adjoints.push(
            lu.solve_transpose_in(&observe, b)
                .map_err(|e| b.numerical(e))?
                .0,
        );
    }
    let mut plot = Plot {
        name: "Sensitivity Analysis".into(),
        axis: "Hz".into(),
        x: freqs.to_vec(),
        traces: Vec::new(),
    };
    for p in params {
        b.tick(
            size.saturating_mul(size)
                .saturating_mul(freqs.len().saturating_add(2))
                .saturating_add(work.devices.len()),
        )?;
        let change = ac_change(work, x0, bias.as_ref().unwrap_or(lin), p, nonlinear, b)?;
        let mut magnitude = Vec::new();
        let mut phase = Vec::new();
        magnitude
            .try_reserve_exact(freqs.len())
            .map_err(|_| b.resource(freqs.len(), "Not enough memory for AC sensitivity trace"))?;
        phase
            .try_reserve_exact(freqs.len())
            .map_err(|_| b.resource(freqs.len(), "Not enough memory for AC sensitivity phase"))?;
        for ((&f, x), y) in freqs.iter().zip(&states).zip(&adjoints) {
            b.poll()?;
            let omega = std::f64::consts::TAU * f;
            let value = match &change {
                Change::Excitation(db) => {
                    y.iter().zip(db).fold(Z::default(), |s, (&y, &d)| s + y * d)
                }
                Change::Matrices {
                    g,
                    c,
                    dispersion,
                    scale,
                    diode_contact,
                } => {
                    let mut total = Z::default();
                    for i in 0..size {
                        if i % 64 == 0 {
                            b.poll()?;
                        }
                        let mut w = Z::default();
                        for j in 0..size {
                            let (re, im) = (g[i][j], omega * c[i][j]);
                            if re != 0. || im != 0. {
                                w += Z::new(re, im) * x[j];
                            }
                        }
                        total += y[i] * w;
                    }
                    // Evaluate the same frequency-dependent HFET stamps
                    // as the forward solve, at each perturbed bias. The
                    // two lists may even have different lengths (kappa=0).
                    let project = |list: &[semi::hfet::Dispersion]| {
                        let mut sum = Z::default();
                        semi::hfet::ac_fixup(|i, j, v| sum += y[i] * v * x[j], list, f);
                        sum
                    };
                    let delta = project(&dispersion[0]) - project(&dispersion[1]);
                    total += Z::new(delta.re / scale, delta.im / scale);
                    // The direct derivative is the product of the forward
                    // and adjoint contact currents times dR/dRS. Obtain
                    // both currents from the intrinsic junction admittance
                    // to avoid subtracting nearly equal contact voltages.
                    diode_contact.as_ref().map_or(-total, |contact| {
                        let yj = Z::new(contact.conductance, omega * contact.capacitance);
                        let branch_current =
                            |state: &[Z]| yj * (state[contact.anode] - state[contact.cathode]);
                        (branch_current(x) * contact.scale) * branch_current(y) - total
                    })
                }
            };
            if !(value.re.is_finite() && value.im.is_finite()) {
                return Err(format!("Non-finite sensitivity to {} at {f} Hz", p.name));
            }
            magnitude.push(value.abs());
            phase.push(value.arg().to_degrees());
        }
        let name = format!("d({})/d({})", out.spec, p.name);
        plot.traces.push(Trace {
            name: name.clone(),
            unit: ratio(out_unit, p.unit),
            values: magnitude,
        });
        plot.traces.push(Trace {
            name: format!("phase({name})"),
            unit: "deg".into(),
            values: phase,
        });
    }
    Ok(vec![plot])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    // ----- circuit construction -----------------------------------------

    fn dev(name: &str, nodes: &[usize], value: f64) -> Device {
        Device {
            name: name.into(),
            nodes: nodes.to_vec(),
            value,
            ..Default::default()
        }
    }

    fn vsrc(name: &str, p: usize, n: usize, dc: f64, ac: f64) -> Device {
        let mut d = dev(name, &[p, n], dc);
        d.source.dc = dc;
        d.source.ac = (ac, 0.);
        d
    }

    fn isrc(name: &str, p: usize, n: usize, dc: f64, ac: f64) -> Device {
        vsrc(name, p, n, dc, ac)
    }

    /// Assigns branch unknowns after the nodes like the parser does.
    fn ckt(names: &[&str], devices: Vec<Device>) -> Circuit {
        let mut c = Circuit {
            nodes: std::iter::once("0")
                .chain(names.iter().copied())
                .map(String::from)
                .collect(),
            devices,
            temp: 27.,
            ..Default::default()
        };
        let mut next = c.nodes.len();
        for d in &mut c.devices {
            if d.name.starts_with(['v', 'e', 'h', 'l']) {
                d.branch = Some(next);
                next += 1;
            }
        }
        c
    }

    fn strings(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    fn go(c: &Circuit, line: &str) -> Result<Vec<Plot>, String> {
        let flag = AtomicBool::new(false);
        let mut b = Budget {
            context: Default::default(),
            cancel: &flag,
            start: Instant::now(),
            limits: Limits::Bounded,
            work: 8_000_000_000,
            left: 8_000_000,
            notes: Vec::new(),
        };
        run(c, &strings(line), &mut b)
    }

    fn trace<'a>(p: &'a Plot, name: &str) -> &'a [f64] {
        &p.traces
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| {
                panic!(
                    "missing {name} in {:?}",
                    p.traces.iter().map(|t| &t.name).collect::<Vec<_>>()
                )
            })
            .values
    }

    fn close(a: f64, b: f64, rel: f64, abs: f64) {
        assert!((a - b).abs() <= abs.max(rel * b.abs()), "{a} vs {b}");
    }

    fn kt4(temp_c: f64) -> f64 {
        4. * BOLTZMANN * (temp_c + KELVIN)
    }

    fn divider_fixture() -> Circuit {
        ckt(
            &["in", "out"],
            vec![
                vsrc("vin", 1, 0, 0., 0.),
                dev("r1", &[1, 2], 1e3),
                dev("r2", &[2, 0], 1e3),
            ],
        )
    }

    fn rc(r: f64, cap: f64) -> Circuit {
        ckt(
            &["in", "out"],
            vec![
                vsrc("v1", 1, 0, 0., 1.),
                dev("r1", &[1, 2], r),
                dev("c1", &[2, 0], cap),
            ],
        )
    }

    // ----- .tf ------------------------------------------------------------

    #[test]
    fn tf_fixture_gain_and_resistances_with_names_and_units() {
        let p = &go(&divider_fixture(), ".tf v(out) vin").unwrap();
        assert_eq!(p.len(), 1);
        let p = &p[0];
        assert_eq!(p.name, "Transfer Function");
        assert_eq!(p.x, [0.]);
        let names: Vec<_> = p.traces.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "v(transfer_function)",
                "v(vin#input_impedance)",
                "v(output_impedance_at_v(out))"
            ]
        );
        let units: Vec<_> = p.traces.iter().map(|t| t.unit.as_str()).collect();
        assert_eq!(units, ["", "Ohms", "Ohms"]);
        for (t, e) in p.traces.iter().zip([0.5, 2000., 500.]) {
            assert!((t.values[0] - e).abs() < 1e-9, "{} {e}", t.values[0]);
        }
    }

    #[test]
    fn tf_matches_series_parallel_reduction_on_a_resistive_network() {
        let c = ckt(
            &["in", "a", "out"],
            vec![
                vsrc("v1", 1, 0, 1., 0.),
                dev("r1", &[1, 2], 2200.),
                dev("r2", &[2, 0], 3300.),
                dev("r3", &[2, 3], 1500.),
                dev("r4", &[3, 0], 1000.),
            ],
        );
        let p = &go(&c, ".tf v(out) v1").unwrap()[0];
        // Independent hand calculation.
        let (r1, r2, r3, r4) = (2200., 3300., 1500., 1000.);
        let leg = r3 + r4;
        let shunt = r2 * leg / (r2 + leg);
        let gain = shunt / (r1 + shunt) * r4 / leg;
        let zin = r1 + shunt;
        let zout = r4 * (r3 + r1 * r2 / (r1 + r2)) / (r4 + r3 + r1 * r2 / (r1 + r2));
        close(p.traces[0].values[0], gain, 1e-12, 0.);
        close(p.traces[1].values[0], zin, 1e-12, 0.);
        close(p.traces[2].values[0], zout, 1e-12, 0.);
    }

    #[test]
    fn tf_with_inverting_amplifier_of_finite_gain() {
        for open_loop in [10., 1e3, 1e5] {
            let (r1, r2) = (1e3, 10e3);
            let c = ckt(
                &["in", "inn", "out"],
                vec![
                    vsrc("vin", 1, 0, 0., 0.),
                    dev("r1", &[1, 2], r1),
                    dev("r2", &[2, 3], r2),
                    dev("e1", &[3, 0, 0, 2], open_loop),
                ],
            );
            let p = &go(&c, ".tf v(out) vin").unwrap()[0];
            let gain = -(r2 / r1) / (1. + (1. + r2 / r1) / open_loop);
            close(p.traces[0].values[0], gain, 1e-9, 0.);
            close(p.traces[1].values[0], r1 + r2 / (1. + open_loop), 1e-9, 0.);
            assert!(p.traces[2].values[0].abs() < 1e-9);
        }
    }

    #[test]
    fn tf_with_current_source_input_and_current_output() {
        // 1 A pushed into node a: input impedance is the node resistance.
        let c = ckt(
            &["a"],
            vec![isrc("i1", 0, 1, 0., 0.), dev("r1", &[1, 0], 250.)],
        );
        let p = &go(&c, ".tf v(a) i1").unwrap()[0];
        close(p.traces[0].values[0], 250., 1e-12, 0.);
        close(p.traces[1].values[0], 250., 1e-12, 0.);
        close(p.traces[2].values[0], 250., 1e-12, 0.);
        assert_eq!(p.traces[1].name, "v(i1#input_impedance)");

        // Current into a load sensed by a 0 V source.
        let c = ckt(
            &["in", "s"],
            vec![
                vsrc("vin", 1, 0, 0., 0.),
                dev("r1", &[1, 2], 1e3),
                vsrc("vs", 2, 0, 0., 0.),
            ],
        );
        let p = &go(&c, ".tf i(vs) vin").unwrap()[0];
        close(p.traces[0].values[0], 1e-3, 1e-12, 0.);
        assert_eq!(p.traces[2].name, "v(vs#output_impedance)");
        close(p.traces[2].values[0], 1e3, 1e-12, 0.);
        // Same source on both ends reports the same resistance.
        let p = &go(&c, ".tf i(vin) vin").unwrap()[0];
        close(p.traces[1].values[0], p.traces[2].values[0], 0., 0.);
        close(p.traces[1].values[0], 1e3, 1e-12, 0.);
    }

    #[test]
    fn tf_open_input_is_reported_as_the_open_circuit_limit() {
        let c = ckt(
            &["g", "d"],
            vec![
                vsrc("vg", 1, 0, 0., 0.),
                dev("g1", &[2, 0, 1, 0], 2e-3),
                dev("r1", &[2, 0], 1e3),
            ],
        );
        let p = &go(&c, ".tf v(d) vg").unwrap()[0];
        close(p.traces[0].values[0], -2., 1e-12, 0.);
        // 1 V on the gate draws no current: the branch current is exactly 0.
        assert!(p.traces[1].values[0] > 1e12);
        close(p.traces[2].values[0], 1e3, 1e-12, 0.);
    }

    #[test]
    fn tf_refuses_nonsense() {
        let c = divider_fixture();
        for line in [
            ".tf",
            ".tf v(out)",
            ".tf v(out) vin extra",
            ".tf v(out) nosuch",
            ".tf v(out) r1",
            ".tf v(nosuch) vin",
            ".tf v(0) vin",
            ".tf v(out,out) vin",
            ".tf out vin",
            ".tf i(r1) vin",
            ".tf v(out",
            ".tf x(out) vin",
        ] {
            assert!(go(&c, line).is_err(), "accepted `{line}`");
        }
        // The unknown analysis keyword is refused as well.
        assert!(go(&c, ".pz v(out) vin").is_err());
        assert!(run(
            &c,
            &[],
            &mut Budget {
                context: Default::default(),
                cancel: &AtomicBool::new(false),
                start: Instant::now(),
                limits: Limits::Bounded,
                work: 1000,
                left: 1000,
                notes: Vec::new(),
            }
        )
        .is_err());
    }

    #[test]
    fn tf_singular_dc_system_fails() {
        let c = ckt(
            &["a", "b"],
            vec![
                vsrc("v1", 1, 0, 1., 0.),
                dev("c1", &[1, 2], 1e-9),
                dev("c2", &[2, 0], 1e-9),
            ],
        );
        assert!(go(&c, ".tf v(b) v1").is_err());
    }

    // ----- .noise -----------------------------------------------------------

    #[test]
    fn noise_fixture_values_and_plot_layout() {
        let mut c = divider_fixture();
        c.temp = 26.85;
        c.devices[0].source.ac = (1., 0.);
        let plots = go(&c, ".noise v(out) vin dec 5 10 10000").unwrap();
        assert_eq!(plots.len(), 2);
        assert_eq!(plots[0].name, "Noise Spectral Density Curves");
        assert_eq!(plots[0].axis, "Hz");
        assert_eq!(plots[0].x.len(), 16);
        close(plots[0].x[5], 100., 1e-12, 0.);
        assert!((trace(&plots[0], "onoise_spectrum")[0] - 2.87818e-9).abs() < 1e-12);
        close(
            trace(&plots[0], "inoise_spectrum")[0],
            (kt4(26.85) * 2000.).sqrt(),
            1e-12,
            0.,
        );
        assert_eq!(plots[1].name, "Integrated Noise");
        assert_eq!(plots[1].axis, "Integrated Noise");
        assert_eq!(plots[1].x, [0.]);
        assert!((trace(&plots[1], "v(onoise_total)")[0] - 2.87674e-7).abs() < 1e-10);
        // Flat spectrum integrates exactly.
        close(
            trace(&plots[1], "v(onoise_total)")[0],
            (kt4(26.85) * 500. * (10000. - 10.)).sqrt(),
            1e-9,
            0.,
        );
        close(
            trace(&plots[1], "v(inoise_total)")[0],
            (kt4(26.85) * 2000. * (10000. - 10.)).sqrt(),
            1e-9,
            0.,
        );
        assert_eq!(plots[0].traces[0].unit, "V/sqrt(Hz)");
        assert_eq!(plots[1].traces[0].unit, "V");
    }

    #[test]
    fn noise_rc_lowpass_matches_closed_forms() {
        let (r, cap) = (10e3, 1e-9);
        let c = rc(r, cap);
        let plots = go(&c, ".noise v(out) v1 dec 10 10 1meg").unwrap();
        let s_r = kt4(27.) * r;
        let p = &plots[0];
        assert_eq!(p.x.len(), 51);
        for (i, &f) in p.x.iter().enumerate() {
            let w = std::f64::consts::TAU * f * r * cap;
            close(
                trace(p, "onoise_spectrum")[i],
                (s_r / (1. + w * w)).sqrt(),
                1e-9,
                0.,
            );
            close(trace(p, "inoise_spectrum")[i], s_r.sqrt(), 1e-9, 0.);
        }
        let fc = 1. / (std::f64::consts::TAU * r * cap);
        let exact = (s_r * fc * ((1e6 / fc).atan() - (10. / fc).atan())).sqrt();
        close(trace(&plots[1], "v(onoise_total)")[0], exact, 5e-3, 0.);
        // ngspice 47 integrates the output at the upper endpoint gain.
        close(
            trace(&plots[1], "v(inoise_total)")[0],
            1.4405846338454085e-5,
            1e-6,
            0.,
        );
        // Input-referred density is flat, so its integral is exact.
        close(
            trace(&plots[1], "v(inoise_integral)")[0],
            (s_r * (1e6 - 10.)).sqrt(),
            1e-6,
            0.,
        );
    }

    #[test]
    fn noise_through_a_nonreciprocal_amplifier_uses_the_adjoint_system() {
        // Rs and Rg noise reach the output through the transconductance, the
        // load resistor noise sees the load only. The matrix is not symmetric.
        let (rs, rg, gm, rl, cl) = (1e3, 100e3, 4e-3, 5e3, 2e-9);
        let c = ckt(
            &["in", "g", "out"],
            vec![
                vsrc("v1", 1, 0, 0., 1.),
                dev("rs", &[1, 2], rs),
                dev("rg", &[2, 0], rg),
                dev("g1", &[3, 0, 2, 0], gm),
                dev("rl", &[3, 0], rl),
                dev("cl", &[3, 0], cl),
            ],
        );
        let plots = go(&c, ".noise v(out) v1 dec 3 100 1meg").unwrap();
        let p = &plots[0];
        let zg = rs * rg / (rs + rg);
        let k = kt4(27.);
        for (i, &f) in p.x.iter().enumerate() {
            let w = std::f64::consts::TAU * f;
            let zl = Z::new(1., 0.) / Z::new(1. / rl, w * cl);
            let zl2 = zl.abs().powi(2);
            let s_out = (k / rs + k / rg) * zg * zg * gm * gm * zl2 + k / rl * zl2;
            close(trace(p, "onoise_spectrum")[i], s_out.sqrt(), 1e-9, 0.);
            let gain = gm * zl.abs() * rg / (rs + rg);
            close(
                trace(p, "inoise_spectrum")[i],
                (s_out / (gain * gain)).sqrt(),
                1e-9,
                0.,
            );
        }
        // The same amplifier through .tf: gain -gm*RL, output impedance RL.
        let p = &go(&c, ".tf v(out) v1").unwrap()[0];
        close(p.traces[0].values[0], -gm * rl * rg / (rs + rg), 1e-9, 0.);
        close(p.traces[2].values[0], rl, 1e-9, 0.);
    }

    #[test]
    fn noise_is_referred_to_current_sources_in_amperes() {
        let c = ckt(
            &["a"],
            vec![isrc("i1", 0, 1, 0., 1.), dev("r1", &[1, 0], 2e3)],
        );
        let plots = go(&c, ".noise v(a) i1 lin 3 100 300").unwrap();
        let p = &plots[0];
        assert_eq!(p.x, [100., 200., 300.]);
        close(
            trace(p, "onoise_spectrum")[1],
            (kt4(27.) * 2e3).sqrt(),
            1e-12,
            0.,
        );
        close(
            trace(p, "inoise_spectrum")[1],
            (kt4(27.) / 2e3).sqrt(),
            1e-12,
            0.,
        );
        assert_eq!(p.traces[1].unit, "A/sqrt(Hz)");
        assert_eq!(plots[1].traces[1].unit, "A");
    }

    #[test]
    fn noise_summary_keeps_every_nth_point_and_device_contributions() {
        let c = ckt(
            &["in", "out"],
            vec![
                vsrc("v1", 1, 0, 0., 1.),
                dev("r1", &[1, 2], 1e3),
                dev("r2", &[2, 0], 3e3),
            ],
        );
        let plots = go(&c, ".noise v(out) v1 dec 4 10 10k 4").unwrap();
        let p = &plots[0];
        assert_eq!(p.x.len(), 4); // steps 0, 4, 8 and 12 of 13
        assert_eq!(p.x.len(), p.traces[0].values.len());
        for (f, e) in p.x.iter().zip([10., 100., 1000., 10000.]) {
            close(*f, e, 1e-9, 0.);
        }
        for i in 0..p.x.len() {
            let sq = |name: &str| trace(p, name)[i].powi(2);
            close(
                sq("onoise_r1") + sq("onoise_r2"),
                sq("onoise_spectrum"),
                1e-12,
                0.,
            );
            // Divider seen by r1: parallel of source (0) -> r1 noise shorted at out.
            let r_par = 1e3 * 3e3 / 4e3;
            close(sq("onoise_spectrum"), kt4(27.) * r_par, 1e-12, 0.);
        }
        let t = &plots[1];
        let total = trace(t, "v(onoise_total)")[0].powi(2);
        let parts =
            trace(t, "v(onoise_total_r1)")[0].powi(2) + trace(t, "v(onoise_total_r2)")[0].powi(2);
        close(total, parts, 1e-12, 0.);
        assert!(t.traces.iter().any(|t| t.name == "v(inoise_total_r1)"));
    }

    #[test]
    fn noise_instance_temperature_and_noisy_switch() {
        let mut c = divider_fixture();
        c.devices[0].source.ac = (1., 0.);
        c.devices[1].params.insert("noisy".into(), 0.);
        c.devices[2].params.insert("temp".into(), 127.);
        let p = &go(&c, ".noise v(out) vin lin 1 1k 1k").unwrap();
        assert_eq!(p.len(), 1);
        // Only r2 contributes, at 400.15 K, seen as r2 || r1.
        close(
            trace(&p[0], "onoise_spectrum")[0],
            (kt4(127.) * 250.).sqrt(),
            1e-12,
            0.,
        );
        // Quiet everywhere: a legitimate zero spectrum.
        c.devices[2].params.insert("noisy".into(), 0.);
        let p = &go(&c, ".noise v(out) vin lin 1 1k 1k").unwrap();
        assert_eq!(trace(&p[0], "onoise_spectrum"), [0.]);
    }

    #[test]
    fn noise_single_frequency_has_no_integrated_plot() {
        let mut c = divider_fixture();
        c.devices[0].source.ac = (1., 0.);
        for line in [
            ".noise v(out) vin dec 5 1k 1k",
            ".noise v(out) vin lin 1 1k 5k",
            ".noise v(out) vin lin 7 1k 1k",
        ] {
            let p = go(&c, line).unwrap();
            assert_eq!(p.len(), 1, "{line}");
            assert_eq!(p[0].x, [1000.], "{line}");
        }
    }

    #[test]
    fn noise_octave_and_linear_grids() {
        let mut c = divider_fixture();
        c.devices[0].source.ac = (1., 0.);
        let p = &go(&c, ".noise v(out) vin oct 1 100 800").unwrap()[0];
        assert_eq!(p.x.len(), 4);
        close(p.x[3], 800., 1e-9, 0.);
        let p = &go(&c, ".noise v(out) vin lin 5 0 100").unwrap()[0];
        assert_eq!(p.x, [0., 25., 50., 75., 100.]);
        assert!(trace(p, "onoise_spectrum").iter().all(|v| v.is_finite()));
    }

    #[test]
    fn noise_refuses_nonsense() {
        let mut c = divider_fixture();
        for line in [
            ".noise",
            ".noise v(out) vin dec 5 10",
            ".noise v(out) vin dec 5 10 1k 1 2",
            ".noise v(out) nosuch dec 5 10 1k",
            ".noise v(out) r1 dec 5 10 1k",
            ".noise v(out) vin dec 0 10 1k",
            ".noise v(out) vin dec -1 10 1k",
            ".noise v(out) vin dec 5.5 10 1k",
            ".noise v(out) vin dec 5 0 1k",
            ".noise v(out) vin dec 5 1k 10",
            ".noise v(out) vin dec 5 -10 1k",
            ".noise v(out) vin lin 5 -10 1k",
            ".noise v(out) vin foo 5 10 1k",
            ".noise v(out) vin dec 5 abc 1k",
            ".noise v(out) vin dec 5 10 1k x",
            ".noise v(out) vin dec 5 10 1k -1",
            ".noise i(vin) vin dec 5 10 1k",
            ".noise v(0) vin dec 5 10 1k",
            ".noise v(nosuch) vin dec 5 10 1k",
            ".noise v(out) vin dec 1000000 1 1e300",
            ".noise v(out) vin dec 100000 1 1e12",
        ] {
            c.devices[0].source.ac = (1., 0.);
            assert!(go(&c, line).is_err(), "accepted `{line}`");
        }
        // No AC magnitude on the input source.
        c.devices[0].source.ac = (0., 0.);
        assert!(go(&c, ".noise v(out) vin dec 5 10 1k")
            .unwrap_err()
            .contains("no AC value"));
    }

    #[test]
    fn noise_refuses_invalid_resistance_and_budget_cancellation() {
        let mut c = divider_fixture();
        c.devices[0].source.ac = (1., 0.);
        c.devices[1].value = -5.;
        assert!(go(&c, ".noise v(out) vin dec 5 10 1k").is_err());
        let c = divider_fixture();
        let mut c2 = c.clone();
        c2.devices[0].source.ac = (1., 0.);
        let flag = AtomicBool::new(true);
        let mut b = Budget {
            context: Default::default(),
            cancel: &flag,
            start: Instant::now(),
            limits: Limits::Bounded,
            work: 1_000_000,
            left: 1_000_000,
            notes: Vec::new(),
        };
        let err = run(&c2, &strings(".noise v(out) vin dec 5 10 1k"), &mut b).unwrap_err();
        assert!(err.contains("cancelled"));
        let mut b = Budget {
            context: Default::default(),
            cancel: &AtomicBool::new(false),
            start: Instant::now(),
            limits: Limits::Bounded,
            work: 1_000_000,
            left: 10,
            notes: Vec::new(),
        };
        assert!(run(&c2, &strings(".noise v(out) vin dec 5 10 1k"), &mut b).is_err());
    }

    #[test]
    fn power_law_integration_is_exact_for_one_over_f_squared_spectra() {
        // The single-pole low pass above its corner follows f^-2; a pure power
        // law segment must integrate exactly through the fitted exponent.
        let s = Segment::new(200., 100.);
        let law = |f: f64| 5. / (f * f);
        let got = s.integrate(law(200.), law(200.).ln(), law(100.).ln());
        close(got, 5. * (1. / 100. - 1. / 200.), 1e-12, 0.);
        // k = -1 takes the logarithmic branch.
        let law = |f: f64| 3. / f;
        let got = s.integrate(law(200.), law(200.).ln(), law(100.).ln());
        close(got, 3. * (2_f64).ln(), 1e-12, 0.);
        // Flat spectra and zero width.
        assert_eq!(
            Segment::new(5., 3.).integrate(2., 2_f64.ln(), 2_f64.ln()),
            4.
        );
        assert_eq!(Segment::new(3., 3.).integrate(2., 0., 1.), 0.);
    }

    // ----- .sens ------------------------------------------------------------

    fn bridge() -> Circuit {
        ckt(
            &["s", "a", "b"],
            vec![
                vsrc("v1", 1, 0, 12., 0.),
                isrc("i1", 0, 2, 1e-3, 0.),
                dev("r1", &[1, 2], 1e3),
                dev("r2", &[2, 0], 2200.),
                dev("r3", &[1, 3], 3300.),
                dev("r4", &[3, 0], 4700.),
                dev("r5", &[2, 3], 1e4),
            ],
        )
    }

    #[test]
    fn parsed_resistor_noise_at_dc() {
        let deck="divider\nvin in 0 dc 1 ac 1\nr1 in out 1k\nr2 out 0 1k\n.noise v(out) vin lin 5 0 100 1\n.end";
        let plots = crate::run(deck, &AtomicBool::new(false)).unwrap().0;
        let expected = (kt4(27.) * 500.).sqrt();
        assert_eq!(plots[0].x, [0., 25., 50., 75., 100.]);
        assert_eq!(trace(&plots[0], "onoise_r1_1overf"), [0.; 5]);
        for &v in trace(&plots[0], "onoise_spectrum") {
            close(v, expected, 1e-12, 0.)
        }
        close(
            trace(&plots[1], "v(onoise_total)")[0],
            10. * expected,
            1e-12,
            0.,
        );
        let active = deck.replace("r1 in out 1k", "r1 in out 1k rm\n.model rm r kf=1e-20");
        assert!(crate::run(&active, &AtomicBool::new(false))
            .unwrap_err()
            .contains("noise density at 0 Hz"));
    }

    #[test]
    fn prepared_sensitivity_restores_model_and_instance_after_both_probes() {
        let mut mos = dev("m1", &[1, 2, 0, 0], 0.);
        mos.model.kind = "nmos".into();
        mos.model.params = [("kp".into(), 1e-4), ("vto".into(), 0.5)].into();
        mos.params = [("w".into(), 2e-6), ("l".into(), 1e-6)].into();
        let mut work = ckt(&["d", "g"], vec![mos]);
        work.allocate_internal_nodes().unwrap();
        let x = [0., 1., 1.2];
        let base = system(&work, &x).unwrap();
        let cancel = AtomicBool::new(false);
        let mut budget = crate::new_budget(&cancel);
        for knob in [Knob::Instance("w".into()), Knob::Model("kp".into())] {
            let mut p = Param {
                device: 0,
                knob,
                name: String::new(),
                unit: "",
                value: 0.,
            };
            p.value = read(&work, &p);
            let mut uncached = work.clone();
            uncached.devices[0].prepared = None;
            let result = partial(&mut work, &x, &p, 1e-4, &mut budget).unwrap();
            assert_ne!(result.0[1], 0.);
            assert_eq!(
                result,
                partial(&mut uncached, &x, &p, 1e-4, &mut budget).unwrap()
            );
            assert_eq!(system(&work, &x).unwrap(), base);
        }
    }

    #[test]
    fn sensitivity_keeps_continuous_parameters_without_perturbing_selectors() {
        let soi="level=57 tox=4n tsi=55n tbox=120n vth0=.4 k1=.55 k2=-.02 u0=450 vsat=100000 nch=2e17 capmod=2";
        for (model, instance) in [
            ("level=54 capmod=2 mobmod=0 vth0=.4", "nf=1"),
            ("level=49 capmod=2 mobmod=1 vth0=.4", ""),
            (soi, ""),
        ] {
            let deck = format!(
                "sens
vdd dd 0 1.2
rd dd d 1k
vg g 0 .8
m1 d g 0 0 mm w=1u l=100n {instance}
.model mm nmos({model})
.sens v(d)
.end"
            );
            let p = sensitivity_deck(&deck);
            assert!(!p
                .traces
                .iter()
                .any(|t| t.name.contains("mod)") || t.name.contains("m1_nf")));
            let solve = |v: f64| {
                let source = deck
                    .replace(".sens v(d)", ".op")
                    .replace("vth0=.4", &format!("vth0={v}"));
                trace(&sensitivity_deck(&source), "v(d)")[0]
            };
            let h = 1e-5;
            let fd = (solve(0.4 + h) - solve(0.4 - h)) / (2. * h);
            close(trace(&p, "d(v(d))/d(m1:vth0)")[0], fd, 1e-5, 1e-10);
        }
    }

    #[test]
    fn sensitivity_distinguishes_model_and_instance_fields() {
        let mut d = dev("m1", &[1, 2, 0, 0], 0.);
        d.model.params.insert("level".into(), 68.);
        assert!(!continuous(&d, "nf", true));
        for flag in ["cogidl", "corsrd", "cothrml", "coign"] {
            assert!(!continuous(&d, flag, false));
        }
        d.name = "q1".into();
        assert!(continuous(&d, "nf", false));
        assert!(continuous(&d, "icbar", false));
        assert!(!continuous(&d, "icvbe", true));
        for flag in ["flsh", "flnqs", "tunode"] {
            assert!(!continuous(&d, flag, false));
        }
    }

    #[test]
    fn multiplier_sensitivity_includes_the_control_bias() {
        let p=sensitivity_deck("mult\nvx x 0 dc 0 ac 1\nvy yy 0 dc 4\nr1 yy y 1k\nr2 y 0 1k\na1 [x y] out mu\n.model mu mult\n.sens v(out) ac lin 1 1k 1k\n.end");
        // Gain is 4 R2 / (R1+R2), evaluated at equal resistances.
        for (name, expected) in [("r1", -1e-3), ("r2", 1e-3)] {
            let key = format!("d(v(out))/d({name})");
            let angle = trace(&p, &format!("phase({key})"))[0].to_radians();
            close(trace(&p, &key)[0] * angle.cos(), expected, 1e-7, 0.);
        }
    }

    #[test]
    fn hfet_sensitivity_tracks_dispersion() {
        let deck="HFET\nvd d 0 2 ac 1\nvg g 0 .8\nz1 d g 0 mm m=1\n.model mm nhfet(level=5 gatemod=0 kappa=.7 delf=500meg fgds=1g lambda=.15)\n.sens i(vd) ac lin 3 500meg 2g\n.end";
        let p = sensitivity_deck(deck);
        assert!(!p.traces.iter().any(|t| t.name.contains("gatemod")));
        // Central differences of independent ngspice-47 .ac runs with
        // +/- 1e-4 relative changes, evaluated at the sweep endpoints.
        for (name, expected) in [
            ("z1:kappa", [-1.53036059678e-5, -1.07191911026e-4]),
            ("z1_m", [-4.2636011325e-4, -4.90681926791e-4]),
            ("z1:lambda", [-2.76041780512e-3, -3.17685959308e-3]),
            ("z1:delf", [-6.73615646867e-14, -1.17711457825e-13]),
            ("z1:fgds", [4.12724208133e-14, 2.22734935921e-13]),
        ] {
            let key = format!("d(i(vd))/d({name})");
            for (i, want) in [0, 2].into_iter().zip(expected) {
                let mag = trace(&p, &key)[i];
                let angle = trace(&p, &format!("phase({key})"))[i].to_radians();
                close(mag * angle.cos(), want, 1e-6, 0.);
                if name == "z1_m" && i == 2 {
                    close(mag * angle.sin(), -1.40364550882e-5, 1e-6, 0.);
                }
            }
        }
    }

    // Reference derivatives below are from separate ngspice-47 OP/AC
    // solves. Central steps are 1e-4 relative. For reverse leakage use
    // a three-point forward difference at zero with a 1e-10 A step.
    #[test]
    fn semiconductor_dc_card_edits() {
        for (device,output,key,expected) in [
          ("v1 in 0 .7\nr1 in a 100\nd1 a 0 dm\n.model dm d(is=1e-14 n=1.05 rs=5)","a","d1:rs",0.00020863436367),
          ("vdd vdd 0 5\nvin in 0 1.5\nrg in g 100\nrd vdd d 5k\nrs s 0 500\nm1 d g s 0 mm w=20u l=1u\n.model mm nmos(level=1 kp=50u vto=.8 gamma=.4 phi=.65 lambda=.03 rsh=10 js=1e-8 tox=20n)","d","m1:rsh",0.00053224062624),
          ("vdd vdd 0 12\nvin in 0 -1\nrg in g 100\nrd vdd d 2k\nrs s 0 200\nj1 d g s jm\n.model jm njf(vto=-2 beta=1m lambda=.02 rd=10 rs=10 is=1e-14)","d","j1:is",-3093.012344),
        ]{
            let p=sensitivity_deck(&format!("card edits\n{device}\n.sens v({output})\n.end"));
            close(trace(&p,&format!("d(v({output}))/d({key})"))[0],expected,1e-5,0.);
        }
    }

    #[test]
    fn mos6_inherited_channel_modulation() {
        let run = |extra: &str| {
            sensitivity_deck(&format!("MOS6
vdd vdd 0 5
vin in 0 1.5
rg in g 100
rd vdd d 5k
rs s 0 500
m1 d g s 0 mm w=20u l=1u
.model mm nmos(level=6 vto=.8 kv=2 nv=.5 kc=5e-5 nc=1 gamma=.4 phi=.65 lambda=.03 lambda1=0 sigma=.01 tox=20n {extra})
.sens v(d)
.end"))
        };
        let p = run("");
        assert_eq!(trace(&p, "d(v(d))/d(m1:lambda)")[0], 0.);
        for key in ["m1:lambda0", "@mm[lambda]"] {
            close(
                trace(&p, &format!("d(v(d))/d({key})"))[0],
                -2.97041768175,
                1e-6,
                0.,
            );
        }
        let explicit = run("lambda0=.05");
        assert_eq!(trace(&explicit, "d(v(d))/d(m1:lambda)")[0], 0.);
        assert!(!explicit
            .traces
            .iter()
            .any(|t| t.name.contains("@mm[lambda]")));
        assert!(trace(&explicit, "d(v(d))/d(m1:lambda0)")[0] < 0.);
    }

    #[test]
    fn gp_reverse_leakage_and_gain_sensitivity() {
        let run = |cmd: &str| {
            sensitivity_deck(&format!("common emitter
vcc vcc 0 12
vin in 0 .7 ac 1
rb in b 1k
rc vcc c 2k
re e 0 100
ce e 0 100u
q1 c b e qn
.model qn npn(is=1e-15 bf=120 br=4 nf=1 nr=1 vaf=80 var=20 ikf=.05 ikr=.02 ise=1e-14 ne=1.5 isc=1e-14 nc=2 rb=80 rbm=20 irb=1e-4 re=1 rc=5
+ cje=1p vje=.75 mje=.33 cjc=.6p vjc=.7 mjc=.4 xcjc=.5 tf=.3n xtf=2 vtf=5 itf=.05 tr=20n cjs=1p vjs=.6 mjs=.4)
.sens v(c) {cmd}
.end"))
        };
        let dc = run("");
        let ac = run("ac lin 1 100 100");
        assert_eq!(ac.x, [100.]);
        for (key, value, re, im) in [
            ("isc", -11553.75056, -278140.90439, -69943.80360),
            ("bf", -0.00015234029, -0.01272308832, -0.00307313591),
            ("nf", 6.070512248, 193.59733315, 48.64499077),
        ] {
            let key = format!("d(v(c))/d(q1:{key})");
            close(trace(&dc, &key)[0], value, 1e-5, 0.);
            let mag = trace(&ac, &key)[0];
            let phase = trace(&ac, &format!("phase({key})"))[0].to_radians();
            close(mag * phase.cos(), re, 2e-5, 0.);
            close(mag * phase.sin(), im, 2e-5, 0.);
        }
    }

    fn sensitivity_deck(deck: &str) -> Plot {
        crate::run(deck, &AtomicBool::new(false))
            .unwrap()
            .0
            .remove(0)
    }

    // Same device topology and operating point as the ngspice differential
    // pair regression. Equal card values deliberately have different names.
    fn differential_pair(rb: f64, cmd: &str) -> Plot {
        sensitivity_deck(&format!(
            "differential pair
.model right npn(bf=80 rb={rb} ccs=2p tf=.3n tr=6n cje=3p cjc=2p va=50)
.model left npn(bf=80 rb=100 ccs=2p tf=.3n tr=6n cje=3p cjc=2p va=50)
q1 a br tail right
q2 b bl tail left
q3 ref ref ee left
q4 tail ref ee right
rs1 dr br 1k
rs2 bl dl 1k
rc1 a cc 10k
rc2 b cc 10k
rbias ref cc 20k
vcm dl 0 0 ac 1
vdm dl dr 0 ac 1
vcc cc 0 12
vee ee 0 -12
{cmd}
.end"
        ))
    }

    #[test]
    fn gp_defaults_aliases_and_independent_shared_model_edit() {
        let p = differential_pair(100., ".sens v(b,a)");
        let get = |name: &str| trace(&p, &format!("d(v(b,a))/d({name})"))[0];
        // ngspice-42 device partials, also checked by editing a separate
        // Q1 card with RBM held at the resolved 100 ohms.
        for (key, value) in [
            ("q1:is", 4.5500078e16),
            ("q1:bf", 0.018519344),
            ("q1:nf", -133.97058),
            ("q1:vaf", -0.01143805),
            ("q1:rb", -0.0014879445),
            ("q1:rbm", 0.000141085),
            ("q1:tnom", -0.6960348),
            ("q1_area", 4.684694),
            ("q1_m", 4.684694),
            ("q1_temp", 0.2496894),
        ] {
            close(get(key), value, 3e-5, 0.);
        }
        assert!(get("q4:bf").abs() < 1e-11);
        assert!(p
            .traces
            .iter()
            .all(|t| !t.name.contains(":va)") && !t.name.contains(":ccs)")));
        close(get("@left[bf]"), -get("@right[bf]"), 1e-8, 0.);
        let output = |r| {
            let op = differential_pair(r, ".op");
            trace(&op, "v(b)")[0] - trace(&op, "v(a)")[0]
        };
        let h = 0.01;
        let slope = (output(100. + h) - output(100. - h)) / (2. * h);
        close(get("@right[rb]"), slope, 1e-5, 0.);
    }

    #[test]
    fn gp_ac_base_resistance_matches_ngspice_bias_perturbation() {
        let p = differential_pair(100., ".sens v(b,a) ac lin 1 1k 1k");
        let name = "d(v(b,a))/d(@right[rbm])";
        let z = Z::from_polar(
            trace(&p, name)[0],
            trace(&p, &format!("phase({name})"))[0].to_radians(),
        );
        // ngspice-42 AC outputs from two independent operating points,
        // RBM = 100 +/- 0.0002 ohms on the right model.
        close(z.re, -0.01336156224, 1e-5, 0.);
        close(z.im, 3.41502057e-5, 1e-5, 0.);
    }

    #[test]
    fn shared_diode_ac_partial_matches_card_edit_including_phase() {
        let simulate = |cap: f64, cmd: &str| {
            sensitivity_deck(&format!(
                "paired junctions
vin in 0 0 ac 1
ra in a 1k
rb a b 3k
da a 0 jj
db b 0 jj
.model jj d(cj0={cap:e} js=1e-14)
{cmd}
.end"
            ))
        };
        let phasor = |p: &Plot, name: &str| {
            Z::from_polar(
                trace(p, name)[0],
                trace(p, &format!("phase({name})"))[0].to_radians(),
            )
        };
        let c = 20e-12;
        let h = c * 1e-4;
        let ac = |cap| phasor(&simulate(cap, ".ac lin 1 2meg 2meg"), "v(b)");
        let delta = ac(c + h) - ac(c - h);
        let p = simulate(c, ".sens v(b) ac lin 1 2meg 2meg");
        let z = phasor(&p, "d(v(b))/d(@jj[cjo])");
        close(z.re, delta.re / (2. * h), 2e-6, 1e-9);
        close(z.im, delta.im / (2. * h), 2e-6, 1e-9);
    }

    #[test]
    fn shared_totals_use_lexical_model_identity() {
        let p = sensitivity_deck(
            "qualified names
vin in 0 .5
x1 in left block
vother other 0 .5
x2 other right block
.subckt block in out
.model local d(js=1e-14)
r1 in out 1k
d1 out 0 local
d2 out 0 local
.ends
.sens v(left)
.end",
        );
        assert!(trace(&p, "d(v(left))/d(@x1:local[is])")[0].abs() > 1.);
        assert_eq!(trace(&p, "d(v(left))/d(@x2:local[is])")[0], 0.);
    }

    #[test]
    fn dc_sensitivity_of_a_bridge_matches_reference_partials() {
        let p = &go(&bridge(), ".sens v(a,b)").unwrap()[0];
        assert_eq!(p.name, "Sensitivity Analysis");
        assert_eq!(p.axis, "Sensitivity Analysis");
        assert_eq!(p.x, [0.]);
        // Values from the independent nodal reference of the oracle corpus.
        for (name, expected, unit) in [
            ("r1", -0.0017234936787469124, "V/ohm"),
            ("r2", 0.0009939076200908433, "V/ohm"),
            ("r3", 0.000657085470896221, "V/ohm"),
            ("r4", -0.0005101963654899639, "V/ohm"),
            ("r5", 3.109383289201517e-05, "V/ohm"),
            ("v1", 0.07920007920048099, "V/V"),
            ("i1", 544.5005445103845, "V/A"),
        ] {
            let full = format!("d(v(a,b))/d({name})");
            close(trace(p, &full)[0], expected, 1e-6, 1e-12);
            assert_eq!(p.traces.iter().find(|t| t.name == full).unwrap().unit, unit);
        }
        assert_eq!(p.traces.len(), 7);
    }

    #[test]
    fn dc_sensitivity_agrees_with_brute_force_resolves() {
        let c = bridge();
        let p = &go(&c, ".sens v(a,b)").unwrap()[0];
        let flag = AtomicBool::new(false);
        for (i, d) in c.devices.iter().enumerate() {
            let value = |scale: f64| {
                let mut c = c.clone();
                c.devices[i].value *= scale;
                let mut b = Budget {
                    context: Default::default(),
                    cancel: &flag,
                    start: Instant::now(),
                    limits: Limits::Bounded,
                    work: 8_000_000_000,
                    left: 8_000_000,
                    notes: Vec::new(),
                };
                let x = solve(&c, &mut b).unwrap();
                x[2] - x[3]
            };
            let h = 1e-4;
            let numeric = (value(1. + h) - value(1. - h)) / (2. * h * d.value);
            close(
                trace(p, &format!("d(v(a,b))/d({})", d.name))[0],
                numeric,
                1e-6,
                1e-12,
            );
        }
    }

    #[test]
    fn dc_sensitivity_covers_controlled_sources_and_current_outputs() {
        // vout = -gm * RL * vin
        let c = ckt(
            &["in", "out"],
            vec![
                vsrc("vin", 1, 0, 0.5, 0.),
                dev("g1", &[2, 0, 1, 0], 2e-3),
                dev("rl", &[2, 0], 5e3),
            ],
        );
        let p = &go(&c, ".sens v(out)").unwrap()[0];
        let (gm, rl, vin) = (2e-3, 5e3, 0.5);
        close(trace(p, "d(v(out))/d(g1)")[0], -rl * vin, 1e-6, 0.);
        close(trace(p, "d(v(out))/d(rl)")[0], -gm * vin, 1e-6, 0.);
        close(trace(p, "d(v(out))/d(vin)")[0], -gm * rl, 1e-6, 0.);
        // Branch current of the source: i = 0 (no load on the gate).
        let p = &go(
            &ckt(
                &["in"],
                vec![vsrc("v1", 1, 0, 3., 0.), dev("r1", &[1, 0], 1e3)],
            ),
            ".sens i(v1)",
        )
        .unwrap()[0];
        close(trace(p, "d(i(v1))/d(v1)")[0], -1e-3, 1e-6, 0.);
        close(trace(p, "d(i(v1))/d(r1)")[0], 3. / 1e6, 1e-6, 0.);
        assert_eq!(p.traces[0].unit, "A/V");
    }

    #[test]
    fn dc_sensitivity_of_a_zero_valued_parameter_uses_one_sided_steps() {
        let c = ckt(
            &["a"],
            vec![vsrc("v1", 1, 0, 0., 0.), dev("r1", &[1, 0], 1e3)],
        );
        let p = &go(&c, ".sens i(v1)").unwrap()[0];
        close(trace(p, "d(i(v1))/d(v1)")[0], -1e-3, 1e-6, 0.);
    }

    #[test]
    fn ac_sensitivity_of_an_rc_lowpass_matches_closed_forms() {
        let (r, cap) = (1e3, 1e-6);
        let p = &go(&rc(r, cap), ".sens v(out) ac dec 2 10 1000").unwrap()[0];
        assert_eq!(p.axis, "Hz");
        assert_eq!(p.x.len(), 5);
        close(p.x[2], 100., 1e-9, 0.);
        for (i, &f) in p.x.iter().enumerate() {
            let w = std::f64::consts::TAU * f;
            let h = Z::new(1., 0.) / Z::new(1., w * r * cap);
            let h2 = h * h;
            let expectations = [
                ("d(v(out))/d(r1)", Z::new(0., -w * cap) * h2),
                ("d(v(out))/d(c1)", Z::new(0., -w * r) * h2),
                ("d(v(out))/d(v1.acmag)", h),
            ];
            for (name, z) in expectations {
                close(trace(p, name)[i], z.abs(), 1e-6, 1e-15);
                let phase = trace(p, &format!("phase({name})"))[i];
                close(phase, z.arg().to_degrees(), 1e-6, 1e-6);
            }
        }
        let t = p
            .traces
            .iter()
            .find(|t| t.name == "d(v(out))/d(c1)")
            .unwrap();
        assert_eq!(t.unit, "V/F");
        let t = p
            .traces
            .iter()
            .find(|t| t.name == "phase(d(v(out))/d(r1))")
            .unwrap();
        assert_eq!(t.unit, "deg");
    }

    #[test]
    fn ac_sensitivity_includes_phase_of_excitation_inductors_and_coupling() {
        // L-R divider driven with a 30 degree phase on the source.
        let mut c = ckt(
            &["in", "out"],
            vec![
                vsrc("v1", 1, 0, 0., 2.),
                dev("l1", &[1, 2], 1e-3),
                dev("r1", &[2, 0], 100.),
            ],
        );
        c.devices[0].source.ac = (2., 30.);
        let p = &go(&c, ".sens v(out) ac lin 3 1k 5k").unwrap()[0];
        for (i, &f) in p.x.iter().enumerate() {
            let w = std::f64::consts::TAU * f;
            let (l, r) = (1e-3, 100.);
            let z = Z::new(r, w * l);
            let phase = Z::new(30_f64.to_radians().cos(), 30_f64.to_radians().sin());
            let h = Z::new(r, 0.) / z;
            // d/dL = -jw r / z^2 * vac ; d/d(acmag) = phase * h
            let dl = Z::new(0., -w * r) / (z * z) * phase * Z::new(2., 0.);
            close(trace(p, "d(v(out))/d(l1)")[i], dl.abs(), 1e-6, 1e-12);
            let dm = phase * h;
            close(trace(p, "d(v(out))/d(v1.acmag)")[i], dm.abs(), 1e-6, 1e-12);
            close(
                trace(p, "phase(d(v(out))/d(v1.acmag))")[i],
                dm.arg().to_degrees(),
                1e-6,
                1e-6,
            );
            let dr = Z::new(0., w * l) / (z * z) * phase * Z::new(2., 0.);
            close(trace(p, "d(v(out))/d(r1)")[i], dr.abs(), 1e-6, 1e-12);
        }
    }

    #[test]
    fn ac_sensitivity_agrees_with_brute_force_on_a_feedback_network() {
        // Gain stage with VCVS and capacitive feedback.
        let c = ckt(
            &["in", "inn", "out"],
            vec![
                vsrc("vin", 1, 0, 0., 1.),
                dev("r1", &[1, 2], 2e3),
                dev("rf", &[2, 3], 9e3),
                dev("cf", &[2, 3], 5e-9),
                dev("e1", &[3, 0, 0, 2], 200.),
                dev("cl", &[3, 0], 1e-9),
            ],
        );
        let p = &go(&c, ".sens v(out) ac dec 3 100 10k").unwrap()[0];
        let ac_out = |c: &Circuit, f: f64| -> Z {
            let flag = AtomicBool::new(false);
            let mut b = Budget {
                context: Default::default(),
                cancel: &flag,
                start: Instant::now(),
                limits: Limits::Bounded,
                work: 8_000_000_000,
                left: 8_000_000,
                notes: Vec::new(),
            };
            let x = solve(c, &mut b).unwrap();
            let l = linearize(c, &x).unwrap();
            let s = matrix::complex(ac_matrix(&l, f), ac_rhs(c)).unwrap();
            s[3] - s[0]
        };
        for name in ["r1", "rf", "cf", "e1", "cl"] {
            let i = c.devices.iter().position(|d| d.name == name).unwrap();
            for (k, &f) in p.x.iter().enumerate() {
                let h = 1e-5;
                let mut hi = c.clone();
                hi.devices[i].value *= 1. + h;
                let mut lo = c.clone();
                lo.devices[i].value *= 1. - h;
                let d = (ac_out(&hi, f) - ac_out(&lo, f)) / Z::new(2. * h * c.devices[i].value, 0.);
                let tag = format!("d(v(out))/d({name})");
                let floor = if name == "cl" { 0.1 } else { 1e-14 };
                close(trace(p, &tag)[k], d.abs(), 1e-6, floor);
                if name != "cl" {
                    let got = trace(p, &format!("phase({tag})"))[k];
                    let wrapped = (got - d.arg().to_degrees() + 540.).rem_euclid(360.) - 180.;
                    assert!(
                        wrapped.abs() < 1e-4,
                        "{tag}: {got} vs {}",
                        d.arg().to_degrees()
                    );
                }
            }
        }
    }

    #[test]
    fn sens_refuses_nonsense() {
        let mut c = rc(1e3, 1e-6);
        for line in [
            ".sens",
            ".sens out",
            ".sens v(out) ac",
            ".sens v(out) ac dec 2 10",
            ".sens v(out) dc",
            ".sens v(out) ac foo 2 10 1k",
            ".sens v(out) ac dec 0 10 1k",
            ".sens v(out) ac dec 2 0 1k",
            ".sens v(out) ac dec 2 1k 10",
            ".sens v(out) ac dec x 10 1k",
            ".sens v(out) ac dec 2 10 1k 5",
            ".sens v(0)",
            ".sens v(nosuch)",
            ".sens i(r1)",
            ".sens i(nosuch)",
            ".sens v(out) ac dec 1000000 1 1e300",
        ] {
            assert!(go(&c, line).is_err(), "accepted `{line}`");
        }
        // Without any AC source there is nothing to differentiate.
        c.devices[0].source.ac = (0., 0.);
        assert!(go(&c, ".sens v(out) ac dec 2 10 1k")
            .unwrap_err()
            .contains("AC value"));
        // A circuit with nothing to perturb.
        let c = ckt(
            &["a"],
            vec![isrc("i1", 0, 1, 0., 0.), vsrc("vx", 1, 0, 0., 0.)],
        );
        assert!(go(&c, ".sens i(vx) ac dec 2 10 1k")
            .unwrap_err()
            .contains("no parameters"));
    }

    #[test]
    fn sens_grid_matches_reference_counting() {
        let g = sens_grid("dec", "2", "10", "1000", Limits::Bounded).unwrap();
        assert_eq!(g.len(), 5);
        close(g[1], 10. * 10_f64.sqrt(), 1e-12, 0.);
        assert_eq!(
            sens_grid("dec", "5", "100", "100", Limits::Bounded).unwrap(),
            [100.]
        );
        assert_eq!(
            sens_grid("oct", "1", "1", "8", Limits::Bounded)
                .unwrap()
                .len(),
            4
        );
        assert_eq!(
            sens_grid("lin", "1", "5", "9", Limits::Bounded).unwrap(),
            [5.]
        );
        assert_eq!(
            sens_grid("lin", "3", "1", "5", Limits::Bounded).unwrap(),
            [1., 3., 5.]
        );
    }
}

#[cfg(test)]
#[test]
fn gain_white_and_corner_sources() {
    let deck="gain noise\nv1 a 0 ac 1\nr1 a i 1k noisy=0\na1 i o amp\n.model amp gain(gain=3 noise_voltage=2u noise_current=1n noise_corner=10 noise_exponent=2)\n.noise v(o) v1 lin 2 1 10 1\n.end";
    let (plots, _) = crate::run(deck, &std::sync::atomic::AtomicBool::new(false)).unwrap();
    let at = |name: &str| {
        plots[0]
            .traces
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .values[0]
    };
    for (name, expected) in [
        ("onoise_1_nv_white", 2e-6),
        ("onoise_1_nv_flicker", 2e-5),
        ("onoise_1_nc_white", 3e-6),
        ("onoise_spectrum", 1313_f64.sqrt() * 1e-6),
    ] {
        assert!(
            (at(name) / expected - 1.).abs() < 1e-8,
            "{name} {}",
            at(name)
        );
    }
}
