//! Real-reference power waves. A port is a Thevenin source whose branch
//! current points into the source, hence opposite to the DUT current.
use super::*;
use matrix::Z;

// ngspice vsrctemp.c defaults for a port with a time-domain tone.
const DEFAULT_Z0: f64 = 50.;
const DEFAULT_POWER: f64 = 1e-3;
const DEFAULT_FREQ: f64 = 1e9;
const PORT_KEYS: [&str; 5] = ["portnum", "z0", "pwr", "freq", "phase"];

fn key(token: &str) -> &str {
    token.split_once('=').map_or(token, |(k, _)| k)
}

/// A card is an RF port when one of its whitespace-separated tokens names
/// `portnum` or `z0`; a longer word or expression containing them does not.
pub(super) fn is_port(tokens: &[String]) -> bool {
    tokens.iter().any(|t| matches!(key(t), "portnum" | "z0"))
}

pub(super) fn parse_port(tokens: Vec<String>, d: &mut Device, kind: u8) -> Result<String, String> {
    if kind != b'v' {
        return Err("RF ports require a voltage source".into());
    }
    let mut rest = Vec::new();
    let mut fields = tokens.iter().map(String::as_str);
    while let Some(field) = fields.next() {
        let name = key(field);
        if !PORT_KEYS.contains(&name) {
            rest.push(field);
            continue;
        }
        let given = field.get(name.len() + 1..);
        let value = number(
            given
                .or_else(|| fields.next())
                .ok_or("Missing port parameter")?,
        )?;
        // The time-domain tone is a cosine: freq and phase carry any sign
        // and ngspice ignores phase there, but power must have a real root.
        let valid = match name {
            "portnum" => value.fract() == 0. && (1. ..=64.).contains(&value),
            "z0" => value > 0.,
            "pwr" => value >= 0.,
            _ => true,
        };
        if !valid {
            return Err(format!(
                "Expected portnum 1–64, a positive real z0 and a nonnegative pwr, got {name} {value}"
            ));
        }
        if d.params.insert(name.into(), value).is_some() {
            return Err(format!("Duplicate {name}"));
        }
    }
    if !d.params.contains_key("portnum") {
        return Err("Missing portnum".into());
    }
    d.params.entry("z0".into()).or_insert(DEFAULT_Z0);
    Ok(rest.join(" "))
}

/// Applies a port's `pwr`/`freq` to its parsed source, as ngspice does: if
/// either is given the port replaces the waveform with the open-circuit
/// tone `sqrt(4 pwr z0) cos(2 pi freq t)`, the other one taking its default.
/// With neither, the card keeps its ordinary DC/AC/waveform description.
pub(super) fn drive(d: &mut Device) -> Result<(), String> {
    if !d.params.contains_key("portnum")
        || !(d.params.contains_key("pwr") || d.params.contains_key("freq"))
    {
        return Ok(());
    }
    let get = |name: &str, default: f64| d.params.get(name).copied().unwrap_or(default);
    let (power, z0, freq) = (
        get("pwr", DEFAULT_POWER),
        get("z0", DEFAULT_Z0),
        get("freq", DEFAULT_FREQ),
    );
    d.source.drive_port((power * 4. * z0).sqrt(), freq)
}

struct Port {
    name: String,
    p: usize,
    n: usize,
    branch: usize,
    root_z: f64,
}

// Each port excitation is a row in the transposed voltage/current
// matrices. Solve Iᵀ Zᵀ = Vᵀ or Vᵀ Yᵀ = Iᵀ, avoiding explicit inverses.
fn convert(lhs: &[Vec<Z>], rhs: &[Vec<Z>], b: &mut Budget<'_>) -> Result<Option<Vec<Z>>, String> {
    let n = lhs.len();
    let cells = n
        .checked_mul(n)
        .ok_or_else(|| b.resource(usize::MAX, "RF port matrix size overflow"))?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(cells)
        .map_err(|_| b.resource(cells, "Not enough memory for RF port conversion"))?;
    for j in 0..n {
        b.tick(n.saturating_pow(3))?;
        let col: Vec<Z> = rhs.iter().map(|r| r[j]).collect();
        match matrix::complex_in(lhs, &col, b) {
            Ok(row) => values.extend(row),
            Err(_) => {
                b.poll()?;
                return Ok(None);
            }
        }
    }
    Ok(Some(values))
}

pub(super) fn run(
    c: &Circuit,
    args: &[String],
    b: &mut Budget<'_>,
    report: &mut String,
) -> Result<Plot, String> {
    let mut numbered = std::collections::BTreeMap::new();
    for d in &c.devices {
        if let Some(&num) = d.params.get("portnum") {
            let port = Port {
                name: d.name.clone(),
                p: d.nodes[0],
                n: d.nodes[1],
                branch: d.branch.ok_or("Missing port branch")?,
                root_z: d.params["z0"].sqrt(),
            };
            if numbered.insert(num as usize, port).is_some() {
                return Err(format!("Duplicate portnum {num}"));
            }
        }
    }
    let n = numbered.len();
    if n == 0 || !numbered.keys().copied().eq(1..=n) {
        return Err(
            "Number RF voltage sources with consecutive portnum values starting at 1".into(),
        );
    }
    let ports: Vec<_> = numbered.into_values().collect();
    let noise = args.get(4).is_some_and(|v| v == "1");
    let grid = frequency_grid(&args[..4], c.limits)?;
    over_frequencies(c, grid, |c, grid| scan(c, &ports, noise, grid, b, report))
}

fn scan(
    c: &Circuit,
    ports: &[Port],
    noise: bool,
    grid: Vec<f64>,
    b: &mut Budget<'_>,
    report: &mut String,
) -> Result<Plot, String> {
    let n = ports.len();
    let mut names = signals(c);
    let all = c.save.is_empty() || c.save.iter().any(|s| s == "all");
    let bias = solve(c, b)?;
    let mut rows = Vec::new();
    for name in &names {
        rows.push(probe::Probe::build(c, &bias, name)?);
    }
    if all {
        for port in ports {
            let name = format!("v({}#res)", port.name);
            if names.contains(&name) {
                return Err(format!("RF port signal conflicts with {name}"));
            }
            names.push(name);
        }
    }
    let extra = if noise {
        2 * n * n + if n == 2 { 8 } else { 0 }
    } else {
        0
    };
    b.output((6 * n * n + 1 + 2 * names.len() + extra).saturating_mul(grid.len()))?;
    let stamps = sparse_ac(c, &bias)?;
    let mut rf_noise = if noise {
        Some(RfNoise::new(c, &bias, &stamps, n)?)
    } else {
        None
    };
    let mut plot = Plot {
        name: "SP Analysis".into(),
        axis: "Hz".into(),
        ..Default::default()
    };
    let mut groups = Vec::new();
    for (prefix, unit) in [("s", ""), ("y", "S"), ("z", "Ohms")] {
        let mut traces = Vec::new();
        for row in 1..=n {
            for col in 1..=n {
                let name = format!("{prefix}_{row}_{col}");
                traces.push(Trace {
                    name: name.clone(),
                    unit: unit.into(),
                    ..Default::default()
                });
                traces.push(Trace {
                    name: format!("phase({name})"),
                    unit: "deg".into(),
                    ..Default::default()
                });
            }
        }
        groups.push(Some(traces));
    }
    // SP raw vectors are sampled with the final port driven by 1 V.
    // The matrix solves below use unit incident power instead.
    let mut response = Vec::new();
    for name in names {
        let unit = if name.starts_with("i(") { "A" } else { "V" };
        for (label, unit) in [(name.clone(), unit), (format!("phase({name})"), "deg")] {
            response.push(Trace {
                name: label,
                unit: unit.into(),
                ..Default::default()
            });
        }
    }
    for f in grid {
        let mut v = vec![vec![Z::ZERO; n]; n];
        let mut i = v.clone();
        let mut s = vec![Z::ZERO; n * n];
        for (j, source) in ports.iter().enumerate() {
            let mut rhs = vec![Z::ZERO; c.size()];
            rhs[source.branch] = Z::from(2. * source.root_z);
            let x = stamps.ac(f, rhs, b).map_err(|e| b.numerical(e))?;
            if j + 1 == n {
                let scale = 2. * source.root_z;
                let measured = rows.iter().map(|probe| probe.response(&x, f) / scale);
                let drives = ports
                    .iter()
                    .enumerate()
                    .map(|(k, p)| x[p.n] / scale + Z::from(if k == j { 1. } else { 0. }));
                for (pair, value) in response.chunks_exact_mut(2).zip(measured.chain(drives)) {
                    pair[0].values.push(value.abs());
                    pair[1].values.push(value.arg().to_degrees());
                }
            }
            for (k, q) in ports.iter().enumerate() {
                v[j][k] = x[q.p] - x[q.n];
                i[j][k] = -x[q.branch];
                s[k * n + j] = (v[j][k] / q.root_z - i[j][k] * q.root_z) * 0.5;
            }
        }
        plot.x.push(f);
        for (idx, group) in groups.iter_mut().enumerate() {
            let Some(traces) = group else { continue };
            let values = match idx {
                0 => Some(s.clone()),
                1 => convert(&v, &i, b)?,
                _ => convert(&i, &v, b)?,
            };
            if idx == 1 {
                if let Some(data) = &mut rf_noise {
                    let y = values
                        .as_ref()
                        .ok_or("SP noise requires a nonsingular port voltage matrix")?;
                    data.sample(c, ports, y, f, b)?;
                }
            }
            let Some(values) = values else {
                report.push_str(&format!(
                    "Omitted {} matrix: singular or inaccurate conversion at {f} Hz.\n",
                    if idx == 1 { "Y" } else { "Z" }
                ));
                *group = None;
                continue;
            };
            for (pair, z) in traces.chunks_exact_mut(2).zip(values) {
                pair[0].values.push(z.abs());
                pair[1].values.push(z.arg().to_degrees());
            }
        }
    }
    plot.traces = groups.into_iter().flatten().flatten().collect();
    if let Some(data) = rf_noise {
        plot.traces.extend(data.traces);
    }
    plot.traces.extend(response);
    Ok(plot)
}

struct RfNoise {
    adjoint: sparse::Stamps,
    sources: Vec<small::Generator>,
    traces: Vec<Trace>,
}

impl RfNoise {
    fn new(c: &Circuit, bias: &[f64], stamps: &sparse::Stamps, n: usize) -> Result<Self, String> {
        let mut traces = Vec::new();
        let mut add = |name: String, unit: &str| {
            traces.push(Trace {
                name: name.clone(),
                unit: unit.into(),
                ..Default::default()
            });
            traces.push(Trace {
                name: format!("phase({name})"),
                unit: "deg".into(),
                ..Default::default()
            });
        };
        for i in 1..=n {
            for j in 1..=n {
                add(format!("i(cy_{i}_{j})"), "A²/Hz");
            }
        }
        if n == 2 {
            for (name, unit) in [("nf", "dB"), ("sopt", ""), ("nfmin", "dB"), ("rn", "Ohms")] {
                add(name.into(), unit);
            }
        }
        Ok(Self {
            adjoint: stamps.transpose(),
            sources: small::generators(c, bias)?,
            traces,
        })
    }

    fn sample(
        &mut self,
        c: &Circuit,
        ports: &[Port],
        y: &[Z],
        f: f64,
        b: &mut Budget<'_>,
    ) -> Result<(), String> {
        let n = ports.len();
        let mut observations = Vec::with_capacity(n);
        // Remove the loading by all reference impedances. For an internal
        // noise source, the short-circuit observation is Y V - I_DUT.
        for (p, row) in ports.iter().zip(y.chunks_exact(n)) {
            let mut rhs = vec![Z::ZERO; c.size()];
            rhs[p.branch] = Z::from(1.);
            for (q, &admittance) in ports.iter().zip(row) {
                rhs[q.p] += admittance;
                rhs[q.n] -= admittance;
            }
            rhs[0] = Z::ZERO;
            observations.push(self.adjoint.ac(f, rhs, b).map_err(|e| b.numerical(e))?);
        }
        b.tick(n * n * self.sources.len())?;
        let mut values = vec![Z::ZERO; n * n];
        for i in 0..n {
            for j in i..n {
                let mut cy = Z::ZERO;
                for source in &self.sources {
                    cy += source.cross(c, &observations[i], &observations[j], f);
                }
                if i == j {
                    cy.im = 0.;
                    if cy.re < 0. {
                        return Err(format!("Negative SP noise power at {f} Hz"));
                    }
                }
                values[j * n + i] = cy.conj();
                values[i * n + j] = cy;
            }
        }
        if n == 2 {
            let parameters = two_port(y, &values, ports[0].root_z.powi(-2), c.temp)?;
            values.extend(parameters);
        }
        for (pair, z) in self.traces.chunks_exact_mut(2).zip(values) {
            if !z.abs().is_finite() {
                return Err(format!("Invalid SP noise at {f} Hz"));
            }
            pair[0].values.push(z.abs());
            pair[1].values.push(z.arg().to_degrees());
        }
        Ok(())
    }
}

// Refer output current noise to a series voltage at port 1. Its
// correlation with the input current determines the optimum source.
fn two_port(y: &[Z], cy: &[Z], y0: f64, temp: f64) -> Result<[Z; 4], String> {
    let kt4 = 4. * small::BOLTZMANN * (temp + 273.15);
    let gain = y[2].norm_sqr();
    if gain == 0. {
        return Err("SP noise figure is undefined for zero forward transfer".into());
    }
    let output = cy[3].re / kt4;
    let rn = (output / gain).max(1e-30);
    let coupled = cy[1] / kt4 / output.max(1e-30) * y[2];
    let corr = y[0] - coupled;
    let independent = (cy[0].re / kt4 - rn * coupled.norm_sqr()).max(0.);
    let optimum = Z::new(corr.re.hypot((independent / rn).sqrt()), -corr.im);
    let mismatch = Z::from(y0) - optimum;
    let sopt = mismatch / (Z::from(y0) + optimum);
    let minimum = 1. + 2. * rn * (corr.re + optimum.re);
    let factor = minimum + rn / y0 * mismatch.norm_sqr();
    Ok([
        Z::from(10. * factor.log10()),
        sopt,
        Z::from(10. * minimum.log10()),
        Z::from(rn),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn analyze(body: &str, flag: &str) -> Result<Plot, String> {
        let deck = format!("RF\n{body}\n.sp lin 2 100meg 200meg {flag}\n.end");
        Ok(super::super::run(&deck, &AtomicBool::new(false))?
            .0
            .remove(0))
    }

    fn sample(p: &Plot, name: &str) -> Z {
        let first = |n: &str| p.traces.iter().find(|t| t.name == n).unwrap().values[0];
        Z::from_polar(first(name), first(&format!("phase({name})")).to_radians())
    }

    fn deck_run(body: &str, analysis: &str) -> Result<Plot, String> {
        let deck = format!("RF\n{body}\n{analysis}\n.end");
        Ok(super::super::run(&deck, &AtomicBool::new(false))?
            .0
            .remove(0))
    }

    fn column<'a>(p: &'a Plot, name: &str) -> &'a [f64] {
        &p.traces
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing trace {name}"))
            .values
    }

    // Open-circuit amplitude 2 sqrt(pwr z0) divided by the load at node a.
    fn assert_tone(body: &str, step: &str, stop: &str, open: f64, freq: f64, divider: f64) {
        let p = deck_run(body, &format!(".tran {step} {stop}")).unwrap();
        let v = column(&p, "v(a)");
        assert!(v.len() > 100, "{body}: only {} samples", v.len());
        for (&t, &got) in p.x.iter().zip(v) {
            let want = open * divider * (2. * std::f64::consts::PI * freq * t).cos();
            assert!(
                (got - want).abs() < 1e-5 * open + 1e-12,
                "{body}: v({t}) = {got}, not {want}"
            );
        }
    }

    #[test]
    fn port_tone_drives_a_matched_load_like_ngspice() {
        // ngspice 47: pwr 1m into z0 50 gives 0.223607 V peak across 50 ohm.
        let open = (4. * 1e-3 * 50f64).sqrt();
        let matched = "V1 a 0 portnum 1 z0 50 pwr 0.001 freq 1meg\nR1 a 0 50";
        let p = deck_run(matched, ".tran 10n 2u").unwrap();
        let peak = column(&p, "v(a)").iter().copied().fold(f64::MIN, f64::max);
        assert!((peak - 0.223607).abs() < 1e-6, "peak {peak}");
        assert_tone(matched, "10n", "2u", open, 1e6, 0.5);
        // Spelling and phase: key=value, any order, phase has no time-domain effect.
        for card in [
            "V1 a 0 portnum=1 z0=50 pwr=1m freq=1meg",
            "V1 a 0 freq 1meg pwr 1m z0 50 portnum 1",
            "V1 a 0 portnum 1 pwr 1m freq 1meg phase 90",
            "V1 a 0 portnum 1 pwr 1m freq 1meg phase=-45",
            "V1 a 0 portnum 1 pwr 1m freq -1meg",
        ] {
            assert_tone(&format!("{card}\nR1 a 0 50"), "10n", "2u", open, 1e6, 0.5);
        }
    }

    #[test]
    fn port_tone_scales_with_z0_power_and_load() {
        let open = |pwr: f64, z0: f64| (pwr * 4. * z0).sqrt();
        assert_tone(
            "V1 a 0 portnum 1 z0 75 pwr 2m freq 2meg\nR1 a 0 75",
            "10n",
            "2u",
            open(2e-3, 75.),
            2e6,
            0.5,
        );
        assert_tone(
            "V1 a 0 portnum 1 z0 100 pwr 1m freq 1meg\nR1 a 0 100",
            "10n",
            "2u",
            open(1e-3, 100.),
            1e6,
            0.5,
        );
        // A mismatched load divides the Thevenin source: 25 / (50 + 25).
        assert_tone(
            "V1 a 0 portnum 1 pwr 1m freq 1meg\nR1 a 0 25",
            "10n",
            "2u",
            open(1e-3, 50.),
            1e6,
            1. / 3.,
        );
        // A zero frequency is the constant cos(0).
        assert_tone(
            "V1 a 0 portnum 1 pwr 1m freq 0\nR1 a 0 50",
            "10n",
            "2u",
            open(1e-3, 50.),
            0.,
            0.5,
        );
        assert_tone(
            "V1 a 0 portnum 1 pwr 0 freq 1meg\nR1 a 0 50",
            "10n",
            "2u",
            0.,
            1e6,
            0.5,
        );
    }

    #[test]
    fn port_tone_defaults_follow_ngspice() {
        // ngspice vsrctemp.c: either keyword makes a tone; the other is 1 GHz or 1 mW.
        let open = (4e-3f64 * 50.).sqrt();
        assert_tone(
            "V1 a 0 portnum 1 pwr 4m\nR1 a 0 50",
            "10p",
            "2n",
            (4. * 4e-3 * 50f64).sqrt(),
            1e9,
            0.5,
        );
        assert_tone(
            "V1 a 0 portnum 1 freq 1meg\nR1 a 0 50",
            "10n",
            "2u",
            open,
            1e6,
            0.5,
        );
        assert_tone(
            "V1 a 0 portnum 1 z0 100 freq 1meg\nR1 a 0 100",
            "10n",
            "2u",
            (4e-3f64 * 100.).sqrt(),
            1e6,
            0.5,
        );
    }

    #[test]
    fn port_without_pwr_or_freq_keeps_the_ordinary_source() {
        let p = deck_run("V1 a 0 sin(0 1 1meg) portnum 1\nR1 a 0 50", ".tran 10n 2u").unwrap();
        for (&t, &v) in p.x.iter().zip(column(&p, "v(a)")) {
            let want = 0.5 * (2. * std::f64::consts::PI * 1e6 * t).sin();
            assert!((v - want).abs() < 1e-6, "v({t}) = {v}, not {want}");
        }
        let p = deck_run("V1 a 0 dc 1 portnum 1\nR1 a 0 50", ".tran 10n 1u").unwrap();
        assert!(column(&p, "v(a)").iter().all(|v| (v - 0.5).abs() < 1e-9));
    }

    #[test]
    fn port_tone_replaces_a_waveform_and_sets_the_operating_point() {
        let body = "V1 a 0 sin(0 1 3meg) portnum 1 pwr 1m freq 1meg\nR1 a 0 50";
        assert_tone(body, "10n", "2u", (4e-3f64 * 50.).sqrt(), 1e6, 0.5);
        // ngspice .op: the tone at t = 0, or the explicit DC value.
        let op = |card: &str| {
            let p = deck_run(&format!("{card}\nR1 a 0 50"), ".op").unwrap();
            column(&p, "v(a)")[0]
        };
        assert!((op("V1 a 0 portnum 1 freq 1g") - 0.223607).abs() < 1e-6);
        assert!((op("V1 a 0 dc 2 portnum 1 freq 1g") - 1.).abs() < 1e-9);
        assert!((op("V1 a 0 dc 2 portnum 1") - 1.).abs() < 1e-9);
    }

    #[test]
    fn power_sets_the_nonlinear_port_bias_unless_dc_is_explicit() {
        let stage = "vcc vcc 0 5
v1 in 0 dc 0.75 portnum 1 z0 50
v2 out 0 portnum 2 z0 50 pwr 0.5 freq 1g
cb in b 10p
rb vcc b 200k
q1 c b 0 qn
rc vcc c 500
rl c out 1k
.model qn npn(bf=100 cjc=1p cje=2p tf=10p rb=10)";
        let gain = |card: &str| {
            let p = deck_run(card, ".sp dec 2 10meg 1g").unwrap();
            column(&p, "s_2_1")[0]
        };
        let implicit = gain(stage);
        assert!((implicit - 0.8252614).abs() < 0.002, "{implicit}");
        assert!((implicit - gain(&stage.replace("v2 out 0", "v2 out 0 dc 10"))).abs() < 1e-9);
        assert!((implicit - gain(&stage.replace("v2 out 0", "v2 out 0 dc 0"))).abs() > 1e-3);
    }

    #[test]
    fn port_cards_are_detected_by_token_and_validated() {
        let tokens = |text: &str| {
            text.split_whitespace()
                .map(String::from)
                .collect::<Vec<_>>()
        };
        for text in ["portnum 1", "z0=50", "dc 1 portnum=2", "pwr 1m z0 75"] {
            assert!(is_port(&tokens(text)), "{text}");
        }
        for text in [
            "dc 1 ac 1",
            "acportnum 1",
            "myz0=1",
            "pwl(0 0 1u 1)",
            "pwr 1m freq 1g",
        ] {
            assert!(!is_port(&tokens(text)), "{text}");
        }
        let error = deck_run("V1 a 0 acportnum 1\nR1 a 0 50", ".op").unwrap_err();
        assert!(error.contains("source specification"), "{error}");
        for card in [
            "V1 a 0 portnum 1 pwr -1m",
            "V1 a 0 portnum 1 pwr 1m pwr 2m",
            "V1 a 0 portnum 1 freq 1meg freq 2meg",
            "V1 a 0 portnum 1 phase 1 phase 2",
            "V1 a 0 portnum 1 z0 0",
            "V1 a 0 portnum 1 z0 -50",
            "V1 a 0 portnum 0",
            "V1 a 0 portnum 65",
            "V1 a 0 portnum 1.5",
            "V1 a 0 portnum 1 freq",
            "V1 a 0 z0 50",
        ] {
            assert!(
                deck_run(&format!("{card}\nR1 a 0 50"), ".op").is_err(),
                "{card}"
            );
        }
        assert!(deck_run("I1 a 0 portnum 1 pwr 1m\nR1 a 0 50", ".op").is_err());
    }

    // Number of values rf::run stores against what it charges to the output budget.
    fn accounting(body: &str, flag: &str) -> (usize, usize) {
        let deck = format!("RF\n{body}\n.sp lin 2 100meg 200meg {flag}\n.end");
        let cancel = AtomicBool::new(false);
        let mut b = new_budget(&cancel);
        let lines = expand::expand(&deck, &mut b, None).unwrap();
        let mut c = parse::parse(&lines, crate::Limits::Bounded).unwrap();
        c.allocate_internal_nodes().unwrap();
        analog::resolve(&mut c).unwrap();
        behavior::resolve(&mut c).unwrap();
        measure::prepare(&mut c).unwrap();
        let before = b.left;
        let (kind, args) = c.analyses[0].split_first().unwrap();
        assert_eq!(kind, ".sp");
        let p = super::run(&c, args, &mut b, &mut String::new()).unwrap();
        let stored = p.x.len() + p.traces.iter().map(|t| t.values.len()).sum::<usize>();
        (before - b.left, stored)
    }

    #[test]
    fn port_values_are_charged_to_the_output_budget() {
        // The v(port#res) names join `names` before the charge is made.
        let one = "V1 a 0 portnum 1 pwr 1m freq 2g\nR1 a 0 25";
        let two = "V1 a 0 portnum 1\nV2 b 0 portnum 2\nR1 a x 100\nR2 x b 100\nC1 x 0 2p\nG1 b 0 x 0 0.02";
        for (body, flag) in [(one, ""), (one, "1"), (two, ""), (two, "1")] {
            let (charged, stored) = accounting(body, flag);
            assert_eq!(charged, stored, "{body} {flag}");
        }
        let plot = analyze(two, "").unwrap();
        for name in ["v(v1#res)", "v(v2#res)"] {
            assert!(plot.traces.iter().any(|t| t.name == name), "{name}");
        }
    }

    #[test]
    fn ordinary_sources_are_not_ports_and_the_tone_does_not_change_s_parameters() {
        let body = |tone: &str| {
            format!("V0 bias 0 dc 1\nR0 bias x 1k\nV1 a 0 portnum 1\nV2 b 0 portnum 2 {tone}\nR1 a x 100\nR2 x b 100")
        };
        let plain = analyze(&body(""), "").unwrap();
        let driven = analyze(&body("pwr 10m freq 5g"), "").unwrap();
        assert!(plain.traces.iter().any(|t| t.name == "s_2_2"));
        assert!(!plain
            .traces
            .iter()
            .any(|t| t.name.starts_with("s_3_") || t.name.starts_with("s_0_")));
        for name in ["s_1_1", "s_2_1", "s_1_2", "s_2_2", "y_1_1", "z_2_1"] {
            assert!(
                (sample(&plain, name) - sample(&driven, name)).abs() < 1e-12,
                "{name}"
            );
        }
        // Ordinary sources take no port number, so ports 1 and 3 are not consecutive.
        let numbered = "V0 bias 0 dc 1\nV1 a 0 portnum 1\nR1 a bias 50";
        assert!(analyze(&format!("{numbered}\nV2 b 0 portnum 3\nR2 b 0 50"), "").is_err());
    }

    #[test]
    fn rf_noise_flag_and_one_port_thermal_power() {
        let one = "V1 a 0 portnum=1 z0=75 pwr=1m freq=2g\nR1 a 0 25";
        for flag in ["", "0"] {
            let p = analyze(one, flag).unwrap();
            assert!(!p.traces.iter().any(|t| t.name.contains("cy_")));
        }
        let p = analyze(one, "1").unwrap();
        assert!(!p.traces.iter().any(|t| t.name == "rn"));
        let expected = 4. * small::BOLTZMANN * 300.15 / 25.;
        assert!((sample(&p, "i(cy_1_1)").re / expected - 1.).abs() < 1e-12);
        for flag in ["2", "-1", "yes", "1 1"] {
            assert!(analyze(one, flag).is_err());
        }
    }

    #[test]
    fn rf_complex_cross_spectrum_and_two_port_parameters() {
        // ngspice 47. The controlled source makes the transfer asymmetric
        // and the shared RC path gives a nonzero imaginary correlation.
        let p=analyze("V1 a 0 portnum 1\nV2 b 0 portnum 2\nR1 a x 100\nR2 x b 100\nC1 x 0 2p\nG1 b 0 x 0 0.02","1").unwrap();
        let cross = sample(&p, "i(cy_1_2)");
        assert!((cross - sample(&p, "i(cy_2_1)").conj()).abs() < 1e-35);
        // The reference uses the 2014 Boltzmann constant.
        assert!((cross - Z::new(-8.25544188732636e-23, 1.037409423414478e-23)).abs() < 4e-29);
        for (name, expected) in [
            ("nf", Z::from(15.44948906610056)),
            ("nfmin", Z::from(14.10155283482522)),
            ("rn", Z::from(1001.579136704174)),
            ("sopt", Z::new(0.5190997762576364, 0.007238474742692292)),
        ] {
            assert!((sample(&p, name) - expected).abs() < 1e-10);
        }
    }
}
