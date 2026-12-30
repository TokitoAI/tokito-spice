//! TXL and coupled multiconductor transmission lines. A TXL line uses the
//! distributed line of lossy.rs. A CPL line is one device whose unknowns are
//! its conductor currents.
use super::*;
mod ac;
mod kernel;
pub(super) use ac::{ac_fixup, AcBundle};
pub(super) use kernel::{pade, Fit, State};

const MAX_WIRES: usize = 8;
type Matrix = Vec<Vec<f64>>;

/// Store each symmetric matrix in upper triangle order, by row.
pub(super) fn parameters(kind: &str, tokens: &[String], limits: Limits) -> Result<Params, String> {
    let mut p = Params::new();
    let mut key = "";
    let mut count = 0;
    for token in tokens {
        let raw = if let Some((k, value)) = token.split_once('=') {
            key = match k {
                "r" | "l" | "g" | "c" => k,
                "length" | "len" => "length",
                _ => return Err(format!("Unknown {kind} model parameter {k}")),
            };
            count = 0;
            value
        } else {
            token
        };
        if key.is_empty()
            || limits.exceeds(count + 1, MAX_WIRES * (MAX_WIRES + 1) / 2)
            || (count != 0 && (key == "length" || kind == "txl"))
        {
            return Err(format!("Invalid {kind} parameter vector at {token}"));
        }
        let value = number(raw)?;
        p.insert(format!("{key}{count}"), value);
        count += 1;
    }
    if !p.contains_key("l0") || !p.contains_key("c0") {
        return Err("CPL and TXL require inductance and capacitance".into());
    }
    Ok(p)
}

fn matrix(params: &Params, key: &str, n: usize) -> Result<Matrix, String> {
    let mut result = vec![vec![0.; n]; n];
    if !params.contains_key(&format!("{key}0")) {
        return Ok(result);
    }
    let mut index = 0;
    let error = || {
        format!(
            "CPL matrix {key} requires {} upper-triangle values",
            n * (n + 1) / 2
        )
    };
    // The packed upper triangle writes both symmetric entries.
    #[allow(clippy::needless_range_loop)]
    for i in 0..n {
        for j in i..n {
            let v = *params.get(&format!("{key}{index}")).ok_or_else(error)?;
            result[i][j] = v;
            result[j][i] = v;
            index += 1;
        }
    }
    if params.contains_key(&format!("{key}{index}")) {
        return Err(error());
    }
    Ok(result)
}

/// Reject a matrix that is not positive (semi)definite, by symmetric elimination
/// with the largest remaining diagonal as pivot.
fn check_definite(mut a: Matrix, strict: bool) -> Result<(), String> {
    let error =
        || Err("CPL requires positive definite L and C and positive semidefinite R and G".into());
    let scale = a.iter().flatten().fold(0f64, |v, x| v.max(x.abs()));
    if !scale.is_finite() {
        return Err("CPL matrix overflow".into());
    }
    let mut left: Vec<_> = (0..a.len()).collect();
    while let Some(at) =
        (0..left.len()).max_by(|&i, &j| a[left[i]][left[i]].total_cmp(&a[left[j]][left[j]]))
    {
        let p = left.swap_remove(at);
        let pivot = a[p][p];
        if pivot <= scale * 1e-13 {
            // Only a zero remainder is semidefinite.
            left.push(p);
            let rest = left.iter().flat_map(|&i| left.iter().map(move |&j| (i, j)));
            let flat = rest
                .into_iter()
                .all(|(i, j)| a[i][j].abs() <= scale * 1e-12);
            return if strict || !flat { error() } else { Ok(()) };
        }
        for &i in &left {
            let f = a[i][p] / pivot;
            for &j in &left {
                a[i][j] -= f * a[p][j];
            }
        }
    }
    Ok(())
}

/// Both physical port diagonals and cross terms receive gmin/10.
pub(super) fn port_gmin(y: &mut Load, x: &[f64], ends: [usize; 2], gmin: f64) {
    for a in ends {
        for b in ends {
            y.add(x, a, b, 0.1 * gmin);
        }
    }
}

/// A CPL line. The device nodes are the near conductors and their reference,
/// the far conductors and their reference, then the near and far conductor
/// currents, positive into the line.
#[derive(Debug, Clone)]
pub(super) struct Bundle {
    n: usize,
    l: Matrix,
    c: Matrix,
    r: Matrix,
    g: Matrix,
    length: f64,
    stamp: Option<Box<kernel::Stamp>>,
}

impl Bundle {
    fn wire(&self, t: &[usize], end: usize, i: usize) -> usize {
        t[end * (self.n + 1) + i]
    }
    fn reference(&self, t: &[usize], end: usize) -> usize {
        self.wire(t, end, self.n)
    }
    fn current(&self, t: &[usize], end: usize, i: usize) -> usize {
        t[2 * (self.n + 1) + end * self.n + i]
    }

    /// Bias equations of one conductor as (row, column, value). ngspice uses
    /// only its own resistance: mutual resistance and leakage act on signals.
    fn dc_terms(&self, t: &[usize], i: usize) -> [(usize, usize, f64); 7] {
        let [near, far] = [0, 1].map(|end| self.current(t, end, i));
        let r = self.r[i][i].max(kernel::MIN_RESISTANCE);
        [
            (near, near, 1.),
            (near, far, 1.),
            (far, self.wire(t, 0, i), 1.),
            (far, self.reference(t, 0), -1.),
            (far, self.wire(t, 1, i), -1.),
            (far, self.reference(t, 1), 1.),
            (far, near, -r * self.length),
        ]
    }

    pub(super) fn load(&self, t: &[usize], x: &[f64], y: &mut Load, gmin: f64) {
        let n = self.n;
        for i in 0..n {
            port_gmin(y, x, [0, 1].map(|end| self.wire(t, end, i)), gmin);
            for end in 0..2 {
                let row = self.current(t, end, i);
                y.add(x, self.wire(t, end, i), row, 1.);
                y.add(x, self.reference(t, end), row, -1.);
            }
            let Some(s) = &self.stamp else {
                for (row, col, v) in self.dc_terms(t, i) {
                    y.add(x, row, col, v);
                }
                continue;
            };
            for end in 0..2 {
                let row = self.current(t, end, i);
                y.add(x, row, row, -1.);
                for j in 0..n {
                    let at = i * n + j;
                    for (side, v) in [(end, s.near[at]), (1 - end, -s.far[1][at])] {
                        y.add(x, row, self.wire(t, side, j), v);
                        y.add(x, row, self.reference(t, side), -v);
                    }
                    y.add(x, row, self.current(t, 1 - end, j), -s.far[0][at]);
                }
                y.f[row] -= s.rhs[end][i];
            }
        }
    }

    /// Currents, then voltages, of the near and far conductors.
    fn ports(&self, t: &[usize], x: &[f64]) -> [[Vec<f64>; 2]; 2] {
        let all = |f: &dyn Fn(usize, usize) -> f64| {
            [0, 1].map(|end| (0..self.n).map(|i| f(end, i)).collect())
        };
        [
            all(&|end, i| x[self.current(t, end, i)]),
            all(&|end, i| x[self.wire(t, end, i)] - x[self.reference(t, end)]),
        ]
    }
}

/// Transient history of one CPL line.
pub(super) struct Track {
    device: usize,
    history: kernel::History,
    trial: kernel::Step,
}

impl Track {
    pub(super) fn new(device: usize, d: &Device, x0: &[f64]) -> Result<Option<Self>, String> {
        let Some(b) = &d.bundle else { return Ok(None) };
        let kernel = kernel::Kernel::new(&b.l, &b.c, &b.r, &b.g, b.length).ok_or_else(|| {
            format!(
                "{}: no stable CPL propagation fit for these parameters",
                d.name
            )
        })?;
        let [_, bias] = b.ports(&d.nodes, x0);
        Ok(Some(Self {
            device,
            history: kernel::History::new(kernel, bias),
            trial: kernel::Step::default(),
        }))
    }
    pub(super) fn delay(&self) -> f64 {
        self.history.shortest_delay()
    }
    /// Exponentials evaluated by one trial step.
    pub(super) fn work(&self) -> usize {
        self.history.work()
    }
    pub(super) fn predict(&mut self, w: &mut Circuit, t: f64, h: f64) -> Result<(), String> {
        let (trial, stamp) = self.history.step(t, h);
        if !stamp.rhs.iter().flatten().all(|v| v.is_finite()) {
            return Err("Coupled line history is not finite".into());
        }
        self.trial = trial;
        if let Some(b) = &mut w.devices[self.device].bundle {
            b.stamp = Some(Box::new(stamp));
        }
        Ok(())
    }
    pub(super) fn accept(&mut self, w: &Circuit, x: &[f64], t: f64) {
        let d = &w.devices[self.device];
        if let Some(b) = &d.bundle {
            let trial = std::mem::take(&mut self.trial);
            self.history.accept(t, trial, b.ports(&d.nodes, x));
        }
    }
}

/// Port current unknowns of a TXL or CPL line, near end first.
pub(super) fn port_currents(d: &Device) -> &[usize] {
    match &d.bundle {
        Some(b) => &d.nodes[2 * (b.n + 1)..],
        None if d.txl => &d.nodes[4..],
        None => &[],
    }
}

fn high_resistance(
    name: &str,
    ports: &[usize],
    r: f64,
    c: f64,
    node: &mut dyn FnMut() -> Result<usize, String>,
) -> Result<Vec<Device>, String> {
    // ngspice switches a very resistive Y to three pi cells. Its resistor
    // card values use the reciprocal of each segment's resistance.
    let points = [ports[0], node()?, node()?, ports[2]];
    let mut devices = vec![];
    for (i, &p) in points.iter().enumerate() {
        if i != 0 {
            devices.push(Device {
                name: format!("r{name}#{i}"),
                nodes: vec![points[i - 1], p],
                value: 3. / r,
                ..Default::default()
            });
        }
        devices.push(Device {
            name: format!("c{name}#{i}"),
            nodes: vec![p, ports[1]],
            value: c * if i == 0 || i == 3 { 1. / 6. } else { 1. / 3. },
            ..Default::default()
        });
    }
    Ok(devices)
}

pub(super) fn expand(
    name: &str,
    model: &Model,
    options: &Params,
    ports: &[usize],
    node: &mut dyn FnMut() -> Result<usize, String>,
    limits: Limits,
) -> Result<Vec<Device>, String> {
    if options.len() > 1
        || options
            .keys()
            .any(|k| !matches!(k.as_str(), "len" | "length"))
    {
        return Err("Expected a single line length override".into());
    }
    let p = &model.params;
    let length = *options
        .values()
        .next()
        .or_else(|| p.get("length0"))
        .ok_or("CPL/TXL length is required")?;
    let n = (ports.len() / 2).saturating_sub(1);
    if !length.is_finite()
        || length <= 0.
        || n == 0
        || limits.exceeds(n, MAX_WIRES)
        || ports.len() != 2 * (n + 1)
        || model.kind == "txl" && n != 1
    {
        let wires = if limits.bounded() {
            "1–8 wires"
        } else {
            "wires"
        };
        return Err(format!(
            "Expected two equal groups of {wires} plus references and a positive line length"
        ));
    }
    let r = matrix(p, "r", n)?;
    let l = matrix(p, "l", n)?;
    let c = matrix(p, "c", n)?;
    let g = matrix(p, "g", n)?;
    for (m, strict) in [(&r, false), (&g, false), (&l, true), (&c, true)] {
        check_definite(m.clone(), strict)?;
    }
    let mut nodes = ports.to_vec();
    let txl = model.kind == "txl";
    let (r0, l0, c0, g0) = (r[0][0], l[0][0], c[0][0], g[0][0]);
    if txl && r0 / l0 > 1.6e10 {
        return high_resistance(name, ports, r0 * length, c0 * length, node);
    }
    for _ in 0..2 * n {
        nodes.push(node()?);
    }
    let mut device = Device {
        name: name.into(),
        nodes,
        txl,
        ..Default::default()
    };
    // ngspice drops a small leakage from a line with little loss.
    let leaky = g0 > 0. && (r0 / l0 >= 5e5 || g0 >= 1e-2);
    if txl {
        let params = Params::from([
            ("l".into(), l0),
            ("c".into(), c0),
            ("len".into(), length),
            ("r".into(), r0),
            // TXL interpolates its travelling waves linearly and doesn't
            // request LTRA convolution-based step cuts.
            ("lininterp".into(), 1.),
            ("truncdontcut".into(), 1.),
        ]);
        let leak = if leaky { g0 / c0 } else { 0. };
        let model = lossy::Model::new(&params)?.with_leak(leak);
        device.lossy = lossy::Line::new(model, [0.; 4]);
    } else {
        device.bundle = Some(Box::new(Bundle {
            n,
            l,
            c,
            r,
            g,
            length,
            stamp: None,
        }));
    }
    Ok(vec![device])
}

#[cfg(test)]
mod tests {
    use super::*;
    const TXL: &str = "y1 a 0 b 0 lm\n.model lm txl r=2 l=250n g=0 c=100p length=1";
    const CPL:&str="p1 a n 0 b f 0 lm\nr3 n 0 50\nr4 f 0 50\n.model lm cpl r=.05 0 .05 l=250n 50n 250n g=0 0 0 c=100p -10p 100p length=1";
    fn simulate(card: &str, analysis: &str) -> Result<Plot, String> {
        let src = if analysis.starts_with(".tran") {
            "pulse(0 1 1n 1n 1n 12n 30n)"
        } else {
            "1 ac 1"
        };
        let deck =
            format!("Test\nv1 in 0 {src}\nr1 in a 50\nr2 b 0 50\n{card}\n{analysis}\n.end\n");
        run(&deck, &AtomicBool::new(false)).map(|mut v| v.0.remove(0))
    }
    fn trace<'a>(p: &'a Plot, name: &str) -> &'a [f64] {
        &p.traces.iter().find(|t| t.name == name).unwrap().values
    }
    fn sample(p: &Plot, name: &str, time_ns: f64) -> f64 {
        let t = time_ns * 1e-9;
        let i = p.x.partition_point(|&x| x < t);
        let v = trace(p, name);
        v[i - 1] + (v[i] - v[i - 1]) * (t - p.x[i - 1]) / (p.x[i] - p.x[i - 1])
    }
    #[test]
    fn txl_and_cpl_dc() {
        for (card, want) in [(TXL, 0.49019607842637253), (CPL, 0.49975012493253124)] {
            let p = simulate(card, ".op").unwrap();
            assert!((trace(&p, "v(b)")[0] - want).abs() < 1e-9);
        }
        let alias = simulate(&CPL.replace("p1 a", "y1 a"), ".op").unwrap();
        assert!((trace(&alias, "v(b)")[0] - 0.49975012493253124).abs() < 1e-9);
        let fallback = simulate(
            "y1 a 0 b 0 lm\n.model lm txl r=1000 l=1n c=100p length=1",
            ".op",
        )
        .unwrap();
        assert!((trace(&fallback, "v(b)")[0] - 0.499955).abs() < 1e-8);
    }
    // ngspice 47 raw node voltages interpolated at the same times.
    #[test]
    fn txl_ac_terminations_and_port_currents() {
        let p = simulate(TXL, ".ac dec 2 1meg 1g").unwrap();
        // ngspice-42 and 47 both repeat the two currents under i(y1).
        // Each vector here has one value per frequency.
        for (name, want, tol) in [
            ("v(a)", 0.5, 2e-12),
            ("v(b)", 1.25e-12, 1e-22),
            ("i(y1#i1)", 0.01, 1e-13),
            ("i(y1#i2)", 2.5e-14, 1e-24),
            ("phase(v(b))", 180., 1e-6),
        ] {
            let values = trace(&p, name);
            assert_eq!(values.len(), p.x.len());
            for &v in values {
                assert!((v - want).abs() < tol, "{name}: {v}");
            }
        }
    }

    #[test]
    fn default_steps_match_every_point_of_ngspice() {
        // No tmax and default tolerances. The waves of a line are dated in
        // picoseconds, so one rounding step on the clock moves them by 1 ps.
        // Points are (index, time, voltage) from ngspice 47.
        for (deck, node, count, points) in [
            (
                "txl default
vin in 0 pulse(0 3.3 1n 0.3n 0.2n 2n 6n)
rs in a 25
y1 a 0 b 0 lm
.model lm txl r=8 l=6n g=0 c=1.2p length=10
cl b 0 2p
rl b 0 1k
.tran 0.1n 15n
.end
",
                "v(b)",
                188,
                &[
                    (20, 1.07e-09, -8.47209926340229e-13),
                    (43, 3.050000000000001e-09, 2.985474798681726),
                    (66, 4.75e-09, 0.4147077882646086),
                    (89, 7.000000000000001e-09, -0.07108639122822656),
                    (112, 8.74999999999999e-09, 2.836558282245984),
                    (135, 1.045e-08, 1.121248917247063),
                    (158, 1.274999999999998e-08, -0.09024034267595114),
                    (181, 1.444999999999999e-08, 2.593435963556712),
                ][..],
            ),
            (
                "cpl default
vin in 0 pulse(0 2.5 0.5n 0.2n 0.2n 1.5n 5n)
rs in a1 40
ra a2 0 40
p1 a1 a2 0 b1 b2 0 lc
rb1 b1 0 60
cb2 b2 0 1p
rb2 b2 0 60
.model lc cpl r=1 0 1 l=8e-9 1e-9 8e-9 g=0 0 0 c=1.2e-12 -0.2e-12 1.2e-12 length=8
.tran 0.1n 12n
.end
",
                "v(b2)",
                177,
                &[
                    (20, 7.7e-10, -6.279196074802905e-13),
                    (43, 2.4e-09, -0.05132372754671662),
                    (66, 4.129046503731695e-09, 0.04573620668921948),
                    (89, 5.730000000000001e-09, 0.00540960270936791),
                    (112, 7.335e-09, -0.05100977076307112),
                    (135, 9.028919084038324e-09, 0.04520045658805887),
                    (158, 1.071e-08, 0.004725773301445382),
                ][..],
            ),
        ] {
            let p = run(deck, &AtomicBool::new(false)).unwrap().0.remove(0);
            assert_eq!(p.x.len(), count);
            for &(k, t, v) in points {
                assert!((p.x[k] - t).abs() <= 1e-14 * t, "{node} time {k}");
                let got = trace(&p, node)[k];
                assert!((got - v).abs() < 1e-9, "{node}[{k}]: {got:e} vs {v:e}");
            }
        }
    }

    #[test]
    fn leaky_txl_matches_ngspice() {
        let body = "Leaky TXL
v1 in 0 dc 0.2 pulse(0.2 1 1n 1n 1n 12n 30n)
r1 in a 50
r2 b 0 50
y1 a 0 b 0 lm
.model lm txl r=2 l=250n g=1m c=100p length=1
.options reltol=1e-6
";
        let flag = AtomicBool::new(false);
        let p = run(&format!("{body}.op\n.end"), &flag).unwrap().0.remove(0);
        let at = |name: &str| trace(&p, name)[0];
        // ngspice 47 has no leakage at the operating point.
        assert!((at("v(a)") - 0.101960784).abs() < 1e-9);
        assert!((at("v(b)") - 0.0980392157).abs() < 1e-9);
        assert!((at("i(y1#i1)") + at("i(v1)")).abs() < 1e-12);
        assert!((at("i(y1#i2)") + at("v(b)") / 50.).abs() < 1e-12);
        let p = run(&format!("{body}.tran .1n 40n 0 .1n\n.end"), &flag)
            .unwrap()
            .0
            .remove(0);
        for (t, want) in [
            (
                0.5,
                [
                    1.463801051e-01,
                    4.873126989e-02,
                    1.072397903e-03,
                    -9.746253978e-04,
                ],
            ),
            (
                2.3,
                [
                    5.461733525e-01,
                    4.877510195e-02,
                    9.076532940e-03,
                    -9.755020385e-04,
                ],
            ),
            (
                5.4,
                [
                    4.986383230e-01,
                    9.570970050e-02,
                    1.002723355e-02,
                    -1.914194010e-03,
                ],
            ),
            (
                8.1,
                [
                    4.980663115e-01,
                    4.781588230e-01,
                    1.003867380e-02,
                    -9.563176460e-03,
                ],
            ),
            (
                13.3,
                [
                    4.974021930e-01,
                    4.781951175e-01,
                    1.005195615e-02,
                    -9.563902355e-03,
                ],
            ),
            (
                20.7,
                [
                    9.862957305e-02,
                    9.579094975e-02,
                    2.027408540e-03,
                    -1.915818995e-03,
                ],
            ),
            (
                33.2,
                [
                    4.990116775e-01,
                    9.576657685e-02,
                    1.001976645e-02,
                    -1.915331535e-03,
                ],
            ),
        ] {
            for (name, want) in ["v(a)", "v(b)", "i(y1#i1)", "i(y1#i2)"].iter().zip(want) {
                let got = sample(&p, name, t);
                assert!((got - want).abs() < 1e-5, "{name} at {t}n: {got} {want}");
            }
        }
    }

    /// ngspice 47 with a bias of 0.2 V. The first line counts as lossless.
    /// The second has a conjugate pair of poles.
    #[test]
    fn biased_txl_starts_like_ngspice() {
        for (line, length, want) in [
            (
                "r=.05 l=250n g=1m",
                1,
                [
                    (0.5, 0.149975012, 0.0500249875),
                    (3.5, 0.549975012, 0.0500249875),
                    (7.9, 0.5, 0.5),
                    (24.2, 0.1, 0.1),
                ],
            ),
            (
                "r=300 l=250n g=0",
                4,
                [
                    (3.5, 0.744903676, 0.00132211198),
                    (10., 0.865753265, 0.000895631878),
                    (24.2, 0.266449312, 0.000963061222),
                    (39., 0.88426108, 0.00199620421),
                ],
            ),
        ] {
            let deck = format!(
                "TXL
v1 in 0 pulse(0.2 1 1n 1n 1n 12n 30n)
r1 in a 50
r2 b 0 50
y1 a 0 b 0 lm
.model lm txl {line} c=100p length={length}
.options reltol=1e-6
.tran .1n 40n 0 .1n
.end"
            );
            let p = run(&deck, &AtomicBool::new(false)).unwrap().0.remove(0);
            for (t, near, far) in want {
                for (name, want) in [("v(a)", near), ("v(b)", far)] {
                    let got = sample(&p, name, t);
                    assert!(
                        (got - want).abs() < 5e-5,
                        "{line}: {name} at {t}n: {got} {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn rejected_step_leaves_no_trace_in_the_history() {
        let deck = format!("v1 a 0 1\nr1 a 0 50\nr2 b 0 50\n{CPL}\n.tran 1n 9n\n.end");
        let lines: Vec<String> = deck.lines().map(String::from).collect();
        let circuit = crate::parse::parse(&lines, crate::Limits::Bounded).unwrap();
        let line = circuit.devices.iter().position(|d| d.bundle.is_some());
        let line = line.unwrap();
        let unknowns = circuit.devices[line].nodes.iter().max().unwrap() + 1;
        let at =
            |scale: f64| -> Vec<f64> { (0..unknowns).map(|k| scale * (k as f64).sin()).collect() };
        // The delay is about 5 ns: the rejected step reaches past it.
        let path = |rejected: Option<f64>| {
            let mut w = circuit.clone();
            let mut track = Track::new(line, &w.devices[line], &at(1.))
                .unwrap()
                .unwrap();
            for (k, t) in [2e-9, 4.5e-9, 9e-9].into_iter().enumerate() {
                let from = [0., 2e-9, 4.5e-9][k];
                if let Some(h) = rejected {
                    track.predict(&mut w, from + h, h).unwrap();
                }
                track.predict(&mut w, t, t - from).unwrap();
                track.accept(&w, &at(2. + k as f64), t);
            }
            track.predict(&mut w, 10e-9, 1e-9).unwrap();
            w.devices[line].bundle.take().unwrap().stamp.unwrap().rhs
        };
        let clean = path(None);
        assert!(clean.iter().flatten().any(|v| v.abs() > 1e-3));
        assert_eq!(clean, path(Some(7e-9)));
    }

    #[test]
    fn urc_pulse_restart_current() {
        let deck="urc\nv1 in 0 pulse(0 1 0 1n 1n 50n 100n)\nrs in a 50\nu1 a b 0 um l=100u n=6\nrl b 0 1meg\n.model um urc(k=2 fmax=1g rperl=1000 cperl=1e-10)\n.tran 1n 100n\n.end";
        let p = run(deck, &AtomicBool::new(false)).unwrap().0.remove(0);
        // ngspice 47 equalizes the last two intervals before 51 ns.
        // The earlier 42 grid restarted at 51.0620635 ns (8.981668 uA).
        for (t, i) in [
            (50.48, -1.068114921e-6),
            (51., -9.320475540e-7),
            (51.1, 9.049604596e-6),
            (52., 1.004738993e-5),
        ] {
            let v = sample(&p, "i(v1)", t);
            assert!((v - i).abs() < 1e-8, "{t}: {v}");
        }
    }

    #[test]
    fn distributed_driver_current_at_pulse_corners() {
        // Interpolated ngspice 47 results for a CMOS driver and capacitive
        // load, on the default grid and on a fine one. The coarse TXL result
        // depends on the picosecond to which ngspice truncates each knot.
        const LTRA: &str = "o1 a 0 b 0 lm\n.model lm ltra r=12 l=9n c=.5p len=16 steplimit rel=1";
        const TXL: &str = "y1 a 0 b 0 lm\n.model lm txl r=12 l=9n g=0 c=.5p length=16";
        let coarse = (".tran 200p 5n 0 100p", 2.4032, [2e-8, 1e-9, 2e-4]);
        let fine = (
            ".options reltol=1e-6\n.tran 200p 5n 0 4p",
            2.3,
            [1e-11, 1e-11, 1e-6],
        );
        for (line, (run_card, gate_time, tolerance), want) in [
            (LTRA, coarse, [-1.825563605e-4, 1.327319513e-6, 4.396680945]),
            (TXL, coarse, [-1.826816598e-4, 1.496647077e-6, 4.391129336]),
            (LTRA, fine, [-1.812331937e-4, 2.384959096e-6, 4.409023406]),
            (TXL, fine, [-1.811384224e-4, 2.383137198e-6, 4.482601255]),
        ] {
            let deck = format!(
                "line driven by CMOS
vdd p 0 5
vin g 0 pulse(0 5 1n 200p 200p 1n 4n)
mn 0 g a 0 n1 w=18u l=.9u
mp p g a p p1 w=36u l=1u
.model n1 nmos(vto=.8 kp=48u gamma=.3 phi=.55 tox=18u)
.model p1 pmos(vto=-.8 kp=21u gamma=.45 phi=.61 tox=18u)
ca a 0 25f
cb b 0 7.5f
{line}
{run_card}
.end"
            );
            let p = run(&deck, &AtomicBool::new(false)).unwrap().0.remove(0);
            let probes = [("i(vdd)", 1.135), ("i(vin)", gate_time), ("v(b)", 4.29)];
            for (k, (name, at)) in probes.into_iter().enumerate() {
                let got = sample(&p, name, at);
                assert!(
                    (got - want[k]).abs() < tolerance[k],
                    "{name} at {at} ns: {got}, not {}: {line} {run_card}",
                    want[k]
                );
            }
        }
    }

    #[test]
    fn txl_biased_capacitive_load() {
        let deck="TXL\nv1 in 0 pulse(5 0 1n .2n .2n 12n 30n)\nr1 in a 50\nc1 b 0 7.398f\ny1 a 0 b 0 lm\n.model lm txl r=12.45 l=8.972n c=.468p g=0 length=16\n.save v(b) i(y1#i1) i(y1#i2)\n.tran .2n 14n 0 .1n\n.end";
        let p = run(deck, &AtomicBool::new(false)).unwrap().0.remove(0);
        // ngspice-42 reference with a large R/L and a nonzero bias.
        for (t, b) in [
            (0.8792, 4.99987815),
            (4.45588969, -0.18701517),
            (7.95588969, -0.02915497),
            (13.47, -0.10581228),
        ] {
            let voltage = sample(&p, "v(b)", t);
            assert!((voltage - b).abs() < 0.002, "{t}: {voltage}");
        }
        assert!((sample(&p, "i(y1#i1)", 13.47) - 0.02508466).abs() < 5e-6);
    }

    #[test]
    fn txl_pulse() {
        let p = simulate(TXL, ".tran .05n 24n").unwrap();
        for (t, a, b) in [
            (2.5, 0.50100555, 0.),
            (6.5, 0.50495784, 0.24456611),
            (12., 0.50981085, 0.49018571),
            (17., 0.00731639, 0.49020495),
            (22., 0.00241492, 5.375e-5),
        ] {
            for (key, want) in [("v(a)", a), ("v(b)", b)] {
                let got = sample(&p, key, t);
                assert!((got - want).abs() < 0.001, "{t} {key} {got} vs {want}");
            }
        }
    }
    #[test]
    fn txl_step_ceiling_follows_the_first_step_beyond_the_delay() {
        // Delay 16 ps. ngspice 47 caps the lossy line at 0.9 of it once a
        // step has outlasted it, and never caps the lossless line.
        for (r, points) in [(1, 848), (0, 152)] {
            let deck = format!(
                "short\nv1 in 0 pulse(0 5 1n .1n .1n 5n 20n)\nr1 in a 50\nc1 b 0 1p\nr2 b 0 1k\ny1 a 0 b 0 lm\n.model lm txl r={r} l=8.792n g=0 c=.468p length=.25\n.tran .1n 12n\n.end\n"
            );
            let p = run(&deck, &AtomicBool::new(false)).unwrap().0.remove(0);
            assert_eq!(p.x.len(), points, "r={r}");
        }
    }
    #[test]
    fn cpl_near_and_far_end_crosstalk() {
        let p = simulate(CPL, ".tran .05n 24n").unwrap();
        for (t, b, n, f) in [
            (2.5, 0., 0.03780753, 0.),
            (6.5, 0.27619273, 0.03780753, -0.1255512),
            (8., 0.49712537, 0.03780753, 0.00028102),
            (12., 0.49712537, 0.00721677, 0.00028102),
            (17., 0.49922123, -0.03759545, -0.0007597),
            (22., 0.00285018, -0.03773987, -0.00028638),
        ] {
            for (key, want) in [("v(b)", b), ("v(n)", n), ("v(f)", f)] {
                let got = sample(&p, key, t);
                assert!((got - want).abs() < 0.001, "{t} {key} {got} vs {want}");
            }
        }
    }
    #[test]
    fn cpl_validation_and_length() {
        for card in [
            CPL.replace("250n 50n", "250n 350n"),
            CPL.replace("0 0 0", "0 0"),
            CPL.replace(".05 0 .05", "-1 0 .05"),
            CPL.replace("length=1", "length=0"),
            CPL.replace("p1 a n", "p1 a"),
        ] {
            assert!(simulate(&card, ".op").is_err(), "{card}");
        }
        let p=simulate(".subckt cable x y\ny1 x 0 y 0 lm len=2\n.model lm txl (r=2 l=250n c=100p length=1)\n.ends\nx1 a b cable",".op").unwrap();
        assert!((trace(&p, "v(b)")[0] - 50. / 104.).abs() < 1e-10);
    }

    #[test]
    fn matched_lossless_modes_recombine_in_ac() {
        // Both modes have Z0=50 ohms. Their delays are 6 and 4 ns. At
        // 125 MHz the mode phases differ by 90 degrees.
        let card="p1 a n 0 b f 0 lm\nr3 n 0 50\nr4 f 0 50\n.model lm cpl r=0 0 0 l=250n 50n 250n g=0 0 0 c=100p 20p 100p length=1";
        let p = simulate(card, ".ac lin 3 125meg 250meg").unwrap();
        for key in ["v(b)", "v(f)"] {
            assert!((trace(&p, key)[0] - 0.5 / 2f64.sqrt()).abs() < 1e-10);
        }
        assert!((trace(&p, "v(b)")[2]).abs() < 1e-10);
        assert!((trace(&p, "v(f)")[2] - 0.5).abs() < 1e-10);
    }

    #[test]
    fn asymmetric_losses_and_three_conductors() {
        let card="p1 a n x 0 b f z 0 lm\nr3 n 0 50\nr4 f 0 50\nr5 x 0 50\nr6 z 0 50\n.model lm cpl r=1 0 0 2 0 3\n+l=250n 50n 0 260n 50n 270n\n+c=100p -10p 0 105p -10p 110p length=1";
        let dc = simulate(card, ".op").unwrap();
        assert!((trace(&dc, "v(b)")[0] - 50. / 101.).abs() < 1e-10);
        assert!(trace(&dc, "v(f)")[0].abs() < 1e-10);
        // ngspice leaves leakage and mutual resistance out of the bias.
        let leaky = simulate(&format!("{card} g=1m 0 0 1m 0 1m"), ".op").unwrap();
        assert_eq!(trace(&leaky, "v(b)"), trace(&dc, "v(b)"));
    }
    #[test]
    fn open_conductor_dc_and_cpl_history() {
        let (p, _) = run(
            "Open conductor\nv1 in 0 1\nr1 in a 50\nr2 b 0 50\np1 a n 0 b f 0 lm\n.model lm cpl r=.2 0 .2 l=9.13n 4.4n 9.13n g=0 0 0 c=5.45p -1.8p 5.45p length=20\n.tran 100p 10n\n.end",
            &AtomicBool::new(false),
        ).unwrap();
        // ngspice 47 uses physical R for the operating point and initializes
        // the incident currents to zero for the first transient sample.
        for (name, dc, first) in [
            ("v(b)", 0.48076923, 0.25788703),
            ("v(n)", 0., 0.0911412),
            ("v(f)", 0., -0.0911412),
        ] {
            let v = trace(&p[0], name);
            assert!(
                (v[0] - dc).abs() < 1e-6 && (v[1] - first).abs() < 1e-6,
                "{name} {:?}",
                &v[..2]
            );
        }
    }
    #[test]
    fn cpl_with_mutual_losses_matches_ngspice() {
        // ngspice 47. The bias ignores mutual resistance and leakage, and the
        // incident waves start at zero, so the first step moves every node.
        let nodes = ["v(a)", "v(b)", "v(n)", "v(f)"];
        let coupled = [
            (0., [0.5744680851, 0.55319148936, 0., 0.]),
            (
                0.05,
                [0.6853102015, 0.2934452814, 0.03287218325, -0.0857072687],
            ),
            (
                0.95,
                [0.6450891645, 0.3253807864, 0.1288473576, -0.1673617719],
            ),
            (
                2.05,
                [1.367711037, 0.5296330034, 0.2220084686, -0.0711927671],
            ),
            (
                5.05,
                [1.591569533, 1.612326734, 0.04073537665, 0.05675027261],
            ),
            (
                19.05,
                [1.611816989, 1.631320411, -0.008222504791, 0.01238944253],
            ),
        ];
        let (p, _) = run(
            "Leaky pair\nv1 in 0 pulse(1 3 1n 1n 1n 20n 40n)\nr1 in a 50\nr2 b 0 65\nr3 n 0 80\nr4 f 0 120\np1 a n 0 b f 0 lm\n.model lm cpl r=.5 .1 .3 l=9.13n 4.4n 8.2n g=1m -.2m 2m c=5.45p -1.8p 4.9p length=5\n.tran 100p 20n\n.end",
            &AtomicBool::new(false),
        ).unwrap();
        for (t, values) in coupled {
            for (name, want) in nodes.into_iter().zip(values) {
                let got = if t == 0. {
                    trace(&p[0], name)[0]
                } else {
                    sample(&p[0], name, t)
                };
                assert!(
                    (got - want).abs() < 1e-9,
                    "{name} at {t} ns: {got} vs {want}"
                );
            }
        }
    }
    #[test]
    fn cpl_raises_a_zero_resistance_to_its_floor() {
        // ngspice 47 uses 1e-4 ohm per unit length.
        let (p, _) = run(
            "Lossless pair\nv1 in 0 1\nr1 in a 1\nr2 b 0 1\nr3 n 0 1\nr4 f 0 1\np1 a n 0 b f 0 lm\n.model lm cpl r=0 0 0 l=9.13n 4.4n 8.2n g=0 0 0 c=5.45p -1.8p 4.9p length=5\n.tran 100p 1n\n.end",
            &AtomicBool::new(false),
        )
        .unwrap();
        for (name, bias, moved) in [
            ("v(a)", 0.50012496875771, 0.986363232),
            ("v(b)", 0.49987503124209, 0.01363676796),
        ] {
            assert!((trace(&p[0], name)[0] - bias).abs() < 1e-9);
            assert!((sample(&p[0], name, 0.05) - moved).abs() < 1e-9);
        }
    }
    #[test]
    fn cpl_reports_physical_conductor_currents() {
        // ngspice 47, its p1#branch1_0, branch1_1, branch2_0 and branch2_1.
        // The four loads differ, so a modal current would not match.
        let (p, _) = run(
            "Unequal loads\nv1 in 0 dc 1 ac 1 pulse(1 3 1n 1n 1n 20n 40n)\nr1 in a 50\nr2 b 0 65\nr3 n 0 80\nr4 f 0 120\np1 a n 0 b f 0 lm\n.model lm cpl r=.3 0 .3 l=9.13n 4.4n 9.13n g=0 0 0 c=5.45p -1.8p 5.45p length=5\n.op\n.ac lin 1 100meg 100meg\n.tran 100p 20n\n.end",
            &AtomicBool::new(false),
        )
        .unwrap();
        let plot = |axis: &str| p.iter().find(|p| p.axis == axis).unwrap();
        // ngspice prints no CPL branch in AC, so use Ohm's law at the loads.
        let ac = plot("Hz");
        for (name, node, ohms) in [
            ("i(p1#i2)", "v(n)", 80.),
            ("i(p1#i3)", "v(b)", 65.),
            ("i(p1#i4)", "v(f)", 120.),
        ] {
            let (i, v) = (trace(ac, name)[0], trace(ac, node)[0]);
            assert!(
                v > 1e-3 && (i * ohms - v).abs() < 1e-9,
                "{name}: {i} at {v} V"
            );
        }
        let tran = plot("s");
        for (name, start, moving) in [
            ("i(p1#i1)", 8.58369098714e-03, 2.68232326507e-02),
            ("i(p1#i2)", 0., -8.92701443616e-04),
            ("i(p1#i3)", -8.58369098714e-03, -2.54036392134e-02),
            ("i(p1#i4)", 0., -9.74030710721e-04),
        ] {
            let first = trace(tran, name)[0];
            assert!((first - start).abs() < 1e-8, "{name}: {first} vs {start}");
            let got = sample(tran, name, 4.15);
            assert!((got - moving).abs() < 1e-7, "{name}: {got} vs {moving}");
        }
    }
    #[test]
    fn cpl_with_txl_at_both_ends() {
        // ngspice 47. A 20-unit coupled run between two short lossy lines.
        for (pulse, start, far, near) in [
            ("0 4", 0., 3.6021466, 0.6291094),
            ("4 0", 2.2153219, -0.8213699, -0.5534582),
        ] {
            let deck = format!(
                "Two lines
v1 in 0 pulse({pulse} 1n 1n 1n 20n 40n)
r1 in a 20
rt1 n 0 50
r2 z 0 100
rt2 f 0 50
y1 a 0 b 0 short
p1 b n 0 c f 0 pair
y2 c 0 z 0 short
.model pair cpl r=.2 0 .2 l=9.13n 4.4n 9.13n g=0 0 0 c=5.45p -1.8p 5.45p length=20
.model short txl r=.2 g=0 l=9.13n c=3.65p length=2
.tran .1n 60n 0 .35n
.end"
            );
            let (p, _) = run(&deck, &AtomicBool::new(false)).unwrap();
            let z = trace(&p[0], "v(z)");
            assert!((z[11] - start).abs() < 0.002);
            assert!((z[38] - far).abs() < 0.002);
            assert!((trace(&p[0], "v(n)")[38] - near).abs() < 0.002);
        }
    }
    #[test]
    fn fractional_picosecond_delay_during_ramps() {
        // ngspice 47. Although each maximum step is below the shortest
        // delay, the clock advances by 10 ps for TXL and 3704 ps for CPL
        // on some steps, including both of the ramp samples below.
        for (line, pulse, timing, samples) in [
            (
                "y1 a 0 b 0 line\n.model line txl g=0 r=.2 l=9.13n c=3.65p length=.05",
                "95p 85p 85p 90p 300p",
                "2p 600p 0 9.12p",
                [(0.13604, 0.216988638), (0.31104, 0.349307757)],
            ),
            (
                "p1 a n 0 b f 0 line\nrt1 n 0 50\nrt2 f 0 50\n.model line cpl r=.2 0 .2 l=9.13n 4.4n 9.13n g=0 0 0 c=5.45p -1.8p 5.45p length=20",
                "35n 17n 17n 36n 120n",
                ".8n 200n 0 3703.6p",
                [(44.259, 0.159601865), (97.259, 0.405616950)],
            ),
        ] {
            let deck = format!(
                "Short line
v1 in 0 pulse(0 1 {pulse})
r1 in a 50
r2 b 0 65
{line}
.tran {timing}
.end"
            );
            let (plots, _) = run(&deck, &AtomicBool::new(false)).unwrap();
            for (time, want) in samples {
                let got = sample(&plots[0], "v(b)", time);
                assert!((got - want).abs() < 1e-6, "{line} at {time} ns: {got} vs {want}");
            }
        }
    }
    #[test]
    fn bipolar_driver_junction_charge_grid() {
        let (p, _) = run(
            "Bipolar transmission line driver
v1 in 0 pulse(0 4 1n 1n 1n 5n 14n)
vcc cc 0 3
db 0 in dm
.model dm d(is=1e-14)
r1 in b 1200
q1 a b 0 qm
.model qm npn(is=1e-14 bf=120 rb=40 cje=0.1p cjc=0.22p)
r2 cc a 160
o1 a 0 z 0 ln
.model ln ltra rel=1.2 nocontrol r=.2 l=9n c=3.65p len=20
r3 z 0 160
.tran .1n 10n
.end",
            &AtomicBool::new(false),
        )
        .unwrap();
        // The reverse biased input diode has no diffusion storage.
        let z = trace(&p[0], "v(z)");
        assert_eq!(z.len(), 123);
        assert!((z[75] + 0.63031763).abs() < 0.0002);
        assert!((z[79] + 0.62829917).abs() < 0.0002);
    }

    #[test]
    fn cpl_physical_admittance_on_rising_and_falling_edges() {
        // ngspice 47, including the return of the first reflected wave.
        for (levels, bias, samples) in [
            (
                "0 1",
                0.,
                [
                    (1.1, 0.747970189, 0.058081742, 0., 0.),
                    (2.9, 0.750564175, 0.057833664, 1.493432021, 0.111766393),
                    (5.5, 1.114358114, -0.001028203, 0.737261716, -0.112782099),
                ],
            ),
            (
                "5 0",
                5.,
                [
                    (1.1, 1.260107181, 4.709549418, 4.998466239, 4.998466239),
                    (2.9, 1.246768520, 4.710421071, -2.466892722, 4.441435416),
                    (5.5, -0.571930548, 5.005001035, 1.313720954, 5.563940031),
                ],
            ),
        ] {
            let deck = format!(
                "Coupled step response
vr a1 0 pulse({levels} 1n .1n .1n 30n 60n)
v2 a2 0 {bias}
r1 b1 0 1meg
r2 b2 0 1meg
rs1 a1 n1 50
rs2 a2 n2 50
p1 n1 n2 0 b1 b2 0 pair
.model pair cpl r=.2 0 .2 l=9.13n 3.3n 9.13n g=0 0 0 c=.365p -.09p .365p length=24
.tran .02n 10n
.end"
            );
            let (plots, _) = run(&deck, &AtomicBool::new(false)).unwrap();
            for (t, a, b, c, d) in samples {
                for (name, want) in [("v(n1)", a), ("v(n2)", b), ("v(b1)", c), ("v(b2)", d)] {
                    let got = sample(&plots[0], name, t);
                    assert!(
                        (got - want).abs() < 1e-6,
                        "{name} at {t} ns: {got} vs {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn cpl_four_wires_preserve_picosecond_history_at_breakpoints() {
        // Interpolated ngspice 47 voltages across both corners and after
        // the return of the slowest of the four modes.
        let deck = "Four coupled wires
vs drive 0 pwl(15.9n 0 16.1n 5 31.9n 5 32.1n 0)
ra drive a 1k
rb b 0 1k
rc c 0 1k
rd d 0 1k
re e 0 1meg
rf f 0 1meg
rg g 0 1meg
rh h 0 1meg
p1 a b c d 0 e f g h 0 bus
.model bus cpl r=.3 0 0 0 .3 0 0 .3 0 .3
+l=9n 5.4n 0 0 9n 5.4n 0 9n 5.4n 9n
+c=.35p -.03p 0 0 .35p -.03p 0 .35p -.03p .35p length=6.3
.tran .2n 50n 0 .05n
.end";
        let (plots, _) = run(deck, &AtomicBool::new(false)).unwrap();
        for (t, values) in [
            (15.935, [0.112617594, -0.0, -0.0, -0.0, -0.0]),
            (
                32.025,
                [
                    4.635205159,
                    5.029594801,
                    0.014679138,
                    -0.012576753,
                    0.009330716,
                ],
            ),
            (
                50.0,
                [
                    0.040643748,
                    0.043981819,
                    -0.035338824,
                    0.003745008,
                    0.016707122,
                ],
            ),
        ] {
            for (name, want) in ["v(a)", "v(e)", "v(f)", "v(g)", "v(h)"]
                .into_iter()
                .zip(values)
            {
                let got = sample(&plots[0], name, t);
                assert!(
                    (got - want).abs() < 2e-6,
                    "{name} at {t} ns: {got} vs {want}"
                );
            }
        }
    }
}
