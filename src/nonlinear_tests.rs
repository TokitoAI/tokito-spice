//! Check nonlinear bias against closed forms and independent re-solves.
use super::*;
use matrix::Z;
use std::sync::atomic::AtomicBool;

fn dev(name: &str, nodes: &[usize], value: f64) -> Device {
    Device {
        name: name.into(),
        nodes: nodes.to_vec(),
        value,
        ..Default::default()
    }
}

fn diode_circuit(cjo: f64) -> Circuit {
    let mut v1 = dev("v1", &[1, 0], 1.0);
    v1.source.dc = 1.0;
    v1.source.ac = (1., 0.);
    let mut d1 = dev("d1", &[2, 0], 0.);
    d1.model.kind = "d".into();
    d1.model.params.insert("is".into(), 1e-14);
    if cjo != 0. {
        // Specify a constant junction capacitance for the RC closed form.
        d1.model.params.insert("m".into(), 0.);
        d1.model.params.insert("cjo".into(), cjo);
    }
    let mut c = Circuit {
        nodes: ["0", "in", "out"].map(String::from).to_vec(),
        devices: vec![v1, dev("r1", &[1, 2], 1e3), d1],
        temp: 27.,
        ..Default::default()
    };
    c.devices[0].branch = Some(3);
    for (k, v) in [("reltol", 1e-13), ("abstol", 1e-18), ("vntol", 1e-14)] {
        c.options.insert(k.into(), v);
    }
    c.options.insert("itl1".into(), 500.);
    c
}

fn budget(flag: &AtomicBool) -> Budget<'_> {
    Budget {
        context: Default::default(),
        cancel: flag,
        start: Instant::now(),
        limits: Limits::Bounded,
        work: 8_000_000_000,
        left: 8_000_000,
        notes: Vec::new(),
    }
}

fn go(c: &Circuit, line: &str) -> Result<Vec<Plot>, String> {
    let flag = AtomicBool::new(false);
    let args: Vec<String> = line.split_whitespace().map(String::from).collect();
    small::run(c, &args, &mut budget(&flag))
}

fn trace<'a>(p: &'a Plot, name: &str) -> &'a [f64] {
    &p.traces
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("missing {name}"))
        .values
}

fn close(a: f64, b: f64, rel: f64, abs: f64) {
    assert!((a - b).abs() <= abs.max(rel * b.abs()), "{a} vs {b}");
}

fn bias(c: &Circuit) -> (Vec<f64>, f64, f64) {
    let flag = AtomicBool::new(false);
    let x = solve(c, &mut budget(&flag)).unwrap();
    let id = (1.0 - x[2]) / 1e3;
    let vt = 1.380649e-23 * 300.15 / 1.602176634e-19;
    let gd = (id + 1e-14) / vt;
    (x, id, gd)
}

#[test]
fn diode_shot_and_resistor_thermal_noise_follow_the_bias_point() {
    let c = diode_circuit(0.);
    let (_, id, gd) = bias(&c);
    let z = 1. / (1e-3 + gd);
    let k = 1.380649e-23 * 300.15;
    let psd = (4. * k / 1e3 + 2. * 1.602176634e-19 * id) * z * z;
    let plots = go(&c, ".noise v(out) v1 dec 2 10 1k 1").unwrap();
    let p = &plots[0];
    assert_eq!(p.traces.len(), 2 + 2);
    for i in 0..p.x.len() {
        close(trace(p, "onoise_spectrum")[i], psd.sqrt(), 1e-6, 0.);
        // Source to output gain is z / R.
        close(
            trace(p, "inoise_spectrum")[i],
            psd.sqrt() * 1e3 / z,
            1e-6,
            0.,
        );
        let shot = (2. * 1.602176634e-19 * id).sqrt() * z;
        close(trace(p, "onoise_d1")[i], shot, 1e-6, 0.);
    }
}

#[test]
fn diode_capacitance_rolls_noise_off_with_frequency() {
    let cj = 50e-9;
    let c = diode_circuit(cj);
    let (_, id, gd) = bias(&c);
    let k = 1.380649e-23 * 300.15;
    let s = 4. * k / 1e3 + 2. * 1.602176634e-19 * id;
    let plots = go(&c, ".noise v(out) v1 dec 3 100 1meg").unwrap();
    for (i, &f) in plots[0].x.iter().enumerate() {
        let y = Z::new(1e-3 + gd, std::f64::consts::TAU * f * cj);
        let zz = Z::new(1., 0.) / y;
        close(
            trace(&plots[0], "onoise_spectrum")[i],
            (s * zz.abs().powi(2)).sqrt(),
            1e-6,
            0.,
        );
    }
    // The integral lies between the flat band and zero and is finite.
    let total = trace(&plots[1], "v(onoise_total)")[0];
    assert!(total.is_finite() && total > 0.);
}

#[test]
fn diode_flicker_noise_adds_bias_dependent_inverse_frequency_power() {
    let mut c = diode_circuit(0.);
    let (_, id, gd) = bias(&c);
    let z = 1. / (1e-3 + gd);
    let cmd = ".noise v(out) v1 dec 2 10 1k";
    let white = go(&c, cmd).unwrap();
    let kf = 1e-16;
    c.devices[2].model.params.insert("kf".into(), kf);
    let noisy = go(&c, cmd).unwrap();
    assert_eq!(noisy[0].x, white[0].x);
    for (i, f) in noisy[0].x.iter().enumerate() {
        let excess = trace(&noisy[0], "onoise_spectrum")[i].powi(2)
            - trace(&white[0], "onoise_spectrum")[i].powi(2);
        close(excess, kf * id * z * z / f, 1e-6, 0.);
    }
}

#[test]
fn tf_of_a_biased_diode_is_a_resistive_divider_with_the_dynamic_resistance() {
    let c = diode_circuit(0.);
    let (_, _, gd) = bias(&c);
    let rd = 1. / gd;
    let p = &go(&c, ".tf v(out) v1").unwrap()[0];
    close(p.traces[0].values[0], rd / (1e3 + rd), 1e-6, 0.);
    close(p.traces[1].values[0], 1e3 + rd, 1e-6, 0.);
    close(p.traces[2].values[0], 1e3 * rd / (1e3 + rd), 1e-6, 0.);
}

fn tweak(c: &Circuit, device: usize, key: Option<&str>, scale: f64) -> Circuit {
    let mut c = c.clone();
    match key {
        None => c.devices[device].value *= scale,
        Some(k) => *c.devices[device].model.params.get_mut(k).unwrap() *= scale,
    }
    c
}

#[test]
fn dc_sensitivity_of_the_diode_circuit_matches_resolving_the_bias() {
    let c = diode_circuit(0.);
    let p = &go(&c, ".sens v(out)").unwrap()[0];
    assert!(p.traces.iter().any(|t| t.name == "d(v(out))/d(d1:is)"));
    let h = 1e-3;
    let value = |c: &Circuit| bias(c).0[2];
    let cases: [(usize, Option<&str>, f64, &str); 3] = [
        (1, None, 1e3, "r1"),
        (2, Some("is"), 1e-14, "d1:is"),
        (0, None, 1., "v1"),
    ];
    for (device, key, base, name) in cases {
        let d = (value(&tweak(&c, device, key, 1. + h)) - value(&tweak(&c, device, key, 1. - h)))
            / (2. * h * base);
        close(trace(p, &format!("d(v(out))/d({name})"))[0], d, 1e-4, 1e-12);
    }
}

#[test]
fn ac_sensitivity_includes_the_bias_shift_of_the_nonlinear_device() {
    let cj = 20e-9;
    let c = diode_circuit(cj);
    let freqs = [100., 3e3, 1e5];
    let p = &go(&c, ".sens v(out) ac dec 1 100 1e5").unwrap()[0];
    assert_eq!(p.x.len(), 4);
    let ac_out = |c: &Circuit, f: f64| -> Z {
        let flag = AtomicBool::new(false);
        let mut b = budget(&flag);
        let x = solve(c, &mut b).unwrap();
        let l = linearize(c, &x).unwrap();
        let s = matrix::complex(ac_matrix(&l, f), ac_rhs(c)).unwrap();
        s[2] - s[0]
    };
    let h = 1e-3;
    let cases: [(usize, Option<&str>, f64, &str); 3] = [
        (1, None, 1e3, "r1"),
        (2, Some("is"), 1e-14, "d1:is"),
        (2, Some("cjo"), cj, "d1:cjo"),
    ];
    for (device, key, base, name) in cases {
        let hi = tweak(&c, device, key, 1. + h);
        let lo = tweak(&c, device, key, 1. - h);
        for (k, &f) in p.x.iter().enumerate() {
            let d = (ac_out(&hi, f) - ac_out(&lo, f)) / Z::new(2. * h * base, 0.);
            let tag = format!("d(v(out))/d({name})");
            close(trace(p, &tag)[k], d.abs(), 2e-4, 1e-14);
            close(
                trace(p, &format!("phase({tag})"))[k],
                d.arg().to_degrees(),
                1e-3,
                1e-3,
            );
        }
    }
    let _ = freqs;
    // Source magnitude is linear: derivative equals the transfer itself.
    for (k, &f) in p.x.iter().enumerate() {
        close(
            trace(p, "d(v(out))/d(v1.acmag)")[k],
            ac_out(&c, f).abs(),
            1e-9,
            0.,
        );
    }
}

#[test]
fn sens_without_the_bias_shift_would_be_wrong_so_the_shift_is_exercised() {
    // is changes the bias current strongly, so dY/dp differs from the
    // fixed-bias partial. Compare against a bias frozen re-linearization.
    let c = diode_circuit(0.);
    let flag = AtomicBool::new(false);
    let x0 = solve(&c, &mut budget(&flag)).unwrap();
    let frozen = |scale: f64| {
        let c = tweak(&c, 2, Some("is"), scale);
        let l = linearize(&c, &x0).unwrap();
        let s = matrix::complex(ac_matrix(&l, 1e3), ac_rhs(&c)).unwrap();
        s[2] - s[0]
    };
    let h = 1e-3;
    let fixed = (frozen(1. + h) - frozen(1. - h)) / Z::new(2. * h * 1e-14, 0.);
    let p = &go(&c, ".sens v(out) ac lin 1 1k 1k").unwrap()[0];
    let got = trace(p, "d(v(out))/d(d1:is)")[0];
    assert!(
        (got - fixed.abs()).abs() > 0.05 * got,
        "{got} vs {}",
        fixed.abs()
    );
}

#[test]
fn an_exhausted_budget_is_reported_instead_of_a_singular_matrix() {
    let deck = "v1 in 0 1\nr1 in a 1k\nc1 a b 1u\nc2 b 0 1u\n.op\n.end";
    let lines: Vec<_> = deck.lines().map(String::from).collect();
    let c = parse::parse(&lines, crate::Limits::Bounded).unwrap();
    let flag = AtomicBool::new(false);
    let mut whole = budget(&flag);
    let work = whole.work;
    solve(&c, &mut whole).unwrap();
    let mut half = budget(&flag);
    half.work = (work - whole.work) / 2;
    assert_eq!(solve(&c, &mut half).unwrap_err(), WORK_LIMIT);
}
