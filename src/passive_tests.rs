//! Passive R, C and L cards through `run()`. Expected numbers are closed
//! forms or values recorded from ngspice 42 (marked `ngspice 42`).
use super::*;
use std::sync::atomic::AtomicBool;

const K: f64 = 1.380649e-23;

fn sim(deck: &str) -> Result<Vec<Plot>, String> {
    run(deck, &AtomicBool::new(false)).map(|(plots, _)| plots)
}

fn ok(deck: &str) -> Vec<Plot> {
    sim(deck).unwrap_or_else(|e| panic!("{e}\n{deck}"))
}

fn trace<'a>(p: &'a Plot, name: &str) -> &'a [f64] {
    p.traces
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| {
            let have: Vec<_> = p.traces.iter().map(|t| t.name.as_str()).collect();
            panic!("no trace {name}; have {have:?}")
        })
        .values
        .as_slice()
}

fn first(p: &Plot, name: &str) -> f64 {
    trace(p, name)[0]
}

fn close(label: &str, a: f64, b: f64, rel: f64) {
    let tol = rel * a.abs().max(b.abs()).max(1e-300);
    assert!((a - b).abs() <= tol, "{label}: {a:e} vs {b:e}");
}

fn rejected(deck: &str, needle: &str) {
    match sim(deck) {
        Ok(_) => panic!("accepted:\n{deck}"),
        Err(e) => assert!(e.contains(needle), "`{e}` lacks `{needle}`\n{deck}"),
    }
}

fn poly(nominal: f64, tc1: f64, tc2: f64, t: f64, tnom: f64) -> f64 {
    let d = t - tnom;
    nominal * (1. + tc1 * d + tc2 * d * d)
}

// ----- model cards and geometry -----------------------------------------

const RESISTOR_DECK: &str = "ngspice 42 resistor cards
V1 in 0 1
R1 in a rm w=2u l=20u
R2 a 0 rm 2k tc1=0.01 tc2=1e-5 temp=60
R3 in b 1k m=2 scale=3 dtemp=10 tc1=1m
R4 b 0 rm2 dtemp=5
R5 in c 1k tce=2
R6 c 0 1k
.model rm r rsh=100 tc1=2m tc2=1u tnom=20 narrow=0.1u short=0.2u defw=3u l=7u r=999
.model rm2 r r=5000 tc1=1m tnom=30
.temp 40
.save v(a) v(b) v(c) @r1[resistance] @r2[resistance] @r3[resistance] @r4[resistance] @r4[temp] @r4[dtemp] @r2[temp] @r3[m] @r3[scale] @r1[w] @r1[l]
.op
.end
";

#[test]
fn resistor_models_geometry_multiplicity_and_temperature_match_ngspice() {
    let p = &ok(RESISTOR_DECK)[0];
    // ngspice 42 operating point.
    close("v(a)", first(p, "v(a)"), 0.7142713020318395, 1e-12);
    close("v(b)", first(p, "v(b)"), 0.7678341780770103, 1e-12);
    close("v(c)", first(p, "v(c)"), 0.4356811888410818, 1e-12);
    // (20u - 2 * 0.2u) / (2u - 2 * 0.1u) * 100 ohm at the model nominal temperature.
    close("r1", first(p, "@r1[resistance]"), 19.6 / 1.8 * 100., 1e-12);
    // The model default resistance only applies without geometry.
    assert_eq!(first(p, "@r2[resistance]"), 2000.);
    assert_eq!(first(p, "@r4[resistance]"), 5000.);
    assert_eq!(first(p, "@r4[temp]"), 40.);
    assert_eq!(first(p, "@r4[dtemp]"), 5.);
    assert_eq!(first(p, "@r2[temp]"), 60.);
    assert_eq!(first(p, "@r3[m]"), 2.);
    assert_eq!(first(p, "@r3[scale]"), 3.);
    assert_eq!(first(p, "@r1[w]"), 2e-6);
    // R3 = 1k at 40+10 C, tnom 27 C (options default), tc1 = 1m, scale 3, m 2.
    let r3 = poly(1000., 1e-3, 0., 50., 27.) * 3. / 2.;
    let r4 = poly(5000., 1e-3, 0., 45., 30.);
    close("v(b)", first(p, "v(b)"), r4 / (r3 + r4), 1e-12);
    // tce replaces tc1 and tc2.
    let r5 = 1000. * 1.01_f64.powf(2. * (40. - 27.));
    close("v(c)", first(p, "v(c)"), 1000. / (r5 + 1000.), 1e-12);
}

#[test]
fn capacitor_models_match_ngspice() {
    let deck = "ngspice 42 capacitor cards
V1 in 0 1
C1 in a cm w=2u l=20u
C2 a 0 cm 3p tc1=1m tc2=1u temp=70
C3 in b 1p m=3 scale=2 dtemp=10 tc1=1m
C4 b 0 cm2
C5 in d cm2 w=4u l=5u
C7 in f cm4 l=2u
C8 f 0 2p cm4
C9 in g cm5 w=3u l=4u
R1 a 0 1g
R2 b 0 1g
R3 d 0 1g
R4 f 0 1g
R5 g 0 1g
.model cm c cj=1e-3 cjsw=1e-9 narrow=0.1u short=0.2u tc1=2m tc2=1u tnom=20 defw=3u cap=9p
.model cm2 c cap=2p tc1=1m tnom=30
.model cm4 c cj=1e-3 cjsw=2e-10 w=5u narrow=0.2u short=0.1u tc2=3u
.model cm5 c thick=1e-8 di=4 tc1=1m
.temp 40
.save @c1[capacitance] @c2[capacitance] @c3[capacitance] @c4[capacitance] @c5[capacitance] @c7[capacitance] @c8[capacitance] @c9[capacitance]
.op
.end
";
    let p = &ok(deck)[0];
    // ngspice 42: the model `cap` wins over geometry; instance values win over both.
    close("c1", first(p, "@c1[capacitance]"), 9.3636e-12, 1e-12);
    close("c2", first(p, "@c2[capacitance]"), 3.1575e-12, 1e-12);
    // Capacitance reported with the multiplier, default model tnom is 27 C.
    close("c3", first(p, "@c3[capacitance]"), 6.138e-12, 1e-12);
    close("c4", first(p, "@c4[capacitance]"), 2.02e-12, 1e-12);
    close("c5", first(p, "@c5[capacitance]"), 2.02e-12, 1e-12);
    // Geometry: the instance length defaults to zero, not to the model value.
    let l = 2e-6;
    let (w, narrow, short) = (5e-6, 0.2e-6, 0.1e-6);
    let geometry = 1e-3 * (w - narrow) * (l - short) + 2e-10 * 2. * ((l - short) + (w - narrow));
    let factor = 1. + 3e-6 * 13. * 13.;
    close("c7", first(p, "@c7[capacitance]"), geometry * factor, 1e-12);
    // Instance value with a geometry model keeps the value.
    close("c8", first(p, "@c8[capacitance]"), 2e-12 * factor, 1e-12);
    // 4 * eps0 / 10 nm per square metre times (defw 10u - 0) * (4u - 0)
    // for the default width of 3u: thickness model with the dielectric constant.
    let eps0 = 1. / (4. * std::f64::consts::PI * 1e-7 * 299_792_458f64.powi(2));
    let cj = 4. * eps0 / 1e-8;
    close(
        "c9",
        first(p, "@c9[capacitance]"),
        cj * 3e-6 * 4e-6 * (1. + 1e-3 * 13.),
        1e-12,
    );
}

#[test]
fn inductor_models_match_ngspice() {
    let deck = "ngspice 42 inductor cards
V1 in 0 1
L1 in d lm nt=10
R1 d 0 1
L2 in e 1u m=2 scale=3 tc1=1m dtemp=7
R2 e 0 1
L3 in g lm2
R3 g 0 1
L4 in f lm3 nt=5
R4 f 0 1
.model lm l csect=1e-6 length=1e-2 mu=100 tc1=1m tnom=20
.model lm2 l ind=3u tc1=2m tc2=1u
.model lm3 l dia=2e-3 length=5e-2 mu=1
.temp 40
.save @l1[inductance] @l2[inductance] @l3[inductance] @l4[inductance] @l2[m]
.op
.end
";
    let p = &ok(deck)[0];
    // ngspice 42 values.
    close(
        "l1",
        first(p, "@l1[inductance]"),
        1.2224219856983943e-06,
        1e-12,
    );
    close("l2", first(p, "@l2[inductance]"), 3.06e-06, 1e-12);
    close(
        "l3",
        first(p, "@l3[inductance]"),
        3.0785070000000002e-06,
        1e-12,
    );
    close(
        "l4",
        first(p, "@l4[inductance]"),
        1.940805104922662e-09,
        1e-12,
    );
    assert_eq!(first(p, "@l2[m]"), 2.);
}

#[test]
fn model_without_a_value_can_derive_zero_but_never_a_negative_element() {
    let deck = "zero elements
V1 in 0 1 ac 1
L1 in a lz
R1 a b 1k
C1 b 0 cz
.model lz l
.model cz c
.ac lin 1 1k 1k
.end
";
    let p = &ok(deck)[0];
    close("v(b)", first(p, "v(b)"), 1., 1e-12);
    // ngspice keeps a negative capacitance from a zero default length; it is refused here.
    rejected(
        "negative\nV1 in 0 1\nC1 in 0 cm3\n.model cm3 c cj=2e-3 w=7u l=3u del=0.05u\n.op\n",
        "capacitance",
    );
}

// ----- multiplicity and scale -------------------------------------------

#[test]
fn multiplicity_matches_parallel_copies() {
    // AC response of an RLC network with every element multiplied.
    let multiplied = "m
V1 in 0 ac 1
R1 in a 2k m=2 scale=1.5
L1 a b 4m m=2 scale=1.5
C1 b 0 10n m=2 scale=1.5
R2 b 0 5k
.ac dec 3 1k 1meg
.end
";
    let explicit = "m
V1 in 0 ac 1
R1 in a 1.5k
L1 a b 3m
C1 b 0 30n
R2 b 0 5k
.ac dec 3 1k 1meg
.end
";
    // R: 2k*1.5/2, L: 4m*1.5/2, C: 10n*1.5*2.
    let (x, y) = (&ok(multiplied)[0], &ok(explicit)[0]);
    assert_eq!(x.x, y.x);
    for name in ["v(a)", "v(b)", "phase(v(b))", "i(v1)"] {
        for (a, b) in trace(x, name).iter().zip(trace(y, name)) {
            close(name, *a, *b, 1e-10);
        }
    }
}

#[test]
fn multiplied_capacitor_current_and_charge_in_transient() {
    // R = 1k / 4 and C = 1u * 3, initial voltage 2 V: i(c1) = -V0/R exp(-t/RC).
    let deck = "rc
R1 a 0 1k m=4
C1 a 0 1u m=3 ic=2
.options savecurrents reltol=1e-6
.tran 5u 5m 0 5u uic
.end
";
    let p = &ok(deck)[0];
    let (r, c) = (250., 3e-6);
    for (t, v) in p.x.iter().zip(trace(p, "v(a)")) {
        let expected = 2. * (-t / (r * c)).exp();
        assert!((v - expected).abs() < 4e-3, "t={t}: {v} vs {expected}");
    }
    let i = trace(p, "i(c1)");
    for (k, t) in p.x.iter().enumerate().skip(1) {
        let expected = -2. / r * (-t / (r * c)).exp();
        assert!(
            (i[k] - expected).abs() < 2e-3 * (2. / r),
            "t={t}: {} vs {expected}",
            i[k]
        );
    }
    for (a, b) in i.iter().zip(trace(p, "i(r1)")) {
        assert!((a + b).abs() < 1e-5 * 2. / r, "{a} {b}");
    }
}

#[test]
fn inductor_multiplier_scales_the_branch_inductance_and_initial_current() {
    // L = 5m * 1.1 / 2 behind 10 ohm: i(t) = i0 exp(-R t / L) under uic.
    let deck = "rl
R1 a 0 10
L1 a 0 5m m=2 scale=1.1 ic=0.1
.options savecurrents reltol=1e-6
.tran 1u 2m 0 1u uic
.end
";
    let p = &ok(deck)[0];
    let l = 5e-3 * 1.1 / 2.;
    for (t, i) in p.x.iter().zip(trace(p, "i(l1)")) {
        let expected = 0.1 * (-10. * t / l).exp();
        assert!((i - expected).abs() < 2e-4, "t={t}: {i} vs {expected}");
    }
}

#[test]
fn mutual_inductance_uses_the_inductance_without_the_multiplier() {
    // Two windings with a 2x multiplier on the first. M = k sqrt(La Lb)
    // uses the inductances before dividing by m. Closed form of the AC solution.
    let deck = "k
V1 in 0 ac 1
R1 in a 10
L1 a 0 1m m=2
L2 b 0 4m
K1 L1 L2 0.8
R2 b 0 50
.ac lin 3 1k 5k
.end
";
    let p = &ok(deck)[0];
    for (n, f) in p.x.iter().enumerate() {
        let w = std::f64::consts::TAU * f;
        let (l1, l2) = (0.5e-3, 4e-3);
        let m = 0.8 * (1e-3_f64 * 4e-3).sqrt();
        // v_a = jw (l1 i1 + m i2), v_b = jw (l2 i2 + m i1) = -50 i2' (i2 enters winding)
        // Solve for the two winding currents by Cramer's rule.
        let z = |re: f64, im: f64| (re, im);
        let mul = |a: (f64, f64), b: (f64, f64)| (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0);
        let sub = |a: (f64, f64), b: (f64, f64)| (a.0 - b.0, a.1 - b.1);
        let div = |a: (f64, f64), b: (f64, f64)| {
            let d = b.0 * b.0 + b.1 * b.1;
            ((a.0 * b.0 + a.1 * b.1) / d, (a.1 * b.0 - a.0 * b.1) / d)
        };
        // Unknown currents i1 (into L1) and i2 (into L2).
        // (10 + jw l1) i1 + jw m i2 = 1 ; jw m i1 + (50 + jw l2) i2 = 0
        let a11 = z(10., w * l1);
        let a12 = z(0., w * m);
        let a22 = z(50., w * l2);
        let det = sub(mul(a11, a22), mul(a12, a12));
        let i1 = div(a22, det);
        let i2 = div(mul(z(-1., 0.), mul(a12, z(1., 0.))), det);
        let va = sub(z(1., 0.), mul(z(10., 0.), i1));
        let vb = mul(z(-50., 0.), i2);
        let mag = |v: (f64, f64)| v.0.hypot(v.1);
        close("v(a)", trace(p, "v(a)")[n], mag(va), 1e-10);
        close("v(b)", trace(p, "v(b)")[n], mag(vb), 1e-10);
    }
}

// ----- temperature -------------------------------------------------------

#[test]
fn dc_sweep_stops_where_the_accumulated_value_does() {
    // ngspice 47 point counts and last values.
    for (sweep, count, last) in [
        ("v1 0 50 0.1", 500, 49.900_000_000_000_44),
        ("v1 100 0 -0.01", 10000, 0.009_999_999_985_749_979),
        ("v1 0 5 0.1", 51, 4.999_999_999_999_998),
        ("v1 1 0 -0.001", 1001, -8.812_395_257_962_18e-16),
        ("temp -20 80 0.1", 1000, 79.900_000_000_021_92),
    ] {
        let p = &ok(&format!("Sweep\nv1 a 0 0\nr1 a 0 1k\n.dc {sweep}\n.end\n"))[0];
        assert_eq!(p.x.len(), count, "{sweep}");
        assert_eq!(p.x[count - 1], last, "{sweep}");
    }
}

#[test]
fn dc_temperature_sweep_moves_every_passive() {
    let deck = "temp
V1 in 0 5
R1 in a rm 1k
R2 a 0 2k tc1=3m tc2=2u
C1 a 0 1n tc1=1m tc2=1u m=2
L1 a b 1m tc1=2m scale=2
R3 b 0 1k tce=-1
.model rm r tc1=2m tnom=20
.save v(a) v(b) @c1[capacitance] @l1[inductance] @r1[temp]
.dc temp -20 100 20
.end
";
    let p = &ok(deck)[0];
    assert_eq!(p.x.len(), 7);
    for (k, t) in p.x.iter().enumerate() {
        let r1 = poly(1000., 2e-3, 0., *t, 20.);
        let r2 = poly(2000., 3e-3, 2e-6, *t, 27.);
        let r3 = 1000. * 1.01_f64.powf(-(t - 27.));
        // Inductor is a DC short.
        let va = 5. * (r2 * r3 / (r2 + r3)) / (r1 + r2 * r3 / (r2 + r3));
        close("v(a)", trace(p, "v(a)")[k], va, 1e-10);
        close("v(b)", trace(p, "v(b)")[k], va * r3 / r3, 1e-10);
        close(
            "c1",
            trace(p, "@c1[capacitance]")[k],
            poly(1e-9, 1e-3, 1e-6, *t, 27.) * 2.,
            1e-12,
        );
        close(
            "l1",
            trace(p, "@l1[inductance]")[k],
            poly(1e-3, 2e-3, 0., *t, 27.) * 2.,
            1e-12,
        );
        assert_eq!(trace(p, "@r1[temp]")[k], *t);
    }
}

#[test]
fn temperature_sweep_does_not_leak_into_the_next_analysis() {
    let deck = "leak
V1 in 0 1
R1 in a 1k tc1=1m
R2 a 0 1k
.temp 30
.dc temp 0 100 50
.op
.end
";
    let plots = ok(deck);
    assert_eq!(plots[0].x, [0., 50., 100.]);
    let expected = |t: f64| 1000. / (poly(1000., 1e-3, 0., t, 27.) + 1000.);
    for (k, t) in plots[0].x.iter().enumerate() {
        close("sweep", trace(&plots[0], "v(a)")[k], expected(*t), 1e-12);
    }
    close("op", first(&plots[1], "v(a)"), expected(30.), 1e-12);
}

#[test]
fn nominal_temperature_comes_from_options_then_the_model() {
    let deck = |extra: &str, model: &str| {
        format!(
            "tnom\nV1 in 0 1\nR1 in a rm 1k\nR2 a 0 1k tc1=1m\n.model rm r tc1=2m {model}\n{extra}\n.op\n"
        )
    };
    let v = |extra: &str, model: &str| first(&ok(&deck(extra, model))[0], "v(a)");
    let divider = |r1: f64, r2: f64| r2 / (r1 + r2);
    // Default nominal temperature 27 C, circuit at 27 C: no change.
    close("default", v("", ""), 0.5, 1e-12);
    close(
        ".options tnom",
        v(".temp 80\n.options tnom=35", ""),
        divider(
            poly(1000., 2e-3, 0., 80., 35.),
            poly(1000., 1e-3, 0., 80., 35.),
        ),
        1e-12,
    );
    // The model tnom only affects the elements using the model.
    close(
        "model tnom",
        v(".temp 80\n.options tnom=35", "tnom=10"),
        divider(
            poly(1000., 2e-3, 0., 80., 10.),
            poly(1000., 1e-3, 0., 80., 35.),
        ),
        1e-12,
    );
}

#[test]
fn instance_temp_and_dtemp_follow_ngspice_rules() {
    let v = |opts: &str| {
        let deck = format!("t\nV1 in 0 1\nR1 in a 1k {opts} tc1=1m\nR2 a 0 1k\n.temp 50\n.op\n");
        first(&ok(&deck)[0], "v(a)")
    };
    let r = |t: f64| 1000. / (poly(1000., 1e-3, 0., t, 27.) + 1000.);
    close("none", v(""), r(50.), 1e-12);
    close("dtemp", v("dtemp=-20"), r(30.), 1e-12);
    close("temp", v("temp=90"), r(90.), 1e-12);
}

// ----- sweeps, probes and currents --------------------------------------

#[test]
fn dc_resistance_sweep_sets_the_nominal_value() {
    let deck = "sweep
V1 in 0 5
R1 in a 1k m=2 scale=1.5 tc1=1m
R2 a 0 2k
.temp 60
.dc r1 500 2k 500
.end
";
    let p = &ok(deck)[0];
    for (x, v) in p.x.iter().zip(trace(p, "v(a)")) {
        let r1 = poly(*x, 1e-3, 0., 60., 27.) * 1.5 / 2.;
        close("v(a)", *v, 5. * 2000. / (r1 + 2000.), 1e-12);
    }
}

#[test]
fn saved_resistor_current_includes_multiplicity() {
    let deck = "i
V1 in 0 3
R1 in a 1k m=2 scale=1.5
R2 a 0 1k
.options savecurrents
.save i(r1) @r1[i] @r1[p] i(r2)
.op
.end
";
    let p = &ok(deck)[0];
    let r1 = 1000. * 1.5 / 2.;
    let i = 3. / (r1 + 1000.);
    close("i(r1)", first(p, "i(r1)"), i, 1e-12);
    close("@r1[i]", first(p, "@r1[i]"), i, 1e-12);
    close("@r1[p]", first(p, "@r1[p]"), i * i * r1, 1e-12);
    close("i(r2)", first(p, "i(r2)"), i, 1e-12);
}

#[test]
fn ac_resistance_only_changes_small_signal_analyses() {
    let deck = "acres
V1 in 0 dc 1 ac 1
R1 in out 1k ac=3k m=2
R2 out 0 1k
.options savecurrents
.op
.ac lin 3 1k 3k
.end
";
    let plots = ok(deck);
    // DC: R1 = 500. AC: 3k / 2 = 1.5k.
    close("op", first(&plots[0], "v(out)"), 1000. / 1500., 1e-12);
    for v in trace(&plots[1], "v(out)") {
        close("ac", *v, 1000. / (1500. + 1000.), 1e-12);
    }
    for v in trace(&plots[1], "i(r1)") {
        close("i(r1)", *v, 1. / 2500., 1e-12);
    }
}

// ----- noise --------------------------------------------------------------

#[test]
fn resistor_thermal_and_flicker_noise_follow_the_model() {
    let deck = "noise
V1 in 0 dc 1 ac 1
R1 in out rm 2k m=2 dtemp=20 tc1=1m
R2 out 0 1k noisy=0
.model rm r kf=1e-12 af=1.3 ef=0.9
.temp 40
.noise v(out) V1 lin 3 10 1000 1
.end
";
    let plots = ok(deck);
    let d = &plots[0];
    let r1 = poly(2000., 1e-3, 0., 60., 27.) / 2.;
    let g = 1. / r1;
    let current = 1. / (r1 + 1000.);
    let zout = r1 * 1000. / (r1 + 1000.);
    for (k, f) in d.x.iter().enumerate() {
        let thermal = 4. * K * (60. + 273.15) * g * zout * zout;
        let flicker = 2. * 1e-12 * (current / 2.).powf(1.3) / f.powf(0.9) * zout * zout;
        close(
            "thermal",
            trace(d, "onoise_r1_thermal")[k].powi(2),
            thermal,
            1e-9,
        );
        close(
            "1overf",
            trace(d, "onoise_r1_1overf")[k].powi(2),
            flicker,
            1e-9,
        );
        close(
            "total",
            trace(d, "onoise_spectrum")[k].powi(2),
            thermal + flicker,
            1e-9,
        );
        close(
            "r1",
            trace(d, "onoise_r1")[k].powi(2),
            thermal + flicker,
            1e-9,
        );
    }
    // The quiet resistor reports nothing.
    assert!(d.traces.iter().all(|t| !t.name.contains("r2")));
}

#[test]
fn resistor_flicker_noise_area_uses_the_noise_exponents() {
    let deck = "area
V1 in 0 dc 1 ac 1
R1 in out rm w=5u l=50u
R2 out 0 1k noisy=0
.model rm r rsh=300 kf=2e-13 af=1.2 ef=0.9 narrow=0.2u short=0.5u lf=0.8 wf=1.1
.temp 27
.noise v(out) V1 lin 2 100 200 1
.end
";
    let d = &ok(deck)[0];
    let r: f64 = (50e-6 - 1e-6) / (5e-6 - 0.4e-6) * 300.;
    let area = (50e-6_f64 - 1e-6).powf(0.8) * (5e-6_f64 - 0.4e-6).powf(1.1);
    let current = 1. / (r + 1000.);
    let zout = r * 1000. / (r + 1000.);
    for (k, f) in d.x.iter().enumerate() {
        let flicker = 2e-13 * current.powf(1.2) / (area * f.powf(0.9)) * zout * zout;
        close(
            "1overf",
            trace(d, "onoise_r1_1overf")[k].powi(2),
            flicker,
            1e-9,
        );
    }
}

// ----- parsing -------------------------------------------------------------

#[test]
fn value_model_and_keyword_forms_are_interchangeable() {
    let a = "forms\nV1 in 0 1\nR1 in a rm 1k\nR2 a b 2k rm\nR3 b c r=3k tc=1m 2u\nR4 c 0 resistance=500 tc2=1u\nC1 a 0 c=1n\nL1 b 0 l=1m\n.model rm r tc1=1m tnom=20\n.temp 60\n.op\n";
    let b = "forms\nV1 in 0 1\nR1 in a rm 1k\nR2 a b rm 2k\nR3 b c 3k tc1=1m tc2=2u\nR4 c 0 500 tc2=1u\nC1 a 0 capacitance=1n\nL1 b 0 inductance=1m\n.model rm r tc1=1m tnom=20\n.temp 60\n.op\n";
    let (x, y) = (&ok(a)[0], &ok(b)[0]);
    for t in &x.traces {
        close(&t.name, t.values[0], first(y, &t.name), 1e-12);
    }
}

#[test]
fn model_cards_are_scoped_to_subcircuits() {
    let deck = "scope
.subckt div in out
.model rl r rsh=100 tc1=1m
R1 in out rl w=1u l=10u
R2 out 0 2k tc1=2m
.ends
V1 in 0 1
X1 in o1 div
.temp 60
.op
";
    let p = &ok(deck)[0];
    let r1 = poly(1000., 1e-3, 0., 60., 27.);
    let r2 = poly(2000., 2e-3, 0., 60., 27.);
    close("v(o1)", first(p, "v(o1)"), r2 / (r1 + r2), 1e-12);
}

#[test]
fn passive_cards_refuse_what_they_cannot_model() {
    let head = "bad\nV1 in 0 1\n";
    for (card, needle) in [
        ("R1 in 0 nosuch", "unknown model"),
        ("R1 in 0 dm", "is type `d` but this device needs `r`"),
        ("C1 in 0 rm", "is type `r` but this device needs `c`"),
        ("L1 in 0 cm", "is type `c` but this device needs `l`"),
        ("R1 in 0 rm", "no resistance"),
        ("R1 in 0 1k temp=50 dtemp=2", "either temp or dtemp"),
        ("R1 in 0 1k temp=-300", "absolute zero"),
        ("R1 in 0 1k scale=0", "`scale` must not be zero"),
        ("R1 in 0 1k noisy=2", "noisy=0 or noisy=1"),
        ("R1 in 0 1k bv_max=5", "not supported"),
        ("R1 in 0 rm rm", "more than one model"),
        ("C1 in 0 1p ac=2", "not supported"),
        ("L1 in 0 1m w=2", "not supported"),
        ("R1 in 0 rg w=1u l=1u", "non-positive resistance"),
    ] {
        rejected(
            &format!("{head}{card}\n.model rm r\n.model cm c\n.model dm d\n.model rg r rsh=10 narrow=1u\n.op\n"),
            needle,
        );
    }
    for (model, needle) in [
        (".model rm r foo=1", "`foo` is not supported on a `r` model"),
        (".model cm c rsh=1", "not supported on a `c` model"),
        (".model lm l cj=1", "not supported on a `l` model"),
        (".model rm r tnom=-300", "absolute zero"),
    ] {
        rejected(&format!("{head}R1 in 0 1k\n{model}\n.op\n"), needle);
    }
}

#[test]
fn model_parameter_aliases_are_equivalent() {
    let with = |model: &str| {
        let deck =
            format!("alias\nV1 in 0 1\nR1 in a rm w=2u l=20u\nR2 a 0 1k\n.model rm {model}\n.op\n");
        first(&ok(&deck)[0], "v(a)")
    };
    let canonical = with("r rsh=100 narrow=0.1u short=0.2u tc1=1m tc2=1u");
    assert_eq!(
        canonical,
        with("r rsh=100 dw=0.1u dlr=0.2u tc1r=1m tc2r=1u")
    );
    let cap = |model: &str| {
        let deck = format!("alias\nV1 in 0 1 ac 1\nC1 in a cm w=2u l=20u\nR1 a 0 1k\n.model cm {model}\n.ac lin 1 1meg 1meg\n");
        first(&ok(&deck)[0], "v(a)")
    };
    assert_eq!(
        cap("c cj=1e-3 cjsw=1e-9 defl=1u"),
        cap("c cox=1e-3 capsw=1e-9 l=1u")
    );
}

#[test]
fn ngspice_47_zero_sheet_width_is_open_except_for_ac_override() {
    let plots = ok(r#"open sheet
vin in 0 dc 1 ac 1
r1 in 0 rm l=11u w=2u ac=2.5k
.model rm r rsh=1000 narrow=1u
.op
.tran 1n 2n
.ac lin 1 1meg 1meg
.end"#);
    assert_eq!(plots.len(), 3);
    for p in plots {
        let want = if p.name == "AC Analysis" { 0.0004 } else { 0. };
        for &x in trace(&p, "i(vin)") {
            close("i(vin)", x, want, 1e-14);
        }
    }
    rejected("bad geometry\nvin in 0 1\nr1 in 0 rm l=2u w=2u\n.model rm r rsh=1k narrow=1u short=1u\n.op","non-positive resistance");
}

#[test]
fn ngspice_47_signed_capacitance_and_scalar_temperature_fallback() {
    let (plots,log)=run("compensation\nvin in 0 0 ac 1\nc1 in 0 -1p\n.temp 0 25 50 75 100\n.ac lin 1 1meg 1meg\n.end",&AtomicBool::new(false)).unwrap();
    assert_eq!(plots.len(), 1);
    assert!(log.contains("running once at 27 C"));
    close(
        "magnitude",
        first(&plots[0], "i(vin)"),
        std::f64::consts::TAU * 1e-6,
        1e-12,
    );
    close("phase", first(&plots[0], "phase(i(vin))"), 90., 1e-12);
}

#[test]
fn validate_output_aliases_and_unique_analysis() {
    let deck =
        "aliases\nv1 vout 0 1\nr1 vout 0 1k\n.dc v1 0 1 1\n.print v1#branch\n.plot dc vout\n.end";
    let p = ok(deck);
    assert_eq!(trace(&p[0], "v(vout)"), &[0., 1.]);
    assert_eq!(trace(&p[0], "i(v1)"), &[0., -0.001]);
    rejected(&deck.replace(".print", ".op\n.print"), "Expected .print");
    let (_, warnings) = run(
        &deck.replace(".plot dc vout", ".plot dc missing"),
        &AtomicBool::new(false),
    )
    .unwrap();
    assert!(warnings.contains("vector"), "{warnings}");
}

#[test]
fn ideal_signed_and_uncoupled_transformers() {
    for (l, k) in [(1., 0.), (1., 1.), (1., -1.), (-1., 0.25), (1., 1.1)] {
        let deck = format!("mutual voltage\nI1 0 a ac 1\nL1 a 0 {l}\nL2 b 0 4\nR2 b 0 50\nK1 L1 L2 {k}\n.ac lin 1 10 10\n.end");
        let (plots, log) = run(&deck, &AtomicBool::new(false)).unwrap();
        // An ideal current source fixes primary current independently of L1.
        // The secondary sees jωM in series with jωL2.
        let w = std::f64::consts::TAU * 10.;
        let want = (w * 2. * k).abs() / (w * 4. / 50.).hypot(1.);
        assert!((trace(&plots[0], "v(b)")[0] - want).abs() < 1e-9);
        assert_eq!(
            log.contains("not positive definite"),
            k.abs() >= 1. || l < 0.
        );
        assert_eq!(log.contains("negative inductance"), l < 0.);
    }
}
