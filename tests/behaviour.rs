//! Behavioural source expressions against ngspice 47.
use std::sync::atomic::AtomicBool;
use tokito_spice::run;

#[allow(clippy::approx_constant)]
/// `v(o)` with `v(a) = 0`, `v(b) = 1` and `v(c) = -2`.
const VALUES: &[(&str, f64)] = &[
    ("1/v(a)", 1e+32),
    ("v(a)/v(a)", 0.0),
    ("ln(v(a))", -1e+99),
    ("log10(v(a))", -1e+99),
    ("sqrt(v(a))", 0.0),
    ("v(a)^0", 1.0),
    ("v(a)^v(a)", 1.0),
    ("pow(v(a),-1)", 0.0),
    ("pow(v(a),0)", 0.0),
    ("pow(v(a),v(a))", 0.0),
    ("pwr(v(a),0.5)", 0.0),
    ("pwr(v(c),0.5)", -1.414213562373095),
    ("v(c)^3", -8.0),
    ("v(c)^2.0000000000000004", 4.0),
    ("pow(v(c),-3)", -0.125),
    ("pwr(v(c),3)", -8.0),
    ("exp(1000*v(b))", 1.0000000000000255e+99),
    ("exp(227*v(b))", 3.844566629966115e+98),
    ("exp(228*v(b))", 9.999999999999944e+98),
    ("cos(1e5*v(b))", -0.9993608074387339),
    ("tan(77*v(b))", -32.26857577593182),
    ("atanh(v(b)/3)", 0.34657359027997264),
    ("acos(v(b)/3)", 1.2309594173407747),
    ("u(v(a))", 0.5),
    ("u2(v(b)/4)", 0.25),
    ("uramp(v(c))", 0.0),
    ("sgn(v(a))", 0.0),
    ("min(v(a),v(c))", -2.0),
    ("max(v(a),v(c))", 0.0),
    ("nint(v(b)*2.5)", 2.0),
    ("floor(v(c)*1.5)", -3.0),
    ("ceil(v(c)*1.5)", -3.0),
    ("pwl(v(b),0,0,1,3,4,7)", 3.0),
    ("pwl(v(b),4,7,1,3,0,0)", 3.0),
    ("pwl(v(c),4,7,1,3,0,0)", -6.0),
    ("v(a) ? 3 : 4", 4.0),
    ("v(b) > 0 ? v(c) : 1/v(a)", -2.0),
    ("v(a) || v(b)", 1.0),
    ("v(a) && 1/v(a)", 0.0),
    ("!v(a)", 1.0),
    ("-v(b)^2", -1.0),
    ("2^v(b)", 2.0),
    ("0^v(b)", 0.0),
    ("v(b)==1", 1.0),
    ("abs(v(c))", 2.0),
    ("cosh(v(b))", 1.5430806348152437),
    ("asinh(v(b))", 0.881373587019543),
    ("1/v(a)*0", 0.0),
    ("v(b)/v(a)*v(a)", 0.0),
    ("temper*v(b)", 27.0),
    ("hertz+v(b)", 1.0),
    // The slope of a power by a zero base exists when the exponent is not a
    // plain number.
    ("pow(v(a),1/2)", 0.0),
    // The 32-bit count of the periods overflows.
    ("sin(1e11*(v(b)>0))", 0.928693465437276),
    ("tan(1e11*(v(b)>0))", 2.50429837839049),
    // Signs and `!` around a power.
    ("2^-3^2", 0.001953125),
    ("2*-3^2", -18.0),
    ("2^3^2", 64.0),
    ("2^!v(a)^2", 2.0),
    ("!v(a)^0", 0.0),
    ("!v(b)+1", 1.0),
    ("v(a)==v(b)<2", 0.0),
    ("v(b) ? 1 : sqrt(v(c))", 1.0),
];

/// Expressions ngspice cannot solve with the same voltages. It evaluates both
/// sides of `&&` and `||`, and every slope even if a factor of it is zero.
const FAILURES: &[&str] = &[
    "v(0)*(1e200*v(b))*(1e200*v(b))",
    "v(a) && sqrt(v(c))",
    "v(b) || sqrt(v(c))",
    "0*sqrt(v(c))",
    "v(a)*v(a)^0.5",
    "v(b) ? sqrt(0) : 2",
    "log(v(c))",
    "pwr(v(a),-1)",
];

/// `v(x)` where 1 V drives a source of 1e-4 A times the expression through
/// 1 kOhm, with `v(a) = 0.3`.
const FEEDBACK: &[(&str, f64)] = &[
    ("pwr((0-v(x)),0.5)", 1.1051243698827238),
    ("(0-v(x))^3", 1.1533284821561387),
    ("(0-v(x))^2.0000000000000004", 0.9160797830996161),
    ("pow((0-v(x)),-3)", 1.079494742279462),
    ("pwr((0-v(x)),3)", 1.1534673028119407),
    ("exp(1000*v(x))", 0.0023002825603744793),
    ("exp(227*v(x))", 0.010098832312187257),
    ("exp(228*v(x))", 0.01005473456918169),
    ("cos(1e5*v(x))", 0.9000032400931203),
    ("tan(77*v(x))", 0.4667912370528845),
    ("atanh(v(x)/3)", 0.9665903568851697),
    ("acos(v(x)/3)", 0.8724276160490472),
    ("u2(v(x)/4)", 0.9756097560975608),
    ("uramp((0-v(x)))", 1.0),
    ("min(v(a),(0-v(x)))", 1.1111111111111112),
    ("max(v(a),(0-v(x)))", 0.9700000000000001),
    ("nint(v(x)*2.5)", 0.8),
    ("floor((0-v(x))*1.5)", 1.2000000000000002),
    ("ceil((0-v(x))*1.5)", 1.1),
    ("pwl(v(x),0,0,1,3,4,7)", 0.7692307692307693),
    ("pwl(v(x),4,7,1,3,0,0)", 0.7692229888084421),
    ("pwl((0-v(x)),4,7,1,3,0,0)", 1.4284991712433617),
    ("v(x) > 0 ? (0-v(x)) : 1/v(a)", 1.1111111111111112),
    ("v(a) || v(x)", 0.9),
    ("-v(x)^2", 1.1270166537925475),
    ("2^v(x)", 0.8230818731027193),
    ("0^v(x)", 1.0),
    ("v(x)==1", 0.9999999989989999),
    ("abs((0-v(x)))", 0.9090909090909091),
    ("cosh(v(x))", 0.8606233681534756),
    ("asinh(v(x))", 0.9177963532174178),
    ("v(x)/v(a)*v(a)", 0.9090909090909091),
    ("temper*v(x)", 0.2702702702702703),
    ("hertz+v(x)", 0.9090909090909091),
    ("10*v(x)^(1/2)", 0.38196601125),
    ("10*v(x)^(1/3)", 0.317672196171),
    ("10*sin(2e10+v(x))", 1.00923125215742),
    ("v(x)^v(x)", 0.908360358977617),
    ("1/v(x)", 0.88729833462077),
    ("acosh(3+v(x))", 0.798990783431386),
    ("v(x)*v(x)-v(x)/(1+v(x))", 0.957271581744083),
];

/// ngspice stops its iteration this far from the solution.
const LOOSE: &[&str] = &["(0-v(x))^3", "pwl((0-v(x)),4,7,1,3,0,0)"];

fn voltage(deck: &str, node: &str) -> Result<f64, String> {
    let (plots, _) = run(deck, &AtomicBool::new(false))?;
    let trace = plots[0].traces.iter().find(|t| t.name == node);
    Ok(trace.ok_or("no trace")?.values[0])
}

#[test]
fn values_match_ngspice() {
    for &(text, want) in VALUES {
        let deck =
            format!("t\nv1 a 0 0\nv2 b 0 1\nv3 c 0 -2\nb1 o 0 v={text}\nr1 o 0 1\n.op\n.end\n");
        let got = voltage(&deck, "v(o)").unwrap_or_else(|e| panic!("{text}: {e}"));
        assert!(
            (got - want).abs() <= 1e-12 * want.abs(),
            "{text}: {got} {want}"
        );
    }
}

#[test]
fn an_undefined_part_fails_the_whole_expression() {
    for text in FAILURES {
        let deck =
            format!("t\nv1 a 0 0\nv2 b 0 1\nv3 c 0 -2\nb1 o 0 v={text}\nr1 o 0 1\n.op\n.end\n");
        let got = voltage(&deck, "v(o)");
        assert!(got.is_err(), "{text}: {got:?}");
    }
}

#[test]
fn feedback_reaches_the_solution_of_ngspice() {
    for &(text, want) in FEEDBACK {
        let deck =
            format!("t\nv2 b 0 1\nva a 0 0.3\nr0 b x 1k\nb1 x 0 i=1e-4*({text})\n.op\n.end\n");
        let got = voltage(&deck, "v(x)").unwrap_or_else(|e| panic!("{text}: {e}"));
        let bound = if LOOSE.contains(&text) { 2e-4 } else { 2e-5 };
        assert!(
            (got - want).abs() <= bound * want.abs(),
            "{text}: {got} {want}"
        );
    }
}

/// ngspice solves the operating point again at each frequency.
#[test]
fn hertz_is_the_frequency_of_a_small_signal_analysis() {
    let deck = |cards: &str, analysis: &str| {
        format!("t\nv1 a 0 dc 2 ac 1 portnum 1\nv2 c 0 dc 0 portnum 2\nr3 c o 50\n{cards}r2 o 0 1k\n{analysis} lin 3 1k 3k\n.end\n")
    };
    let trace = |deck: &str, name: &str| {
        let (plots, _) = run(deck, &AtomicBool::new(false)).unwrap();
        let mut traces = plots[0].traces.iter();
        traces.find(|t| t.name == name).unwrap().values.clone()
    };
    let near = |got: &[f64], want: [f64; 3]| {
        assert_eq!(got.len(), 3);
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-5 * w, "{got:?} {want:?}");
        }
    };
    let linear = "b1 o 0 v=v(a)*hertz/1k\n";
    let curved = "b1 o 0 v=v(a)^3+sin(v(a))*hertz\n";
    near(&trace(&deck(linear, ".ac"), "v(o)"), [1., 2., 3.]);
    near(
        &trace(&deck(curved, ".ac"), "v(o)"),
        [404.1468, 820.2937, 1236.4405],
    );
    near(&trace(&deck(linear, ".sp"), "s_2_1"), [1., 2., 3.]);
    // ngspice 47 reports no sensitivity to a source behind a B source at all.
    let sensitivity = deck(linear, ".sens v(o) ac");
    let (plots, _) = run(&sensitivity, &AtomicBool::new(false)).unwrap();
    let traces = &plots[0].traces;
    let by_source = traces.iter().find(|t| t.name == "d(v(o))/d(v1.acmag)");
    near(&by_source.unwrap().values, [1., 2., 3.]);
    // The noise analysis of ngspice reads the frequency one point late.
    let behind = "r1 a x 1k\nb1 o 0 v=v(x)*hertz/1k\n";
    let noise = trace(&deck(behind, ".noise v(o) v1"), "onoise_spectrum");
    near(&noise, [0., 4.0713715295e-9, 8.142743059e-9]);
    let op = deck(linear, ".ac").replace(".ac lin 3 1k 3k", ".op");
    assert_eq!(voltage(&op, "v(o)"), Ok(0.));
}

/// Each slope passes the whole sum, and no slope needs operations of its own.
#[test]
fn a_wide_sum_stays_small() {
    let mut deck = String::from("t\n");
    for k in 0..1600 {
        deck += &format!("v{k} n{k} 0 1\n");
    }
    deck += "b1 o 0 v=v(n0)";
    for k in 1..1600 {
        deck += &format!("\n++v(n{k})+1");
    }
    deck += "\nr1 o 0 1\n.op\n.end\n";
    assert_eq!(voltage(&deck, "v(o)").unwrap().round(), 3199.);
}

/// The resistor divides by a current that is zero at the start.
#[test]
fn a_resistor_can_depend_on_its_own_current() {
    let deck = "t\nv1 1 0 1\nr1 1 0 r='5*i(r1)'\n.op\n.end\n";
    let got = voltage(deck, "i(v1)").unwrap();
    assert!((got + 0.2_f64.sqrt()).abs() < 1e-3, "{got}");
}

/// A slope of 1e64 next to a source of 0 V, in the dense and sparse solvers.
#[test]
fn a_fixed_node_can_have_an_extreme_slope() {
    for sections in [1, 200] {
        let mut deck = String::from("t\nv1 a 0 0\nv2 n0 0 1\nb1 o 0 v=1/v(a)\nr1 o 0 1\n");
        for k in 0..sections {
            deck += &format!("r{k}s n{k} n{} 1\n", k + 1);
        }
        deck += ".op\n.end\n";
        let got = voltage(&deck, "v(o)").unwrap();
        assert!((got / 1e32 - 1.).abs() < 1e-12, "{sections}: {got}");
    }
}
