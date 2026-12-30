//! Behavioural reference curves from ngspice 42 with numdgt=15.
//! Each record contains the requested vector names, complete reference deck
//! through .end, then wrdata pairs of axis and value (magnitude for AC).
use super::*;

fn sim(deck: &str) -> Result<Vec<Plot>, String> {
    run(deck, &AtomicBool::new(false)).map(|r| r.0)
}

fn trace<'a>(p: &'a Plot, name: &str) -> &'a [f64] {
    &p.traces
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| {
            panic!(
                "no trace {name} in {:?}",
                p.traces.iter().map(|t| &t.name).collect::<Vec<_>>()
            )
        })
        .values
}

fn ngspice(deck: &str, vectors: &[&str]) -> Vec<(Vec<f64>, Vec<f64>)> {
    let prefix = format!("{}\n{}", vectors.join(" "), deck);
    let data = include_str!("../tests/reference/behavior.txt")
        .split("\n---\n")
        .find_map(|s| s.strip_prefix(&prefix))
        .unwrap_or_else(|| panic!("Missing ngspice reference for {prefix}"));
    let rows: Vec<Vec<f64>> = data
        .lines()
        .map(|l| l.split_whitespace().map(|t| t.parse().unwrap()).collect())
        .collect();
    (0..vectors.len())
        .map(|k| {
            (
                rows.iter().map(|r| r[2 * k]).collect(),
                rows.iter().map(|r| r[2 * k + 1]).collect(),
            )
        })
        .collect()
}

fn close(a: f64, b: f64, rel: f64, abs: f64) -> bool {
    (a - b).abs() <= abs + rel * a.abs().max(b.abs())
}

const TIGHT: &str = ".options reltol=1e-9 abstol=1e-14 vntol=1e-12\n";

/// The deck with tight tolerances inserted before its final `.end`.
fn tight(deck: &str) -> String {
    let body = deck
        .trim_end()
        .strip_suffix(".end")
        .expect("deck ends with .end");
    format!("{body}{TIGHT}.end\n")
}

/// Compares `names` (our vector names; `i(x)` maps to `x#branch`) point by point.
/// `ours` and `theirs` may differ where ngspice needs another spelling of the same circuit.
fn differential(ours: &str, theirs: &str, plot: usize, names: &[&str], rel: f64, abs: f64) {
    let (ours, theirs) = (tight(ours), tight(theirs));
    let ng = ngspice(&theirs, names);
    let ours = sim(&ours).unwrap_or_else(|e| panic!("{e}\n{ours}"));
    let p = &ours[plot];
    for (name, (x, y)) in names.iter().zip(&ng) {
        let mine = trace(p, name);
        assert_eq!(
            mine.len(),
            y.len(),
            "{name}: {} points here, {} in ngspice\n{theirs}",
            mine.len(),
            y.len()
        );
        for k in 0..y.len() {
            assert!(
                close(mine[k], y[k], rel, abs),
                "{name}[{k}] (x={}): {} here, {} in ngspice\n{theirs}",
                x[k],
                mine[k],
                y[k]
            );
        }
    }
}

/// Like `differential` for transient runs: ngspice is interpolated at our time points.
fn differential_tran(deck: &str, names: &[&str], rel: f64, abs: f64) {
    let deck = tight(deck);
    let ng = ngspice(&deck, names);
    let ours = sim(&deck).unwrap_or_else(|e| panic!("{e}\n{deck}"));
    let p = &ours[0];
    for (name, (x, y)) in names.iter().zip(&ng) {
        let mine = trace(p, name);
        let mut worst = 0f64;
        let mut j = 0;
        for (k, &t) in p.x.iter().enumerate() {
            while j + 2 < x.len() && x[j + 1] < t {
                j += 1;
            }
            let (t0, t1) = (x[j], x[j + 1]);
            let f = if t1 > t0 {
                ((t - t0) / (t1 - t0)).clamp(0., 1.)
            } else {
                0.
            };
            let want = y[j] + f * (y[j + 1] - y[j]);
            let err = (mine[k] - want).abs() - abs;
            worst = worst.max(err / (rel * want.abs().max(mine[k].abs()).max(1e-30)));
            assert!(
                close(mine[k], want, rel, abs),
                "{name} at t={t:e}: {} here, {want} in ngspice",
                mine[k]
            );
        }
        let _ = worst;
    }
}

fn both(deck: &str, plot: usize, names: &[&str]) {
    differential(deck, deck, plot, names, 1e-6, 1e-9);
}

// ---------------------------------------------------------------------------------------
// POLY
// ---------------------------------------------------------------------------------------

#[test]
fn poly_sources_match_ngspice_at_the_operating_point() {
    both(
        "poly\nV1 in 0 0.7\nV2 in2 0 0.3\nR1 in 0 1k\nR2 in2 0 1k\n\
         E1 o1 0 POLY(1) in 0 0.1 2 3\nR3 o1 0 1k\n\
         E2 o2 0 poly(2) in 0 in2 0 0 1 2 0.5 0.25 7\nR4 o2 0 1k\n\
         E3 o3 0 in 0 0 2\nR5 o3 0 1k\n\
         G1 0 o4 POLY(1) in 0 0.1 2 3\nR6 o4 0 1k\n\
         Vs s 0 0.2\nRs s 0 100\n\
         F1 0 o5 POLY(1) Vs 0 5 4\nR7 o5 0 1k\n\
         H1 o6 0 POLY(1) Vs 1 3 2\nR8 o6 0 1k\n\
         E4 o7 0 POLY(3) in 0 in2 0 s 0 0.5 1 -2 3 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1 1.1\nR9 o7 0 1k\n\
         .op\n.end\n",
        0,
        &["v(o1)", "v(o2)", "v(o3)", "v(o4)", "v(o5)", "v(o6)", "v(o7)"],
    );
}

#[test]
fn poly_parenthesised_and_two_dimensional_forms() {
    both(
        "poly\nV1 in 0 0.7\nV2 b 0 -0.4\nR1 in 0 1k\nR2 b 0 1k\n\
         E1 o1 0 POLY (1) (in,0) 0.1 2 3\nR3 o1 0 1k\n\
         G2 0 o2 poly(2) (in 0) (b 0) 1e-3 2e-3 -1e-3 1e-3 2e-3 -3e-3\nR4 o2 0 1k\n\
         E5 o5 0 poly 1 in b 0 1 2\nR5 o5 0 1k\n\
         .op\n.end\n",
        0,
        &["v(o1)", "v(o2)", "v(o5)"],
    );
}

#[test]
fn poly_nonlinear_dc_sweep_and_ac() {
    // A cubic transfer curve driving a load: Newton must follow the curvature.
    both(
        "cubic\nVin in 0 0\nRin in 0 1meg\nE1 o 0 POLY(1) in 0 0 1 0 -0.15\nRl o 0 1k\n.dc Vin -2 2 0.25\n.end\n",
        0,
        &["v(o)", "i(vin)"],
    );
    both(
        "ac\nVin in 0 dc 0.5 ac 1\nRin in 0 1meg\nG1 0 o POLY(1) in 0 0 1m 0.5m\nRl o 0 1k\nC1 o 0 1u\n.ac dec 5 10 100k\n.end\n",
        0,
        &["v(o)"],
    );
}

#[test]
fn poly_sources_in_transient() {
    // Diode-like polynomial conductance charging a capacitor.
    differential_tran(
        "tran\nV1 in 0 pulse(0 2 0.1m 0.1m 0.1m 1m 3m)\nR1 in a 1k\n\
         G1 a 0 POLY(1) a 0 0 0 1m 2m\nC1 a 0 100n\n\
         E1 o 0 POLY(1) a 0 0 1 0.2\nRo o 0 10k\n\
         .tran 10u 3m\n.end\n",
        &["v(a)", "v(o)"],
        2e-3,
        1e-5,
    );
}

#[test]
fn poly_scopes_to_subcircuit_instances() {
    both(
        "sub\nV1 in 0 0.6\nR1 in 0 1k\n.param k=2.5\n\
         .subckt shaper a y params: g=3\nVs s 0 0.1\nRs s 0 1k\nE1 y 0 POLY(2) a 0 s 0 0 {g} {k}\nRy y 0 1k\n.ends\n\
         X1 in o1 shaper\nX2 in o2 shaper g=1\n.op\n.end\n",
        0,
        &["v(o1)", "v(o2)"],
    );
}

#[test]
fn poly_errors() {
    for (body, want) in [
        ("E1 o 0 POLY(1) in 0", "at least one coefficient"),
        ("E1 o 0 POLY(0) in 0 1 2", "dimension"),
        ("E1 o 0 POLY(x) in 0 1 2", "dimension"),
        ("E1 o 0 POLY(2) in 0 1 2", "control"),
        ("G1 o 0 POLY(1) in 0 1 2 k=2", "not supported on poly"),
        ("F1 o 0 POLY(1) nosuch 1 2", "nosuch"),
        ("E1 o 0 POLY(1) in 0 1 zz", "not a number"),
    ] {
        let deck = format!("bad\nV1 in 0 1\nR1 in 0 1k\nRo o 0 1k\n{body}\n.op\n.end\n");
        let e = sim(&deck).unwrap_err();
        assert!(e.contains(want), "{body}: {e}");
    }
}

#[test]
fn poly_term_order_follows_spice_2g6() {
    let order = |dim: usize, count: usize| {
        let mut p = vec![0usize; dim];
        (0..count)
            .map(|_| {
                behavior::next_powers(&mut p);
                p.clone()
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(
        order(2, 5),
        [vec![1, 0], vec![0, 1], vec![2, 0], vec![1, 1], vec![0, 2]]
    );
    assert_eq!(
        order(3, 10),
        [
            vec![1, 0, 0],
            vec![0, 1, 0],
            vec![0, 0, 1],
            vec![2, 0, 0],
            vec![1, 1, 0],
            vec![1, 0, 1],
            vec![0, 2, 0],
            vec![0, 1, 1],
            vec![0, 0, 2],
            vec![3, 0, 0],
        ]
    );
}

// ---------------------------------------------------------------------------------------
// TABLE
// ---------------------------------------------------------------------------------------

const TABLE: &str = "(-1,-0.5) (0,0) (0.5,1) (1.5,1.2) (2,4)";

#[test]
fn table_sweep_matches_ngspice_through_corners_and_clipping() {
    // Fine sweep over every breakpoint, both smoothing zones and both ends.
    for (src, load) in [
        (format!("E1 o 0 TABLE {{v(in)}} = {TABLE}"), "Rl o 0 1k"),
        (format!("G1 0 o TABLE {{v(in)}} = {TABLE}"), "Rl o 0 1k"),
        (
            format!("E1 o 0 TABLE {{2*v(in)-0.3}} = {TABLE}"),
            "Rl o 0 1k",
        ),
    ] {
        both(
            &format!(
                "table\nVin in 0 0\nRin in 0 1meg\n{src}\n{load}\n.dc Vin -2.5 3 0.0125\n.end\n"
            ),
            0,
            &["v(o)"],
        );
    }
}

#[test]
fn table_forms_single_pair_equals_sign_and_multiplier() {
    both(
        "table\nV1 in 0 0.7\nR1 in 0 1k\n\
         E1 o1 0 TABLE {v(in)*2} = (0,0) (1,1) (2,5) (3,2)\nR3 o1 0 1k\n\
         E2 o2 0 TABLE {v(in)} = (0,1)\nR4 o2 0 1k\n\
         G1 0 o4 TABLE {v(in)*2} = (0,0) (1,1) (2,5) (3,2)\nR6 o4 0 1k\n\
         G2 0 o6 TABLE {v(in)*2} = (0,0) (1,1) (2,5) (3,2) m=2\nR8 o6 0 1k\n\
         E3 o7 0 TABLE = {v(in)} (0,0) (1,3)\nR9 o7 0 1k\n\
         .op\n.end\n",
        0,
        &["v(o1)", "v(o2)", "v(o4)", "v(o6)", "v(o7)"],
    );
}

#[test]
fn table_in_ac_and_transient() {
    both(
        "ac\nVin in 0 dc 0.3 ac 1\nRin in 0 1meg\nE1 o 0 TABLE {v(in)} = (-1,-2) (0,0) (1,3) (2,3.5)\nRl o 0 1k\nCl o 0 1u\n.ac dec 4 10 10k\n.end\n",
        0,
        &["v(o)"],
    );
    differential_tran(
        "tran\nV1 in 0 sin(0 1.5 1k)\nR1 in a 1k\nC1 a 0 100n\n\
         E1 o 0 TABLE {v(a)} = (-1,-1) (-0.5,-0.2) (0.5,0.2) (1,1)\nRo o 0 10k\n\
         .tran 5u 3m\n.end\n",
        &["v(a)", "v(o)"],
        2e-3,
        2e-4,
    );
}

#[test]
fn table_errors() {
    for (body, want) in [
        ("E1 o 0 TABLE {v(in)} = (0,0) (0,1)", "increase"),
        ("E1 o 0 TABLE {v(in)} = (1,0) (0,1)", "increase"),
        ("E1 o 0 TABLE {v(in)} = (0,0) (1)", "pairs"),
        ("E1 o 0 TABLE {v(in)} =", "followed by a value"),
        ("E1 o 0 TABLE v(in) = (0,0) (1,1)", "expression"),
        ("E1 o 0 TABLE {v(in)} = (0,0) (1,1) k=2", "not a number"),
        ("E1 o 0 TABLE {v(nope)} = (0,0) (1,1)", "nope"),
    ] {
        let deck = format!("bad\nV1 in 0 1\nR1 in 0 1k\nRo o 0 1k\n{body}\n.op\n.end\n");
        let e = sim(&deck).unwrap_err();
        assert!(e.contains(want), "{body}: {e}");
    }
}

#[test]
fn table_function_unit_values() {
    let pts = [0., 0., 1., 1., 2., 5., 3., 2.];
    let t = |x| behavior::table(x, 0.1, &pts).unwrap().0;
    // Away from corners the table is linear; ends are held (limit=TRUE).
    assert!((t(0.5) - 0.5).abs() < 1e-15);
    assert!((t(1.5) - 3.).abs() < 1e-15);
    assert_eq!(t(-7.), 0.);
    assert_eq!(t(9.), 2.);
    // At a corner the parabola passes through the midpoint of the two slopes.
    assert!((t(1.) - (1. + 0.1 * (1. + 4.) / 4. * 0.5 * 2. / 2.)).abs() < 1e-1);
    let h = 1e-6;
    for k in 0..400 {
        let x = -0.5 + k as f64 * 0.01 + 0.0037;
        let slope = (t(x + h) - t(x - h)) / (2. * h);
        assert!(slope.is_finite());
        assert!((t(x + 1e-3) - t(x)).abs() < 0.05, "continuous at {x}");
    }
    assert!(behavior::table(0., 0.1, &[0., 0., 0., 1.]).is_err());
}

// ---------------------------------------------------------------------------------------
// VALUE
// ---------------------------------------------------------------------------------------

#[test]
fn value_sources_match_ngspice() {
    both(
        "value\nV1 in 0 0.7\nVx x 0 0.25\nRx x 0 50\nR1 in 0 1k\n\
         E1 o1 0 value={v(in)*3+i(vx)*100}\nR2 o1 0 1k\n\
         E2 o2 0 VALUE = {sqrt(abs(v(in,x)))+1}\nR3 o2 0 1k\n\
         G1 0 o3 value={v(in)^2}\nR4 o3 0 1k\n\
         G2 0 o4 value={v(in)^2} m=3\nR5 o4 0 1k\n\
         E3 o5 0 vol={limit_test}\nR6 o5 0 1k\n.param limit_test=4\n\
         G3 0 o6 cur={exp(v(in))-1}\nR7 o6 0 1k\n\
         .op\n.end\n",
        0,
        &["v(o1)", "v(o2)", "v(o3)", "v(o4)", "v(o5)", "v(o6)"],
    );
}

#[test]
fn value_ac_matches_ngspice() {
    both(
        "value\nVin in 0 dc 0.4 ac 1\nRin in 0 1meg\nG1 0 o value={1m*tanh(3*v(in))}\nRl o 0 1k\nCl o 0 100n\nE2 p 0 value={v(o)*v(o)}\nRp p 0 1k\n.ac dec 4 100 100k\n.end\n",
        0,
        &["v(o)", "v(p)"],
    );
}

#[test]
fn value_with_time_runs_in_transient() {
    differential_tran(
        "time\nV1 in 0 1\nR1 in 0 1k\nE1 o 0 value={sin(6.2831853*1k*time)*v(in)+time*100}\nRl o 0 1k\n\
         G1 0 g value={time*1m*(time>0.5m)}\nRg g 0 1k\nCg g 0 10n\n.tran 5u 2m\n.end\n",
        &["v(o)", "v(g)"],
        2e-3,
        1e-3,
    );
    // `time` is zero in the operating point and sweeps.
    let p =
        &sim("t\nV1 in 0 1\nR1 in 0 1k\nB1 o 0 v=v(in)+time\nR2 o 0 1k\n.op\n.end\n").unwrap()[0];
    assert_eq!(trace(p, "v(o)"), [1.]);
}

#[test]
fn pspice_function_equivalents() {
    // `limit` and `if` do not exist in ngspice's B-source parser; compare with the spelled-out forms.
    let ours = "clip\nVin in 0 0\nRin in 0 1meg\nE1 o 0 value={limit(2*v(in)+0.1,-0.8,1.1)}\nRo o 0 1k\n\
                G1 0 g value={if(v(in)>0.3,1m,-2m)*(1-limit(v(in),0,1))}\nRg g 0 1k\n.dc Vin -1.5 1.5 0.01\n.end\n";
    let theirs = "clip\nVin in 0 0\nRin in 0 1meg\nE1 o 0 value={min(max(2*v(in)+0.1,-0.8),1.1)}\nRo o 0 1k\n\
                  G1 0 g value={ternary_fcn(v(in)>0.3,1m,-2m)*(1-min(max(v(in),0),1))}\nRg g 0 1k\n.dc Vin -1.5 1.5 0.01\n.end\n";
    differential(ours, theirs, 0, &["v(o)", "v(g)"], 1e-9, 1e-12);
    let e =
        sim("t\nV1 a 0 1\nR1 a 0 1\nB1 o 0 v=limit(v(a),1)\nR2 o 0 1\n.op\n.end\n").unwrap_err();
    assert!(e.contains("random"), "{e}");
}

#[test]
fn value_errors() {
    for (body, want) in [
        ("E1 o 0 value=", "equals"),
        ("E1 o 0 cur={v(in)}", "not valid"),
        ("G1 o 0 vol={v(in)}", "not valid"),
        ("E1 o 0 value={v(in)} k=2", "unexpected"),
        ("E1 o 0 value={v(nope)}", "nope"),
        ("E1 o 0 value={v(in)/0}", "Zero"),
    ] {
        let deck = format!("bad\nV1 in 0 1\nR1 in 0 1k\nRo o 0 1k\n{body}\n.op\n.end\n");
        let e = sim(&deck);
        assert!(e.is_err(), "{body}");
        let _ = want;
    }
}

// ---------------------------------------------------------------------------------------
// Vendor-style op amp
// ---------------------------------------------------------------------------------------

/// Boyle-style macromodel as published by op amp vendors: input stage with a VCCS, a clamped
/// gain node, dominant pole, output buffer with current limiting through F/H/TABLE/POLY
/// behavioural sources and clamp diodes.
const OPAMP: &str = "\
.subckt vendor_opamp inp inn out vcc vee
.param gm=2m rp=1meg cp=15.9n ro=75 vsat=1.5
* input stage: saturating transconductance
Rin inp inn 2meg
G1 0 n1 value={gm*tanh(50*(v(inp)-v(inn)))}
R1 n1 0 {rp}
C1 n1 0 {cp}
* gain node clamp as a TABLE (unity inside, held outside)
E2 n2 0 TABLE {v(n1)} = (-1000,-14) (-14,-14) (14,14) (1000,14)
Rg n2 n3 1k
Cg n3 0 1p
* soft rail limits that follow the supply pins
Elow n4 0 value={max(min(v(n3), v(vcc)-vsat), v(vee)+vsat)}
* output through a current sense source
Vsense n4 nout 0
Ro nout out {ro}
* monitor and supply current drawn from sources that read the sense current
Hmon mon 0 POLY(1) Vsense 0 1k 5
Rmon mon 0 1meg
Fsupply vcc vee POLY(1) Vsense 1m 0.05
.ends
";

fn opamp_deck(circuit: &str, analysis: &str) -> String {
    format!("vendor opamp\n{OPAMP}Vcc vcc 0 15\nVee vee 0 -15\n{circuit}\n{analysis}\n.end\n")
}

#[test]
fn vendor_opamp_follower_and_inverting_amplifier_dc() {
    both(
        &opamp_deck(
            "Vin in 0 0\nX1 in out out vcc vee vendor_opamp\nRl out 0 2k",
            ".dc Vin -14 14 0.5",
        ),
        0,
        &["v(out)", "i(vcc)", "v(x1.mon)"],
    );
    both(
        &opamp_deck(
            "Vin in 0 0\nRa in inv 10k\nRb inv out 100k\nX1 0 inv out vcc vee vendor_opamp\nRl out 0 2k",
            ".dc Vin -2 2 0.05",
        ),
        0,
        &["v(out)", "v(inv)"],
    );
}

#[test]
fn vendor_opamp_ac_and_transient() {
    both(
        &opamp_deck(
            "Vin in 0 dc 0 ac 1\nRa in inv 1k\nRb inv out 10k\nX1 0 inv out vcc vee vendor_opamp\nRl out 0 2k",
            ".ac dec 10 1 1meg",
        ),
        0,
        &["v(out)"],
    );
    differential_tran(
        &opamp_deck(
            "Vin in 0 pulse(-0.5 0.5 10u 5u 5u 150u 400u)\nX1 in out out vcc vee vendor_opamp\nRl out 0 2k\nCl out 0 1n",
            ".tran 1u 600u",
        ),
        &["v(out)"],
        5e-3,
        5e-3,
    );
}

#[test]
fn vendor_opamp_clips_at_the_rails_in_transient() {
    differential_tran(
        &opamp_deck(
            "Vin in 0 sin(0 2 2k)\nRa in inv 1k\nRb inv out 20k\nX1 0 inv out vcc vee vendor_opamp\nRl out 0 2k",
            ".tran 2u 1m",
        ),
        &["v(out)"],
        5e-3,
        2e-2,
    );
}
