use super::*;

fn simulate(card: &str, analysis: &str) -> Result<Plot, String> {
    let source = if analysis.starts_with(".tran") {
        "pulse(0 1 0 1n 1n 50n 100n)"
    } else {
        "1 ac 1"
    };
    let deck =
        format!("Line\nv1 in 0 {source}\nr1 in a 50\n{card}\nr2 b 0 100\n{analysis}\n.end\n");
    run(&deck, &AtomicBool::new(false)).map(|mut p| p.0.remove(0))
}

fn trace<'a>(p: &'a Plot, name: &str) -> &'a [f64] {
    &p.traces.iter().find(|v| v.name == name).unwrap().values
}

// ngspice 42 binary rawfiles from the decks above. The time grids differ
// around breakpoints, so compare interpolated values between edges.
#[test]
fn distributed_lines_match_ngspice() {
    for (params, dc, mag, phase, transient) in [
        (
            "l=250n c=100p",
            0.6666666666666667,
            0.6666666666666666,
            180.,
            [0., 0.6666667, 0.6666667, 0.6666667],
        ),
        (
            "r=2 l=250n c=100p",
            0.6578947368421052,
            0.6534665638821235,
            179.99396950389203,
            [0., 0.65460716, 0.65638066, 0.65788754],
        ),
        (
            "r=100 c=100p",
            0.4,
            0.12409897023774834,
            -114.72446649642717,
            [0.15594044, 0.30138463, 0.36035093, 0.38989834],
        ),
        (
            "r=100 g=.001",
            0.3783271800815132,
            0.3783271800815132,
            0.,
            [0.37832718; 4],
        ),
        (
            "k=1.5 rperl=100 cperl=100p",
            0.4,
            0.11890625260204982,
            -110.48329756110975,
            [0.15791603, 0.29818855, 0.35731860, 0.38841511],
        ),
    ] {
        let card = if params.starts_with('k') {
            format!("u1 a b 0 lm l=1 n=3\n.model lm urc {params}")
        } else {
            format!("o1 a 0 b 0 lm\n.model lm ltra len=1 {params}")
        };
        let op = simulate(&card, ".op").unwrap();
        assert!((trace(&op, "v(b)")[0] - dc).abs() < 1e-9, "{params}");
        let ac = simulate(&card, ".ac lin 2 100meg 200meg").unwrap();
        assert!((trace(&ac, "v(b)")[0] - mag).abs() < 1e-9, "{params}");
        assert!(
            ((trace(&ac, "phase(v(b))")[0] - phase + 180.).rem_euclid(360.) - 180.).abs() < 1e-7
        );
        let tr = simulate(&card, ".tran .1n 20n").unwrap();
        let y = trace(&tr, "v(b)");
        for (ns, want) in [4., 8., 12., 18.].into_iter().zip(transient) {
            let t = ns * 1e-9;
            let k = tr.x.partition_point(|&v| v < t);
            let actual = y[k - 1] + (y[k] - y[k - 1]) * (t - tr.x[k - 1]) / (tr.x[k] - tr.x[k - 1]);
            assert!(
                (actual - want).abs() < 0.0002,
                "{params} {ns} ns: {actual} expected {want}"
            );
        }
    }
}

#[test]
fn invalid_distributed_lines_fail_before_solving() {
    for params in [
        "r=1 c=1",
        "r=1 c=1 len=-1",
        "r=-1 c=1 len=1",
        "r=1 l=1 len=1",
        "r=1 l=1 g=1 c=1 len=1",
        "r=1 c=1 len=1 quadinterp lininterp",
    ] {
        assert!(simulate(&format!("o1 a 0 b 0 lm\n.model lm ltra {params}"), ".op").is_err());
    }
    for params in ["", "l=0", "l=1 n=0", "l=1 n=2.5", "l=1 n=1e9"] {
        assert!(simulate(&format!("u1 a b 0 lm {params}\n.model lm urc"), ".op").is_err());
    }
}

#[test]
fn large_ac_circuits_preserve_propagation() {
    let padding = (0..105)
        .map(|i| format!("rx{i} x{i} 0 1k\n"))
        .collect::<String>();
    for card in [
        "t1 a 0 b 0 z0=50 td=5n",
        "o1 a 0 b 0 lm\n.model lm ltra l=250n c=100p r=2 len=1",
    ] {
        let ac = ".ac lin 3 50meg 150meg";
        let small = simulate(card, ac).unwrap();
        let large = simulate(&format!("{padding}{card}"), ac).unwrap();
        for name in ["v(b)", "phase(v(b))"] {
            for (&x, &y) in trace(&small, name).iter().zip(trace(&large, name)) {
                let diff = if name.starts_with("phase") {
                    (x - y + 180.).rem_euclid(360.) - 180.
                } else {
                    x - y
                };
                assert!(diff.abs() < 1e-7, "{name} {x} {y}");
            }
        }
    }
}
