//! The time points that switches, source corners and automatic digital bridges
//! cause, compared with ngspice 47.

use std::sync::atomic::AtomicBool;
use tokito_spice::{run, Plot};

/// Both kinds of switches, with a hysteresis of either sign.
const FILTERS: &str = "neg hysteresis and current
v1 c 0 sin(0 1 10k)
r1 c c2 1k
c1 c2 0 10n
v2 s 0 2
s1 s o c2 0 a
r2 o 0 1k
c2 o 0 10n
vm c2x 0 0
r3 c2 c2x 10k
w1 s o2 vm b
r4 o2 0 1k
c4 o2 0 10n
s2 s o3 o2 0 d
r5 o3 0 1k
c5 o3 0 1n
.model a sw(vt=0.1 vh=-0.2 ron=10 roff=1meg)
.model b csw(it=10u ih=-20u ron=10 roff=1meg)
.model d sw(vt=0.5 vh=0.3 ron=10 roff=1meg)
.tran 1u 300u
.end
";

/// Two switches that move their own control voltage, from given voltages.
const RELAXATION: &str = "relaxation uic
v1 s 0 5
r1 s a 10k
c1 a 0 1n ic=1
s1 a 0 a 0 m on
s2 s b a 0 n
r2 b 0 1k
c2 b 0 1p
.model m sw(vt=2 vh=1 ron=100 roff=1g)
.model n sw(vt=2 vh=0 ron=100 roff=1g)
.tran 0.1u 100u uic
.end
";

fn simulate(deck: &str) -> Plot {
    run(deck, &AtomicBool::new(false)).unwrap().0.remove(0)
}

/// Compares the number of time points, and the voltages at some of them.
fn follows(deck: &str, points: usize, nodes: &[&str], rows: &[(usize, f64, &[f64])]) {
    let plot = simulate(deck);
    assert_eq!(plot.x.len(), points);
    for &(k, t, volts) in rows {
        assert!(
            (plot.x[k] - t).abs() < 1e-9 * t,
            "{} s, ngspice {t} s",
            plot.x[k]
        );
        for (node, want) in nodes.iter().zip(volts) {
            let trace = plot.traces.iter().find(|t| t.name == *node).unwrap();
            let got = trace.values[k];
            assert!(
                (got - want).abs() < 1e-9,
                "{node} at {t} s: {got}, ngspice {want}"
            );
        }
    }
}

#[test]
fn time_points_near_a_transition_match_ngspice() {
    follows(
        FILTERS,
        324,
        &["v(o)", "v(o2)", "v(o3)"],
        &[
            (
                64,
                5.373074140554526e-05,
                &[1.706317411625284, 1.706317411625284, 1.9801980198019802],
            ),
            (
                162,
                0.0001469570424906208,
                &[1.9801980142596607, 1.9801980142596607, 1.9735912035193],
            ),
            (
                321,
                0.00029808144771258403,
                &[
                    0.02083397221648261,
                    0.02083397221648261,
                    0.0019980020169603372,
                ],
            ),
        ],
    );
}

#[test]
fn a_switch_in_its_own_control_path_oscillates_like_ngspice() {
    follows(
        RELAXATION,
        1367,
        &["v(a)", "v(b)"],
        &[
            (
                273,
                2.091315877324716e-05,
                &[2.5856324660110284, 4.539808109721591],
            ),
            (
                683,
                4.903267774911758e-05,
                &[1.0741153425708923, 5.010039294264071e-06],
            ),
            (
                1364,
                9.981953051681482e-05,
                &[1.7383282086459404, 5.416734308228366e-06],
            ),
        ],
    );
}

#[test]
fn a_switch_without_hysteresis_conducts_at_its_threshold() {
    for (model, flag, closed) in [
        ("vt=0 vh=0", "", true),
        ("vt=0 vh=0", "off", true),
        ("vt=0 vh=-0.5", "off", true),
        ("vt=0 vh=0.5", "", false),
        ("vt=0 vh=0.5", "off", false),
        ("vt=0 vh=0.5", "on", true),
    ] {
        let plot = simulate(&format!(
            "t\nv1 a 0 1\nr1 a b 1k\ns1 b 0 c 0 m {flag}\nvc c 0 0\n\
             .model m sw({model} ron=1 roff=1meg)\n.op\n.end\n"
        ));
        let b = plot.traces.iter().find(|t| t.name == "v(b)").unwrap();
        assert_eq!(b.values[0] < 0.5, closed, "{model} {flag}");
    }
}

/// The rounded time before some period ends hides the first corner of the
/// next pulse from ngspice.
#[test]
fn a_pulse_near_a_period_end_skips_the_same_corners() {
    follows(
        "periods\nv1 1 0 dc 0 pulse 0 2 1u 1n 1n 100u 200u\nr1 1 2 1k\nc1 2 0 1u\n\
         .tran 5u 3m\n.end\n",
        1174,
        &["v(2)"],
        &[
            (649, 0.0016014999999999996, &[0.758860951857171]),
            (1170, 0.0029851769699974413, &[0.9171503792759061]),
        ],
    );
}

/// The driver of the bridge ramps its current, turns to an input, and leaves
/// the iteration of ngspice unfinished at some points.
#[test]
fn a_line_shared_with_a_digital_driver_matches_ngspice() {
    follows(
        "bridge
vctl ctl 0 pulse 0 3 10m 1u 1u 10m 20m
vb b 0 2
ainv ctl not_ctl invert
rq not_ctl 0 1k
.model invert d_inverter
.subckt driver in enable out bus
atran in enable int tristate
arec int out buffer
rout int bus 20
.ends
.model buffer d_buffer
.model tristate d_tristate
xb b not_ctl out_b bus driver
rload bus 0 1k
.tran 1m 40m
.end
",
        243,
        &["v(bus)", "v(xb.int)"],
        &[
            (18, 2.2370236e-9, &[2.9126247227125894, 2.970877217166841]),
            (
                64,
                0.010000653400099998,
                &[2.7116859970851865, 2.76591971702689],
            ),
        ],
    );
}

#[test]
fn a_repeating_waveform_keeps_its_corners() {
    follows(
        "t\nv1 a 0 pwl(0 0 0.3u 1 0.7u 1 1.1u -0.5 1.3u 0) r=0.3u td=0.05u\n\
         r1 a b 1k\nc1 b 0 100p\n.tran 0.02u 9.1u\n.end\n",
        547,
        &["v(a)", "v(b)"],
        &[
            (200, 3.1999999999999994e-06, &[-0.375, -0.250575367263279]),
            (460, 7.619999999999996e-06, &[1.0, 0.9222257558365797]),
            (
                545,
                9.079999999999994e-06,
                &[-0.2374999999999865, 0.12308522009743693],
            ),
        ],
    );
}
