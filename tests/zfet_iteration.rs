//! Samples from ngspice 47 ASCII raw files for the decks below.

use std::sync::atomic::AtomicBool;
use tokito_spice::run;

const HFET1: &str = "nhfet(level=5 vto=.12 rd=15 rs=12 rg=5 rf=3 ri=2 cds=.1p ggr=0 js1s=0 js1d=0)";
const HFET2: &str = "nhfet(level=6 vto=.12 rd=15 rs=12 js=.05)";
const TRAN: &str = ".tran 100p 24n";
const UIC: &str = ".ic v(output)=-1.5 v(gate)=-.4\n.tran 100p 24n uic";
const INSTANCE_IC: &str = " off icvds=-1.5 icvgs=-.7";

fn switching_deck(model: &str, supply: &str, instance: &str, analysis: &str) -> String {
    format!(
        "Z device pulse into a capacitive load
vsupply supply 0 {supply}
vin input 0 pulse(-1.5 .85 2n 25p 60p 12n 30n)
rg input gate 1k
rl supply output 680
cl output 0 .15p
z1 output gate 0 device{instance}
.model device {model}
{analysis}
.end"
    )
}

fn check_switching(deck: &str, count: usize, tolerance: f64, samples: &[(usize, f64, [f64; 2])]) {
    let (plots, _) = run(deck, &AtomicBool::new(false)).unwrap();
    let plot = &plots[0];
    assert_eq!(plot.x.len(), count, "{deck}");
    for &(index, time, voltages) in samples {
        assert!(
            (plot.x[index] - time).abs() < 2e-20,
            "sample {index} has time {} instead of {time}\n{deck}",
            plot.x[index]
        );
        for (node, expected) in ["v(gate)", "v(output)"].into_iter().zip(voltages) {
            let trace = plot.traces.iter().find(|trace| trace.name == node).unwrap();
            let actual = trace.values[index];
            assert!(
                (actual - expected).abs() < tolerance,
                "sample {index} at {node}: {actual} vs {expected}\n{deck}",
            );
        }
    }
}

#[test]
fn hfet_level_five_limits_the_channel_with_separate_capacitive_contacts() {
    check_switching(
        &switching_deck(HFET1, "3", "", TRAN),
        276,
        1e-6,
        &[
            (27, 2e-9, [-1.499_999_999_999_955, 3.000_000_000_000_009]),
            (
                30,
                2.01625e-9,
                [-0.196_147_654_890_754_6, 3.005_767_472_102_128],
            ),
            (
                31,
                2.01734375e-9,
                [-0.122_109_199_272_492_8, 3.006_158_508_912_706],
            ),
        ],
    );
}

#[test]
fn hfet_level_five_limits_with_default_gate_leakage() {
    let model = HFET1.replace(" ggr=0", "");
    check_switching(
        &switching_deck(&model, "3", "", TRAN),
        276,
        1e-6,
        &[
            (27, 2e-9, [-1.498_109_562_200_610, 2.998_718_635_491_230]),
            (
                31,
                2.01734375e-9,
                [-0.121_953_035_775_027_4, 3.004_938_915_568_511],
            ),
        ],
    );
}

#[test]
fn hfet_level_six_limits_the_gate_junctions() {
    check_switching(
        &switching_deck(HFET2, "3", "", TRAN),
        283,
        2e-4,
        &[
            (
                45,
                2.02959375e-9,
                [0.205_376_027_934_089_7, 2.982_861_686_833_874],
            ),
            (
                47,
                2.04534375e-9,
                [0.553_404_869_564_192_7, 2.844_237_136_393_287],
            ),
        ],
    );
}

#[test]
fn statz_mesfet_reuses_the_accepted_gate_charge_for_iteration() {
    check_switching(
        &switching_deck(
            "nmf(level=1 vto=-.9 beta=2m alpha=2 b=.3 lambda=.02 rd=15 rs=12 cgs=.5p cgd=.2p)",
            "3",
            "",
            TRAN,
        ),
        264,
        1e-8,
        &[
            (
                36,
                2.07925e-9,
                [-0.807_484_338_122_055_2, 3.324_342_870_488_955],
            ),
            (
                37,
                2.13525e-9,
                [-0.635_512_838_306_970, 3.335_229_248_410_966],
            ),
        ],
    );
}

#[test]
fn hfets_start_off_and_switch_under_reverse_bias() {
    check_switching(
        &switching_deck(HFET1, "-3", " off", TRAN),
        276,
        1e-6,
        &[
            (0, 0., [-1.499_999_999_999_956, -3.000_000_000_000_119]),
            (
                169,
                14.043e-9,
                [0.642_161_479_246_651_6, -0.651_306_942_083_178_2],
            ),
        ],
    );
    check_switching(
        &switching_deck(HFET2, "-3", " off", TRAN),
        281,
        2e-4,
        &[
            (0, 0., [-1.500_054_509_483_186, -3.000_130_094_107_158]),
            (
                47,
                2.257125e-9,
                [1.176_874_029_460_772, -1.384_009_252_919_662],
            ),
        ],
    );
}

#[test]
fn hfets_use_instance_initial_voltages_under_uic() {
    check_switching(
        &switching_deck(HFET1, "3", INSTANCE_IC, UIC),
        280,
        1e-6,
        &[
            (0, 1e-12, [-0.946_208_379_763_427_4, -1.464_358_776_680_989]),
            (
                172,
                14.064e-9,
                [0.191_150_350_706_083_2, 0.990_939_553_397_002_2],
            ),
        ],
    );
    check_switching(
        &switching_deck(HFET2, "3", INSTANCE_IC, UIC),
        286,
        2e-4,
        &[
            (0, 1e-12, [-1.499_999_999_356_664, -1.456_310_679_612_598]),
            (
                52,
                2.089_374_445_521_502e-9,
                [0.789_980_455_464_640_4, 2.205_263_749_686_579],
            ),
        ],
    );
}

#[test]
fn hfet_level_five_keeps_forward_and_reverse_instances_independent() {
    let forward = "zforward forward 0 0 hm";
    let reverse = "zreverse reverse 0 0 hm";
    // ngspice 47 leaves HFETAload's inverse flag set after loading a reverse
    // instance. The forward source current changes from -1.008 mA to
    // +0.438 mA if the reverse instance is loaded first. Use the ngspice
    // currents observed with each instance loaded independently.
    for (first, second) in [(forward, reverse), (reverse, forward)] {
        let deck = format!(
            "HFET1 current under fixed terminal biases
vf forward 0 1
vr reverse 0 -1
{first}
{second}
.model hm nhfet(level=5 vto=-.3)
.op
.end"
        );
        let (plots, _) = run(&deck, &AtomicBool::new(false)).unwrap();
        let plot = &plots[0];
        for (name, expected) in [
            ("i(vf)", -1.008_322_789_583_472e-3),
            ("i(vr)", 1.127_012_221_819_873e-3),
        ] {
            let trace = plot.traces.iter().find(|trace| trace.name == name).unwrap();
            let actual = trace.values[0];
            assert!(
                (actual - expected).abs() < 1e-10,
                "{first} then {second}, {name}: {actual} vs {expected}"
            );
        }
    }
}
