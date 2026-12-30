//! Terminal measurements from ngspice 47, with default 1 pS junction shunts.
use crate::run;
use std::sync::atomic::AtomicBool;

fn check(deck: &str, trace: &str, expected: f64, tolerance: f64) {
    let (plots, _) = run(deck, &AtomicBool::new(false)).unwrap();
    let got = plots[0]
        .traces
        .iter()
        .find(|t| t.name == trace)
        .unwrap()
        .values[0];
    assert!(
        (got - expected).abs() <= tolerance * expected.abs(),
        "{trace}: {got:e}, expected {expected:e}\n{deck}"
    );
}

const PLANAR: &str = "m1 d g s b mm w=20u l=2u ad=60p as=60p pd=46u ps=46u
vb b 0 0
.model mm nmos(vto=0.7 uo=600 tox=20n nsub=2e16 xj=200n ld=100n
+ delta=0.5 nfs=1e10 cgso=2e-10 cgdo=2e-10 cgbo=4e-10 cj=2e-4
+ mj=0.5 cjsw=2e-10 mjsw=0.33 pb=0.8 js=0.001 kf=1e-26 af=1";
const POWER: &str = "m1 d g s mm
.model mm vdmos(vto=3 kp=0.25 lambda=0.01 theta=0.05 mtriode=1 ksubthres=0.1
+ rd=0.05 rs=0.02 rg=1 cgdmax=1n cgdmin=100p a=0.5 cgs=1.5n cjo=500p
+ m=0.5 vj=0.8 fc=0.5 is=1p n=1 rb=0.01 tt=50n eg=1.11 xti=3
+ kf=1e-23 af=1 tnom=27 tcvth=0.002 mu=-1.5 texp0=1.5)";

fn models() -> [String; 3] {
    [
        format!("{PLANAR} level=2 ucrit=10000 uexp=0.1 vmax=50000 neff=1 lambda=0.02 tpg=1)"),
        format!("{PLANAR} level=3 eta=0.05 theta=0.1 kappa=0.2 vmax=100000)"),
        POWER.into(),
    ]
}

#[test]
fn operating_points_and_temperature() {
    let expected = [
        [
            0.0012522481966573,
            0.00092481381951864,
            0.00067651463078187,
            0.00039699787408315,
        ],
        [
            0.0011336612570912,
            0.00092288647198887,
            0.00072790396997902,
            0.00043382190616185,
        ],
        [
            2.771273293949321,
            1.801101516996511,
            1.081757970627706,
            0.3726695391991122,
        ],
    ];
    for (i, model) in models().iter().enumerate() {
        let (sat, lin, vg) = if i == 2 {
            (10., 0.5, 7.)
        } else {
            (3.3, 0.33, 2.31)
        };
        for sign in [1., -1.] {
            // Away from tnom the threshold correction depends on polarity.
            let mut currents = expected[i];
            if sign < 0. {
                currents[0] = [1.22927229082778e-3, 1.1152833340355e-3, 2.454150525206444][i];
                currents[2] = [6.95942761425958e-4, 7.47706175955163e-4, 1.2935923844163426][i];
            }
            let card = if sign > 0. {
                model.clone()
            } else {
                model
                    .replace("nmos(", "pmos(")
                    .replace("vdmos(", "vdmos(pchan ")
                    .replace("vto=", "vto=-")
            };
            for ((temp, vd), id) in [(-40, sat), (27, sat), (125, sat), (27, lin)]
                .into_iter()
                .zip(currents)
            {
                let deck = format!(
                    "bias\n{card}\n.temp {temp}\nvd d 0 {}\nvg g 0 {}\nvs s 0 0\n.op\n.end",
                    sign * vd,
                    sign * vg
                );
                check(&deck, "i(vd)", -sign * id, 1e-6);
            }
        }
    }
}

#[test]
fn gate_admittance_and_output_noise() {
    for (i, model) in models().iter().enumerate() {
        let (vd, vg, freq, ig) = if i == 2 {
            (10., 7., 1e4, 1.130321243119188e-4)
        } else {
            (3.3, 2.31, 1e6, 3.151502845080919e-7)
        };
        let bias = format!("noise and AC\n{model}\nvg g 0 {vg} ac 1\nvs s 0 0");
        check(
            &format!("{bias}\nvd d 0 {vd}\n.ac dec 1 {freq} 1e8\n.end"),
            "i(vg)",
            ig,
            1e-4,
        );
        // Bias tee isolates the voltage source without altering the DC operating point.
        let noise = format!("{bias}\nvd dd 0 {vd}\nldc dd d 1e6\ncout d out 1\nrl out 0 1000\n.noise v(out) vg dec 6 1 1e7 1\n.end");
        check(
            &noise,
            "onoise_spectrum",
            [3.818710844e-7, 3.351533293e-7, 7.059319631e-7][i],
            0.002,
        );
        let thermal = noise
            .replace("kf=1e-26", "kf=0")
            .replace("kf=1e-23", "kf=0");
        check(
            &thermal,
            "onoise_spectrum",
            [5.11111606e-9, 4.98240737e-9, 5.589017915562797e-9][i],
            0.015,
        );
    }
}

#[test]
fn vdmos_reverse_channel_and_body_diode() {
    for (vd, vg, id) in [
        (-0.4, 7., 0.3233993466257274),
        (-0.7, 0., 0.472381288882556),
    ] {
        let deck = format!("reverse\n{POWER}\nvd d 0 {vd}\nvg g 0 {vg}\nvs s 0 0\n.op\n.end");
        check(&deck, "i(vd)", id, 0.001);
    }
}

#[test]
fn saved_channel_slopes_follow_spice_orientation() {
    let [second, third, power] = models();
    for (model, vd, vg, field, expected) in [
        (second, 3.3, 0.5, "@m1[gds]", 5.164287866011789e-10),
        (third, 3.3, 2.31, "@m1[gm]", 8.555397965040723e-4),
        (power, -0.2, 7., "@m1[gds]", 0.8274155439953096),
    ] {
        let deck = format!(
            "MOS probes\n{model}\nvd d 0 {vd}\nvg g 0 {vg}\nvs s 0 0\n.op\n.save {field}\n.end"
        );
        check(&deck, field, expected, 1e-7);
    }
}

// Raw branch currents and pulse samples independently checked with ngspice 42 and 47.
const SIX: &str = "level=6 vto=.57 kv=1.25 nv=.65 kc=42u nc=1.47 gamma=.39 gamma1=.07
+ sigma=.025 lambda0=.03 lambda1=.016 ld=.12u";
const NINE: &str = "level=9 vto=.57 kp=84u tox=19n nsub=2e16 xj=.23u ld=.12u
+ theta=.16 eta=.05 kappa=.23 vmax=85k nfs=1e10 delta=.6";

fn biased(model: &str) -> String {
    format!(
        "channel
vd d 0 1
vg g 0 1.7 ac 1
vb b 0 -.35
m1 d g 0 b mm l=2u w=12u m=2
.model mm nmos({model})"
    )
}

#[test]
fn mos6_and_mos9_reverse_linear_and_saturation() {
    for (model, expected) in [
        (
            SIX,
            [
                271.91484184,
                -214.25743065,
                -518.93665109,
                -649.69137339,
                -673.15540799,
                -696.20736177,
                -719.71238553,
            ],
        ),
        (
            NINE,
            [
                270.32692731,
                -213.60269589,
                -394.34090125,
                -410.00848870,
                -419.26422881,
                -427.15391809,
                -434.29978319,
            ],
        ),
    ] {
        let deck = format!("{}\n.dc vd -.25 2.75 .5\n.end", biased(model));
        let (plots, _) = run(&deck, &AtomicBool::new(false)).unwrap();
        let current = &plots[0]
            .traces
            .iter()
            .find(|t| t.name == "i(vd)")
            .unwrap()
            .values;
        assert_eq!(current.len(), expected.len());
        for (&got, ua) in current.iter().zip(expected) {
            assert!(
                (got * 1e6 - ua).abs() < 0.001,
                "{model} {got} expected {ua} uA"
            );
        }
    }
}

#[test]
fn mos6_geometry_temperature_and_defaults() {
    for (model, id) in [
        ("level=6", -1.02000000622e-3),
        (
            "level=6 tox=21n u0=530 nsub=1e16 lambda=.04",
            -9.00562876475e-4,
        ),
    ] {
        check(
            &format!(
                "{}\n.op\n.end",
                biased(model).replace("vd d 0 1", "vd d 0 2.75")
            ),
            "i(vd)",
            id,
            1e-6,
        );
    }
    let pm = biased(SIX)
        .replace("nmos", "pmos")
        .replace("vto=.57", "vto=-.57")
        .replace("1.7", "-1.7")
        .replace("-.35", ".35")
        .replace("vd d 0 1", "vd d 0 -3");
    check(
        &format!("{pm}\n.temp 75\n.op\n.end"),
        "i(vd)",
        6.52351319355e-4,
        1e-6,
    );
}

#[test]
fn mos9_ac_currents() {
    let deck = format!("{}\n.ac lin 1 1meg 1meg\n.end", biased(NINE));
    check(&deck, "i(vd)", 5.77910065416e-4, 1e-6);
    check(&deck, "i(vg)", 3.21568560834e-7, 1e-6);
}

#[test]
fn mos6_pulse() {
    let deck = format!(
        "pulse
vdd dd 0 3
rd dd d 2k
vg g 0 pulse(0 2 1n 1n 1n 2n 8n)
cl d 0 .5p
m1 d g 0 0 mm l=2u w=12u
.model mm nmos({SIX} tox=22n cgso=200p cgdo=200p)
.tran 5p 6n
.end"
    );
    let (plots, _) = run(&deck, &AtomicBool::new(false)).unwrap();
    let plot = &plots[0];
    let drain = &plot
        .traces
        .iter()
        .find(|t| t.name == "v(d)")
        .unwrap()
        .values;
    for (time, expected) in [
        (1.5e-9, 2.982106391),
        (3e-9, 2.204244588),
        (5e-9, 2.482189878),
    ] {
        let i = plot.x.partition_point(|&t| t < time);
        let part = (time - plot.x[i - 1]) / (plot.x[i] - plot.x[i - 1]);
        let value = drain[i - 1] + part * (drain[i] - drain[i - 1]);
        assert!(
            (value - expected).abs() < 0.003,
            "{value} expected {expected} at {time}"
        );
    }
}

#[test]
fn mos9_parallel_flicker_noise() {
    // ngspice 47 sums the uncorrelated noise powers of both devices.
    let deck = format!(
        "noise
vd dd 0 1
ldc dd d 1e6
cout d out 1
rl out 0 1000
vg g 0 1.7 ac 1
vb b 0 -.35
m1 d g 0 b mm l=2u w=12u m=2
.model mm nmos({NINE} kf=1e-26 af=1)
.noise v(out) vg dec 1 1 1e7
.end"
    );
    check(&deck, "onoise_spectrum", 2.34821021027e-4, 1e-5);
}

#[test]
fn mos6_and_mos9_require_supported_parameters() {
    for model in ["level=6 kv=0", "level=6 kc=-1", "level=9 nlev=1"] {
        let deck = format!("{}\n.op\n.end", biased(model));
        assert!(run(&deck, &AtomicBool::new(false)).is_err(), "{model}");
    }
}
