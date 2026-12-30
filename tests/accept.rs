//! Cards that ngspice 47 accepts and Tokito once refused or read otherwise.
//! Every expected value was read from ngspice 47.
use std::sync::atomic::AtomicBool;
use tokito_spice::{run, Plot};

/// A deck, the signals compared, the number of time points, and some of them.
type Case = (
    &'static str,
    &'static [&'static str],
    usize,
    &'static [(usize, f64, &'static [f64])],
);

const TRANSIENTS: &[Case] = &[
    (
        "JFET with initial voltages\n\
v1 a 0 5\n\
r1 a d 1k\n\
r2 g 0 100k\n\
j1 d g s jj ic=2,-1\n\
r3 s 0 100\n\
c3 s 0 1p\n\
.model jj njf(vto=-2 beta=1m cgs=5p cgd=2p rd=10 rs=10)\n\
.tran 1n 50n uic\n\
.end\n",
        &["v(a)", "v(d)", "v(g)", "v(s)", "i(v1)"],
        64,
        &[
            (
                0,
                5.0000000000000005e-12,
                &[
                    5.0,
                    2.084600871819047,
                    -0.9541086415144309,
                    0.013928286736172307,
                    -0.0029153991281809528,
                ],
            ),
            (
                21,
                8.188129426646252e-09,
                &[
                    5.0,
                    3.4121694250456627,
                    -0.5635836011243296,
                    0.1593270908257652,
                    -0.0015878305749543373,
                ],
            ),
            (
                63,
                5.0000000000000004e-08,
                &[
                    5.0,
                    3.3325429189637665,
                    -0.5237464420972195,
                    0.16725114083333914,
                    -0.0016674570810362335,
                ],
            ),
        ],
    ),
    (
        "MOSFET with initial voltages\n\
v1 a 0 5\n\
r1 a d 1k\n\
r2 a g 100k\n\
m1 d g 0 0 n l=1u w=10u ic=2,1,0\n\
.model n nmos(level=1 vto=.5 kp=50u cgso=1n cgdo=1n)\n\
.tran 1n 50n uic\n\
.end\n",
        &["v(a)", "v(d)", "v(g)", "i(v1)"],
        66,
        &[
            (
                0,
                5.0000000000000005e-12,
                &[
                    5.0,
                    3.335554809571789,
                    1.6760871868188474,
                    -0.0016976843185600235,
                ],
            ),
            (
                22,
                7.835030430512373e-09,
                &[
                    5.0,
                    1.8436484496160426,
                    4.846565240144098,
                    -0.003157885897982517,
                ],
            ),
            (
                65,
                5.0000000000000004e-08,
                &[
                    5.0,
                    1.7829425563424572,
                    4.999966528869815,
                    -0.003217057778368845,
                ],
            ),
        ],
    ),
    (
        "PMOS between initial voltages and node voltages\n\
v1 a 0 5\n\
r1 d 0 1k\n\
r2 g 0 100k\n\
m1 d g a a p l=1u w=10u ic=-1,-2\n\
.ic v(d)=3 v(g)=1\n\
.model p pmos(level=1 vto=-.5 kp=50u cgso=1n cgdo=1n rd=10 rs=10)\n\
.tran 1n 50n uic\n\
.end\n",
        &["v(a)", "v(d)", "v(g)", "i(v1)"],
        68,
        &[
            (
                0,
                5.0000000000000005e-12,
                &[
                    5.0,
                    2.5703811676637405,
                    2.279378169511846,
                    -0.002593174949358956,
                ],
            ),
            (
                22,
                5.807809801074333e-09,
                &[
                    5.0,
                    3.0880044661182042,
                    0.20567484433803046,
                    -0.00309006121456179,
                ],
            ),
            (
                67,
                5.0000000000000004e-08,
                &[
                    5.0,
                    3.168594407695419,
                    3.205207917804802e-06,
                    -0.0031685944397474297,
                ],
            ),
        ],
    ),
    (
        "bipolar transistor with initial voltages\n\
v1 a 0 5\n\
r1 a c 1k\n\
r2 a b 100k\n\
q1 c b 0 q ic=0.3,2\n\
.model q npn(cje=10p cjc=5p)\n\
.tran 1n 50n uic\n\
.end\n",
        &["v(a)", "v(c)", "v(b)", "i(v1)"],
        62,
        &[
            (
                0,
                5.0000000000000005e-12,
                &[
                    5.0,
                    2.0057108120690916,
                    0.3012841362351291,
                    -0.0030412763465685576,
                ],
            ),
            (
                20,
                9.960000000000001e-09,
                &[
                    5.0,
                    4.481460085663992,
                    0.7586511597496569,
                    -0.0005609534027385121,
                ],
            ),
            (
                61,
                5.0000000000000004e-08,
                &[
                    5.0,
                    4.084517138311344,
                    0.7727356226452852,
                    -0.0009577555054622044,
                ],
            ),
        ],
    ),
    (
        "PNP with one initial voltage\n\
v1 a 0 5\n\
r1 c 0 1k\n\
r2 b 0 100k\n\
q1 c b a q icvbe=-0.4\n\
.model q pnp(cje=10p cjc=5p rb=100 re=1 rc=10 tf=1n)\n\
.tran 1n 50n uic\n\
.end\n",
        &["v(a)", "v(c)", "v(b)", "i(v1)"],
        62,
        &[
            (
                0,
                5.0000000000000005e-12,
                &[
                    5.0,
                    4.939825584500117,
                    4.588486957182632,
                    -0.004985710458663917,
                ],
            ),
            (
                20,
                9.960000000000001e-09,
                &[
                    5.0,
                    2.7463052421637433,
                    4.192550519184978,
                    -0.002788230751551879,
                ],
            ),
            (
                61,
                5.0000000000000004e-08,
                &[
                    5.0,
                    2.86190507517139,
                    4.1913873103843855,
                    -0.0029038189524701608,
                ],
            ),
        ],
    ),
    (
        "diode whose initial voltage has no effect\n\
v1 a 0 1\n\
r1 a b 1k\n\
d1 b 0 d ic=0.3\n\
.model d d(is=1e-14 cjo=10p)\n\
.tran 1n 50n uic\n\
.end\n",
        &["v(a)", "v(b)", "i(v1)"],
        62,
        &[
            (
                0,
                5.0000000000000005e-12,
                &[1.0, 0.0004997501249371851, -0.0009995002498750629],
            ),
            (
                20,
                9.960000000000001e-09,
                &[1.0, 0.5536587199231607, -0.00044634128007683927],
            ),
            (
                61,
                5.0000000000000004e-08,
                &[1.0, 0.6294407107718423, -0.0003705592892281577],
            ),
        ],
    ),
    (
        "BSIM3 with initial voltages\n\
v1 a 0 3\n\
r1 a d 1k\n\
r2 a g 10k\n\
m1 d g 0 0 n l=1u w=10u ic=2,1,0\n\
.model n nmos(level=8 version=3.3.0 vth0=.5 cgso=1n cgdo=1n)\n\
.tran 1n 50n uic\n\
.end\n",
        &["v(a)", "v(d)", "v(g)", "i(v1)"],
        66,
        &[
            (
                0,
                5.0000000000000005e-12,
                &[
                    3.0,
                    2.445650733267955,
                    1.1421179504016874,
                    -0.0007401374716918766,
                ],
            ),
            (
                22,
                7.4302632973603e-09,
                &[
                    3.0,
                    1.895651255857685,
                    2.999995123227422,
                    -0.001104349231819573,
                ],
            ),
            (
                65,
                5.0000000000000004e-08,
                &[
                    3.0,
                    1.8956769788043606,
                    3.0000019965486184,
                    -0.0011043228215407773,
                ],
            ),
        ],
    ),
    (
        "BSIM4 with initial voltages\n\
v1 a 0 1.2\n\
r1 a d 1k\n\
r2 a g 10k\n\
m1 d g 0 0 n l=0.1u w=10u ic=1,0.5,0\n\
.model n nmos(level=54 version=4.8.0 cgso=0.1n cgdo=0.1n)\n\
.tran 1n 20n uic\n\
.end\n",
        &["v(a)", "v(d)", "v(g)", "i(v1)"],
        65,
        &[
            (
                0,
                2.0000000000000004e-12,
                &[
                    1.2000000000000002,
                    0.8442162089596988,
                    0.4861033406480856,
                    -0.0004271734569754928,
                ],
            ),
            (
                21,
                3.165483252231086e-09,
                &[
                    1.2000000000000002,
                    0.046332242084790365,
                    1.2000029547068238,
                    -0.0011536674624445275,
                ],
            ),
            (
                64,
                2e-08,
                &[
                    1.2000000000000002,
                    0.04632120069565373,
                    1.1999977802370696,
                    -0.0011536790212806395,
                ],
            ),
        ],
    ),
    (
        "MESFET with initial voltages\n\
v1 a 0 3\n\
r1 a d 1k\n\
r2 g 0 1k\n\
z1 d g 0 zz ic=2,-0.5\n\
.model zz nmf(vto=-1.8 beta=2.5m cgs=1p cgd=0.5p)\n\
.tran 1n 20n uic\n\
.end\n",
        &["v(a)", "v(d)", "v(g)", "i(v1)"],
        61,
        &[(
            0,
            2.0000000000000004e-12,
            &[
                3.0,
                1.9883307749921275,
                -0.5036940888457141,
                -0.0010116692250078723,
            ],
        )],
    ),
    (
        "negative resistor\n\
i1 0 b sin(0 1m 1meg)\n\
r2 b 0 -3k\n\
r1 b 0 1k\n\
c1 b 0 1n\n\
.tran 10n 2u\n\
.end\n",
        &["v(b)"],
        208,
        &[
            (0, 0.0, &[0.0]),
            (69, 6.228000000000004e-07, &[0.20501446387145514]),
            (207, 2e-06, &[-0.11586010283729926]),
        ],
    ),
    (
        "negative multiplier of a capacitor\n\
v1 a 0 1\n\
r1 a b 1k tc1=-1 dtemp=10\n\
r2 b 0 1k\n\
c1 b 0 1n m=-1\n\
c2 b 0 5n scale=1\n\
.tran 1n 1u\n\
.end\n",
        &["v(a)", "v(b)", "i(v1)"],
        1008,
        &[
            (0, 0.0, &[1.0, -0.125, 0.000125]),
            (
                336,
                3.292800000000013e-07,
                &[1.0, -0.12500000000002914, 0.00012500000000000326],
            ),
            (
                1007,
                1e-06,
                &[1.0, -0.12500000000008915, 0.00012500000000000992],
            ),
        ],
    ),
    (
        "negative multiplier and scale of an inductor\n\
v1 a 0 pulse(0 1 0 1n 1n 1u 2u)\n\
r1 a b 1k\n\
l1 b 0 1m m=-2 scale=-1\n\
.tran 1n 1u\n\
.end\n",
        &["v(a)", "v(b)", "i(l1)", "i(v1)"],
        1016,
        &[
            (0, 0.0, &[0.0, 0.0, 0.0, 0.0]),
            (
                338,
                3.237383382580812e-07,
                &[
                    1.0,
                    0.523888292179663,
                    0.0004761117078204599,
                    -0.00047611170782033694,
                ],
            ),
            (
                1015,
                1e-06,
                &[
                    1.0,
                    0.13547060844030057,
                    0.0008645293915596708,
                    -0.0008645293915596994,
                ],
            ),
        ],
    ),
    (
        "step longer than the run\n\
v1 a 0 sin(0 1 1meg)\n\
r1 a b 1k\n\
c1 b 0 1n\n\
.tran 5u 2u\n\
.end\n",
        &["v(a)", "v(b)", "i(v1)"],
        60,
        &[
            (0, 0.0, &[0.0, 0.0, 0.0]),
            (
                20,
                4.7631142635030937e-07,
                &[
                    0.1482907589822763,
                    0.2523153134631016,
                    0.00010402455448082527,
                ],
            ),
            (
                59,
                2e-06,
                &[
                    -4.898587196589413e-16,
                    -0.13353772892128335,
                    -0.00013353772892128288,
                ],
            ),
        ],
    ),
    (
        "two waveforms\n\
v1 a 0 sin(0 1 1k) pulse(0 2 0 1u 1u 1m 2m)\n\
r1 a 0 1k\n\
.tran 10u 1m\n\
.end\n",
        &["v(a)", "i(v1)"],
        116,
        &[
            (0, 0.0, &[0.0, 0.0]),
            (38, 0.00023731999999999998, &[2.0, -0.002]),
            (115, 0.001, &[2.0, -0.002]),
        ],
    ),
    (
        "multiplier inside a current source\n\
i1 0 a 1m m=3 ac 2 sin(1m 1m 1k)\n\
r1 a 0 1k\n\
.tran 10u 1m\n\
.end\n",
        &["v(a)"],
        108,
        &[
            (0, 0.0, &[3.0]),
            (36, 0.00029280000000000007, &[5.892174948623012]),
            (107, 0.001, &[2.999999999999999]),
        ],
    ),
    (
        "edge of one femtosecond\n\
v1 a 0 pulse(0 5 0 1f 1f 2u 4u)\n\
r1 a b 100\n\
d1 b c d\n\
c1 c 0 1n\n\
r2 c 0 1k\n\
.model d d(cjo=10p tt=1n)\n\
.tran 1u 100u\n\
.end\n",
        &["v(a)", "v(b)", "v(c)", "i(v1)"],
        2180,
        &[
            (
                0,
                0.0,
                &[
                    0.0,
                    8.918414374564685e-29,
                    -8.918414374564685e-28,
                    8.918414374564686e-31,
                ],
            ),
            (
                726,
                3.200029360287275e-05,
                &[
                    5.0,
                    1.1457999941607562,
                    0.5157813930550499,
                    -0.03854200005839244,
                ],
            ),
            (
                2179,
                9.999999999999999e-05,
                &[
                    0.0,
                    -0.0004262529566668779,
                    0.5031883241642329,
                    -4.262529566668779e-06,
                ],
            ),
        ],
    ),
("VDMOS half bridge with initial voltages\n\
v1 a 0 24\n\
v2 g 0 pulse(0 10 0 10n 10n 0.3u 0.7u)\n\
v3 h s pulse(10 0 0 10n 10n 0.35u 0.7u)\n\
r2 g gl 3\n\
r3 h gh 3\n\
m1 a gh s nv\n\
m2 s gl 0 nv ic=10,1\n\
l1 s o 10u ic=1\n\
c1 o 0 1u ic=5\n\
ro o 0 2\n\
.tran 5n 0.3u uic\n\
.model nv vdmos(vto=3 kp=20 lambda=.01 theta=.05 rd=.05 rq=.1 vq=5 rs=.02 rg=1 rb=.01 cgs=1n cgdmax=1n cgdmin=50p a=.5 cjo=500p vj=.7 tt=20n vp=.5 is=1e-12)\n\
.end\n",
&["v(s)", "v(gl)", "v(o)"],99,&[(24,1e-08,&[11.415811606198295, 6.4295907948031665, 4.985108763456919]), (49,5.9036509832178286e-08,&[-0.07937124814148147, 9.987115956705956, 4.912967022596095]), (74,1.840365098321784e-07,&[-0.07401274044446168, 9.999912754678139, 4.731622783364677]), (98,3e-07,&[-0.06982225399630429, 9.99988464969361, 4.566703672379654])]),
("PMOS power transistor with node voltages\n\
v1 a 0 -12\n\
r1 a d 100\n\
r2 d g 1k\n\
m1 d g 0 pv\n\
.ic v(d)=-6 v(g)=-3\n\
.tran 5n 0.5u uic\n\
.model pv vdmos(pchan vto=-3 kp=10 rd=.05 rs=.02 rg=1 rb=.01 cgs=1n cgdmax=1n cgdmin=50p cjo=500p tt=20n is=1e-12)\n\
.end\n",
&["v(d)", "v(g)"],118,&[(29,6.383648598355843e-08,&[-5.963404947028765, -3.07694043893344]), (59,2.138364859835586e-07,&[-4.563430212261302, -3.091052362744472]), (88,3.5883648598355873e-07,&[-4.027249758992693, -3.0961078090910097]), (117,5e-07,&[-3.7485753082358344, -3.0986944690267366])]),
];

/// Decks with one point, and signals there.
const POINTS: &[(&str, &[(&str, f64)])] = &[
    ("resistor without resistance\nv1 a 0 1\nr1 a b 0\nr2 b 0 1k\n.op\n.end\n", &[("v(b)", 1.)]),
    ("negative multiplier\nv1 a 0 1\nr1 a b 1k\nr2 b 0 3k m=-1\n.op\n.end\n", &[("v(b)", 1.5)]),
    ("negative resistor\nv1 a 0 1\nr1 a b 1k\nr2 b 0 -3k\n.op\n.end\n", &[("v(b)", 1.5)]),
    ("repeated level\nv1 a 0 dc 1 ac 1 dc 2\nr1 a 0 1k\n.op\n.end\n", &[("v(a)", 2.)]),
    ("repeated small signal\nv1 a 0 dc 1 ac 1 ac 2\nr1 a b 1k\nr2 b 0 1k\n.ac lin 1 1k 1k\n.end\n", &[("v(b)", 1.)]),
    ("bare level before a level\nv1 a 0 1 dc 3\nr1 a 0 1k\ni1 0 b 2m dc 1m\nr2 b 0 1k\n.op\n.end\n", &[("v(a)", 1.), ("v(b)", 2.)]),
    ("small signal without a number\nv1 a b acmag 3 ac\nv2 b 0 ac 1\nr1 a 0 1k\n.ac lin 1 1k 1k\n.end\n", &[("v(a)", 2.)]),
    ("repeated small signal keeps the phase\nv1 a b ac 1 90 ac 1\nv2 b 0 ac 1\nr1 a 0 1k\n.ac lin 1 1k 1k\n.end\n", &[("v(a)", std::f64::consts::SQRT_2)]),
    ("waveform after a repeated one\nv1 a 0 pwl(0 0 1u 1 2u 0) r=0 pulse(3 2 0 1u 1u 1u 4u)\nr1 a 0 1k\n.op\n.end\n", &[("v(a)", 3.)]),
    ("negative resistance adds negative noise\nv1 a 0 1 ac 1\nr1 a b 1k\nr2 b 0 -3k\n.noise v(b) v1 dec 2 1 1k\n.end\n", &[("onoise_spectrum", 4.986391e-9), ("inoise_spectrum", 3.324261e-9)]),
    ("BSIM3 with an unknown patch\nv1 d 0 1\nv2 g 0 1.5\nm1 d g 0 0 n l=1u w=4u\n.model n nmos(level=8 version=3.2.4.1 vth0=.5)\n.op\n.end\n", &[("i(v1)", -6.177973486438395e-5)]),
    ("BSIM3 with an unknown noise selector\nv1 d 0 1\nv2 g 0 1.5\nm1 d g 0 0 n l=1u w=4u\n.model n nmos(level=8 version=3.2.4 noimod=5 vth0=.5)\n.op\n.end\n", &[("i(v1)", -6.177973486438395e-5)]),
    ("multiplier on a model\nv1 d 0 1\nv2 g 0 1.5\nm1 d g 0 0 n l=1u w=4u\n.model n nmos(level=8 vth0=.5 m=3)\n.op\n.end\n", &[("i(v1)", -6.177973486438395e-5)]),
];

fn sim(deck: &str) -> Plot {
    let title = deck.lines().next().unwrap();
    let mut plots = run(deck, &AtomicBool::new(false))
        .unwrap_or_else(|e| panic!("{title}: {e}"))
        .0;
    plots.swap_remove(0)
}

fn signal<'a>(plot: &'a Plot, name: &str) -> &'a [f64] {
    let trace = plot.traces.iter().find(|t| t.name == name);
    &trace.unwrap_or_else(|| panic!("missing {name}")).values
}

#[test]
fn transients_match_ngspice() {
    for (deck, names, count, points) in TRANSIENTS {
        let title = deck.lines().next().unwrap();
        let plot = sim(deck);
        assert_eq!(plot.x.len(), *count, "{title}");
        for (at, time, values) in *points {
            assert!((plot.x[*at] - time).abs() <= 1e-8 * time, "{title}: {at}");
            for (name, want) in names.iter().zip(*values) {
                let got = signal(&plot, name)[*at];
                assert!(
                    (got - want).abs() < 1e-7,
                    "{title}: {name} {at} {got} {want}"
                );
            }
        }
    }
}

#[test]
fn points_match_ngspice() {
    for (deck, values) in POINTS {
        let title = deck.lines().next().unwrap();
        let plot = sim(deck);
        for (name, want) in *values {
            let got = signal(&plot, name)[0];
            assert!(
                (got / want - 1.).abs() < 1e-6,
                "{title}: {name} {got} {want}"
            );
        }
    }
}

#[test]
fn a_noise_analysis_needs_known_noise_equations() {
    let deck = "noise\nv1 d 0 1\nv2 g 0 1.5 ac 1\nr1 d o 1k\nm1 o g 0 0 n l=1u w=4u\n\
        .model n nmos(level=8 version=3.2.4 noimod=5 vth0=.5)\n.noise v(o) v2 dec 2 1 1k\n.end\n";
    let error = run(deck, &AtomicBool::new(false)).unwrap_err();
    assert!(error.contains("noimod"), "{error}");
}

#[test]
fn initial_voltages_without_a_known_meaning_are_refused() {
    let deck = "hicum\nv1 a 0 5\nr1 a c 1k\nq1 c c 0 0 h icvbe=0.6\n.model h npn level=8\n\
        .tran 1n 10n uic\n.end\n";
    let error = run(deck, &AtomicBool::new(false)).unwrap_err();
    assert!(error.contains("icvbe"), "{error}");
}
