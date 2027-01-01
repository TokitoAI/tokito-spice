//! Sampled ngspice 47 batch transient waveforms (default solver options).
//! Compare at the recorded physical times, including the first step and both edges.
use std::sync::atomic::AtomicBool;
use tokito_spice::{run_with_progress, Plot};

type Sample<const N: usize = 4> = (f64, [f64; N]);

const FD_MODELS: &str = r#".model n1 nmos(level=55 capmod=3 tox=4.5n tsi=50n tbox=80n vth0=.5 k1=.5
+ u0=350 cgso=.1n cgdo=.1n)
.model p1 pmos(level=55 capmod=3 tox=4.5n tsi=50n tbox=80n vth0=-.5 k1=.5 u0=150 cgso=.1n cgdo=.1n)
"#;

const PD_MODELS: &str = r#".model n1 nmos(level=57 tnom=27 tox=4.5e-09 tsi=.0000001 tbox=8e-08 mobmod=0
+ capmod=2 shmod=0 paramchk=0 wint=0 lint=-2e-08 vth0=.42 k1=.49 k2=.1 k3=0 k3b=2.2 nlx=2e-7 dvt0=10
+ dvt1=.55 dvt2=-1.4 dvt0w=0 dvt1w=0 dvt2w=0 nch=4.7e+17 nsub=-1e+15 ngate=1e+20 agidl=1e-15 bgidl=1e9
+ ngidl=1.1 ndiode=1.13 ntun=14.0 nrecf0=2.5 nrecr0=4 vrec0=1.2 ntrecf=.1 ntrecr=.2 isbjt=1e-4 isdif=1e-5
+ istun=2e-5 isrec=4e-2 xbjt=.9 xdif=.9 xrec=.9 xtun=0.01 ahli=1e-9 lbjt0=0.2e-6 ln=2e-6 nbjt=.8 ndif=-1
+ aely=1e8 vabjt=0 u0=352 ua=1.3e-11 ub=1.7e-18 uc=-4e-10 w0=1.16e-06 ags=.25 a1=0 a2=1 b0=.01 b1=10
+ rdsw=0 prwg=0 prwb=-.2 wr=1 rbody=1e0 rbsh=0.0 a0=1.4 keta=0.1 ketas=0.2 vsat=135000 dwg=0 dwb=0
+ alpha0=1e-8 beta0=0 beta1=0.05 beta2=0.07 vdsatii0=.8 esatii=1e7 voff=-.14 nfactor=.7 cdsc=.00002
+ cdscb=0 cdscd=0 cit=0 pclm=2.9 pvag=12 pdiblc1=.18 pdiblc2=.004 pdiblcb=-.234 drout=.2 delta=.01
+ eta0=.05 etab=0 dsub=.2 clc=.0000001 cle=.6 cf=1e-20 ckappa=.6 cgdl=1e-20 cgsl=1e-20 kt1=-.3 kt1l=0
+ kt2=.022 ute=-1.5 ua1=4.31e-09 ub1=-7.61e-18 uc1=-5.6e-11 prt=760 at=22400 cgso=1e-10 cgdo=1e-10
+ cjswg=1e-12 tt=3e-10 asd=0.3 csdesw=1e-12 tcjswg=1e-4 mjswg=.5 pbswg=1)
.model p1 pmos(level=57 tnom=27 tox=4.5e-09 tsi=.0000001 tbox=8e-08 mobmod=2 capmod=2 shmod=0 wint=0
+ lint=-2e-08 vth0=-.42 k1=.49 k2=.1 k3=0 k3b=2.2 nlx=2e-07 dvt0=10 dvt1=.55 dvt2=-1.4 dvt0w=0 dvt1w=0
+ dvt2w=0 nch=4.7e+17 nsub=-1e+15 ngate=1e+20 agidl=1e-16 bgidl=1e9 ngidl=1.1 ndiode=1.13 ntun=14.0
+ nrecf0=2.5 nrecr0=4 vrec0=1.2 ntrecf=.1 ntrecr=.2 isbjt=1e-4 isdif=1e-5 istun=2e-5 isrec=4e-2 xbjt=.9
+ xdif=.9 xrec=.9 xtun=0.01 ahli=1e-9 lbjt0=0.2e-6 ln=2e-6 nbjt=.8 ndif=-1 aely=1e8 vabjt=0 u0=145
+ ua=1.3e-11 ub=1.7e-18 uc=-4e-10 w0=1.16e-06 ags=.25 a1=0 a2=1 b0=.01 b1=10 rdsw=350 prwg=0 prwb=-.2
+ wr=1 rbody=1e0 rbsh=0.0 a0=1.4 keta=0.1 ketas=0.2 vsat=75000 dwg=0 dwb=0 alpha0=1e-8 beta0=0 beta1=0.05
+ beta2=0.07 vdsatii0=1.6 esatii=1e7 voff=-.14 nfactor=.7 cdsc=.00002 cdscb=0 cdscd=0 cit=0 pclm=2.9
+ pvag=12 pdiblc1=.18 pdiblc2=.004 pdiblcb=-.234 drout=.2 delta=.01 eta0=.05 etab=0 dsub=.2 clc=.0000001
+ cle=.6 cf=1e-20 ckappa=.6 cgdl=1e-20 cgsl=1e-20 kt1=-.3 kt1l=0 kt2=.022 ute=-1.5 ua1=4.31e-09
+ ub1=-7.61e-18 uc1=-5.6e-11 prt=760 at=22400 cgso=1e-10 cgdo=1e-10 cjswg=1e-12 tt=3e-10 asd=0.3
+ csdesw=1e-12 tcjswg=1e-4 mjswg=.5 pbswg=1)
"#;

#[rustfmt::skip]
const FD: &[Sample] = &[
    (5.000000000e-14, [1.999999993258, 1.112330006745e-08, 1.999999996486, -1.872312244629e-11]),
    (1.000000000e-13, [1.999999993258, 1.112330060426e-08, 1.999999996486, -1.872296168971e-11]),
    (1.015000000e-10, [1.350948273010, -1.540628966180e-01, 1.977065581680, -3.428045720418e-04]),
    (1.275000000e-10, [3.326648668242e-01, 3.013270222916e-01, 2.066671314211, -4.499755399905e-04]),
    (1.575000000e-10, [9.844863190279e-02, 1.522919374716, 2.042810623278, -3.765094347657e-04]),
    (2.025000000e-10, [7.322361275515e-03, 1.951397246244, 8.448126145342e-01, -1.892564097871e-06]),
    (2.575000000e-10, [3.003075501520e-03, 1.985641071005, 7.270735844719e-02, -7.897518494637e-05]),
    (5.505000000e-10, [6.846948552591e-01, 2.209302734419, 1.795339420630e-02, -3.443770957001e-04]),
    (5.775000000e-10, [1.670380240884, 1.667335148659, -5.174007740038e-02, -4.217272315711e-04]),
    (6.075000000e-10, [1.930617992858, 4.827975170463e-01, 2.044550591141e-02, -6.777431340833e-04]),
    (7.525000000e-10, [1.999599364961, 2.191110970056e-03, 1.994230922166, -8.103260509239e-05]),
    (9.425000000e-10, [1.999999956809, 1.989954005704e-07, 1.999999512803, -7.243328692365e-05]),
    (1.800000000e-09, [1.999999695532, 1.545867763054e-06, 1.999996045124, -7.243851113982e-05]),
];

#[rustfmt::skip]
const FD_VARIED: &[Sample] = &[
    (4.000000000e-14, [1.699999993839, 8.663581665132e-09, 1.699999996834, -1.339803586952e-11]),
    (8.000000000e-14, [1.699999993839, 8.663581998932e-09, 1.699999996834, -1.339798333266e-11]),
    (1.000000000e-10, [1.977349184795, 2.117122428981e-02, 1.700888485079, 3.531215909687e-04]),
    (1.300000000e-10, [1.093152527889, -1.679850687459e-01, 1.668989497428, -2.144191495415e-04]),
    (1.580000000e-10, [4.247300674892e-01, 5.258880923608e-03, 1.728064848873, -3.978297944377e-04]),
    (2.060000000e-10, [8.585356826689e-02, 1.239772967183, 1.806562778355, -3.012002105694e-04]),
    (2.580000000e-10, [2.012901406950e-02, 1.651695637635, 8.522771198517e-01, -3.967977906798e-05]),
    (5.490000000e-10, [9.434102717324e-01, 1.932827889099, 1.448262736122e-02, -2.808782842900e-04]),
    (5.770000000e-10, [1.454905158037, 1.465568773960, -5.054823714183e-02, -2.719396669485e-04]),
    (6.050000000e-10, [1.643160227524, 7.080384272949e-01, -1.160912963407e-01, -4.061648866451e-04]),
    (7.490000000e-10, [1.697492736670, 1.496057185900e-02, 1.672094058946, -5.420980046259e-05]),
    (9.380000000e-10, [1.948940966402, 4.617762634842e-03, 1.696734422369, 2.287622890945e-04]),
    (9.500000000e-10, [1.486156079023, -9.005792004554e-02, 1.676688121535, -1.470121038613e-04]),
];

#[rustfmt::skip]
const PD: &[Sample] = &[
    (5.000000000e-14, [1.999999499782, 3.961269651742e-07, 1.999999499777, -1.150555166418e-08]),
    (1.000000000e-13, [1.999999499782, 3.961269658959e-07, 1.999999499777, -1.150555139356e-08]),
    (1.015000000e-10, [6.247199594331e-01, -7.722120764100e-04, 2.012501985230, -4.248548300675e-03]),
    (1.297878394e-10, [4.902342210283e-02, 1.670924977278, 1.850843087814, -1.867936118841e-03]),
    (1.597878394e-10, [1.528783562166e-03, 1.968977952110, 3.635385574829e-01, -2.016915877186e-04]),
    (2.047878394e-10, [3.714534038611e-04, 1.998602762612, 6.141606346566e-03, -9.065858509772e-05]),
    (2.597878394e-10, [1.964391082911e-06, 1.999991170236, 3.694023659326e-05, 7.755133120638e-05]),
    (5.505000000e-10, [9.434197111196e-01, 2.185822921842, 9.608755764220e-03, -2.248539998977e-03]),
    (5.775000000e-10, [1.910665252733, 8.111644661916e-01, -1.034124367626e-01, -3.204738365272e-03]),
    (6.075000000e-10, [1.981283347917, 3.228584797673e-02, 9.272086404108e-01, -4.101486105938e-03]),
    (7.525000000e-10, [1.999968500799, 1.195489683715e-04, 1.999740390840, -1.102553704871e-03]),
    (9.425000000e-10, [1.999999873712, 8.000895207472e-08, 1.999999929934, -1.099854762583e-03]),
    (1.800000000e-09, [1.999999923274, 7.078732605637e-08, 1.999999909007, -8.142000456842e-04]),
];

#[rustfmt::skip]
const PD_VARIED: &[Sample] = &[
    (4.000000000e-14, [1.699999650895, 2.392296299947e-07, 1.699999650893, -6.626858867209e-09]),
    (8.000000000e-14, [1.699999650895, 2.392296296616e-07, 1.699999650893, -6.626857923520e-09]),
    (1.000000000e-10, [1.790246098775, -1.084953318045e-02, 1.696147272442, 1.214766539624e-03]),
    (1.300000000e-10, [3.400120829461e-01, 2.183100892304e-02, 1.726510922952, -3.305052918792e-03]),
    (1.580000000e-10, [2.647010035240e-02, 1.188803376364, 1.739431857408, -1.751299051766e-03]),
    (2.060000000e-10, [3.022368725636e-03, 1.671669408110, 1.335664525065e-01, 2.113247452809e-04]),
    (2.580000000e-10, [2.927073155582e-04, 1.699172912376, 1.758167745134e-03, -4.385983918376e-04]),
    (5.490000000e-10, [1.162311246432, 1.812424814504, -4.798580768306e-03, -1.837499278041e-03]),
    (5.770000000e-10, [1.621109739188, 6.770429707746e-01, -1.148160822755e-01, -2.824049085854e-03]),
    (6.050000000e-10, [1.665296457982, 7.646956404911e-02, 4.088397338814e-01, -3.750796355998e-03]),
    (7.490000000e-10, [1.699762010942, 8.176940249937e-04, 1.698223290225, 1.961319178311e-04]),
    (9.380000000e-10, [1.422892027843, -8.287800883815e-02, 1.683270973608, -1.911882533204e-03]),
    (9.500000000e-10, [7.831297219776e-01, -1.822073804572e-01, 1.676464510081, -3.535639100375e-03]),
];

const PD_BODY: &[Sample<2>] = &[
    (5.0000000000e-14, [4.0218837200e-01, 1.9999987066e+00]),
    (1.0150000000e-10, [8.4558027958e-01, 2.3314561627e+00]),
    (1.5978783942e-10, [6.2523764820e-01, 2.3231056832e+00]),
    (2.5978783942e-10, [6.2359514219e-01, 2.3230843223e+00]),
    (5.7750000000e-10, [2.9205805970e-01, 1.8837462444e+00]),
    (6.0750000000e-10, [2.9348618538e-01, 1.9751619264e+00]),
];

const PD_VARIED_BODY: &[Sample<2>] = &[
    (4.0000000000e-14, [3.7556452641e-01, 1.6999998254e+00]),
    (1.0000000000e-10, [8.0752953514e-01, 1.7327199039e+00]),
    (1.5800000000e-10, [6.4440198844e-01, 2.0545120017e+00]),
    (2.5800000000e-10, [6.2166934271e-01, 2.0542091536e+00]),
    (5.7700000000e-10, [2.9294453230e-01, 1.6026950529e+00]),
    (6.0500000000e-10, [2.9369005090e-01, 1.6564446453e+00]),
];

#[rustfmt::skip]
const PD_RING: &[Sample] = &[
    (1.921600000000e-10, [2.915126988534e-02, 3.057697912184e-02, 3.538469902983e-02, 1.295795180853e-01]),
    (2.904640000000e-10, [2.553288679508e-01, 1.210539515168e-01, 1.028958193916e-01, 1.701456008936e-01]),
    (3.029640000000e-10, [3.276323319541e-01, 1.411365317275e-01, 1.167253238939e-01, 1.763967888998e-01]),
    (3.279640000000e-10, [4.898868427754e-01, 1.839841295181e-01, 1.473100471453e-01, 1.911176489346e-01]),
    (3.779640000000e-10, [7.065290084794e-01, 2.794694654121e-01, 2.207566991090e-01, 2.319162917442e-01]),
    (4.437512916179e-10, [8.628911748382e-01, 4.440223654742e-01, 3.275332567363e-01, 2.958644062813e-01]),
    (5.075970974233e-10, [9.972726396565e-01, 8.811322385803e-01, 1.922761282115e-01, 2.105461474779e-01]),
    (5.537985487116e-10, [1.093676196142e+00, 1.105934506513e+00, 4.780041145328e-02, 2.524208173561e-01]),
    (6.000000000000e-10, [1.187727569254e+00, 1.180720402790e+00, 1.061825503368e-02, 3.461269881490e-01]),
];

#[rustfmt::skip]
const FD_OFF: &[Sample<2>] = &[
    (2.000000000000e-14, [-3.186136926978e-07, 1.773067803690e-11]),
    (5.020000000000e-11, [-1.027092489850e-01, -4.136955197296e-04]),
    (5.500000000000e-11, [-3.141193982877e+00, -2.615937646351e-03]),
    (6.000000000000e-11, [-1.921224798406e+00, -1.535241084134e-04]),
    (2.556000000000e-10, [-1.360220236414e+00, 6.994366881865e-04]),
    (2.602000000000e-10, [6.290558144307e-01, 2.714090823611e-04]),
    (2.670000000000e-10, [4.578034688552e-01, 6.913890390559e-05]),
    (2.870000000000e-10, [2.557214509270e-01, 1.652940454814e-06]),
    (3.970000000000e-10, [2.563109291888e-04, 1.788660209919e-08]),
];

#[rustfmt::skip]
const FD_OFF_UIC: &[Sample<2>] = &[
    (2.000000000000e-14, [-9.998076791301e-01, -1.532369786617e-10]),
    (2.000000000000e-12, [-9.809489082082e-01, -1.526215195891e-10]),
    (5.600000000000e-12, [-9.704500333508e-01, -7.956018004033e-04]),
    (8.813902710439e-12, [-1.494503397172e+00, 4.520461859749e-04]),
    (1.191060487401e-11, [-2.008512779976e+00, 3.146869037562e-03]),
    (2.191060487401e-11, [-2.775264763979e+00, 2.044454276238e-03]),
    (4.191060487401e-11, [-3.412540897031e+00, 1.124633344546e-03]),
    (1.000000000000e-10, [-3.685920532502e+00, 7.532623226495e-04]),
];

#[rustfmt::skip]
const FD_UIC: &[Sample<2>] = &[
    (1.052651159388e-14, [-9.391921203876e-01, -1.507425295699e-10]),
    (2.000000000000e-12, [-9.213927336878e-01, -1.500388042974e-10]),
    (5.517581957244e-12, [-9.104912227911e-01, -7.956013158833e-04]),
    (9.110266706816e-12, [-1.524468599051e+00, -2.202115175072e-03]),
    (1.135288015652e-11, [-1.913485607513e+00, 3.281723379835e-03]),
    (2.289902890683e-11, [-2.810299840789e+00, 1.993402055635e-03]),
    (4.289902890683e-11, [-3.422929350823e+00, 1.110082347766e-03]),
    (1.000000000000e-10, [-3.685713559719e+00, 7.536530921335e-04]),
];

#[rustfmt::skip]
const PD_UIC: &[Sample<2>] = &[
    (1.044170125580e-14, [9.381004613718e-01, -1.567732637042e-07]),
    (2.000000000000e-12, [9.205580115648e-01, -1.547540354517e-07]),
    (5.521202014103e-12, [9.164204810437e-01, 9.063100279404e-04]),
    (8.928008747040e-12, [1.636957430141e+00, 1.264236475590e-03]),
    (1.140000000000e-11, [2.164957158886e+00, -3.675961316859e-03]),
    (2.300000000000e-11, [2.975697834322e+00, -1.733792079026e-03]),
    (4.300000000000e-11, [3.342361783700e+00, -8.845001767389e-04]),
    (1.000000000000e-10, [3.460975268740e+00, -7.014742310996e-04]),
];

fn inverter_chain(partial: bool, varied: bool) -> String {
    let (delay, rise, fall, high, period, step, stop, supply, length, prefix) = if varied {
        (
            "74p", "42p", "68p", "351p", "830p", "4p", "950p", 1.7, ".29u", "malt",
        )
    } else {
        (
            "50p", "50p", "50p", "400p", "900p", "5p", "1.8n", 2., ".25u", "m",
        )
    };
    let (wp, wn, load) = match (partial, varied) {
        (false, false) => (4., 2., 20.),
        (false, true) => (4.8, 2.3, 20.),
        (true, false) => (20., 10., 100.),
        (true, true) => (22., 12., 100.),
    };
    let mut deck = format!(
        "SOI inverter chain\nvdd vdd 0 {supply}\nvin in 0 pulse(0 {supply} {delay} {rise} {fall} {high} {period})\n"
    );
    for (i, (input, output)) in [("in", "a"), ("a", "b"), ("b", "c")]
        .into_iter()
        .enumerate()
    {
        let n = i + 1;
        deck.push_str(&format!(
            "{prefix}{n}p {output} {input} vdd 0 p1 w={wp}u l={length}\n\
             {prefix}{n}n {output} {input} 0 0 n1 w={wn}u l={length}\n"
        ));
    }
    deck.push_str(&format!("cl c 0 {load}f\n"));
    if partial {
        deck.push_str(PD_MODELS);
        deck.push_str(".options gmin=1e-15\n");
    } else {
        deck.push_str(FD_MODELS);
    }
    deck.push_str(".save v(a) v(b) v(c) i(vdd)\n");
    if partial {
        deck.push_str(&format!(".save v({prefix}1n#body) v({prefix}1p#body)\n"));
    }
    deck.push_str(&format!(".tran {step} {stop}\n.end\n"));
    deck
}

/// `loads` is the count of ngspice 47. It changes if a device limits or starts
/// differently, which the waveforms do not show.
fn compare(partial: bool, varied: bool, expected: &[Sample], loads: u128) {
    let (mut rejected, mut iterations) = (0, 0);
    let plot = run_with_progress(
        &inverter_chain(partial, varied),
        &AtomicBool::new(false),
        |p| {
            rejected = p.rejected;
            iterations = p.iterations;
            Ok(())
        },
    )
    .unwrap()
    .0
    .remove(0);
    assert_eq!(iterations, loads, "loads");
    if partial && !varied {
        assert!(
            rejected > 0,
            "the floating-body switching transient must exercise a retry"
        );
    }
    assert!((plot.x[1] - expected[0].0).abs() < 1e-25, "first step");
    compare_samples(
        &plot,
        ["v(a)", "v(b)", "v(c)", "i(vdd)"],
        expected,
        [1e-6, 1e-6, 1e-6, 1e-9],
    );
    if partial {
        let (signals, samples) = if varied {
            (["v(malt1n#body)", "v(malt1p#body)"], PD_VARIED_BODY)
        } else {
            (["v(m1n#body)", "v(m1p#body)"], PD_BODY)
        };
        compare_samples(&plot, signals, samples, [1e-6; 2]);
    }
}

fn compare_samples<const N: usize>(
    plot: &Plot,
    signals: [&str; N],
    expected: &[Sample<N>],
    tolerance: [f64; N],
) {
    let traces = signals.map(|name| plot.traces.iter().find(|trace| trace.name == name).unwrap());
    let mut worst = [0.0_f64; N];
    for &(time, values) in expected {
        assert!(
            time <= *plot.x.last().unwrap() + 1e-24,
            "reference time {time:e}"
        );
        let hi = plot.x.partition_point(|t| *t < time).min(plot.x.len() - 1);
        let lo = hi - 1;
        let fraction = (time - plot.x[lo]) / (plot.x[hi] - plot.x[lo]);
        for (i, trace) in traces.iter().enumerate() {
            let value = trace.values[lo] + fraction * (trace.values[hi] - trace.values[lo]);
            assert!(value.is_finite(), "{} at {time:e}", trace.name);
            worst[i] = worst[i].max((value - values[i]).abs());
        }
    }
    for ((name, error), limit) in signals.into_iter().zip(worst).zip(tolerance) {
        assert!(error < limit, "{name}: maximum absolute error {error:e}");
    }
    eprintln!("{signals:?}: maximum absolute errors {worst:?}");
}

#[test]
fn fully_depleted_waveforms() {
    compare(false, false, FD, 909);
}

#[test]
fn fully_depleted_waveforms_with_changed_geometry_bias_and_timing() {
    compare(false, true, FD_VARIED, 586);
}

#[test]
fn partially_depleted_waveforms() {
    compare(true, false, PD, 1129);
}

#[test]
fn partially_depleted_waveforms_with_changed_geometry_bias_and_timing() {
    compare(true, true, PD_VARIED, 640);
}

/// A supply ramp drives the ring into a step whose iterates exceed 1e40 V
/// before the iteration gives up.
#[test]
fn step_after_a_divergent_solve_keeps_the_accepted_bias() {
    let stages = 41;
    let mut deck = format!(
        "SOI ring\nvdd vdd 0 pulse(0 2 0 1n 1 1 1)\nvin s0 s{stages} pulse(2 0 .1n 5n 1 1 1)\n"
    );
    for i in 1..=stages {
        let input = i - 1;
        deck.push_str(&format!(
            "m{i}p s{i} s{input} vdd 0 p1 w=10u l=.15u as=15p ad=15p ps=13u pd=13u\n\
             m{i}n s{i} s{input} 0 0 n1 w=4u l=.15u as=6p ad=6p ps=7u pd=7u\n"
        ));
    }
    deck.push_str(PD_MODELS);
    deck.push_str(".options gmin=1e-15\n.tran .2n .6n 0 100p\n.end\n");
    let mut rejected = 0;
    let plot = run_with_progress(&deck, &AtomicBool::new(false), |p| {
        rejected = p.rejected;
        Ok(())
    })
    .unwrap()
    .0
    .remove(0);
    assert_eq!((plot.x.len(), rejected), (25, 1), "accepted, rejected");
    let tail = &plot.x[plot.x.len() - PD_RING.len()..];
    for (time, (expected, _)) in tail.iter().zip(PD_RING) {
        assert!((time - expected).abs() < 1e-18, "{time:e}, {expected:e}");
    }
    compare_samples(
        &plot,
        ["v(s2)", "v(s10)", "v(s41)", "v(m1p#body)"],
        PD_RING,
        [1e-7; 4],
    );
}

/// One device that charges its source through a pulsed gate.
fn follower(level: u8, polarity: char, device: &str, uic: bool) -> String {
    let (vth0, sign) = if polarity == 'p' {
        ("-0.4", "-")
    } else {
        ("0.4", "")
    };
    let (capmod, film, k1) = if level == 55 {
        (3, "50n", ".5")
    } else {
        (2, "100n", ".49")
    };
    let model = format!(
        ".model mm {polarity}mos(level={level} vth0={vth0} u0=300 capmod={capmod} tox=4.5n tsi={film} \
         tbox=80n k1={k1} cgso=.1n cgdo=.1n)\n.save v(s) i(vd)\n"
    );
    if uic {
        format!(
            "five volt initial conditions\nvd d 0 {sign}5\nve e 0 {sign}5\n\
             vg g 0 pulse(0 {sign}5 5p 5p 5p 200p 500p)\nm1 d g s e mm w=4u l=.25u {device}\n\
             rs s 0 5k\ncs s 0 20f\n.ic v(d)={sign}5 v(e)={sign}5 v(s)={sign}1\n\
             {model}.tran 2p 100p uic\n.end\n"
        )
    } else {
        format!(
            "pass device\nvd d 0 {sign}1.8\nvg g 0 pulse(0 {sign}2.6 50p 5p 5p 200p 500p)\n\
             m1 d g s 0 mm w=4u l=.25u {device}\nrs s 0 20k\n{model}.tran 2p 400p\n.end\n"
        )
    }
}

fn compare_follower(deck: &str, expected: &[Sample<2>]) {
    let plot = run_with_progress(deck, &AtomicBool::new(false), |_| Ok(()))
        .unwrap()
        .0
        .remove(0);
    compare_samples(&plot, ["v(s)", "i(vd)"], expected, [1e-7, 2e-9]);
}

#[test]
fn fully_depleted_device_ignores_off() {
    compare_follower(&follower(55, 'p', "off", false), FD_OFF);
    compare_follower(&follower(55, 'p', "off", true), FD_OFF_UIC);
}

#[test]
fn initial_conditions_above_the_node_limit() {
    compare_follower(&follower(55, 'p', "ic=-0.4,-0.3,-0.25", true), FD_UIC);
    compare_follower(&follower(57, 'n', "ic=0.4,0.3,0.25", true), PD_UIC);
}
