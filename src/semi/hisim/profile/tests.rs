// Independent, reduced decks evaluated with ngspice 47 in batch mode.
use std::sync::atomic::AtomicBool;

const MODEL:&str="level=68 version=280 tox=1.8n vfbc=-.91 nsubc=1.9e17 nsubp=2.1e18 lp=90n xld=10n sc1=4 sc3=400p
+ ndep=.45 ndepl=.3 ndeplp=.5 muephw=-.3 muepwp=.1 muephl=-.08 mueplp=.7 muesrl=.0006 mueslp=1.4
+ clm6=2.5 wfc=60f qme1=1p gdl=.01 ptl=.3 pt4=10 vzadd0=.1 pzadd0=.1 nover=4.5e19";

fn run(params: &str, vd: f64, vg: f64, analysis: &str) -> Result<crate::Plot, String> {
    let deck=format!("HiSIM2 reference\nvd d 0 {vd}\nvg g 0 {vg} ac 1\nvs s 0 0\nvb b 0 0\nm1 d g s b m w=10u l=100n nsubcdfm=1e17\n.model m nmos {MODEL} {params}\n{analysis}\n.end");
    Ok(crate::run(&deck, &AtomicBool::new(false))?.0.remove(0))
}
fn value(p: &crate::Plot, name: &str) -> f64 {
    p.traces.iter().find(|t| t.name == name).unwrap().values[0]
}
fn close(actual: f64, reference: f64) {
    assert!(
        (actual / reference - 1.).abs() < 5e-5,
        "{actual:e} vs {reference:e}"
    );
}

#[test]
fn geometry_stress_and_contact_currents() {
    for (params, vd, vg, reference) in [
        ("", 1.5, 1.2, -0.005815956623981847),
        ("", -1.5, -1.2, 0.00013968694677392226),
        (
            "coisti=1 wsti=10u nsti=1e17",
            1.5,
            1.2,
            -0.007847643781876272,
        ),
        ("codfm=1", 1.5, 1.2, -0.006429352680727686),
        (
            "corsrd=-1 rd=50u rs=50u rsh=1",
            1.5,
            1.2,
            -0.005430029286123572,
        ),
    ] {
        close(
            value(&run(params, vd, vg, ".op").unwrap(), "i(vd)"),
            reference,
        );
    }
}

#[test]
fn leakage_and_impact_ionization_conserve_current() {
    for (params,vg,name,reference) in [
        ("coisub=1 sub1=1 sub2=0 slg=1 svds=1 svgs=1 svbs=1",1.2,"i(vb)",3.8245591205908456),
        ("cogidl=1 gidl1=1.65 gidl2=4.9e7 gidl3=1 gidl4=.85 gidl6=-1 gidl7=1.05",0.4,"i(vb)",7.557523347201125e-8),
        ("coiigs=1 gleak1=5.3e6 gleak2=5.2e7 gleak3=.05 gleak4=.3 gleak5=5e5 gleak6=.925 gleak7=1.5u glksd1=2.5e-14 glksd2=8.3e6 glksd3=.55 glkb1=0",1.2,"i(vg)",-3.6518760931296963e-9)
    ]{
        let p=run(params,1.5,vg,".op").unwrap();
        close(value(&p,name),reference);
        let sum:f64=["i(vd)","i(vs)","i(vg)","i(vb)"].iter().map(|n|value(&p,n)).sum();
        assert!(sum.abs()<1e-12);
    }
}

#[test]
fn ac_body_gate_and_relaxation_poles() {
    for (params, re, im) in [
        (
            "conqs=1 dly1=10n dly2=.1 dly3=.1u",
            -3.2748011741250915e-10,
            -1.4583318159511279e-5,
        ),
        (
            "corbnet=1 corg=1 rshg=10",
            -7.089651986010373e-8,
            -1.4582973508399104e-5,
        ),
    ] {
        let p = run(params, 1.5, 1.2, ".ac lin 1 100meg 100meg").unwrap();
        let v = value(&p, "i(vg)");
        let phase = value(&p, "phase(i(vg))").to_radians();
        close(v * phase.sin(), im);
        close(v * phase.cos(), re);
    }
}

#[test]
fn unsupported_or_invalid_active_mechanisms_fail() {
    for params in [
        "coiigs=2",
        "corecip=0",
        "conqs=1 dly1=-1",
        "coisub=1 ibpc1=1",
        "cothrml=1 coign=2",
    ] {
        assert!(run(params, 1.5, 1.2, ".op").is_err(), "{params}");
    }
}

#[test]
fn induced_gate_noise_in_both_directions() {
    // The gate current monitor isolates the induced component. In deep
    // depletion there is no channel source to correlate with.
    for (vd, vg, temp, expected) in [
        (1., 0.8, 27., 4.74792993663e-12),
        (-1., -0.94, 150., 1.64659264530e-11),
        (-1., -1., 150., 0.),
    ] {
        let plot = run(
            "cothrml=1 coign=1",
            vd,
            vg,
            &format!("hn 0 out vg 1\n.temp {temp}\n.noise v(out) vg dec 1 1meg 100g"),
        )
        .unwrap();
        let trace = &plot
            .traces
            .iter()
            .find(|t| t.name == "onoise_spectrum")
            .unwrap()
            .values;
        assert_eq!(trace.len(), 6);
        for (&f, &actual) in plot.x.iter().zip(trace) {
            let reference = expected * f / 1e11;
            assert!(
                (actual - reference).abs() <= 1e-4 * reference,
                "{actual:e} vs {reference:e}"
            );
        }
    }
}

#[test]
fn reverse_source_excitation_in_weak_inversion_and_accumulation() {
    // The source is driven in reverse mode. The drain conductance remains
    // finite below the optional bypass threshold, and the gate current
    // probes the short-channel correction under forward body bias.
    for (vg, vd, vb, temp, probe, reference) in [
        (-1.05, -0.6, -0.5, 27, "i(v_d)", 6.121989720710785e-14),
        (-0.95, -0.6, -0.5, 27, "i(v_d)", 7.488635881485888e-13),
        (-1.2, -0.3, 1., -55, "i(v_g)", 9.788154399668068e-9),
        (-1.4, -0.2, 1., -55, "i(v_g)", 1.010324711240137e-8),
    ] {
        let deck = format!(
            "Reverse AC
v_d d 0 {vd}
v_s s 0 0 ac 1
v_g g 0 {vg}
v_b b 0 {vb}
m1 d g s b m w=10u l=100n
.model m nmos {MODEL}
.temp {temp}
.ac lin 1 1meg 1meg
.end"
        );
        let p = crate::run(&deck, &AtomicBool::new(false))
            .unwrap()
            .0
            .remove(0);
        close(value(&p, probe), reference);
    }
}

#[test]
fn undoped_overlap_uses_centimetre_slope_and_model_defaults() {
    // ngspice 47, source excitation in reverse mode. At zero overlap
    // doping the coupling is proportional to OVSLP in cm, not metres.
    let model = MODEL.replace("nover=4.5e19", "nover=0 lover=19n coovlp=1 coadov=1");
    for (params, reference) in [
        ("", 1.7551407922672762e-13),
        ("ovslp=2.1e-7 ovmag=.6", 1.7551407922672762e-13),
        ("ovslp=4.2e-7 ovmag=.6", 3.510281584471627e-13),
    ] {
        let deck = format!(
            "Overlap
vd d 0 -0.9
vg g 0 -1.2
vs s 0 0 ac 1
vb b 0 0
m1 d g s b m w=10u l=100n
.model m nmos {model} {params}
.temp -55
.ac lin 1 1meg 1meg
.end"
        );
        let (plots, _) = crate::run(&deck, &AtomicBool::new(false)).unwrap();
        close(value(&plots[0], "i(vd)"), reference);
        close(value(&plots[0], "phase(i(vd))"), 90.);
    }
}

#[test]
fn undoped_high_voltage_overlap_matches_source_excitation() {
    for (version, options, re, im) in [
        ("1.24", "", 5.573621393093598e-20_f64, 1.573112774477152e-18),
        (
            "2.20",
            "cordrift=0 novers=0",
            1.0405622036061466e-14,
            7.838388088987307e-15,
        ),
        (
            "2.20",
            "cordrift=1 novers=0",
            1.040562204059883e-14,
            7.838388087375879e-15,
        ),
    ] {
        let deck = format!("HV overlap
m1 d g s b qamod w=50u l=5u
.model qamod nmos level=73 version={version} nover=0 corsrd=0 coovlp=1 coadov=1 lover=19n lovers=19n {options}
v_d d 0 -0.9
v_g g 0 -1.2
v_s s 0 0 ac 1
v_b b 0 0
.ac lin 1 1meg 1meg
.end");
        let (plots, _) = crate::run(&deck, &AtomicBool::new(false)).unwrap();
        close(value(&plots[0], "i(v_d)"), re.hypot(im));
        close(value(&plots[0], "phase(i(v_d))"), im.atan2(re).to_degrees());
    }
}

#[test]
fn negative_overlap_doping_is_rejected_with_or_without_drift() {
    for drift in [0, 1] {
        let deck = format!(
            "Negative doping
m1 d g 0 0 m w=50u l=5u
.model m nmos level=73 version=2.20 nover=-1 cordrift={drift}
vd d 0 1
vg g 0 2
.op
.end"
        );
        let error = crate::run(&deck, &AtomicBool::new(false)).unwrap_err();
        assert!(error.contains("invalid HiSIM model parameters"), "{error}");
    }
}
