//! Voltage and phase references from independent ngspice 42 and 47 runs.
use crate::{run, Plot};
use std::sync::atomic::AtomicBool;
fn simulate(deck: &str) -> Plot {
    run(deck, &AtomicBool::new(false)).unwrap().0.remove(0)
}
fn trace<'a>(plot: &'a Plot, name: &str) -> &'a [f64] {
    &plot
        .traces
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("{name} missing"))
        .values
}
fn check(plot: &Plot, name: &str, expected: &[f64], tol: f64) {
    let actual = trace(plot, name);
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() <= tol, "{name}: {a} expected {e}");
    }
}

const STATIC:&str="analog
v1 x 0 1.5 ac 1
v2 y 0 -.5
a1 x a ga
a2 [x y] b su
a3 [x y] c mu
a4 x y d di
a5 x e li
a6 x f pw
.model ga gain(in_offset=.1 gain=2 out_offset=.2)
.model su summer(in_gain=[2 3] in_offset=[.1 -.1] out_gain=2 out_offset=.4)
.model mu mult(in_gain=[2 3] in_offset=[.1 -.1] out_gain=2 out_offset=.4)
.model di divide(num_gain=3 num_offset=.1 den_gain=2 den_offset=.1 den_lower_limit=.5 den_domain=.1 out_gain=2 out_offset=.4)
.model li limit(out_lower_limit=-1 out_upper_limit=1 limit_range=.1)
.model pw pwl(x_array=[-1 0 1 2] y_array=[.1 0 1 4] input_domain=.1)
.save v(a) v(b) v(c) v(d) v(e) v(f)";

#[test]
fn dc_scales_offsets_and_rounded_corners() {
    let p = simulate(&format!("{STATIC}\n.dc v1 -1.5 2.5 .5\n.end"));
    check(
        &p,
        "v(a)",
        &[-2.6, -1.6, -0.6, 0.4, 1.4, 2.4, 3.4, 4.4, 5.4],
        1e-10,
    );
    check(
        &p,
        "v(b)",
        &[-8.8, -6.8, -4.8, -2.8, -0.8, 1.2, 3.2, 5.2, 7.2],
        1e-10,
    );
    check(
        &p,
        "v(c)",
        &[
            10.48, 6.88, 3.28, -0.32, -3.92, -7.52, -11.12, -14.72, -18.32,
        ],
        1e-10,
    );
    check(
        &p,
        "v(d)",
        &[10.9, 7.15, 3.4, -0.35, -4.1, -7.85, -11.6, -15.35, -19.1],
        1e-10,
    );
    check(
        &p,
        "v(e)",
        &[-1., -0.975, -0.5, 0., 0.5, 0.975, 1., 1., 1.],
        1e-10,
    );
    check(
        &p,
        "v(f)",
        &[0.15, 0.1, 0.05, 0.0275, 0.5, 1.05, 2.5, 4., 5.5],
        1e-10,
    );
}

#[test]
fn linearized_gain_and_moving_control_rails() {
    for pads in [0, 100] {
        let padding = (0..pads)
            .map(|i| format!("rpad{i} pad{i} 0 1k\n"))
            .collect::<String>();
        let p = simulate(&format!("{STATIC}\n{padding}.ac lin 1 1k 1k\n.end"));
        for (k, val) in [
            ('a', 2.),
            ('b', 4.),
            ('c', 7.2),
            ('d', 7.5),
            ('e', 0.),
            ('f', 3.),
        ] {
            check(&p, &format!("v({k})"), &[val], 1e-10);
        }
    }
    let p = simulate(
        "controlled
v1 x 0 dc .875 ac 1
v2 top 0 dc 1 ac 2
v3 bot 0 -1
a1 x top bot y c
.model c climit(limit_range=.2)
.ac lin 1 1k 1k
.end",
    );
    check(&p, "v(y)", &[1.375], 1e-10);
}

#[test]
fn differential_current_and_named_ports() {
    let p = simulate(
        "ports
v1 x 0 2
r1 x y 1k
a1 %i y a mg
a2 %vnam v1 b mg
a3 %vd x y %id c 0 mg
r2 c 0 1
.model mg gain(gain=2)
.op
.end",
    );
    for (k, val) in [('a', 0.004), ('b', -0.004), ('c', -4.)] {
        check(&p, &format!("v({k})"), &[val], 1e-10);
    }
}

const DYNAMIC: &str = "dynamic
v1 x 0 dc 0 ac 1 pulse(0 1 1m .5m .5m 2m 8m)
a1 x a s
a2 x b f
a3 x c i
a4 x d j
.model s slew(rise_slope=500 fall_slope=250)
.model f s_xfer(num_coeff=[1] den_coeff=[1 1] denormalized_freq=1k)
.model i int(gain=2 out_ic=.5 out_lower_limit=-2 out_upper_limit=2)
.model j d_dt(gain=1m out_lower_limit=-10 out_upper_limit=10)
.save v(x) v(a) v(b) v(c) v(d)";

#[test]
fn accepted_state_and_rate_limits() {
    let p = simulate(&format!("{DYNAMIC}\n.tran 5u 6m\n.end"));
    for (t, expected) in [
        (0., [0., 0., 0.5, 0.]),
        (0.0015, [0.25, 0.21546305, 0.50050495, 2.]),
        (0.004, [0.875, 0.72053788, 0.505, -2.]),
        (0.006, [0.375, 0.097027317, 0.505, 0.]),
    ] {
        let i = p.x.iter().position(|x| (x - t).abs() < 1e-14).unwrap();
        for (k, y) in ['a', 'b', 'c', 'd'].into_iter().zip(expected) {
            let value = trace(&p, &format!("v({k})"))[i];
            assert!((value - y).abs() < 1e-5, "{k}: {value} expected {y} at {t}");
        }
    }
}
#[test]
fn frequency_response_and_initial_conditions() {
    let p = simulate(&format!("{DYNAMIC}\n.ac lin 1 1k 1k\n.end"));
    for (k, gain, phase) in [
        ('a', 1., 0.),
        ('b', 0.1571767255, -80.95693892),
        ('c', 0.000318309886, -90.),
        ('d', std::f64::consts::TAU, 90.),
    ] {
        check(&p, &format!("v({k})"), &[gain], 1e-9);
        check(&p, &format!("phase(v({k}))"), &[phase], 1e-7);
    }
    let op = simulate(
        "second
v1 x 0 dc 1 ac 1
a1 x a f
.model f s_xfer(num_coeff=[2 3] den_coeff=[1 2 3] int_ic=[.1 .2])
.save v(a)
.op
.end",
    );
    check(&op, "v(a)", &[0.8], 1e-10);
}
#[test]
fn malformed_models_and_ports_reject() {
    for (ports, model) in [
        ("x y", "summer"),
        ("[x x] y", "mult(in_gain=[1])"),
        ("x y", "gain(noise_voltage=-1)"),
        ("x y", "pwl(x_array=[0 0] y_array=[1 2])"),
        ("x y", "limit(out_lower_limit=1 out_upper_limit=-1)"),
        ("x y", "s_xfer(num_coeff=[1 2 3] den_coeff=[1 2])"),
        ("%vd x y", "gain"),
        ("x y", "int"),
    ] {
        let deck = format!("bad\nv1 x 0 1\na1 {ports} mm\n.model mm {model}\n.op\n.end");
        assert!(run(&deck, &AtomicBool::new(false)).is_err(), "{model}");
    }
}

#[test]
fn signed_denominator_and_clamped_extrapolation() {
    // Tight tolerances make the swept source settle at each corner.
    let p = simulate(
        "signed
v1 x 0 2
v2 y 0 0
a1 x y a div
a2 y b pw
.model div divide(den_lower_limit=1 den_domain=.25)
.model pw pwl(x_array=[-1 0 1] y_array=[1 0 2] input_domain=.1 fraction=false limit=true)
.options reltol=1e-10 vntol=1e-12 abstol=1e-14
.dc v2 -1.5 1.5 .5
.end",
    );
    check(
        &p,
        "v(a)",
        &[
            -4. / 3.,
            -2.13333333333,
            -2.,
            2.,
            2.,
            1.88235294118,
            4. / 3.,
        ],
        1e-9,
    );
    check(&p, "v(b)", &[1., 0.975, 0.5, 0.075, 1., 1.95, 2.], 1e-9);
}

#[test]
fn named_sensor_is_scoped_to_the_subcircuit() {
    let p = simulate(
        "scope
v1 x 0 1
.subckt amp x y
vs x z 0
r z 0 1k
a1 %vnam vs y mg
.model mg gain(gain=2)
.ends
xamp x y amp
.op
.end",
    );
    check(&p, "v(y)", &[0.002], 1e-12);
}

#[test]
fn second_order_transfer_with_frequency_scaling() {
    let p = simulate(
        "second
v1 x 0 dc 0 ac 1
a1 x a f
.model f s_xfer(num_coeff=[1 1] den_coeff=[1 2 3] denormalized_freq=1000)
.save v(a)
.ac dec 1 100 10k
.end",
    );
    check(
        &p,
        "v(a)",
        &[0.40830730262, 0.16490142773, 0.01592153879],
        1e-9,
    );
    check(
        &p,
        "phase(v(a))",
        &[6.3913702354, -80.0348551782, -89.0872623922],
        1e-8,
    );
}

#[test]
fn integrated_states_control_the_timestep() {
    // ngspice 47 accepts 1076 samples. Without MIF LTE the resonator
    // diverges to 3.6e79 V on just 59 samples.
    let p = simulate(
        "lte test
v1 x 0 sin(0 1 10k)
a1 x y_int mod_i
a2 x y_xfer mod_f
a3 x y_ddt mod_d
.model mod_i int(gain=62831.85307179586 out_ic=0 out_lower_limit=-10 out_upper_limit=10)
.model mod_f s_xfer(num_coeff=[1] den_coeff=[1 0.2 1] denormalized_freq=62831.85307179586)
.model mod_d d_dt(gain=1.5915494309189535e-5 out_lower_limit=-10 out_upper_limit=10)
.tran 1m 5m
.end",
    );
    assert!((1050..1100).contains(&p.x.len()), "{}", p.x.len());
    assert!((p.x[2] - 5.040082912555682e-7).abs() < 1e-16);
    for (name, reference) in [
        ("v(y_int)", 1.892055585),
        ("v(y_xfer)", 5.11641119),
        ("v(y_ddt)", 0.999835515),
    ] {
        let peak = trace(&p, name).iter().map(|v| v.abs()).fold(0., f64::max);
        assert!(
            (peak - reference).abs() < 0.001 * reference,
            "{name} {peak}"
        );
    }
}

#[test]
fn diode_harmonics_pass_through_linear_dynamic_blocks() {
    // Diode phasors and buffered RC lowpass from ngspice 47. At harmonic
    // n, the additional outputs have gains 1/(jn) and jn respectively.
    let plots = run(
        "disto s_xfer
vin in 0 dc 0.7 distof1 0.01
r1 in a 1k
d1 a 0 dmod
a1 a out xf
a2 a ii mi
a3 a dd md
.model mi int(gain=6283.185307 out_lower_limit=-10 out_upper_limit=10)
.model md d_dt(gain=159.1549430918953u out_lower_limit=-10 out_upper_limit=10)
r2 out 0 1k
.model dmod d(is=1e-14)
.model xf s_xfer(num_coeff=[1] den_coeff=[1 1] denormalized_freq=6283.185307)
.disto lin 1 1k 1k
.end",
        &AtomicBool::new(false),
    )
    .unwrap()
    .0;
    assert_eq!(plots.len(), 2);
    for (plot, n, input, phase, sign) in [
        (&plots[0], 2.0, 3.0896585116e-5, 116.56505118, 1.),
        (&plots[1], 3.0, 5.5725397912e-7, -71.56505118, -1.),
    ] {
        check(plot, "v(a)", &[input], input * 2e-5);
        check(
            plot,
            "v(out)",
            &[input / (1.0_f64 + n * n).sqrt()],
            input * 2e-5,
        );
        check(plot, "phase(v(out))", &[phase], 1e-6);
        check(plot, "v(ii)", &[input / n], input * 2e-5);
        check(plot, "v(dd)", &[input * n], input * 6e-5);
        check(plot, "phase(v(ii))", &[90. * sign], 1e-6);
        check(plot, "phase(v(dd))", &[-90. * sign], 1e-6);
    }
}

#[test]
fn fractional_limit_corner_tracks_the_rail_in_distortion() {
    // Near top=1+d the output is 1-(0.2-0.9d)^2/(0.8+0.4d).
    let plots = run(
        "moving rail
v1 x 0 1
v2 top 0 dc 1 distof1 .01
v3 bot 0 -1
a1 x top bot y c
.model c climit(limit_range=.1 fraction=true)
.disto lin 1 1k 1k
.end",
        &AtomicBool::new(false),
    )
    .unwrap()
    .0;
    check(&plots[0], "v(y)", &[6.25e-5], 1e-11);
    check(&plots[1], "v(y)", &[1.5625e-7], 1e-12);
}

#[test]
fn hysteresis_follows_accepted_legs_and_smoothed_corners() {
    let deck="hysteresis\nv1 a 0 pwl(0 0 2m 2 4m 0)\na1 a b h\n.model h hyst(in_low=.5 in_high=1.5 hyst=.25 out_lower_limit=-1 out_upper_limit=1 input_domain=.1)\n.tran .01m 4m 0 1u\n.end";
    let p = simulate(deck);
    let y = trace(&p, "v(b)");
    // ngspice 47, reltol=1e-9 vntol=1e-12. Default Newton tolerance
    // leaves a 0.5 mV residual on the quadratic smoothing bands.
    for (t, want) in [
        (0.0007528, -0.9471608),
        (0.0010028, -0.4944),
        (0.002745, 0.954875),
        (0.002995, 0.51),
        (0.003745, -0.944875),
    ] {
        let i = p.x.partition_point(|&v| v < t);
        let actual = y[i - 1] + (y[i] - y[i - 1]) * (t - p.x[i - 1]) / (p.x[i] - p.x[i - 1]);
        assert!((actual - want).abs() < 2e-6, "{t}: {actual}");
    }
    assert!(run(
        &deck.replace("hyst=.25", "hyst=-1"),
        &AtomicBool::new(false)
    )
    .is_err());
}

#[test]
fn grouped_differential_inputs_preserve_subcircuit_scope() {
    let deck="ports\nv1 a 0 2\nv2 b 0 5\nx1 a b y amp\n.subckt amp p n out\na1 %vd(p, n) out g\n.model g gain(gain=4)\n.ends amp\n.op\n.end";
    for group in ["%vd (p n)", "%vd(p, n)", "%vd p n"] {
        check(
            &simulate(&deck.replace("%vd(p, n)", group)),
            "v(y)",
            &[-12.],
            1e-12,
        );
    }
    for group in ["%vd(p,n", "%vd(p,,n)", "%vd((p n))"] {
        assert!(run(&deck.replace("%vd(p, n)", group), &AtomicBool::new(false)).is_err());
    }
}

#[test]
fn conductance_switches_use_output_voltage_and_both_control_polarities() {
    let p = simulate(
        "switches
v1 ctrl 0 0
v2 a b 2
vb b 0 1
v3 c 0 1
a1 ctrl %gd(a b) sw
a2 %g ctrl c 0 ps
.model sw aswitch(r_off=100 r_on=1 limit=true)
.model ps pswitch(cntl_on=0 cntl_off=1 r_off=100 r_on=1 r_cntl_in=1000)
.dc v1 0 1 .25
.end",
    );
    check(
        &p,
        "i(v1)",
        &[0., -0.00025, -0.0005, -0.00075, -0.001],
        1e-12,
    );
    for (i, &x) in p.x.iter().enumerate() {
        assert!((trace(&p, "i(v2)")[i] + 2. * 100f64.powf(x - 1.)).abs() < 1e-9);
        assert!((trace(&p, "i(v3)")[i] + 100f64.powf(-x * x * (3. - 2. * x))).abs() < 1e-9);
    }
}

#[test]
fn zener_breakdown_dc_and_ac() {
    let p=simulate("zener\nv1 p 0 -9\na1 (p 0) zn\n.model zn zener(v_breakdown=9 limit_switch=true)\n.dc v1 -9 0 3\n.end");
    check(&p, "i(v1)", &[0.020001, 6e-6 / 9., 3e-6 / 9., 0.], 3e-12);
    let p=simulate("zener\nv1 p 0 -9 ac 1\na1 %gd(p,0) zn\n.model zn zener(v_breakdown=9)\n.ac lin 1 1 1\n.end");
    check(&p, "i(v1)", &[1. + 1e-6 / 9.], 1e-10);
}
#[test]
fn meters_follow_zero_volt_sensors_and_parallel_windings() {
    let p = simulate(
        "meters
v1 a b 0
r1 a 0 1k
c1 a 0 1u
c2 b 0 2u
l1 n 0 2m
l2 n z 2m
r2 z 0 1k
a1 a cap capmeter
a2 n ind indmeter
.model capmeter cmeter(gain=1e6)
.model indmeter lmeter(gain=1e3)
.op
.end",
    );
    check(&p, "v(cap)", &[3.], 1e-12);
    check(&p, "v(ind)", &[1.], 1e-12);
}

#[test]
fn driver_limits_both_directions_and_charges_the_active_supply() {
    let p = simulate(
        "driver
v1 in 0 0
vp high 0 5
vn low 0 -5
a1 in high low out driver
.model driver ilimit(i_limit_source=2m i_limit_sink=1m)
r1 out 0 1k
.dc v1 -3 3 3
.end",
    );
    check(&p, "v(out)", &[-1., 0., 2.], 1e-9);
    check(&p, "i(vp)", &[0., 0., -0.002], 1e-10);
    check(&p, "i(vn)", &[0.001, 0., 0.], 1e-10);
}
#[test]
fn magnetic_circuit_matches_inductance_magnitude_and_ngspice47_phase() {
    let p = simulate(
        "linear core
v1 in 0 ac 1
r1 in out 10
a1 out 0 flux 0 winding
a2 flux 0 bh
.model winding lcouple(num_turns=10)
.model bh core(h_array=[-1 1] b_array=[-1 1] area=1m length=1)
.ac lin 1 100 100
.end",
    );
    let z = std::f64::consts::TAU * 100. * 0.1;
    check(&p, "v(out)", &[z / z.hypot(10.)], 1e-9);
    check(&p, "phase(v(out))", &[-(10. / z).atan().to_degrees()], 1e-8);
}

#[test]
fn previous_analog_steps_and_initial_history() {
    let (plots, _) = run(
        r#"astate
v1 in 0 dc 1 ac 2 pwl(0 1 1n 3 2n 0 5n 3)
a0 in y0 s0
a1 in y1 s1
a2 in y2 s2
a3 in y3 s3
.model s0 astate(astate_no=0)
.model s1 astate
.model s2 astate(astate_no=2)
.model s3 astate(astate_no=3)
.tran .2n 5n
.ac lin 3 1 100
.end"#,
        &AtomicBool::new(false),
    )
    .unwrap();
    let x = trace(&plots[0], "v(in)");
    for n in 0..=3 {
        let name = format!("v(y{n})");
        let y = trace(&plots[0], &name);
        assert_eq!(y[0], x[0]);
        for j in 1..y.len() {
            let expected = if j >= n { x[j - n] } else { 0. };
            assert!((y[j] - expected).abs() < 1e-12);
        }
        check(&plots[1], &name, &[0.; 3], 1e-12);
    }
}
#[test]
fn complex_table_interpolates_phasors() {
    let (plots, _) = run(
        r#"ac transfer
vin in 0 dc 2 ac 1
a1 in out h
a2 in y h2
a3 in %i(z) h3
r3 z 0 10
.model h xfer(table=[1 0 0 3 6.02059991 90 5 0 180])
.model h2 xfer(r_i=1 table=[1 -8 1 -2 3 -2 2 0 5 -3 0 1] span=4 offset=2)
.model h3 xfer(rad=true db=false table=[0 1 1.57079632679 2 2 0])
.op
.ac lin 7 .5 6.5
.end"#,
        &AtomicBool::new(false),
    )
    .unwrap();
    check(&plots[0], "v(out)", &[2.], 1e-12);
    check(
        &plots[1],
        "v(out)",
        &[
            1.,
            0.9013878188,
            1.520690632,
            1.520690632,
            0.9013878188,
            1.,
            1.,
        ],
        1e-8,
    );
    check(
        &plots[1],
        "phase(v(out))",
        &[
            0.,
            33.69006752,
            80.53767779,
            99.46232221,
            146.30993248,
            180.,
            180.,
        ],
        1e-7,
    );
    check(
        &plots[1],
        "v(z)",
        &[9.0138781887, 15.20690632, 20., 20., 20., 20., 20.],
        1e-7,
    );
    check(
        &plots[1],
        "v(y)",
        &[
            5f64.sqrt(),
            3.8125f64.sqrt(),
            3.3125f64.sqrt(),
            2.3125f64.sqrt(),
            0.8125f64.sqrt(),
            1.,
            1.,
        ],
        1e-10,
    );
}
#[test]
fn complex_table_sensor_and_differential_ac_ports() {
    let deck = r#"transfer sensing
vin in 0 dc 2 ac 1
vref val 0 dc .5 ac 0.5
r1 in is 1k
a1 %i(is) %vd(out val) h
a2 %vd(out val) %id(p n) h
rp p 0 2k
rn n 0 1k
.model h xfer(table=[1 0 2 3 4 0] r_i=true)
.ac lin 3 1 3
.end"#;
    for s in [
        deck.to_string(),
        deck.replace(".ac", ".options pivtol=1e-13\n.ac"),
    ] {
        let p = simulate(&s);
        check(&p, "v(p)", &[8., 10., 32.], 1e-10);
        check(&p, "v(n)", &[4., 5., 16.], 1e-10);
        check(&p, "phase(v(n))", &[180., 53.1301023542, 0.], 1e-8);
    }
}
#[test]
fn differential_gate_boundaries_and_reversed_intervals() {
    let p = simulate(
        r#"Analog gates
va a 0 ac 1
vb b 0 1
a1 [a 0 b 0] y1 0 ma
a2 [a 0 b 0] y2 0 mb
a3 [a 0 b 0] y3 0 mc
a4 [a 0 b 0] y4 0 md
.model ma multi_input_pwl(x=[0 1 2] y=[1 4 6])
.model mb multi_input_pwl(x=[0 1 2] y=[1 4 6] model="nand")
.model mc multi_input_pwl(x=[0 1 2] y=[1 4 6] model="or")
.model md multi_input_pwl(x=[0 1 2] y=[1 4 6] model="nor")
.dc va -.5 2.5 .5
.end"#,
    );
    check(&p, "v(y1)", &[1., 1., 2.5, 4., 4., 4., 4.], 1e-12);
    check(&p, "v(y2)", &[6., 6., 4., 4., 4., 4., 4.], 1e-12);
    check(&p, "v(y3)", &[4., 4., 4., 4., 5., 6., 6.], 1e-12);
    check(&p, "v(y4)", &[4., 4., 4., 4., 1., 1., 1.], 1e-12);
}
#[test]
fn equal_order_feedthrough_slew_reversal_and_limited_derivative() {
    let p = simulate(
        r#"Controller
vin in 0 dc .25 ac 1 pwl(0 .25 1m 1.25 2m -.2 3m 1)
a1 in out main
a2 in y hp
a3 in d diff
a4 in z slewer
.model main s_xfer(in_offset=.3 gain=1.8 num_coeff=[1 0.2 0.9] den_coeff=[4 .5 1] int_ic=[.7 .9] denormalized_freq=1200)
.model hp s_xfer(gain=1.4 num_coeff=[1 0] den_coeff=[2 1] denormalized_freq=1200)
.model diff d_dt(gain=.001 out_offset=.1 out_lower_limit=-1.4 out_upper_limit=1.1 limit_range=.1)
.model slewer slew(rise_slope=150 fall_slope=300)
.tran 1u 3m
.end"#,
    );
    // ngspice 47, including a non-unit leading denominator coefficient.
    for (i, out, y, d, z) in [
        (0, 0.83254375, 0.175, 0., 0.25),
        (502, 1.07235403081212, 0.43008234966027, 1.075, 0.324292),
        (1501, 1.205088704735, 0.03138597570549, -1.34375, 0.473725),
        (3013, 1.6848663255, 0.400290855901, 1.1, 0.3274),
    ] {
        for (name, expected) in [("v(out)", out), ("v(y)", y), ("v(d)", d), ("v(z)", z)] {
            assert!(
                (trace(&p, name)[i] - expected).abs() < 1e-8,
                "{name} at {i}"
            );
        }
    }
    let op = simulate(
        r#"Zero order gain
vin x 0 dc 2 ac 3
a1 x y fx
.model fx s_xfer(num_coeff=[4] den_coeff=[2 1] int_ic=[.1 .2] gain=3 in_offset=1)
r1 y 0 1k
.op
.end"#,
    );
    check(&op, "v(y)", &[0.4], 1e-12);
}
#[test]
fn malformed_transfer_tables_fail() {
    for model in [
        "xfer(table=[1 1 0 2])",
        "xfer(table=[1 0 0] offset=2)",
        "xfer(table=[2 0 1 1 0 1])",
        "xfer(table=[1 1e6 0])",
        "xfer(file=empty)",
        "s_xfer(num_coeff=[1] den_coeff=[1 2 1] int_ic=[1])",
    ] {
        let deck = format!("bad table\nv1 i 0 1\na1 i o block\n.model block {model}\n.op");
        assert!(run(&deck, &AtomicBool::new(false)).is_err(), "{model}");
    }
}

#[test]
fn two_port_microstrip_and_attenuation_match_ngspice47() {
    let deck = "Two-port RF line
v1 src 0 1 ac 1
r1 src a 50
r2 b 0 1000.1
a1 %hd(a 0) %hd(b 0) %vd(a 0) %vd(b 0) line
.model line mlin(l=.01 tand=.001)
.ac lin 1 1g 1g
.end";
    let ac = simulate(deck);
    check(&ac, "v(b)", &[0.943672113934], 1e-9);
    check(&ac, "phase(v(b))", &[-31.245917648], 1e-7);
    let op = simulate(&deck.replace(".ac lin 1 1g 1g", ".op"));
    check(&op, "v(b)", &[0.952385487096], 1e-10);
    check(&op, "i(a1#i1)", &[0.000952290258], 1e-11);
    let ac = simulate(&deck.replace("mlin(l=.01 tand=.001)", "tline(l=.03 z=50 a=8)"));
    check(&ac, "v(b)", &[0.939318268336], 1e-9);
    check(&ac, "phase(v(b))", &[-36.0249222814], 1e-7);
    for invalid in [
        "mlin(model=1)",
        "mlin(disp=7)",
        "mlin(h=0)",
        "tline(z=-2)",
        "tline(l=0)",
    ] {
        assert!(
            run(
                &deck.replace("mlin(l=.01 tand=.001)", invalid),
                &AtomicBool::new(false)
            )
            .is_err(),
            "{invalid}"
        );
    }
}

#[test]
fn coupled_microstrip_and_ideal_crosstalk_match_ngspice47() {
    let deck = "Four matched ports
v1 src 0 ac 1
r1 src p1 50
r2 p2 0 50
r3 p3 0 50
r4 p4 0 50
a1 %hd(p1 0) %hd(p2 0) %hd(p3 0) %hd(p4 0) %vd(p1 0) %vd(p2 0) %vd(p3 0) %vd(p4 0) line
.model line cpmlin(l=.02 s=.0003 tand=.001)
.ac lin 3 .2g 4.2g
.end";
    let ac = simulate(deck);
    check(
        &ac,
        "v(p3)",
        &[0.005126810779, 0.06985487866, 0.127172569026],
        1e-9,
    );
    check(
        &ac,
        "phase(v(p3))",
        &[-98.901148697, 140.249218858, 16.370636395],
        1e-7,
    );
    let ac = simulate(&deck.replace(
        "cpmlin(l=.02 s=.0003 tand=.001)",
        "cpline(l=.025 ze=84.48 zo=53.99 ere=3.34 ero=2.829)",
    ));
    check(
        &ac,
        "v(p3)",
        &[0.010284320353, 0.035493264934, 0.093308794581],
        1e-9,
    );
    check(
        &ac,
        "v(p4)",
        &[0.022612201142, 0.088954709302, 0.088043398683],
        1e-9,
    );
}

#[test]
fn coupled_line_flight_time_and_reflection() {
    let p = simulate(
        "Pulse through coupled lines
v1 src 0 pulse(0 1 1n 10p 10p 980p)
r1 src p1 .1
r2 p2 0 50
r3 p3 0 50
r4 p4 0 50
a1 %hd(p1 0) %hd(p2 0) %hd(p3 0) %hd(p4 0) %vd(p1 0) %vd(p2 0) %vd(p3 0) %vd(p4 0) line
.model line cpline(l=.1 ze=100 zo=50)
.tran 10p 5n
.end",
    );
    let out = trace(&p, "v(p2)");
    for (t, v) in [
        (1.3e-9, 0.),
        (1.5e-9, 0.808369),
        (2.1e-9, 0.9529353),
        (2.5e-9, 0.1445663),
    ] {
        let i = p.x.partition_point(|&x| x < t);
        assert!((out[i] - v).abs() < 1e-6, "at {t} got {}", out[i]);
    }
}

#[test]
fn coupled_microstrip_scattering_ports_have_finite_impedance() {
    let p = simulate(
        "Four terminated ports
v1 p1 0 dc 0 ac 1 portnum 1 z0 50
v2 p2 0 dc 0 ac 1 portnum 2 z0 50
v3 p3 0 dc 0 ac 1 portnum 3 z0 50
v4 p4 0 dc 0 ac 1 portnum 4 z0 50
a1 %hd(p1 0) %hd(p2 0) %hd(p3 0) %hd(p4 0) %vd(p1 0) %vd(p2 0) %vd(p3 0) %vd(p4 0) line
.model line cpmlin(l=.02 s=.0003 tand=.001)
.sp lin 1 .2g .2g
.end",
    );
    check(&p, "s_3_1", &[0.010253621558], 1e-9);
    check(&p, "phase(s_3_1)", &[-98.901148697], 1e-7);
}
#[test]
fn single_microstrip_selectors_at_10_2_ghz() {
    // ngspice 47, magnitude and phase from the loaded port.
    for (model, disp, mag, phase) in [
        (0, 0, 0.9469249408521, 33.62685716053),
        (0, 1, 0.9369829886575, 34.79507712119),
        (0, 2, 0.9373737429977, 33.85013606170),
        (0, 3, 0.9554371272837, 30.89281813604),
        (0, 4, 0.9323487751800, 32.76250957461),
        (0, 5, 0.9238633198690, 42.24387430823),
        (0, 6, 0.9578004335497, 35.91994272222),
        (2, 0, 0.9468354133931, 31.17351902245),
        (2, 1, 0.9384892402374, 32.63008351127),
        (2, 2, 0.9389820811657, 31.27821410047),
        (2, 3, 0.9536807566784, 28.94193250810),
        (2, 4, 0.9347052479886, 30.34051891713),
        (2, 5, 0.9275375294545, 39.22973349205),
        (2, 6, 0.9575680293360, 33.09036940803),
        (3, 0, 0.9409007226999, 28.30341433534),
        (3, 1, 0.9338872840479, 30.15123796886),
        (3, 2, 0.9351205014448, 28.25442781779),
        (3, 3, 0.9466691328059, 26.13758485175),
        (3, 4, 0.9325986268810, 26.91527491563),
        (3, 5, 0.9235706682731, 35.66286646913),
        (3, 6, 0.9514956447016, 29.08097159102),
    ] {
        let p=simulate(&format!("* MLIN test
V1 1 0 AC 1 DC 1
R1 in 1 50.0
R2 out 0 1000.1
A1 %hd(in 0) %hd(out 0) %vd(in 0) %vd(out 0) MLIN1
.MODEL MLIN1 MLIN(w=1e-3 l=10e-3 er=9.8 h=1e-3 t=35e-6 tand=1e-3 rho=0.022e-6 d=0.15e-6 model={model} disp={disp})
.ac lin 1 10.2g 10.2g
.end"));
        check(&p, "v(out)", &[mag], 1e-9);
        check(&p, "phase(v(out))", &[phase], 1e-7);
    }
}
#[test]
fn coupled_microstrip_selectors_at_10_2_ghz() {
    // ngspice 47, magnitude and phase from the loaded port.
    for (model, disp, mag, phase) in [
        (0, 0, 0.3068354917993, 6.29077716593),
        (0, 4, 0.3636728377260, -25.14483330235),
        (1, 0, 0.2889795082483, 5.97494591338),
        (1, 4, 0.3123122444599, -23.55032874374),
    ] {
        let p=simulate(&format!("* Coupled lines SP
V1 source 0 ac 1
R1 source p1 50
R2 p2 0 50
R3 p3 0 50
R4 p4 0 50
A1 %hd(p1 0) %hd(p2 0) %hd(p3 0) %hd(p4 0) %vd(p1 0) %vd(p2 0) %vd(p3 0) %vd(p4 0) CPMLIN1
.MODEL CPMLIN1 CPMLIN(w=1e-3 l=20e-3 s=0.3e-3 er=9.8 h=1e-3 t=35e-6 tand=1e-3 rho=0.022e-6 d=0.15e-6 model={model} disp={disp})
.ac lin 1 10.2g 10.2g
.end"));
        check(&p, "v(p3)", &[mag], 1e-9);
        check(&p, "phase(v(p3))", &[phase], 1e-7);
    }
}
