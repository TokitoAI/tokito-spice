//! Excess-phase transport in distortion analysis.
//!
//! ngspice carries a third base-emitter variable `vbed(t) = vbe(t - td)` for a
//! transistor with `PTF`, where `td = PTF * TF` uses the nominal transit time.
//! It enters the collector current only through the forward junction current
//! in the transport numerator:
//!
//! ```text
//!   ic = (cbe(vbed) - cbc(vbc)) / qb(vbe, vbc) - cbc/BR - cbcn(vbc)
//! ```
//!
//! The base charge `qb` (with its Early and knee terms), the reverse current,
//! the base current and every charge keep the undelayed `vbe` and `vbc`. The
//! analysis already rotates the whole small-signal gain `d ic / d vbe` (see
//! `super::stamp`); upstream's Taylor kernels delay each harmonic of `vbe` by
//! its own angular frequency times `td`, second-order products included.
//!
//! The ordinary equations carry no delay, so the forcing sampled from them
//! needs one correction current per delayed transistor. It is evaluated on the
//! waveform delayed in time, which the caller builds by moving every tone
//! angle back by that tone's `omega * td`:
//!
//! ```text
//!   dic = (cbe(vbed) - cbe(vbe)) / qb(vbe, vbc) + spill * (vbed - vbe)
//! ```
//!
//! The first term is upstream's `vbed` dependence. `spill` is the part of the
//! small-signal gain that the numerator derivative `gbe / qb` does not carry
//! (the `qb` slope). It is linear in the waveform, so it only enters the
//! fundamental, where it makes the sampled forcing agree with the rotated
//! small-signal matrix; every nonlinear product ignores it.
use super::super::{build, junction_current, vars, Bjt, Kind, D, EXP_MAX};
use super::delay;
use crate::Device;

/// A transistor whose forward transport is delayed, prepared once per analysis.
pub(crate) struct Delayed {
    td: f64,
    model: Bjt,
    collector: usize,
    base: usize,
    emitter: usize,
    /// Small-signal gain at the bias beyond `gbe / qb`.
    spill: f64,
}

/// Every transistor with a nonzero delay, in circuit order. Transistors with
/// zero excess phase are not listed, so they cost nothing per sample.
pub(crate) fn prepare(
    devices: &[Device],
    bias: &[f64],
    temp: f64,
    nominal: f64,
) -> Result<Vec<Delayed>, String> {
    let mut out = Vec::new();
    for d in devices.iter().filter(|d| d.name.starts_with('q')) {
        let td = delay(d);
        if td == 0. {
            continue;
        }
        if !td.is_finite() {
            return Err(format!("{}: excess phase delay is not finite", d.name));
        }
        let Kind::Bjt(mut m) = build(d, temp, nominal)?.kind else {
            continue;
        };
        m.phase = None;
        let volts: Vec<f64> = d.nodes.iter().map(|&n| bias[n]).collect();
        // The gain the small-signal matrix delays: d ic / d vbe at fixed vbc.
        let gain = -m.eval(&vars(&volts), 1., false, true).i[m.ci].g[m.ei];
        let vbe = m.ty * (volts[m.bi] - volts[m.ei]);
        let vbc = m.ty * (volts[m.bi] - volts[m.ci]);
        let forward = junction_current(D::var(vbe, 0), m.isbe, m.vt * m.tnf);
        let reverse = junction_current(D::c(vbc), m.isbc, m.vt * m.tnr);
        let qb = m
            .base_charge(D::c(vbe), D::c(vbc), D::c(forward.v), reverse)
            .v;
        out.push(Delayed {
            td,
            collector: d.nodes[m.ci],
            base: d.nodes[m.bi],
            emitter: d.nodes[m.ei],
            spill: gain - m.m * forward.g[0] / qb,
            model: m,
        });
    }
    Ok(out)
}

/// Add the delayed-transport correction to the node currents `f`. `now` is the
/// waveform sample and `late(td)` the same sample with every tone angle moved
/// back by `omega * td`; it runs once per distinct delay.
pub(crate) fn load(
    delayed: &[Delayed],
    now: &[f64],
    late: impl Fn(f64) -> Vec<f64>,
    f: &mut [f64],
) {
    let mut seen: Vec<(f64, Vec<f64>)> = Vec::new();
    for t in delayed {
        let k = match seen.iter().position(|(td, _)| *td == t.td) {
            Some(k) => k,
            None => {
                seen.push((t.td, late(t.td)));
                seen.len() - 1
            }
        };
        let current = t.current(now, &seen[k].1);
        if t.collector != 0 {
            f[t.collector] += current;
        }
        if t.emitter != 0 {
            f[t.emitter] -= current;
        }
    }
}

impl Delayed {
    /// Collector current into the transistor beyond the undelayed equations.
    /// Exactly zero when the delayed and present `vbe` are the same number.
    fn current(&self, now: &[f64], late: &[f64]) -> f64 {
        let m = &self.model;
        let vbe = m.ty * (now[self.base] - now[self.emitter]);
        let vbc = m.ty * (now[self.base] - now[self.collector]);
        let vbed = m.ty * (late[self.base] - late[self.emitter]);
        let forward = junction_current(D::c(vbe), m.isbe, m.vt * m.tnf);
        let reverse = junction_current(D::c(vbc), m.isbc, m.vt * m.tnr);
        let qb = m.base_charge(D::c(vbe), D::c(vbc), forward, reverse).v;
        let step = junction_step(vbe, vbed, m.isbe, m.vt * m.tnf);
        m.ty * (m.m * step / qb + self.spill * (vbed - vbe))
    }
}

/// `junction_current(to) - junction_current(from)` without the cancellation of
/// two nearly equal currents: inside the exponential law the difference is
/// `is * exp(from / vtn) * expm1((to - from) / vtn)`.
fn junction_step(from: f64, to: f64, is: f64, vtn: f64) -> f64 {
    let direct = |v: f64| junction_current(D::c(v), is, vtn).v;
    if from.min(to) >= -3.0 * vtn && from.max(to) / vtn <= EXP_MAX {
        is * (from / vtn).exp() * ((to - from) / vtn).exp_m1()
    } else {
        direct(to) - direct(from)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    const NPN: &str = "excess phase npn
VCC vcc 0 12
Vin in 0 DC 0.7 AC 1 DISTOF1 0.05@TONES@
RB in b 1k
RC vcc c 2k
RE e 0 100
CE e 0 100u
Q1 c b e qn
.model qn NPN(IS=1e-15 BF=120 BR=4 VAF=80 VAR=20 IKF=0.05 IKR=0.02 TF=1n PTF=@PTF@ CJE=1p CJC=0.6p)
.disto dec 2 1meg 10meg@RATIO@
.end";

    // No CJC: ngspice-47 loads the collector-junction quadratic charge
    // coefficient of a PNP without the polarity factor of the emitter one.
    const PNP: &str = "excess phase pnp
VCC vcc 0 -12
Vin in 0 DC -0.7 AC 1 DISTOF1 0.05@TONES@
RB in b 1k
RC vcc c 2k
RE e 0 100
CE e 0 100u
Q1 c b e qp
.model qp PNP(IS=2e-15 BF=80 BR=3 VAF=60 VAR=15 IKF=0.04 IKR=0.02 TF=0.8n PTF=@PTF@ CJE=1p)
.disto dec 2 1meg 10meg@RATIO@
.end";

    fn deck(template: &str, ptf: &str, two_tone: bool) -> String {
        template
            .replace("@PTF@", ptf)
            .replace(
                "@TONES@",
                if two_tone { " 20 DISTOF2 0.03 -35" } else { "" },
            )
            .replace("@RATIO@", if two_tone { " 0.9" } else { "" })
    }

    fn run(deck: &str) -> Vec<crate::Plot> {
        crate::run(deck, &AtomicBool::new(false)).unwrap().0
    }

    fn trace<'a>(plot: &'a crate::Plot, name: &str) -> &'a [f64] {
        &plot.traces.iter().find(|t| t.name == name).unwrap().values
    }

    #[test]
    fn delayed_multiplier_matches_parallel_transistors() {
        for (kind, sign) in [("npn", ""), ("pnp", "-")] {
            let single = format!(
                "parallel devices
vc c 0 {sign}3
vb b 0 {sign}.65 distof1 .002
q1 c b 0 q m=2
.model q {kind}(is=1e-15 tf=1n ptf=60)
.disto lin 1 50meg 50meg
.end"
            );
            let parallel = single.replace(" m=2", "\nq2 c b 0 q");
            let a = run(&single);
            let b = run(&parallel);
            assert_eq!((a.len(), b.len()), (2, 2));
            for (x, y) in a.iter().zip(&b) {
                for key in ["i(vc)", "phase(i(vc))"] {
                    let (v, w) = (trace(x, key)[0], trace(y, key)[0]);
                    assert!((v - w).abs() < 1e-6 * w.abs(), "{kind} {key}: {v} vs {w}");
                }
            }
        }
    }

    /// ngspice 47 `v(c)` magnitude and phase (degrees) at 1, 3.16 and 10 MHz
    /// for each distortion plot.
    fn verify(deck: &str, expected: &[[(f64, f64); 3]]) {
        let plots = run(deck);
        assert_eq!(plots.len(), expected.len());
        for (plot, rows) in plots.iter().zip(expected) {
            let (mag, phase) = (trace(plot, "v(c)"), trace(plot, "phase(v(c))"));
            assert_eq!((mag.len(), phase.len()), (3, 3));
            for (k, &(m, p)) in rows.iter().enumerate() {
                let turn = (phase[k] - p + 180.).rem_euclid(360.) - 180.;
                assert!(
                    (mag[k] - m).abs() <= 3e-3 * m && turn.abs() <= 0.25,
                    "{} point {k}: {} {}, expected {m} {p}",
                    plot.name,
                    mag[k],
                    phase[k]
                );
            }
        }
    }

    #[test]
    fn npn_excess_phase_harmonics() {
        verify(
            &deck(NPN, "60", false),
            &[
                // 2nd harmonic
                [
                    (0.3377698501, 159.92078),
                    (0.2769531609, 120.04144),
                    (0.0923515108, 41.294131),
                ],
                // 3rd harmonic
                [
                    (0.08003482096, 118.95967),
                    (0.07247808228, 13.988094),
                    (0.02164127846, -142.76933),
                ],
            ],
        );
    }

    #[test]
    fn pnp_excess_phase_harmonics() {
        verify(
            &deck(PNP, "45", false),
            &[
                // 2nd harmonic
                [
                    (0.3786754813, -13.572636),
                    (0.3437910504, -41.722911),
                    (0.1764680774, -108.71367),
                ],
                // 3rd harmonic
                [
                    (0.06265744085, 133.3974),
                    (0.06900347766, 49.837982),
                    (0.04172636194, -93.31121),
                ],
            ],
        );
    }

    #[test]
    fn npn_excess_phase_intermodulation() {
        verify(
            &deck(NPN, "60", true),
            &[
                // IM: f1+f2
                [
                    (0.4062803719, 145.91195),
                    (0.3730373133, 125.28564),
                    (0.217565102, 77.061568),
                ],
                // IM: f1-f2
                [
                    (0.4122966183, -125.99971),
                    (0.3895195934, -147.27933),
                    (0.2356780436, 160.93838),
                ],
                // IM: 2f1-f2
                [
                    (0.139548658, -127.75538),
                    (0.1275004258, 150.86119),
                    (0.06187824621, 8.3270554),
                ],
            ],
        );
    }

    #[test]
    fn pnp_excess_phase_intermodulation() {
        verify(
            &deck(PNP, "45", true),
            &[
                // IM: f1+f2
                [
                    (0.4549067523, -27.897873),
                    (0.4368695716, -42.221547),
                    (0.3243481976, -80.763911),
                ],
                // IM: f1-f2
                [
                    (0.4579821911, 54.329948),
                    (0.4459518182, 39.784482),
                    (0.3404015208, -0.29709542),
                ],
                // IM: 2f1-f2
                [
                    (0.108398033, -122.34274),
                    (0.1105877933, 174.00769),
                    (0.09043355454, 47.919454),
                ],
            ],
        );
    }

    #[test]
    fn npn_without_excess_phase_harmonics() {
        verify(
            &deck(NPN, "0", false),
            &[
                // 2nd harmonic
                [
                    (0.3380942542, 160.67406),
                    (0.2791377717, 122.22687),
                    (0.09509356662, 46.271995),
                ],
                // 3rd harmonic
                [
                    (0.08034742418, 120.11331),
                    (0.07426331163, 17.387616),
                    (0.02305283251, -134.98964),
                ],
            ],
        );
    }

    #[test]
    fn pnp_without_excess_phase_harmonics() {
        verify(
            &deck(PNP, "0", false),
            &[
                // 2nd harmonic
                [
                    (0.3786615172, -13.111798),
                    (0.3436690325, -40.263065),
                    (0.175942974, -104.04805),
                ],
                // 3rd harmonic
                [
                    (0.06263175985, 134.10149),
                    (0.06884565202, 51.980448),
                    (0.04146332279, -86.695309),
                ],
            ],
        );
    }

    #[test]
    fn npn_without_excess_phase_intermodulation() {
        verify(
            &deck(NPN, "0", true),
            &[
                // IM: f1+f2
                [
                    (0.4066337015, 146.62834),
                    (0.3745367881, 126.75311),
                    (0.221518062, 80.129998),
                ],
                // IM: f1-f2
                [
                    (0.4124202568, -125.96185),
                    (0.3904797082, -146.4532),
                    (0.2396045842, 163.50689),
                ],
                // IM: 2f1-f2
                [
                    (0.1397475838, -127.33983),
                    (0.1292782176, 152.79991),
                    (0.06510977249, 13.484877),
                ],
            ],
        );
    }

    #[test]
    fn pnp_without_excess_phase_intermodulation() {
        verify(
            &deck(PNP, "0", true),
            &[
                // IM: f1+f2
                [
                    (0.4548915932, -27.460087),
                    (0.4368020996, -41.284816),
                    (0.3240119452, -78.236992),
                ],
                // IM: f1-f2
                [
                    (0.4579803523, 54.352987),
                    (0.4459235456, 40.30598),
                    (0.3401351639, 1.8111204),
                ],
                // IM: 2f1-f2
                [
                    (0.1083891408, -122.0823),
                    (0.1104529476, 175.26225),
                    (0.09000636426, 52.135004),
                ],
            ],
        );
    }

    #[test]
    fn zero_excess_phase_takes_the_plain_path() {
        for template in [NPN, PNP] {
            for two_tone in [false, true] {
                let zero = deck(template, "0", two_tone);
                let absent = zero.replace(" PTF=0", "");
                assert_ne!(zero, absent);
                for (a, b) in run(&zero).iter().zip(&run(&absent)) {
                    for (x, y) in a.traces.iter().zip(&b.traces) {
                        assert_eq!(x.values, y.values, "{} {}", a.name, x.name);
                    }
                }
            }
        }
    }

    fn transistor(ptf: &str) -> (crate::Circuit, Vec<f64>) {
        let deck = format!("phase\nvc c 0 2\nvb b 0 0.9\nve e 0 0.2\nq1 c b e q\n.model q npn(is=1e-15 bf=100 tf=1n ptf={ptf})\n.op\n.end");
        let cancel = AtomicBool::new(false);
        let mut budget = crate::new_budget(&cancel);
        let text = crate::expand::expand(&deck, &mut budget, None).unwrap();
        let mut c = crate::parse::parse(&text, crate::Limits::Bounded).unwrap();
        c.allocate_internal_nodes().unwrap();
        let mut x = vec![0.; c.size()];
        x[c.node("c").unwrap()] = 2.;
        x[c.node("b").unwrap()] = 0.9;
        x[c.node("e").unwrap()] = 0.2;
        (c, x)
    }

    #[test]
    fn only_a_transistor_with_a_delay_is_corrected() {
        let (plain, x) = transistor("0");
        assert!(prepare(&plain.devices, &x, plain.temp, 27.)
            .unwrap()
            .is_empty());

        let (c, x) = transistor("30");
        let delayed = prepare(&c.devices, &x, c.temp, 27.).unwrap();
        assert_eq!(delayed.len(), 1);
        let t = &delayed[0];
        // Without base-charge terms the whole gain is the numerator slope.
        assert!(t.spill.abs() < 1e-9, "{}", t.spill);

        // No change of the delayed voltage, no current, and no rounding residue.
        assert_eq!(t.current(&x, &x), 0.);
        let mut f = vec![0.; x.len()];
        load(&delayed, &x, |_| x.clone(), &mut f);
        assert!(f.iter().all(|&v| v == 0.));

        // A later, larger Vbe adds exactly the junction law's increment
        // to the collector and takes it from the emitter.
        let base = c.node("b").unwrap();
        let mut late = x.clone();
        late[base] += 1e-3;
        let m = &t.model;
        let law = |v: f64| junction_current(D::c(v), m.isbe, m.vt * m.tnf).v;
        let emitter = c.node("e").unwrap();
        let want = law(late[base] - late[emitter]) - law(x[base] - x[emitter]);
        let got = t.current(&x, &late);
        assert!(
            want > 0. && (got - want).abs() <= 1e-9 * want,
            "{got} {want}"
        );
        let mut f = vec![0.; x.len()];
        load(&delayed, &x, |_| late.clone(), &mut f);
        assert_eq!(f[t.collector], got);
        assert_eq!(f[t.emitter], -got);
        assert_eq!(f.iter().filter(|&&v| v != 0.).count(), 2);
    }

    #[test]
    fn junction_step_is_the_exact_difference() {
        let (is, vtn) = (1e-15, 0.0259);
        let law = |v: f64| junction_current(D::c(v), is, vtn).v;
        assert_eq!(junction_step(0.65, 0.65, is, vtn), 0.);
        assert_eq!(junction_step(-1., -1., is, vtn), 0.);
        let step = junction_step(0.6, 0.6003, is, vtn);
        assert!((step - (law(0.6003) - law(0.6))).abs() <= 1e-9 * step);
        // A step far below the rounding of the current itself keeps its slope.
        let to = 0.6 + 1e-12;
        let tiny = junction_step(0.6, to, is, vtn);
        let slope = is * (0.6_f64 / vtn).exp() / vtn * (to - 0.6);
        assert!((tiny - slope).abs() <= 1e-9 * slope, "{tiny} {slope}");
        // Reverse tail and the linear continuation use the junction law itself.
        for (from, to) in [(-1., 0.6), (-1., -2.), (5., 5.1)] {
            assert_eq!(junction_step(from, to, is, vtn), law(to) - law(from));
        }
    }
}
