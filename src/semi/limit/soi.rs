//! Voltage initialization and limiting for unheated BSIM3SOI FD and PD,
//! following the load functions of ngspice 47.
use super::{Device, Held, Phase};
use crate::semi::soi::Iteration;

const NODE_STEP: f64 = 3.;
const FILM_STEP: f64 = 0.2;

fn near(new: f64, old: f64, step: f64, limited: &mut bool) -> f64 {
    let change = new - old;
    if change.abs() > step {
        *limited = true;
        old + step.copysign(change)
    } else {
        new
    }
}

fn off(model: Iteration, d: &Device) -> bool {
    model.sleeps && d.params.get("off").is_some_and(|&value| value != 0.)
}

/// Initial voltages for a transient that skips the operating point.
pub(super) fn initial(model: Iteration, d: &Device, mut at: Vec<f64>) -> Vec<f64> {
    let source = at[2];
    if off(model, d) {
        at[..4].fill(source);
        if let Some(pin) = model.film {
            at[pin] = source;
        }
    } else {
        for (pin, name) in [(0, "icvds"), (1, "icvgs")]
            .into_iter()
            .chain(model.film.map(|pin| (pin, "icvbs")))
        {
            if let Some(value) = d.params.get(name) {
                at[pin] = source + value;
            }
        }
    }
    at
}

/// Set the expansion point and keep the raw node voltages used as the next
/// limiter's reference. Junction initialization sets relative biases while
/// ngspice records zero for the absolute node voltages.
pub(super) fn expansion(
    model: Iteration,
    d: &Device,
    x: &[f64],
    held: &mut Held,
    phase: Phase,
) -> Vec<f64> {
    let active_film = |vbs, vds: f64| {
        if model.sign * vds >= 0. {
            vbs
        } else {
            vbs - vds
        }
    };
    let source = x[2];
    let off = off(model, d);
    let mut at = x.to_vec();
    let mut limited = false;
    let starting = phase == Phase::Junction || (phase == Phase::Fix && off);
    if starting {
        let given = |name| d.params.get(name).copied().unwrap_or(0.);
        let [mut gate, drain, film] = if off {
            [0.; 3]
        } else {
            ["icvgs", "icvds", "icvbs"].map(given)
        };
        if !off && [gate, drain, film] == [0.; 3] {
            gate = model.gate;
        }
        at[0] = source + drain;
        at[1] = source + gate;
        at[3] = source;
        if let Some(pin) = model.film {
            at[pin] = source + film;
        }
    } else {
        // A retry reads accepted history for both prediction and limiting.
        // The last attempted load may belong to a rejected solution.
        let previous = match (phase, &held.points) {
            (Phase::Resume, [Some((last, _)), _]) => {
                at.copy_from_slice(last);
                None
            }
            (Phase::Predict(ratio), [Some((last, _)), Some((older, _))]) => {
                let ahead = |a: f64, b: f64| (1. + ratio) * a - ratio * b;
                // A start with `uic` records its biases but zero for the
                // absolute node voltages.
                let back = if held.cold[1] { 0. } else { older[3] };
                at[3] = ahead(last[3], back);
                at[2] = at[3] - ahead(last[3] - last[2], older[3] - older[2]);
                for pin in [Some(0), Some(1), model.film].into_iter().flatten() {
                    at[pin] = at[2] + ahead(last[pin] - last[2], older[pin] - older[2]);
                }
                model.film.map(|pin| {
                    (
                        at[pin] - at[2],
                        active_film(last[pin] - last[2], last[0] - last[2]),
                    )
                })
            }
            _ if held.at.len() == x.len() => {
                for pin in [0, 1, 2, 3] {
                    at[pin] = near(x[pin], held.at[pin], NODE_STEP, &mut limited);
                }
                model
                    .film
                    .map(|pin| (x[pin] - source, active_film(held.v[2], held.v[1])))
            }
            _ => None,
        };
        if let (Some(pin), Some((raw_vbs, old))) = (model.film, previous) {
            let vds = at[0] - at[2];
            let end = if model.sign * vds >= 0. { 2 } else { 0 };
            let raw = active_film(raw_vbs, vds);
            let kept = near(raw, old, FILM_STEP, &mut limited);
            // Preserve the original bits when the limiter leaves the local
            // bias where it was and the source node has not moved.
            if kept != at[pin] - at[end] {
                at[pin] = at[end] + kept;
            }
        }
    }
    held.v = [
        at[1] - at[2],
        at[0] - at[2],
        model.film.map_or(0., |pin| at[pin] - at[2]),
    ];
    held.at.clone_from(&at);
    if starting {
        held.at[..4].fill(0.);
    } else if phase == Phase::Resume {
        // The first step takes its biases from the start, which `ic` may have
        // changed, and its node voltages from the last iterate.
        held.at[..4].copy_from_slice(&x[..4]);
    }
    // ngspice reports a device as nonconverged if its limiter was active.
    // The circuit solver also checks the change in every unknown.
    held.limited = limited;
    at
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::semi::{build, Kind};

    fn device(level: u8, polarity: char, flags: &str, model: &str) -> (Device, Option<Iteration>) {
        let threshold = if polarity == 'p' { -0.4 } else { 0.4 };
        let lines = [
            format!("m1 d g s 0 mm w=4u l=0.25u {flags}"),
            format!(".model mm {polarity}mos(level={level} vth0={threshold} {model})"),
            ".op".into(),
        ];
        let c = crate::parse::parse(&lines, crate::Limits::Bounded).unwrap();
        let d = c.devices.into_iter().next().unwrap();
        let core = build(&d, 27., 27.).unwrap();
        let Kind::Soi(soi) = &core.kind else {
            panic!("expected SOI model");
        };
        (d, soi.iteration())
    }

    #[test]
    fn junction_bias_uses_the_signed_model_threshold() {
        for (level, polarity) in [(55, 'n'), (55, 'p'), (57, 'n'), (57, 'p')] {
            let (d, model) = device(level, polarity, "", "");
            let mut held = Held::default();
            let at = expansion(model.unwrap(), &d, &[0.; 5], &mut held, Phase::Junction);
            // type * (type * 0.1 + vth0) is 0.5 V for both signs of `vth0`.
            assert!((at[1] - 0.5).abs() < 1e-14, "{level}{polarity}: {at:?}");
            assert_eq!([at[0], at[2], at[3], at[4]], [0.; 4]);
            assert_eq!(held.at, [0.; 5]);
        }
        let (d, model) = device(57, 'p', "ic=-.4,-.2,.1", "");
        let at = expansion(
            model.unwrap(),
            &d,
            &[0.; 5],
            &mut Held::default(),
            Phase::Junction,
        );
        assert_eq!(at, [-0.4, -0.2, 0., 0., 0.1]);
        let bias = initial(model.unwrap(), &d, vec![0., 0., 1., 0.4, 0.]);
        assert_eq!(bias, [0.6, 0.8, 1., 0.4, 1.1]);
    }

    #[test]
    fn first_load_and_rejected_predictions_use_accepted_bias() {
        let (d, model) = device(57, 'p', "", "");
        let model = model.unwrap();
        let last = vec![0.8, 0.5, 1.1, 0.1, 0.85];
        let older = vec![0.5, 0.6, 1.2, -0.1, 1.35];
        let mut held = Held {
            points: [Some((last.clone(), [0.; 3])), Some((older, [0.; 3]))],
            ..Held::default()
        };

        // A rejected step left an unrelated expansion point and limited bias.
        let rejected = [11., 12., 13., 14., 15.];
        held.at = rejected.to_vec();
        held.v = [5., -8., 6.];
        held.limited = true;
        assert_eq!(
            expansion(model, &d, &rejected, &mut held, Phase::Resume),
            last
        );
        assert!(held.settled(&last, (1e-3, 1e-12)));

        let predicted = expansion(model, &d, &rejected, &mut held, Phase::Predict(1.));
        assert!((predicted[2] - 1.).abs() < 1e-14);
        assert!((predicted[1] - 0.4).abs() < 1e-14);
        assert!((predicted[0] - 1.1).abs() < 1e-14);
        assert!((predicted[4] - 0.65).abs() < 1e-14);
        assert!(!held.settled(&predicted, (1e-3, 1e-12)));

        let retry = expansion(model, &d, &rejected, &mut held, Phase::Predict(0.25));
        let mut restored = Held {
            points: held.points.clone(),
            ..Held::default()
        };
        assert_eq!(
            retry,
            expansion(model, &d, &last, &mut restored, Phase::Predict(0.25))
        );
        assert_eq!(held.at, restored.at);
        assert_eq!(held.limited, restored.limited);
    }

    #[test]
    fn the_reverse_film_uses_the_limited_channel_drop() {
        let (d, model) = device(57, 'n', "", "");
        let mut held = Held {
            at: vec![1., 1., 0., 0., 0.1],
            v: [1., 1., 0.1],
            ..Held::default()
        };
        let at = expansion(
            model.unwrap(),
            &d,
            &[-8., 9., 0., 0., -1.9],
            &mut held,
            Phase::Float,
        );
        assert_eq!(at[..4], [-2., 4., 0., 0.]);
        // Vbs(raw) = -1.9 and Vds(limited) = -2, so Vbd = 0.1.
        assert!((at[4] + 1.9).abs() < 1e-14);
        assert!(!held.settled(&at, (1e-3, 1e-12)));
    }

    /// Voltages of the nodes D G S E B that a load receives, then the D G S E
    /// reference and the physical `vgs vds vbs` that it stores, and whether it
    /// limits.
    type Load = (Phase, [f64; 5], [f64; 4], [f64; 3], bool);

    /// Loads of one device that ngspice 47 recorded in its state vector, for
    /// `vth0` of 0.4 V, or -0.4 V with the opposite voltages.
    struct Recorded {
        level: u8,
        polarity: char,
        flags: &'static str,
        /// Loads of an operating point, or of the first step with `uic`.
        first: &'static [Load],
        /// Loads after the first step was accepted, including a rejected step.
        then: &'static [Load],
    }

    #[rustfmt::skip]
    const RECORDED: &[Recorded] = &[
        // vd = -1.2 V, vg = -0.9 V and 2 kOhm at the source. With the gate at
        // +0.5 V the first load conducts nothing, so the source stays at zero.
        Recorded { level: 55, polarity: 'p', flags: "", then: &[], first: &[
            (Phase::Junction, [0., 0., 0., 0., 0.], [0., 0., 0., 0.], [0.5, 0., 0.], false),
            (Phase::Fix, [-1.2, -0.9, 0., 0., 0.], [-1.2, -0.9, 0., 0.], [-0.9, -1.2, 0.], false),
            (Phase::Fix, [-1.2, -0.9, -0.2062213, 0., 0.], [-1.2, -0.9, -0.2062213, 0.], [-0.6937787, -0.9937787, 0.2], true),
            (Phase::Fix, [-1.2, -0.9, -0.2228053, 0., 0.], [-1.2, -0.9, -0.2228053, 0.], [-0.6771947, -0.9771947, 0.2228053], false),
            (Phase::Float, [-1.2, -0.9, -0.22295, 0., 0.], [-1.2, -0.9, -0.22295, 0.], [-0.67705, -0.97705, 0.22295], false),
        ] },
        Recorded { level: 57, polarity: 'p', flags: "", then: &[], first: &[
            (Phase::Junction, [0., 0., 0., 0., 0.], [0., 0., 0., 0.], [0.5, 0., 0.], false),
            (Phase::Fix, [-1.2, -0.9, 0., 0., -0.5961252], [-1.2, -0.9, 0., 0.], [-0.9, -1.2, -0.2], true),
            (Phase::Fix, [-1.2, -0.9, -0.1736797, 0., -0.3238597], [-1.2, -0.9, -0.1736797, 0.], [-0.7263203, -1.0263203, -0.1501799], false),
        ] },
        // `off` holds a partially depleted device only.
        Recorded { level: 55, polarity: 'n', flags: "off", then: &[], first: &[
            (Phase::Junction, [0., 0., 0., 0., 0.], [0., 0., 0., 0.], [0.5, 0., 0.], false),
            (Phase::Fix, [1.2, 0.9, 0.4129739, 0., 0.], [1.2, 0.9, 0.4129739, 0.], [0.4870261, 0.7870261, -0.2], true),
            (Phase::Fix, [1.2, 0.9, 0.1691302, 0., 0.], [1.2, 0.9, 0.1691302, 0.], [0.7308698, 1.0308698, -0.1691302], false),
        ] },
        Recorded { level: 57, polarity: 'n', flags: "off", then: &[], first: &[
            (Phase::Junction, [0., 0., 0., 0., 0.], [0., 0., 0., 0.], [0., 0., 0.], false),
            (Phase::Fix, [1.2, 0.9, 0., 0., 0.5961252], [0., 0., 0., 0.], [0., 0., 0.], false),
            (Phase::Float, [1.2, 0.9, 0., 0., 0.5961252], [1.2, 0.9, 0., 0.], [0.9, 1.2, 0.2], true),
            (Phase::Float, [1.2, 0.9, 0.1736798, 0., 0.3238597], [1.2, 0.9, 0.1736798, 0.], [0.7263202, 1.0263202, 0.1501799], false),
        ] },
        // `uic` from nodes at 5 V that disagree with the biases on the card.
        Recorded { level: 55, polarity: 'p', flags: "ic=-.4,-.3,-.25", first: &[
            (Phase::Resume, [-5., 0., -1., -5., 0.], [-5., 0., -1., -5.], [-0.3, -0.4, -0.25], false),
            (Phase::Float, [-5., 0., -0.8120836, -5., 0.], [-5., 0., -0.8120836, -5.], [0.8120836, -4.1879164, -0.05], true),
            (Phase::Float, [-5., 0., -0.9391969, -5., 0.], [-5., 0., -0.9391969, -5.], [0.9391969, -4.0608031, 0.15], true),
            (Phase::Float, [-5., 0., -0.9391969, -5., 0.], [-5., 0., -0.9391969, -5.], [0.9391969, -4.0608031, 0.35], true),
            (Phase::Float, [-5., 0., -0.9391969, -5., 0.], [-5., 0., -0.9391969, -5.], [0.9391969, -4.0608031, 0.55], true),
            (Phase::Float, [-5., 0., -0.9391969, -5., 0.], [-5., 0., -0.9391969, -5.], [0.9391969, -4.0608031, 0.75], true),
            (Phase::Float, [-5., 0., -0.9391969, -5., 0.], [-5., 0., -0.9391969, -5.], [0.9391969, -4.0608031, 0.9391969], false),
        ], then: &[
            (Phase::Predict(1.), [-5., 0., -0.9391969, -5., 0.], [-13.6, -3.7, -5.8783938, -10.], [2.1783938, -7.7216062, 1.1391969], true),
            (Phase::Float, [-5., 0., -0.9391066, -5., 0.], [-10.6, -0.7, -2.8783938, -7.], [2.1783938, -7.7216062, 0.9391969], true),
            (Phase::Float, [-5., 0., -0.9391066, -5., 0.], [-7.6, 0., -0.9391066, -5.], [0.9391066, -6.6608934, 0.9391066], true),
            (Phase::Float, [-5., 0., -0.9391066, -5., 0.], [-5., 0., -0.9391066, -5.], [0.9391066, -4.0608934, 0.9391066], false),
            (Phase::Predict(0.0526512), [-5., 0., -0.9391066, -5., 0.], [-5.4528, -0.1948093, -1.1992513, -5.2632558], [1.004442, -4.2535487, 1.0018095], false),
            (Phase::Float, [-5., 0., -0.9391921, -5., 0.], [-5., 0., -0.9391921, -5.], [0.9391921, -4.0608079, 0.9391921], false),
        ] },
        Recorded { level: 57, polarity: 'n', flags: "ic=.4,.3,.25", first: &[
            (Phase::Resume, [5., 0., 1., 5., 0.], [5., 0., 1., 5.], [0.3, 0.4, 0.25], false),
            (Phase::Float, [5., 0., 0.9367094, 5., 0.8176024], [5., 0., 0.9367094, 5.], [-0.9367094, 4.0632906, 0.05], true),
            (Phase::Float, [5., 0., 0.9387409, 5., 0.639819], [5., 0., 0.9387409, 5.], [-0.9387409, 4.0612591, -0.15], true),
            (Phase::Float, [5., 0., 0.9383578, 5., 0.5807933], [5., 0., 0.9383578, 5.], [-0.9383578, 4.0616422, -0.35], true),
            (Phase::Float, [5., 0., 0.9381102, 5., 0.5522071], [5., 0., 0.9381102, 5.], [-0.9381102, 4.0618898, -0.3859032], false),
            (Phase::Float, [5., 0., 0.9381044, 5., 0.5515165], [5., 0., 0.9381044, 5.], [-0.9381044, 4.0618956, -0.3865879], false),
        ], then: &[
            (Phase::Predict(1.), [5., 0., 0.9381044, 5., 0.5515165], [13.6, 3.7, 5.8762088, 10.], [-2.1762088, 7.7237912, -0.5865879], true),
            (Phase::Float, [5., 0., 0.9402626, 5., 0.7206088], [10.6, 0.7, 2.8762088, 7.], [-2.1762088, 7.7237912, -0.3865879], true),
            (Phase::Float, [5., 0., 0.9409414, 5., 0.7439763], [7.6, 0., 0.9409414, 5.], [-0.9409414, 6.6590586, -0.1969651], true),
            (Phase::Float, [5., 0., 0.9382256, 5., 0.5731629], [5., 0., 0.9382256, 5.], [-0.9382256, 4.0617744, -0.3650627], false),
        ] },
        Recorded { level: 57, polarity: 'p', flags: "off", first: &[
            (Phase::Resume, [-5., 0., -1., -5., 0.], [-5., 0., -1., -5.], [0., 0., 0.], false),
            (Phase::Float, [-5., 0., -0.9679929, -5., -1.2977584], [-5., 0., -0.9679929, -5.], [0.9679929, -4.0320071, -0.2], true),
            (Phase::Float, [-5., 0., -0.9596234, -5., -0.887325], [-5., 0., -0.9596234, -5.], [0.9596234, -4.0403766, 0.], true),
            (Phase::Float, [-5., 0., -0.9596976, -5., -0.8581537], [-5., 0., -0.9596976, -5.], [0.9596976, -4.0403024, 0.1015439], false),
            (Phase::Float, [-5., 0., -0.959661, -5., -0.8524028], [-5., 0., -0.959661, -5.], [0.959661, -4.040339, 0.1072582], false),
        ], then: &[
            (Phase::Predict(1.), [-5., 0., -0.959661, -5., -0.8524028], [-10., 0., -1.919322, -10.], [1.919322, -8.080678, 0.2145164], false),
            (Phase::Float, [-5., 0., -0.9606762, -5., -0.9225811], [-7., 0., -0.9606762, -7.], [0.9606762, -6.0393238, 0.0380951], true),
            (Phase::Float, [-5., 0., -0.9596367, -5., -0.8575546], [-5., 0., -0.9596367, -5.], [0.9596367, -4.0403633, 0.1020821], false),
        ] },
    ];

    #[test]
    fn loads_store_the_recorded_ngspice_state() {
        for case in RECORDED {
            let (d, model) = device(case.level, case.polarity, case.flags, "");
            let model = model.unwrap();
            let mut held = Held::default();
            if case.first[0].0 == Phase::Resume {
                let start = initial(model, &d, case.first[0].1.to_vec());
                held.points = [Some((start.clone(), [0.; 3])), Some((start, [0.; 3]))];
                held.cold = [true; 2];
            }
            let replay = |loads: &[Load], held: &mut Held| {
                for (k, &(phase, x, reference, bias, limited)) in loads.iter().enumerate() {
                    expansion(model, &d, &x, held, phase);
                    let name = format!("level {} {} {k}", case.level, case.polarity);
                    for (a, b) in held.at.iter().zip(reference).chain(held.v.iter().zip(bias)) {
                        assert!((a - b).abs() < 1e-6, "{name}: {:?} {:?}", held.at, held.v);
                    }
                    assert_eq!(held.limited, limited, "{name}");
                }
            };
            replay(case.first, &mut held);
            let accepted = case.first.last().unwrap().1.to_vec();
            held.points.swap(0, 1);
            held.points[0] = Some((accepted, [0.; 3]));
            held.cold = [false, held.cold[0]];
            replay(case.then, &mut held);
        }
    }

    #[test]
    fn dd_and_self_heated_models_keep_the_general_iteration() {
        for (level, model) in [(56, ""), (55, "shmod=1 rth0=10"), (57, "shmod=1 rth0=10")] {
            assert!(device(level, 'n', "", model).1.is_none());
        }
    }
}
