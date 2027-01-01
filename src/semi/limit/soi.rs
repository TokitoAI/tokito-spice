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

/// Initial voltages for a transient that skips the operating point.
pub(super) fn initial(model: Iteration, d: &Device, mut at: Vec<f64>) -> Vec<f64> {
    let source = at[2];
    if d.params.get("off").is_some_and(|&value| value != 0.) {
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
    let off = d.params.get("off").is_some_and(|&value| value != 0.);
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
            gate = 0.1 + model.threshold;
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
                at[3] = ahead(last[3], older[3]);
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
        for (polarity, gate) in [('n', 0.5), ('p', -0.3)] {
            let (d, model) = device(57, polarity, "", "");
            let mut held = Held::default();
            let at = expansion(model.unwrap(), &d, &[0.; 5], &mut held, Phase::Junction);
            assert!((at[1] - gate).abs() < 1e-14, "{polarity}: {at:?}");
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

    #[test]
    fn dd_and_self_heated_models_keep_the_general_iteration() {
        for (level, model) in [(56, ""), (55, "shmod=1 rth0=10"), (57, "shmod=1 rth0=10")] {
            assert!(device(level, 'n', "", model).1.is_none());
        }
    }
}
