use super::*;
use crate::{Circuit, Model};

fn circuit(kind: &str) -> Circuit {
    let diode = kind == "d";
    let (name, model, instance) = if diode {
        (
            "d1",
            vec![("is", 1e-10), ("rs", 2.), ("cjo", 5e-12), ("tt", 1e-9)],
            vec![("area", 2.)],
        )
    } else {
        let vto = if kind == "pmos" { -0.6 } else { 0.6 };
        (
            "m1",
            vec![
                ("level", 1.),
                ("vto", vto),
                ("kp", 1e-4),
                ("tox", 1e-8),
                ("cgso", 1e-10),
                ("cgdo", 3e-10),
                ("lambda", 0.),
            ],
            vec![("l", 1e-6), ("w", 5e-6)],
        )
    };
    let params = |v: Vec<(&str, f64)>| v.into_iter().map(|(k, v)| (k.to_owned(), v)).collect();
    let mut c = Circuit {
        nodes: ["0", "d", "g", "s", "b"].map(String::from).to_vec(),
        devices: vec![Device {
            name: name.into(),
            nodes: if diode { vec![1, 0] } else { vec![1, 2, 3, 4] },
            model: Model {
                kind: kind.into(),
                params: params(model),
            },
            params: params(instance),
            ..Default::default()
        }],
        temp: 27.,
        ..Default::default()
    };
    c.allocate_internal_nodes().unwrap();
    c
}

fn generation(d: &Device) -> Arc<Prepared> {
    d.prepared.as_ref().unwrap().current()
}

fn compare(d: &Device, v: &[f64], temp: f64, tnom: f64) -> FullResponse {
    let mut fresh = d.clone();
    fresh.prepared = None;
    let actual = evaluate_full(d, v, temp, tnom).unwrap();
    assert_eq!(actual, evaluate_full(&fresh, v, temp, tnom).unwrap());
    let cached = generation(d);
    let mut scratch = Scratch::default();
    assert!(std::ptr::eq(
        resolved(d, temp, tnom, &mut scratch).unwrap(),
        &cached.core
    ));
    assert_eq!(
        linearize_ac(d, v, temp, tnom).unwrap(),
        linearize_ac(&fresh, v, temp, tnom).unwrap()
    );
    actual
}

#[test]
fn prepared_diode_reuses_private_junction_across_bias_and_refreshes_on_edits() {
    let c = circuit("d");
    let mut d = c.devices[0].clone();
    let first = generation(&d);
    for bias in [-2., -0.08, -0., 0., 0.5, 0.7] {
        compare(&d, &[bias, 0., bias - 0.001], 27., 27.);
    }
    assert!(Arc::ptr_eq(&first, &generation(&d)));
    let v = [0.6, 0., 0.55];
    for (temp, tnom) in [(80., 27.), (80., 50.), (27., 27.)] {
        let old = generation(&d);
        compare(&d, &v, temp, tnom);
        assert!(!Arc::ptr_eq(&old, &generation(&d)));
    }
    for edit in 0..9 {
        let old = generation(&d);
        match edit {
            0 => d.gmin = 0.01,
            1 => d.gmin = 1e-12,
            2 => d.nodes.swap(0, 1),
            3 => d.nodes[2] += 1,
            4 => {
                d.params.insert("area".into(), 3.);
            }
            5 => {
                d.model.params.insert("is".into(), 2e-10);
            }
            6 => {
                d.params.insert("dtemp".into(), 8.);
            }
            7 => {
                d.params.insert("m".into(), 3.);
            }
            _ => {
                d.model.params.insert("tnom".into(), 12.);
            }
        }
        compare(&d, &v, 27., 27.);
        assert!(!Arc::ptr_eq(&old, &generation(&d)));
    }
    assert!(Arc::ptr_eq(&first, &generation(&c.devices[0])));
    d.model.params.remove("rs");
    assert!(evaluate_full(&d, &v, 27., 27.).is_err());
    d.internal = 0;
    d.nodes.pop();
    compare(&d, &v[..2], 27., 27.);
    d.internal = 1;
    assert!(evaluate_full(&d, &v[..2], 27., 27.).is_err());
}

#[test]
fn prepared_mos_tracks_accepted_history_only_through_reversal_and_retry() {
    for (kind, sign) in [("nmos", 1.), ("pmos", -1.)] {
        let mut c = circuit(kind);
        let first = generation(&c.devices[0]);
        for (drain, gate, source) in [(1., 1.3, 0.), (0., 0.6, 0.), (0., 1.4, 1.), (0.4, 1., 0.)] {
            let d = &c.devices[0];
            let v = [drain * sign, gate * sign, source * sign, 0.];
            let before = d.meyer_state.clone();
            let expected = compare(d, &v, 27., 27.);
            let rejected = trial_meyer(d, &vars(&[0., -sign, 0., 0.]), 27., 27.).unwrap();
            assert_eq!(d.meyer_state, before);
            assert_eq!(compare(d, &v, 27., 27.), expected);
            let mut fresh = d.clone();
            fresh.prepared = None;
            let next = trial_meyer(&fresh, &vars(&v), 27., 27.).unwrap();
            assert_ne!(next, rejected);
            assert_eq!(next.charge.as_slice(), expected.track);
            assert_eq!(next.previous, Some([gate - source, gate - drain, gate]));
            accept_meyer(&mut c, &[0., v[0], v[1], v[2], 0.]).unwrap();
            assert_eq!(c.devices[0].meyer_state.as_deref(), Some(&next));
            assert!(Arc::ptr_eq(&first, &generation(&c.devices[0])));
        }
        let d = &mut c.devices[0];
        let v = [sign, 1.3 * sign, 0., 0.];
        let live = compare(d, &v, 27., 27.);
        d.meyer_state = Some(Box::default());
        assert_ne!(compare(d, &v, 27., 27.).charges, live.charges);
        d.meyer_state = None;
        assert_ne!(compare(d, &v, 27., 27.).charges, live.charges);
    }
}

#[test]
fn prepared_mos_checks_signed_zero_polarity_and_geometry() {
    let mut d = circuit("nmos").devices.remove(0);
    let v = [1., 1.3, 0., 0.];
    let first = generation(&d);
    d.model.params.insert("lambda".into(), -0.);
    compare(&d, &v, 27., 27.);
    assert!(!Arc::ptr_eq(&first, &generation(&d)));
    d.params.insert("w".into(), 7e-6);
    compare(&d, &v, 27., 27.);
    d.params.insert("temp".into(), 50.);
    compare(&d, &v, 27., 27.);
    d.model.kind = "pmos".into();
    compare(&d, &[-1., -1.3, 0., 0.], 27., 27.);
    d.model.params.insert("level".into(), 2.);
    let mut scratch = Scratch::default();
    assert!(matches!(
        resolved(&d, 27., 27., &mut scratch).unwrap().kind,
        Kind::Mos23(_)
    ));
}

#[test]
fn prepared_inverter_retries_match_ngspice_47() {
    let deck = "Meyer inverter
vdd vdd 0 3.3
vin in 0 pulse(0 3.3 1n 50p 50p 2n 5n)
mn out in 0 0 nm w=2u l=0.5u
mp out in vdd vdd pm w=5u l=0.5u
c1 out 0 2p
.model nm nmos level=1 vto=0.7 kp=100u lambda=0.02 tox=10n cgso=0.3n cgdo=0.3n cbd=5f cbs=5f
.model pm pmos level=1 vto=-0.7 kp=40u lambda=0.02 tox=10n cgso=0.3n cgdo=0.3n cbd=5f cbs=5f
.save v(in) v(out) i(vdd) i(vin)
.tran 100p 11n
.end";
    let mut rejected = 0;
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let (plots, _) = crate::run_with_progress(deck, &cancel, |progress| {
        rejected = progress.rejected;
        Ok(())
    })
    .unwrap();
    assert_eq!(rejected, 2);
    let plot = &plots[0];
    let trace = |name| &plot.traces.iter().find(|t| t.name == name).unwrap().values;
    assert_eq!(plot.x.len(), 154);
    // First accepted samples after each LTE rejection, then the final point.
    for (i, t, out, supply) in [
        (
            49,
            3.076125218131055e-9,
            1.8909326814902292,
            -8.039250389735944e-4,
        ),
        (
            117,
            8.076125218131055e-9,
            1.5572421030228858,
            -8.05307486099724e-4,
        ),
        (153, 11e-9, 2.790613247661175, -4.81797894580653e-4),
    ] {
        assert!((plot.x[i] - t).abs() < 1e-18);
        assert!((trace("v(out)")[i] - out).abs() < 1e-8);
        assert!((trace("i(vdd)")[i] - supply).abs() < 1e-11);
    }
}
