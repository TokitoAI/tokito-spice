//! Match the default ngspice Fourier convention. Resample the final period
//! linearly, exclude its duplicate endpoint and use a sine phase reference.
use super::*;
use std::f64::consts::TAU;

const GRID: usize = 200;
const HARMONICS: usize = 10;

#[derive(Clone, Debug)]
pub(super) struct Request {
    pub(super) frequency: f64,
    pub(super) signals: Vec<String>,
}

fn spectrum(
    t: &[f64],
    values: &[f64],
    period: f64,
) -> Result<([f64; HARMONICS], [f64; HARMONICS]), String> {
    let end = *t.last().ok_or("Empty transient waveform")?;
    let start = end - period;
    if t.len() < 2 || start < t[0] - 8. * f64::EPSILON * end || start >= end {
        return Err(".four needs a full period of saved transient data".into());
    }
    let mut i = t.partition_point(|&time| time <= start).max(1);
    let mut sin = [0.; HARMONICS];
    let mut cos = [0.; HARMONICS];
    for k in 0..GRID {
        let fraction = k as f64 / GRID as f64;
        let time = start + fraction * period;
        while i < t.len() - 1 && t[i] < time {
            i += 1;
        }
        let alpha = ((time - t[i - 1]) / (t[i] - t[i - 1])).clamp(0., 1.);
        let y = (values[i - 1] * (1. - alpha) + values[i] * alpha) / GRID as f64;
        for h in 0..HARMONICS {
            let (s, c) = (TAU * fraction * h as f64).sin_cos();
            sin[h] += y * s;
            cos[h] += y * c;
        }
    }
    sin[0] = cos[0];
    cos[0] = 0.;
    for h in 1..HARMONICS {
        let phase = cos[h].atan2(sin[h]).to_degrees();
        sin[h] = 2. * sin[h].hypot(cos[h]);
        cos[h] = phase;
    }
    Ok((sin, cos))
}

pub(super) fn analyze(
    request: &Request,
    p: &Plot,
    b: &mut Budget<'_>,
) -> Result<[Plot; 2], String> {
    let f = request.frequency;
    let mut chart = Plot {
        name: format!("Fourier analysis · {f} Hz"),
        axis: "Hz".into(),
        x: (0..HARMONICS).map(|i| i as f64 * f).collect(),
        ..Default::default()
    };
    let mut summary = Plot {
        name: format!("Total harmonic distortion · {f} Hz"),
        axis: "THD".into(),
        x: vec![0.],
        ..Default::default()
    };
    b.output(HARMONICS + 1)?;
    for name in &request.signals {
        b.tick(GRID * HARMONICS + p.x.len() + p.traces.len())?;
        b.output(4 * HARMONICS + 1)?;
        let signal = p
            .traces
            .iter()
            .find(|t| &t.name == name)
            .ok_or_else(|| format!(".four missing trace {name}"))?;
        let (amplitude, phase) = spectrum(&p.x, &signal.values, 1. / f)?;
        let scale = signal.values.iter().map(|v| v.abs()).fold(0., f64::max);
        if amplitude[1] <= scale * (GRID as f64 * f64::EPSILON) {
            return Err(format!(
                ".four {name} has no resolvable fundamental at {f} Hz. THD is undefined."
            ));
        }
        let mut relative = amplitude.map(|v| v / amplitude[1]);
        relative[0] = 0.;
        let mut angle = phase.map(|v| v - phase[1]);
        angle[0] = 0.;
        let thd = 100. * relative[2..].iter().fold(0_f64, |total, v| total.hypot(*v));
        summary.traces.push(Trace {
            name: format!("thd({name})"),
            unit: "%".into(),
            values: vec![thd],
        });
        for (label, unit, data) in [
            (name.clone(), signal.unit.as_str(), amplitude),
            (format!("phase({name})"), "deg", phase),
            (format!("normalized({name})"), "", relative),
            (format!("normalized_phase({name})"), "deg", angle),
        ] {
            chart.traces.push(Trace {
                name: label,
                unit: unit.to_string(),
                values: data.to_vec(),
            });
        }
    }
    Ok([chart, summary])
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn measured_second_harmonic_matches_ngspice_42() {
        let (p,_)=run("Harmonics\nv1 a 0 sin(0 1 1k)\nb1 o 0 v=1+v(a)+0.2*v(a)*v(a)\nr1 o 0 1k\n.tran 1u 2m\n.four 1k v(o)\n.end",&AtomicBool::new(false)).unwrap();
        assert_eq!(p.len(), 3);
        assert_eq!(p[1].x[2], 2000.);
        for (got, want) in p[1].traces[0].values.iter().zip([1.1, 0.999996, 0.100002]) {
            assert!((got - want).abs() < 1e-5);
        }
        assert!((p[1].traces[1].values[2] + 90.).abs() < 0.001);
        assert!((p[2].traces[0].values[0] - 10.0003).abs() < 0.001);
    }
    #[test]
    fn rejects_missing_period_invalid_frequencies_and_undefined_thd() {
        for card in [".four 0 v(a)", ".four 1k v(a)", ".four 1 v(a)", ".four 1k"] {
            let deck = format!("DC only\nv1 a 0 1\nr1 a 0 1k\n.tran 1u 2m\n{card}\n.end");
            assert!(run(&deck, &AtomicBool::new(false)).is_err(), "{card}");
        }
        let deck = "DC only\nv1 a 0 1\nr1 a 0 1k\n.tran 1u 2m\n.fourier 1k v(o)\n.end";
        let (_, warnings) = run(deck, &AtomicBool::new(false)).unwrap();
        assert!(warnings.contains("node `o` does not exist"), "{warnings}");
    }
}
