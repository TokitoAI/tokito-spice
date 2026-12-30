//! Offline regression against ngspice 42. Values and tolerances were recorded
//! before integrating the solver. See reference/README.md for provenance.
use std::{collections::BTreeMap, fs, sync::atomic::AtomicBool};
use tokito_spice::{run, Plot};

type Point = (f64, f64);

fn within(a: Point, b: Point, absolute: f64, relative: f64) -> bool {
    (a.0 - b.0).hypot(a.1 - b.1) <= absolute.max(relative * b.0.hypot(b.1))
}

fn select<'a>(plots: &'a [Plot], kind: &str, outer: Option<f64>) -> Option<&'a Plot> {
    if let Some(target) = outer {
        return plots.iter().find(|p| {
            p.traces.iter().any(|t| {
                t.name.starts_with("sweep(") && t.values.iter().all(|v| (v - target).abs() < 1e-12)
            })
        });
    }
    let index = match kind {
        "noise_total" | "disto_h3" | "disto_f1mf2" => 1,
        "disto_2f1mf2" => 2,
        _ => 0,
    };
    plots.get(index)
}

fn read(plot: &Plot, kind: &str, signal: &str, at: Option<f64>) -> Result<Vec<Point>, String> {
    let trace = |n: &str| plot.traces.iter().find(|t| t.name.eq_ignore_ascii_case(n));
    if kind == "pz" {
        let mut roots = Vec::new();
        let label = signal.trim_end_matches('s');
        let count = trace(&format!("count({signal})"))
            .ok_or("missing root count")?
            .values[0];
        if count.fract() != 0. || count < 0. || count as usize > plot.traces.len() / 2 {
            return Err(format!("invalid {signal} count {count}"));
        }
        for index in 1..=count as usize {
            let read_component = |part: &str| {
                let name = format!("{part}({label}({index}))");
                let item = trace(&name).ok_or_else(|| format!("missing {name}"))?;
                if item.unit != "1/s" {
                    return Err(format!("unexpected unit for {name}"));
                }
                Ok(item.values[0])
            };
            roots.push((read_component("real")?, read_component("imag")?));
        }
        return Ok(roots);
    }
    let t = trace(signal)
        .or_else(|| match signal {
            "input_impedance" => plot
                .traces
                .iter()
                .find(|t| t.name.ends_with("#input_impedance)")),
            "output_impedance" => plot.traces.iter().find(|t| {
                t.name.starts_with("v(output_impedance_at_")
                    || t.name.ends_with("#output_impedance)")
            }),
            _ => None,
        })
        .or_else(|| trace(&format!("v({signal})")))
        .ok_or_else(|| {
            format!(
                "missing {signal} in {:?}",
                plot.traces.iter().map(|t| &t.name).collect::<Vec<_>>()
            )
        })?;
    let phase = trace(&format!("phase({})", t.name));
    if phase.is_none()
        && (kind == "ac" || kind.starts_with("disto_") || (kind == "sens" && at.is_some()))
    {
        return Err(format!("missing phase for {signal}"));
    }
    let sample = |i: usize| {
        let (sin, cos) = phase.map_or(0., |p| p.values[i]).to_radians().sin_cos();
        (t.values[i] * cos, t.values[i] * sin)
    };
    let Some(x) = at else {
        return Ok(vec![sample(0)]);
    };
    if let Some(i) = plot
        .x
        .iter()
        .position(|v| (v - x).abs() <= 1e-12 * x.abs().max(1.))
    {
        return Ok(vec![sample(i)]);
    }
    if kind == "tran" {
        let j = plot.x.partition_point(|v| *v < x);
        if j > 0 && j < plot.x.len() {
            let ratio = (x - plot.x[j - 1]) / (plot.x[j] - plot.x[j - 1]);
            return Ok(vec![(
                t.values[j - 1] + ratio * (t.values[j] - t.values[j - 1]),
                0.,
            )]);
        }
    }
    Err(format!("no sample at {x}"))
}

#[test]
fn reference_decks() {
    let mut groups = BTreeMap::new();
    for line in include_str!("reference/expected.tsv")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        let fields = line.split('\t').collect::<Vec<_>>();
        groups
            .entry(fields[0])
            .or_insert_with(Vec::new)
            .push(fields);
    }
    assert_eq!(groups.len(), 31);
    let mut errors = vec![];
    let mut count = 0;
    for (id, rows) in groups {
        let text = fs::read_to_string(format!(
            "{}/tests/reference/{id}.cir",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap();
        let result = run(&text, &AtomicBool::new(false));
        let plots = match result {
            Ok((p, _)) => p,
            Err(e) => {
                errors.push(format!("{id}: {e}"));
                continue;
            }
        };
        for row in rows {
            let [_, kind, signal, inner, outer, abs, rel, values] = row.as_slice() else {
                panic!("bad reference row")
            };
            let coord = |s: &str| {
                if s == "-" {
                    None
                } else {
                    Some(s.parse::<f64>().unwrap())
                }
            };
            let result = select(&plots, kind, coord(outer))
                .ok_or_else(|| format!("missing plot {kind}"))
                .and_then(|p| read(p, kind, signal, coord(inner)));
            let mut got = match result {
                Ok(v) => v,
                Err(e) => {
                    errors.push(format!("{id}: {e}"));
                    continue;
                }
            };
            let expected: Vec<Point> = values
                .split_whitespace()
                .filter(|v| *v != "-")
                .map(|v| {
                    let (a, b) = v.split_once(',').unwrap();
                    (a.parse().unwrap(), b.parse().unwrap())
                })
                .collect();
            let actual = got.clone();
            let ok = got.len() == expected.len()
                && expected.iter().all(|&want| {
                    if let Some(i) = got
                        .iter()
                        .position(|&v| within(v, want, abs.parse().unwrap(), rel.parse().unwrap()))
                    {
                        got.swap_remove(i);
                        true
                    } else {
                        false
                    }
                });
            if !ok {
                errors.push(format!("{id} {kind} {signal} at {inner}, {outer}: got {actual:?}, expected {expected:?}"));
                continue;
            }
            count += 1;
        }
    }
    assert!(
        errors.is_empty(),
        "{count} of 171 checks passed\n{}",
        errors.join("\n")
    );
    assert_eq!(count, 171);
}
