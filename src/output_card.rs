//! Print and plot requests become in-memory vectors. Never interpret redirects.
use super::*;

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Vector {
    pub(super) analysis: String,
    pub(super) source: String,
    name: String,
    transform: String,
    scale: Option<f64>,
}

impl Vector {
    pub(super) fn parse(analysis: &str, name: &str) -> Result<Self, String> {
        // Scale a real vector after solving. Never split on punctuation
        // inside a node name, e.g. v(x1/bias).
        let shown = name;
        let mut scale = None;
        let mut name = name;
        if let Some(base) = name.strip_prefix('-') {
            name = base;
            scale = Some(-1.);
        }
        if let Some(i) = name.rfind([')', ']']) {
            let (base, tail) = name.split_at(i + 1);
            if let Some(value) = tail.strip_prefix('*').or_else(|| tail.strip_prefix('/')) {
                let scalar = number(value)?;
                let factor = if tail.starts_with('/') {
                    scalar.recip()
                } else {
                    scalar
                };
                if !factor.is_finite() {
                    return Err(format!("Invalid vector scale {tail}"));
                }
                name = base;
                scale = Some(scale.unwrap_or(1.) * factor);
            }
        }
        let mut source = name.to_string();
        let mut transform = "";
        if let Some(inner) = name.strip_prefix("abs(").and_then(|s| s.strip_suffix(')')) {
            source = inner.to_owned();
            transform = "abs";
        } else if analysis == "ac" && (name.starts_with("db(") || name.starts_with("ph(")) {
            let inner = name[3..]
                .strip_suffix(')')
                .filter(|s| s.starts_with("v(") || s.starts_with("i("))
                .ok_or_else(|| format!("Expected AC voltage or current in {name}"))?;
            source = inner.to_owned();
            transform = if name.starts_with("db(") { "db" } else { "p" };
        } else if let Some(dev) = name.strip_suffix("#branch") {
            source = format!("i({dev})");
        } else if name.starts_with(['v', 'i']) {
            let (head, tail) = name
                .split_once('(')
                .ok_or_else(|| format!("Expected a vector, got {name}"))?;
            transform = &head[1..];
            if !transform.is_empty()
                && (analysis != "ac" || !matches!(transform, "m" | "r" | "i" | "p" | "db"))
            {
                return Err(format!(
                    "Unsupported vector transform {name} for {analysis}"
                ));
            }
            source = format!("{}({tail}", &head[..1]);
        }
        if scale.is_some() && analysis == "ac" && transform.is_empty() {
            return Err("Scale an explicit AC component such as vr(out) or vm(out)".into());
        }
        Ok(Self {
            scale,
            analysis: format!(".{analysis}"),
            source,
            name: shown.into(),
            transform: transform.into(),
        })
    }

    fn derive(&self, p: &Plot, b: &mut Budget<'_>) -> Result<Trace, String> {
        b.output(p.x.len())?;
        b.tick(p.x.len() + p.traces.len())?;
        let magnitude = p
            .traces
            .iter()
            .find(|s| s.name == self.source)
            .ok_or_else(|| format!("Missing vector {}", self.source))?;
        let scaled = |x: f64| {
            let x = if self.transform == "abs" { x.abs() } else { x };
            let y = x * self.scale.unwrap_or(1.);
            if y.is_finite() {
                Ok(y)
            } else {
                Err(format!("Non-finite output {}", self.name))
            }
        };
        if self.transform.is_empty() || self.transform == "abs" {
            return Ok(Trace {
                name: self.name.clone(),
                unit: magnitude.unit.clone(),
                values: magnitude
                    .values
                    .iter()
                    .copied()
                    .map(scaled)
                    .collect::<Result<_, _>>()?,
            });
        }
        let phase_name = format!("phase({})", self.source);
        let phase = p
            .traces
            .iter()
            .find(|s| s.name == phase_name)
            .ok_or_else(|| format!("Missing phase of {}", self.source))?;
        let unit = match self.transform.as_str() {
            "db" => "dB",
            "p" => "rad",
            _ => &magnitude.unit,
        };
        let mut values = Vec::with_capacity(p.x.len());
        for (&m, &degrees) in magnitude.values.iter().zip(&phase.values) {
            let angle = degrees.to_radians();
            values.push(scaled(match self.transform.as_str() {
                "m" => m,
                "p" => angle,
                "i" => m * angle.sin(),
                "r" => m * angle.cos(),
                "db" if m > 0. => 20. * m.log10(),
                "db" => return Err(format!("{} is undefined at zero magnitude", self.name)),
                _ => return Err(format!("Unknown transform {}", self.name)),
            })?);
        }
        Ok(Trace {
            name: self.name.clone(),
            unit: unit.into(),
            values,
        })
    }
}

pub(super) fn apply(
    c: &Circuit,
    analysis: &str,
    plots: &mut [Plot],
    b: &mut Budget<'_>,
) -> Result<(), String> {
    for v in &c.outputs {
        if v.analysis != analysis || (v.transform.is_empty() && v.scale.is_none()) {
            continue;
        }
        for p in plots.iter_mut() {
            let t = v.derive(p, b)?;
            p.traces.push(t);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn raw_branch_names_and_all() {
        for selector in [".print dc vids#branch", ".save vids#branch", ".plot dc all"] {
            let deck = format!("test\nvids a 0 0\nr1 a 0 2k\n.dc vids 0 2 1\n{selector}\n.end");
            let (plots, _) = run(&deck, &AtomicBool::new(false)).unwrap();
            assert_eq!(
                plots[0]
                    .traces
                    .iter()
                    .find(|t| t.name == "i(vids)")
                    .unwrap()
                    .values,
                [0., -0.0005, -0.001]
            );
        }
    }
    #[test]
    fn signed_currents_and_absolute_values() {
        let deck="VBIC probes\nV1 in 0 1\nR1 in 0 1k\n.dc v1 -1 1 1\n.save -i(v1)\n.print dc abs(i(v1)) -i(v1)\n.end";
        let (plots, _) = run(deck, &AtomicBool::new(false)).unwrap();
        for (label, values) in [
            ("-i(v1)", [-0.001, 0., 0.001]),
            ("abs(i(v1))", [0.001, 0., 0.001]),
        ] {
            let mut hits = plots[0].traces.iter().filter(|t| t.name == label);
            assert_eq!(hits.next().unwrap().values, values);
            assert!(hits.next().is_none());
        }
    }
    #[test]
    fn scaled_outputs_keep_source_units_and_reject_zero_divisors() {
        let deck = "scaled\nV1 x/g 0 3\nR1 x/g 0 1k\n.op\n.print op v(x/g)/10 i(v1)*1k\n.end";
        let (plots, _) = run(deck, &AtomicBool::new(false)).unwrap();
        for (name, expected, unit) in [("v(x/g)/10", 0.3, "V"), ("i(v1)*1k", -3., "A")] {
            let trace = plots[0].traces.iter().find(|t| t.name == name).unwrap();
            assert!((trace.values[0] - expected).abs() < 1e-10);
            assert_eq!(trace.unit, unit);
        }
        let (_, warnings) = run(&deck.replace("/10", "/0"), &AtomicBool::new(false)).unwrap();
        assert!(warnings.contains(".print"), "{warnings}");
    }
    #[test]
    fn rc_complex_forms_match_ngspice_42() {
        let (p,_)=run("RC\nV1 in 0 ac 1\nR1 in out 1k\nC1 out 0 1u\n.ac lin 1 159.154943 159.154943\n.print ac vm(out) vp(out) vdb(out) vr(out) vi(out)\n.plot ac vm(out)\n.end",&AtomicBool::new(false)).unwrap();
        for (name, target, unit) in [
            ("vm(out)", std::f64::consts::FRAC_1_SQRT_2, "V"),
            ("vp(out)", -std::f64::consts::FRAC_PI_4, "rad"),
            ("vdb(out)", -3.01030, "dB"),
            ("vr(out)", 0.5, "V"),
            ("vi(out)", -0.5, "V"),
            ("phase(v(out))", -45., "deg"),
        ] {
            let mut matches = p[0].traces.iter().filter(|t| t.name == name);
            let t = matches.next().unwrap();
            assert_eq!(t.unit, unit);
            assert!((t.values[0] - target).abs() < 1e-6);
            assert!(matches.next().is_none());
        }
    }

    #[test]
    fn print_only_accepts_real_vectors_for_a_requested_analysis() {
        for command in [
            ".print ac v(a)",
            ".print op v(b)",
            ".plot op v(a) > log",
            ".print op vp(a)",
        ] {
            let deck = format!("Bias\nv1 a 0 1\nr1 a 0 1k\n.op\n{command}\n.end");
            let (plots, warnings) = run(&deck, &AtomicBool::new(false)).unwrap();
            assert!(warnings.contains("Warning"), "{command}");
            assert!(
                plots[0].traces.iter().any(|t| t.name == "v(a)"),
                "{command}"
            );
        }
        let deck = "Bias\nv1 a 0 1\nr1 a 0 1k\n.op\n.print op\n.end";
        assert!(run(deck, &AtomicBool::new(false)).is_err());
    }

    #[test]
    fn ac_db_and_ph_of_branch_current() {
        let (p,_)=run("Series current\nv1 in 0 ac 1\nr1 in out 10\nvm out 0 0\n.ac lin 1 1k 1k\n.print ac db(i(vm)) ph(i(vm))\n.end",&AtomicBool::new(false)).unwrap();
        for (name, expected) in [("db(i(vm))", -20.), ("ph(i(vm))", 0.)] {
            let got = p[0].traces.iter().find(|t| t.name == name).unwrap().values[0];
            assert!((got - expected).abs() < 1e-12);
        }
    }
}
