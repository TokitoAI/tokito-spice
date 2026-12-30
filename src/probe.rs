//! Small-signal currents use the same bias and charge derivatives as the
//! circuit Jacobian. The independent source phasor is the only constant term.
use super::*;
use matrix::Z;

pub(super) struct Probe {
    terms: Vec<(usize, f64, f64)>,
    offset: Z,
}
impl Probe {
    pub(super) fn evaluate(&self, x: &[Z], frequency: f64) -> Z {
        self.offset + self.response(x, frequency)
    }
    // Scattering analysis drives only the selected port. Other independent
    // sources have zero amplitude even if they define an AC phasor.
    pub(super) fn response(&self, x: &[Z], frequency: f64) -> Z {
        let omega = std::f64::consts::TAU * frequency;
        self.terms
            .iter()
            .fold(Z::ZERO, |sum, &(i, g, c)| sum + x[i] * Z::new(g, omega * c))
    }

    pub(super) fn build(c: &Circuit, state: &[f64], name: &str) -> Result<Self, String> {
        let pair = |a, b, g: f64, cap: f64| Self {
            terms: vec![(a, g, cap), (b, -g, -cap)],
            offset: Z::ZERO,
        };
        if let Ok((a, b)) = output(c, name) {
            let mut terms = Vec::with_capacity(4);
            for (node, sign) in [(a, 1.), (b, -1.)] {
                let (reference, scale) = c.readback(node);
                terms.push((node, sign * scale, 0.));
                if reference != 0 {
                    terms.push((reference, -sign * scale, 0.));
                }
            }
            return Ok(Self {
                terms,
                offset: Z::ZERO,
            });
        }
        let id = name
            .strip_prefix('@')
            .and_then(|s| s.strip_suffix("[i]"))
            .or_else(|| name.strip_prefix("i(").and_then(|s| s.strip_suffix(')')))
            .ok_or_else(|| format!("AC needs a voltage or current phasor, got {name}"))?;
        let d = c.device(id)?;
        if let Some(i) = d.branch {
            return Ok(pair(i, 0, 1., 0.));
        }
        if let Some(mesh) = &d.cider {
            return Ok(Self {
                terms: mesh.probe(d, state),
                offset: Z::ZERO,
            });
        }
        let t = &d.nodes;
        let mut result = Self {
            terms: Vec::new(),
            offset: Z::ZERO,
        };
        match d.name.as_bytes()[0] {
            b'a' => {
                let block = d.analog.as_ref().ok_or("Missing analog block")?;
                result.terms = block.ac_terms(state);
            }
            b'r' => {
                let g = passive::ac_conductance(c, d).unwrap_or(1. / d.value);
                return Ok(pair(t[0], t[1], g, 0.));
            }
            b'c' => return Ok(pair(t[0], t[1], 0., d.value)),
            b'g' => return Ok(pair(t[2], t[3], d.value, 0.)),
            b'f' => {
                return Ok(pair(
                    c.device(&d.control)?
                        .branch
                        .ok_or("No controlling current")?,
                    0,
                    d.value,
                    0.,
                ))
            }
            b'i' => {
                let (mag, phase) = d.source.ac;
                let (sin, cos) = phase.to_radians().sin_cos();
                result.offset = Z::new(mag * cos, mag * sin);
            }
            b's' | b'w' => return Ok(pair(t[0], t[1], 1. / system::resistance(c, d, state)?, 0.)),
            b'd' | b'q' | b'j' | b'z' | b'm' => {
                let volts: Vec<_> = t.iter().map(|&i| state[i]).collect();
                let lin =
                    semi::linearize(d, &volts, c.temp, *c.options.get("tnom").unwrap_or(&27.))?;
                for (j, &i) in t.iter().enumerate() {
                    result.terms.push((i, lin.g[0][j], lin.c[0][j]));
                }
            }
            b'b' => {
                system::gradients(c, d, state, |i, g| result.terms.push((i, g, 0.)))?;
            }
            _ => return Err(format!("No AC current for {id}")),
        }
        Ok(result)
    }
}
