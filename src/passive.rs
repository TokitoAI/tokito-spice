//! Production resistor, capacitor and inductor cards.
//!
//! The semantics follow ngspice 42 (`res`, `cap` and `ind` device libraries):
//!
//! * instance lines `R|C|L n+ n- [value] [model] [name=value ...]`, the value
//!   and the model may swap places and `r=`, `c=`, `l=` give the value too;
//! * `.model` cards of type `r`, `c` and `l` with geometry (sheet resistance,
//!   narrowing, junction capacitance, solenoid geometry and turns),
//! * multiplicity `m` and `scale`,
//! * temperature through `tnom`, `tc1`, `tc2`, `tce`, instance `temp` and
//!   `dtemp`, the circuit temperature (`.temp`, `.dc temp`) and `.options tnom`,
//! * `ac=` resistance, thermal and flicker resistor noise.
//!
//! `Device::value` always holds the *effective* element value that the solver
//! stamps at the present circuit temperature: ohms for a resistor (already
//! divided by `m`), farads for a capacitor (already multiplied by `m`) and the
//! branch inductance for an inductor (already divided by `m`). `refresh`
//! recomputes it whenever the circuit temperature or a nominal value moves.
//! Devices built without a `given` value or a model (unit tests) keep their
//! `value` untouched.
use super::*;
use std::collections::HashMap;

const ABSOLUTE_ZERO: f64 = -273.15;
const DEFAULT_WIDTH: f64 = 10e-6;
/// The reference simulator rounds pi in its solenoid formulas.
#[allow(clippy::approx_constant)] // Match the reference model’s rounded geometry constant.
const PI_SOLENOID: f64 = 3.141592654;
const MU0: f64 = 4.0 * std::f64::consts::PI * 1e-7;
const C0: f64 = 299_792_458.0;
const EPS0: f64 = 1.0 / (MU0 * C0 * C0);
const EPS_SIO2: f64 = 3.9 * EPS0;

/// Model parameters per type: `(spelling, canonical name)`.
fn model_table(kind: &str) -> &'static [(&'static str, &'static str)] {
    match kind {
        "r" => &[
            ("rsh", "rsh"),
            ("narrow", "narrow"),
            ("dw", "narrow"),
            ("short", "short"),
            ("dlr", "short"),
            ("tc1", "tc1"),
            ("tc1r", "tc1"),
            ("tc2", "tc2"),
            ("tc2r", "tc2"),
            ("tce", "tce"),
            ("defw", "defw"),
            ("w", "defw"),
            ("l", "defl"),
            ("kf", "kf"),
            ("af", "af"),
            ("tnom", "tnom"),
            ("r", "r"),
            ("res", "r"),
            ("resistance", "r"),
            ("lf", "lf"),
            ("wf", "wf"),
            ("ef", "ef"),
        ],
        "c" => &[
            ("cap", "cap"),
            ("capacitance", "cap"),
            ("cj", "cj"),
            ("cox", "cj"),
            ("cjsw", "cjsw"),
            ("capsw", "cjsw"),
            ("defw", "defw"),
            ("w", "defw"),
            ("defl", "defl"),
            ("l", "defl"),
            ("narrow", "narrow"),
            ("short", "short"),
            ("del", "del"),
            ("tc1", "tc1"),
            ("tc2", "tc2"),
            ("tnom", "tnom"),
            ("di", "di"),
            ("thick", "thick"),
        ],
        _ => &[
            ("ind", "ind"),
            ("inductance", "ind"),
            ("tc1", "tc1"),
            ("tc2", "tc2"),
            ("tnom", "tnom"),
            ("csect", "csect"),
            ("dia", "dia"),
            ("length", "length"),
            ("nt", "nt"),
            ("mu", "mu"),
        ],
    }
}

/// Instance parameter spellings per device letter, mapped to canonical names.
/// `value` is the element value itself.
fn instance_key(letter: u8, key: &str) -> Option<&'static str> {
    Some(match (letter, key) {
        (b'r', "resistance" | "r") => "value",
        (b'c', "capacitance" | "cap" | "c") => "value",
        (b'l', "inductance" | "l") => "value",
        (b'r', "ac") => "ac",
        (b'r', "tc" | "tc1") | (b'c' | b'l', "tc1") => "tc1",
        (b'r' | b'c' | b'l', "tc2") => "tc2",
        (b'r', "tce") => "tce",
        (b'r' | b'c' | b'l', "temp") => "temp",
        (b'r' | b'c' | b'l', "dtemp") => "dtemp",
        (b'r' | b'c', "w") => "w",
        (b'r', "l") | (b'c', "l") => "l",
        (b'r' | b'c' | b'l', "m") => "m",
        (b'r' | b'c' | b'l', "scale") => "scale",
        (b'r', "noisy" | "noise") => "noisy",
        (b'c' | b'l', "ic") => "ic",
        (b'l', "nt") => "nt",
        _ => return None,
    })
}

fn kind_of(letter: u8) -> &'static str {
    match letter {
        b'r' => "r",
        b'c' => "c",
        _ => "l",
    }
}

fn what(letter: u8) -> &'static str {
    match letter {
        b'r' => "resistance",
        b'c' => "capacitance",
        _ => "inductance",
    }
}

/// True for parser-built R, C and L devices whose `value` is derived here.
pub(crate) fn is_passive(d: &Device) -> bool {
    matches!(d.name.as_bytes().first(), Some(b'r' | b'c' | b'l'))
        && (d.given.is_some() || !d.model.kind.is_empty())
}

/// Every spelling of a `.model` parameter of type `r`, `c` or `l`.
pub(crate) fn spellings(kind: &str, key: &str) -> impl Iterator<Item = &'static str> {
    let table: &[(&str, &str)] = match kind {
        "r" | "c" | "l" => model_table(kind),
        _ => &[],
    };
    let canonical = table.iter().find(|(s, _)| *s == key).map(|(_, c)| *c);
    let same = move |entry: &&(&str, &str)| Some(entry.1) == canonical;
    table.iter().filter(same).map(|(s, _)| *s)
}

/// Validates a `.model` card of type `r`, `c` or `l` and renames aliases to
/// the canonical parameter names.
pub(crate) fn check_model(kind: &str, params: &mut Params) -> Result<(), String> {
    let table = model_table(kind);
    let mut out = Params::new();
    for (key, &value) in params.iter() {
        let Some(&(_, canonical)) = table.iter().find(|(spelling, _)| spelling == key) else {
            return Err(format!(
                "parameter `{key}` is not supported on a `{kind}` model"
            ));
        };
        if canonical == "r" && (value.is_nan() || value <= 0.0) {
            // ngspice ignores a non-positive default resistance.
            continue;
        }
        if canonical == "tnom" && value <= ABSOLUTE_ZERO {
            return Err("model `tnom` must be above absolute zero (-273.15 C)".into());
        }
        out.insert(canonical.to_string(), value);
    }
    *params = out;
    Ok(())
}

fn positive(s: &str, what: &str) -> Result<f64, String> {
    let v = crate::parse::num(s)?;
    if v > 0.0 {
        Ok(v)
    } else {
        Err(format!("{what} must be greater than zero, got `{s}`"))
    }
}

/// The field whose value wins over every other value of an R, C or L card.
///
/// ngspice first reads `[<value>] [<model> | r=]` and then one more value. That
/// last one it applies after the rest of the card.
fn leading_value(letter: u8, fields: &[String], models: &HashMap<String, Model>) -> Option<usize> {
    let plain = |i: usize| {
        fields.get(i).is_some_and(|t| {
            !t.contains('=')
                && !models.contains_key(t.as_str())
                && t.starts_with(|c: char| matches!(c, '+' | '-' | '.') || c.is_ascii_digit())
        })
    };
    let head = usize::from(plain(0));
    let next = fields.get(head)?.as_str();
    let short = next
        .split_once('=')
        .is_some_and(|(k, _)| k.as_bytes() == [letter]);
    if short && head == 1 {
        return Some(head);
    }
    let at = head + usize::from(short || models.contains_key(next));
    plain(at).then_some(at)
}

/// Fills `d` from the fields after the two terminals of an R, C or L card.
pub(crate) fn parse_fields(
    letter: u8,
    fields: &[String],
    models: &HashMap<String, Model>,
    d: &mut Device,
    limits: crate::Limits,
) -> Result<(), String> {
    let mut given: Option<f64> = None;
    // Negative elements occur in active compensation networks.
    // This does not permit negative values inferred from model geometry.
    let element_value = |token: &str| {
        let v = crate::parse::num(token)?;
        match letter {
            // ngspice keeps a resistance away from zero.
            b'r' => Ok(v.abs().max(1e-12).copysign(if v < 0. { v } else { 1. })),
            _ if v != 0. => Ok(v),
            _ => positive(token, what(letter)),
        }
    };
    let mut model: Option<&Model> = None;
    let mut params = Params::new();
    let mut i = 0;
    let mut leading = None;
    let lead = leading_value(letter, fields, models);
    while i < fields.len() {
        let t = fields[i].as_str();
        i += 1;
        if let Some((key, text)) = t.split_once('=') {
            let (k, _) = crate::parse::kv(t, limits)?;
            let Some(name) = instance_key(letter, key) else {
                return Err(format!("parameter `{k}` is not supported on this device"));
            };
            let v = match name {
                "value" => element_value(text)?,
                "temp" => {
                    let v = crate::parse::num(text)?;
                    if v <= ABSOLUTE_ZERO {
                        return Err("instance temperature must exceed absolute zero".into());
                    }
                    v
                }
                "m" if letter != b'l' => crate::parse::num(text)?,
                "m" | "scale" | "ac" => {
                    let v = crate::parse::num(text)?;
                    if v == 0. {
                        return Err(format!("`{name}` must not be zero"));
                    }
                    v
                }
                "w" | "l" => positive(text, &format!("`{name}`"))?,
                "nt" => {
                    let v = crate::parse::num(text)?;
                    if v < 0.0 {
                        return Err("`nt` must not be negative".into());
                    }
                    v
                }
                "noisy" => {
                    let v = crate::parse::num(text)?;
                    if v != 0. && v != 1. {
                        return Err("Use noisy=0 or noisy=1".into());
                    }
                    v
                }
                _ => crate::parse::num(text)?,
            };
            if name == "value" {
                given = Some(v);
                if lead == Some(i - 1) {
                    leading = given;
                }
            } else {
                params.insert(name.to_string(), v);
            }
            // `tc=<tc1> <tc2>` of the resistor card.
            if letter == b'r' && key == "tc" {
                if let Some(next) = fields.get(i) {
                    if !next.contains('=')
                        && !models.contains_key(next.as_str())
                        && next.starts_with(|c: char| c == '+' || c == '-' || c.is_ascii_digit())
                    {
                        let v = crate::parse::num(next)?;
                        params.insert("tc2".into(), v);
                        i += 1;
                    }
                }
            }
        } else if let Some(m) = models.get(t) {
            if m.kind != kind_of(letter) {
                return Err(format!(
                    "model `{t}` is type `{}` but this device needs `{}`",
                    m.kind,
                    kind_of(letter)
                ));
            }
            if model.replace(m).is_some() {
                return Err("more than one model is named".into());
            }
        } else if t.starts_with(|c: char| c == '+' || c == '-' || c == '.' || c.is_ascii_digit()) {
            given = Some(element_value(t)?);
            if lead == Some(i - 1) {
                leading = given;
            }
        } else {
            return Err(format!("unknown model `{t}`"));
        }
    }
    if params.contains_key("temp") && params.contains_key("dtemp") {
        return Err(format!(
            "Choose either temp or dtemp for a {}",
            match letter {
                b'r' => "resistor",
                b'c' => "capacitor",
                _ => "inductor",
            }
        ));
    }
    if given.is_none() && model.is_none() {
        return Err(format!(
            "expected `<n+> <n-> <{}>` or a model name",
            what(letter)
        ));
    }
    d.given = leading.or(given);
    d.params = params;
    if let Some(m) = model {
        d.model = m.clone();
    }
    Ok(())
}

fn model(d: &Device, key: &str) -> Option<f64> {
    d.model.params.get(key).copied()
}

fn inst(d: &Device, key: &str) -> Option<f64> {
    d.params.get(key).copied()
}

/// Nagaoka coefficient by Lundin's formula, as in the reference simulator.
fn lundin(length: f64, csect: f64) -> f64 {
    const PI: f64 = PI_SOLENOID;
    if csect < 1e-12 || length < 1e-6 {
        return 1.0;
    }
    let x = (csect / PI).sqrt() * 2.0 / length;
    let xx = x * x;
    let xxxx = xx * xx;
    if x < 1.0 {
        let num = 1.0 + 0.383901 * xx + 0.017108 * xxxx;
        let den = 1.0 + 0.258952 * xx;
        num / den - 4.0 * x / (3.0 * PI)
    } else {
        let num = ((4.0 * x).ln() - 0.5) * (1.0 + 0.383901 / xx + 0.017108 / xxxx);
        let den = 1.0 + 0.258952 / xx;
        let kk = 0.093842 / xx + 0.002029 / xxxx - 0.000801 / (xx * xxxx);
        2.0 * (num / den + kk) / (PI * x)
    }
}

/// One-turn inductance of the solenoid model.
fn specific_inductance(d: &Device) -> f64 {
    let dia = model(d, "dia");
    let csect = match dia {
        Some(dia) => PI_SOLENOID * dia * dia / 4.0,
        None => model(d, "csect").unwrap_or(0.0),
    };
    let length = model(d, "length");
    let mut spec = match length {
        Some(l) if l > 0.0 => model(d, "mu").unwrap_or(1.0) * MU0 * csect / l,
        _ => 0.0,
    };
    if let Some(l) = length {
        if dia.is_some() || model(d, "csect").is_some() {
            spec *= lundin(l, csect);
        }
    }
    spec
}

/// The element value at the model's nominal temperature, before the
/// temperature factor, `scale` and `m`.
pub(crate) fn nominal(d: &Device) -> Result<f64, String> {
    let name = &d.name;
    match d.name.as_bytes()[0] {
        b'r' => {
            if let Some(g) = d.given {
                return Ok(g);
            }
            let w = inst(d, "w")
                .or_else(|| model(d, "defw"))
                .unwrap_or(DEFAULT_WIDTH);
            let l = inst(d, "l")
                .or_else(|| model(d, "defl"))
                .unwrap_or(DEFAULT_WIDTH);
            let rsh = model(d, "rsh").unwrap_or(0.0);
            let narrow = model(d, "narrow").unwrap_or(0.0);
            let short = model(d, "short").unwrap_or(0.0);
            if l * w * rsh > 0.0 {
                // A strip pinched to exactly zero width has zero
                // conductance. The instance can still supply a distinct
                // AC resistance. Never infer an open from overflow.
                if w == 2. * narrow && l > 2. * short && (l - 2. * short).is_finite() {
                    return Ok(f64::INFINITY);
                }
                let r = (l - 2.0 * short) / (w - 2.0 * narrow) * rsh;
                if !(r.is_finite() && r > 0.0) {
                    return Err(format!(
                        "{name}: model geometry gives a non-positive resistance"
                    ));
                }
                Ok(r)
            } else if let Some(r) = model(d, "r") {
                Ok(r)
            } else {
                Err(format!(
                    "{name}: no resistance: give a value or a model with `r` or `rsh`"
                ))
            }
        }
        b'c' => {
            if let Some(g) = d.given {
                return Ok(g);
            }
            if let Some(c) = model(d, "cap") {
                return Ok(c);
            }
            let w = inst(d, "w")
                .or_else(|| model(d, "defw"))
                .unwrap_or(DEFAULT_WIDTH);
            // The reference simulator ignores the model default length.
            let l = inst(d, "l").unwrap_or(0.0);
            let del = model(d, "del");
            let narrow = model(d, "narrow").or(del.map(|v| 2.0 * v)).unwrap_or(0.0);
            let short = model(d, "short").or(del.map(|v| 2.0 * v)).unwrap_or(0.0);
            let thick = model(d, "thick");
            let cj = match model(d, "cj") {
                Some(cj) => cj,
                None => match thick {
                    Some(t) if t > 0.0 => match model(d, "di") {
                        Some(di) => di * EPS0 / t,
                        None => EPS_SIO2 / t,
                    },
                    _ => 0.0,
                },
            };
            let cjsw = model(d, "cjsw").unwrap_or(0.0);
            Ok(cj * (w - narrow) * (l - short) + cjsw * 2.0 * ((l - short) + (w - narrow)))
        }
        _ => {
            if let Some(g) = d.given {
                return Ok(g);
            }
            let spec = specific_inductance(d);
            if let Some(nt) = inst(d, "nt") {
                return Ok(spec * nt * nt);
            }
            Ok(match model(d, "ind") {
                Some(l) => l,
                None => {
                    let nt = model(d, "nt").unwrap_or(0.0);
                    nt * nt * spec
                }
            })
        }
    }
}

fn tnom_of(d: &Device, option: f64) -> f64 {
    model(d, "tnom").unwrap_or(option)
}

/// Instance temperature in Celsius: `temp` wins over `dtemp`.
pub(crate) fn instance_temp(d: &Device, circuit_temp: f64) -> f64 {
    match inst(d, "temp") {
        Some(t) => t,
        None => circuit_temp + inst(d, "dtemp").unwrap_or(0.0),
    }
}

/// Multiplier applied to the nominal value by temperature.
fn factor(d: &Device, circuit_temp: f64, tnom_option: f64) -> f64 {
    let diff = instance_temp(d, circuit_temp) - tnom_of(d, tnom_option);
    let tc1 = inst(d, "tc1").or_else(|| model(d, "tc1")).unwrap_or(0.0);
    let tc2 = inst(d, "tc2").or_else(|| model(d, "tc2")).unwrap_or(0.0);
    if d.name.starts_with('r') {
        let tce = inst(d, "tce").or_else(|| model(d, "tce"));
        if let Some(tce) = tce {
            return 1.01_f64.powf(tce * diff);
        }
        ((tc2 * diff) + tc1) * diff + 1.0
    } else {
        1.0 + tc1 * diff + tc2 * diff * diff
    }
}

fn mult(d: &Device) -> f64 {
    inst(d, "m").unwrap_or(1.0)
}

fn scale(d: &Device) -> f64 {
    inst(d, "scale").unwrap_or(1.0)
}

/// Effective stamped value at the circuit temperature.
pub(crate) fn effective(d: &Device, temp: f64, tnom: f64) -> Result<f64, String> {
    let t = instance_temp(d, temp);
    if !(t.is_finite() && t > ABSOLUTE_ZERO) {
        return Err(format!(
            "{}: instance temperature is not above absolute zero",
            d.name
        ));
    }
    let nominal = nominal(d)?;
    let tc = factor(d, temp, tnom);
    let raw = nominal * tc * scale(d);
    let m = mult(d);
    let value = match d.name.as_bytes()[0] {
        b'c' => raw * m,
        _ => raw / m,
    };
    let ok = match d.name.as_bytes()[0] {
        b'r' => {
            value != 0.
                && (value.is_finite()
                    || m == 0.
                    || (nominal == f64::INFINITY && d.given.is_none() && tc.is_finite() && tc > 0.))
        }
        // A negative element, multiplier or scale is meant. A sign that
        // geometry or temperature turns is not.
        b'c' | b'l' if d.given.is_some_and(|v| v < 0.) ^ (scale(d) < 0.) ^ (m < 0.) => {
            value.is_finite() && value <= 0.
        }
        _ => value.is_finite() && value >= 0.0,
    };
    if !ok {
        return Err(format!(
            "{}: the {} {value:e} is not valid at {t} C (check tc1, tc2, tce, geometry and scale)",
            d.name,
            what(d.name.as_bytes()[0])
        ));
    }
    Ok(value)
}

/// Recomputes one device after its nominal value or temperature changed.
pub(crate) fn refresh_device(d: &mut Device, temp: f64, tnom: f64) -> Result<(), String> {
    if is_passive(d) {
        d.value = effective(d, temp, tnom)?;
    }
    Ok(())
}

/// Recomputes every R, C and L for the circuit temperature and `tnom`.
pub(crate) fn refresh(c: &mut Circuit) -> Result<(), String> {
    let tnom = c.options.get("tnom").copied().unwrap_or(27.);
    let temp = c.temp;
    for d in &mut c.devices {
        refresh_device(d, temp, tnom)?;
    }
    Ok(())
}

/// Value perturbed by `.dc` and `.sens` (nominal, before temperature, scale and m).
pub(crate) fn nominal_value(d: &Device) -> f64 {
    if is_passive(d) {
        nominal(d).unwrap_or(d.value)
    } else {
        match d.source.multiplier() {
            0. => d.value,
            m => d.value / m,
        }
    }
}

pub(crate) fn set_nominal(d: &mut Device, v: f64, temp: f64, tnom: f64) -> Result<(), String> {
    if is_passive(d) {
        d.given = Some(v);
        refresh_device(d, temp, tnom)
    } else {
        d.value = v * d.source.multiplier();
        Ok(())
    }
}

/// Inductance without the parallel multiplier, as used by mutual coupling.
pub(crate) fn raw_inductance(d: &Device) -> f64 {
    d.value * mult(d)
}

/// Capacitance without the multiplier. ngspice limits the step by the charge
/// on it, also for `m=0`.
pub(crate) fn single_capacitance(c: &Circuit, d: &Device) -> f64 {
    let m = mult(d);
    if m != 0. {
        return d.value / m;
    }
    let tnom = c.options.get("tnom").copied().unwrap_or(27.);
    nominal(d).map_or(0., |v| v * factor(d, c.temp, tnom) * scale(d))
}

/// AC conductance of a resistor with an `ac=` value.
pub(crate) fn ac_conductance(c: &Circuit, d: &Device) -> Option<f64> {
    if !d.name.starts_with('r') || !is_passive(d) {
        return None;
    }
    let ac = inst(d, "ac")?;
    let tnom = c.options.get("tnom").copied().unwrap_or(27.);
    Some(mult(d) / (ac * factor(d, c.temp, tnom) * scale(d)))
}

/// Thermal and flicker noise of a resistor at the operating point.
pub(crate) struct ResistorNoise {
    /// Thermal current noise density, A^2/Hz.
    pub thermal: f64,
    /// Flicker current noise at 1 Hz, A^2/Hz.
    pub flicker: f64,
    /// Frequency exponent of the flicker noise.
    pub exponent: f64,
}

pub(crate) fn resistor_noise(
    c: &Circuit,
    d: &Device,
    x: &[f64],
) -> Result<Option<ResistorNoise>, String> {
    if inst(d, "noisy") == Some(0.) {
        return Ok(None);
    }
    if d.given.is_none() && d.value == f64::INFINITY && nominal(d)? == f64::INFINITY {
        return Ok(None);
    }
    if inst(d, "m") == Some(0.) {
        return Ok(None);
    }
    if !d.value.is_finite() || d.value == 0. {
        return Err(format!("Invalid resistance on {}", d.name));
    }
    let kelvin = if is_passive(d) {
        instance_temp(d, c.temp)
    } else {
        inst(d, "temp").unwrap_or_else(|| c.temp + inst(d, "dtemp").unwrap_or(0.))
    } + 273.15;
    if !(kelvin.is_finite() && kelvin > 0.) {
        return Err(format!("Invalid temperature for {}", d.name));
    }
    let g = 1. / d.value;
    let thermal = 4. * small::BOLTZMANN * kelvin * g;
    if !is_passive(d) {
        return Ok(Some(ResistorNoise {
            thermal,
            flicker: 0.,
            exponent: 1.,
        }));
    }
    let m = mult(d);
    let current = (x[d.nodes[0]] - x[d.nodes[1]]) * g;
    let kf = model(d, "kf").unwrap_or(0.0);
    let af = model(d, "af").unwrap_or(1.0);
    let ef = model(d, "ef").unwrap_or(1.0);
    let area = if inst(d, "w").is_some() || inst(d, "l").is_some() {
        let w = inst(d, "w")
            .or_else(|| model(d, "defw"))
            .unwrap_or(DEFAULT_WIDTH);
        let l = inst(d, "l")
            .or_else(|| model(d, "defl"))
            .unwrap_or(DEFAULT_WIDTH);
        let narrow = model(d, "narrow").unwrap_or(0.0);
        let short = model(d, "short").unwrap_or(0.0);
        (l - 2. * short).powf(model(d, "lf").unwrap_or(1.0))
            * (w - 2. * narrow).powf(model(d, "wf").unwrap_or(1.0))
    } else {
        1.0
    };
    if !(area.is_finite() && area > 0.) {
        return Err(format!("{}: invalid flicker noise area", d.name));
    }
    let flicker = if kf == 0. {
        0.
    } else {
        m * kf * (current / m).abs().powf(af) / area
    };
    if !flicker.is_finite() {
        return Err(format!("{}: invalid flicker noise", d.name));
    }
    Ok(Some(ResistorNoise {
        thermal,
        flicker,
        exponent: ef,
    }))
}

/// `@device[parameter]` queries for passive parameters.
pub(crate) fn query(c: &Circuit, d: &Device, field: &str) -> Option<f64> {
    if !is_passive(d) {
        return None;
    }
    let letter = d.name.as_bytes()[0];
    let tnom = c.options.get("tnom").copied().unwrap_or(27.);
    let temp = c.temp;
    match field {
        "resistance" if letter == b'r' => nominal(d).ok(),
        "capacitance" if letter == b'c' => Some(d.value),
        "inductance" if letter == b'l' => Some(nominal(d).ok()? * factor(d, temp, tnom) * scale(d)),
        "temp" => Some(inst(d, "temp").unwrap_or(temp)),
        "dtemp" => Some(if inst(d, "temp").is_some() {
            0.
        } else {
            inst(d, "dtemp").unwrap_or(0.)
        }),
        "m" => Some(mult(d)),
        "scale" => Some(scale(d)),
        "tc1" => Some(inst(d, "tc1").unwrap_or(0.)),
        "tc2" => Some(inst(d, "tc2").unwrap_or(0.)),
        "tce" if letter == b'r' => Some(inst(d, "tce").unwrap_or(0.)),
        "w" if letter != b'l' => Some(
            inst(d, "w")
                .or_else(|| model(d, "defw"))
                .unwrap_or(DEFAULT_WIDTH),
        ),
        "l" if letter == b'r' => Some(
            inst(d, "l")
                .or_else(|| model(d, "defl"))
                .unwrap_or(DEFAULT_WIDTH),
        ),
        "l" if letter == b'c' => Some(inst(d, "l").unwrap_or(0.0)),
        _ => None,
    }
}
