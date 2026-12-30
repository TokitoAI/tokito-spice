//! Vectors, plots and number formatting for the control interpreter.
use crate::{Plot, Trace};

/// A real or complex vector. Never empty.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Vector {
    pub re: Vec<f64>,
    pub im: Option<Vec<f64>>,
}

impl Vector {
    pub fn scalar(x: f64) -> Self {
        Self {
            re: vec![x],
            im: None,
        }
    }
    pub fn real(re: Vec<f64>) -> Self {
        Self { re, im: None }
    }
    pub fn complex(re: Vec<f64>, im: Vec<f64>) -> Self {
        Self { re, im: Some(im) }
    }
    pub fn len(&self) -> usize {
        self.re.len()
    }
    pub fn is_complex(&self) -> bool {
        self.im.is_some()
    }
    pub fn at(&self, i: usize) -> (f64, f64) {
        (self.re[i], self.im.as_ref().map_or(0.0, |v| v[i]))
    }
}

/// One named vector of a plot.
#[derive(Debug, Clone)]
pub(super) struct Slot {
    /// Lower-case lookup key (`out`, `v1#branch`, `time`).
    pub key: String,
    /// Name used for the exported trace.
    pub shown: String,
    pub unit: String,
    pub data: Vector,
    /// Whether the vector is written to the returned [`Plot`]s.
    pub export: bool,
}

/// An interpreter plot: either the constants plot, the result of one analysis or a scratch plot.
#[derive(Debug, Clone, Default)]
pub(super) struct IPlot {
    pub title: String,
    pub axis: String,
    /// Key of the default scale vector.
    pub scale: Option<String>,
    pub slots: Vec<Slot>,
    /// Original abscissa, used when the plot has no scale vector.
    pub xs: Vec<f64>,
    /// Names and lengths of the engine plots merged into this one (nested `.dc` sweeps).
    pub chunks: Vec<(String, usize)>,
}

/// Canonical lookup key of a vector name: `v(x)` is `x`, `i(src)` is `src#branch`.
pub(super) fn canon(name: &str) -> String {
    let n: String = name.trim().to_ascii_lowercase();
    if let Some(inner) = n.strip_prefix("v(").and_then(|r| r.strip_suffix(')')) {
        let inner = inner.trim();
        if !inner.contains(',') && !inner.is_empty() {
            return inner.to_string();
        }
        let parts: Vec<&str> = inner.split(',').map(str::trim).collect();
        if parts.len() == 2 && parts[1] == "0" {
            return parts[0].to_string();
        }
        return format!("v({})", parts.join(","));
    }
    if let Some(inner) = n.strip_prefix("i(").and_then(|r| r.strip_suffix(')')) {
        return format!("{}#branch", inner.trim());
    }
    n
}

fn scale_for(axis: &str) -> Option<&'static str> {
    match axis {
        "Hz" => Some("frequency"),
        "s" => Some("time"),
        "V" => Some("v-sweep"),
        "A" => Some("i-sweep"),
        "Celsius" => Some("temp-sweep"),
        "Ohms" => Some("res-sweep"),
        _ => None,
    }
}

impl IPlot {
    pub fn find(&self, key: &str) -> Option<usize> {
        self.slots.iter().position(|s| s.key == key)
    }

    pub fn put(&mut self, key: &str, shown: &str, unit: &str, data: Vector, export: bool) {
        if let Some(i) = self.find(key) {
            let s = &mut self.slots[i];
            s.data = data;
            // A computed result replaces the vector but keeps its place and exported name.
        } else {
            self.slots.push(Slot {
                key: key.to_string(),
                shown: shown.to_string(),
                unit: unit.to_string(),
                data,
                export,
            });
        }
    }

    /// Builds an interpreter plot from the plots one analysis produced. Nested `.dc` sweeps
    /// arrive as several engine plots and are concatenated like ngspice does.
    pub fn from_engine(batch: &[Plot]) -> Result<Self, String> {
        let first = batch.first().ok_or("analysis returned no plot")?;
        let mut ip = IPlot {
            title: first.name.split(" · ").next().unwrap_or("").to_string(),
            axis: first.axis.clone(),
            chunks: batch.iter().map(|p| (p.name.clone(), p.x.len())).collect(),
            ..Default::default()
        };
        ip.xs = batch.iter().flat_map(|p| p.x.iter().copied()).collect();
        if let Some(scale) = scale_for(&first.axis) {
            ip.scale = Some(scale.into());
            ip.slots.push(Slot {
                key: scale.into(),
                shown: scale.into(),
                unit: first.axis.clone(),
                data: Vector::real(ip.xs.clone()),
                export: false,
            });
        }
        let mut i = 0;
        while i < first.traces.len() {
            let t = &first.traces[i];
            let paired = first
                .traces
                .get(i + 1)
                .is_some_and(|n| n.unit == "deg" && n.name == format!("phase({})", t.name));
            let gather = |k: usize| -> Vec<f64> {
                batch
                    .iter()
                    .flat_map(|p| {
                        p.traces
                            .get(k)
                            .map(|t| t.values.clone())
                            .unwrap_or_default()
                    })
                    .collect()
            };
            let data = if paired {
                let mag = gather(i);
                let ph = gather(i + 1);
                if mag.len() != ph.len() {
                    return Err("inconsistent magnitude and phase traces".into());
                }
                let (re, im) = mag
                    .iter()
                    .zip(&ph)
                    .map(|(m, p)| {
                        let (s, c) = p.to_radians().sin_cos();
                        (m * c, m * s)
                    })
                    .unzip();
                Vector::complex(re, im)
            } else {
                Vector::real(gather(i))
            };
            if data.len() != ip.xs.len() {
                return Err(format!("trace `{}` has an inconsistent length", t.name));
            }
            let key = canon(&t.name);
            if ip.find(&key).is_none() {
                ip.slots.push(Slot {
                    key,
                    shown: t.name.clone(),
                    unit: t.unit.clone(),
                    data,
                    export: true,
                });
            }
            i += if paired { 2 } else { 1 };
        }
        ip.add_aliases();
        Ok(ip)
    }

    /// ngspice names for vectors the engine labels differently.
    fn add_aliases(&mut self) {
        let mut extra: Vec<Slot> = Vec::new();
        for s in &self.slots {
            // d(v(out))/d(r1) is ngspice's `r1`.
            if let Some(target) = s
                .shown
                .rsplit_once(")/d(")
                .and_then(|(_, t)| t.strip_suffix(')'))
            {
                extra.push(Slot {
                    key: target.to_ascii_lowercase(),
                    shown: s.shown.clone(),
                    unit: s.unit.clone(),
                    data: s.data.clone(),
                    export: false,
                });
            }
            if let Some(i) = s
                .shown
                .strip_prefix("real(")
                .and_then(|r| r.strip_suffix(')'))
            {
                if let Some(im) = self.slots.iter().find(|o| o.shown == format!("imag({i})")) {
                    if s.data.len() == 1 {
                        extra.push(Slot {
                            key: i.to_string(),
                            shown: i.to_string(),
                            unit: s.unit.clone(),
                            data: Vector::complex(s.data.re.clone(), im.data.re.clone()),
                            export: false,
                        });
                    }
                }
            }
        }
        for s in extra {
            if self.find(&s.key).is_none() {
                self.slots.push(s);
            }
        }
    }

    /// Converts the plot back to the public representation.
    pub fn to_plots(&self) -> Vec<Plot> {
        let total = self.xs.len();
        let x: Vec<f64> = match self.scale.as_ref().and_then(|k| self.find(k)) {
            Some(i) if self.slots[i].data.len() == total && !self.slots[i].data.is_complex() => {
                self.slots[i].data.re.clone()
            }
            _ => self.xs.clone(),
        };
        let chunks: Vec<(String, usize)> = if self.chunks.is_empty() {
            vec![(self.title.clone(), total)]
        } else {
            self.chunks.clone()
        };
        let mut out = Vec::new();
        let mut at = 0;
        for (name, len) in chunks {
            let mut p = Plot {
                name,
                axis: self.axis.clone(),
                x: x[at..at + len].to_vec(),
                traces: Vec::new(),
            };
            for s in self
                .slots
                .iter()
                .filter(|s| s.export && s.data.len() == total)
            {
                p.traces.push(Trace {
                    name: s.shown.clone(),
                    unit: s.unit.clone(),
                    values: match &s.data.im {
                        Some(im) => (at..at + len).map(|i| s.data.re[i].hypot(im[i])).collect(),
                        None => s.data.re[at..at + len].to_vec(),
                    },
                });
                if let Some(im) = &s.data.im {
                    p.traces.push(Trace {
                        name: format!("phase({})", s.shown),
                        unit: "deg".into(),
                        values: (at..at + len)
                            .map(|i| im[i].atan2(s.data.re[i]).to_degrees())
                            .collect(),
                    });
                }
            }
            at += len;
            if !p.traces.is_empty() {
                out.push(p);
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------------------
// Number formatting (C printf compatible)
// ---------------------------------------------------------------------------------------

/// `%.{digits}e`.
pub(super) fn fmt_e(v: f64, digits: usize) -> String {
    let s = format!("{:.*e}", digits, v);
    match s.split_once('e') {
        Some((m, e)) => {
            let (sign, d) = match e.strip_prefix('-') {
                Some(d) => ('-', d),
                None => ('+', e),
            };
            format!("{m}e{sign}{d:0>2}")
        }
        None => s,
    }
}
