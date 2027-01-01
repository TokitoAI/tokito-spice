//! Netlist parser: turns the lines produced by `expand::expand` into a [`Circuit`].
//!
//! Input contract: one logical card per string, already lower case, continuations
//! joined, parameters substituted and subcircuits flattened. The parser still
//! lower-cases defensively, skips blank and `*` comment lines, and refuses
//! everything it does not model. Nothing is dropped silently: an unknown card,
//! an unknown option, a device parameter without an effect, an unexpanded
//! `{expression}` or a trailing token is an error that names the line and card.
//!
//! Layout of the result:
//! * `nodes[0]` is `"0"` (ground). Other nodes follow in order of first use on a
//!   device line. Ground must be referenced explicitly by a device terminal.
//! * Every voltage constraint (V, E, H, L and voltage-type B) gets a branch
//!   index. Branches are contiguous, start at `nodes.len()` and follow deck order.
//! * `Device::nodes` keeps SPICE terminal order as written (a Q card may have
//!   three or four terminals, a D card two, a J card three, an M card four).
//! * `Device::model` is a copy of the `.model` card the device names.
//!
//! R, C and L cards take a value and/or a `.model` of type `r`, `c` or `l`
//! (geometry, multiplicity, temperature coefficients, see `passive.rs`).
//!
//! Supported cards: R C L K V I E G F H B D Q J M S W and the directives
//! `.model .options/.option/.opt .temp .ic .nodeset .save .meas/.measure .global .op .dc
//! .ac .tran .noise .tf .sens .pz .disto .end`. Numeric device and model
//! parameters are only checked for being finite numbers (and, where the meaning
//! is unambiguous, for sign); their meaning is checked by `semi::evaluate`.

use crate::lossy;
use crate::measure;
use crate::mixed;
use crate::source::Source;
use crate::{number, passive, semi, Circuit, Device, Limits, Model, Params};
use std::collections::{HashMap, HashSet};

const MAX_INPUT_BYTES: usize = 8 << 20;
const MAX_LINES: usize = 1 << 20;
const MAX_LINE_BYTES: usize = 32_768;
const MAX_DEVICES: usize = 4096;
use crate::sparse::MAX_SIZE;
const MAX_NAME_BYTES: usize = 256;
const MAX_MODELS: usize = 4096;
const MAX_ANALYSES: usize = 16;
const MAX_SAVES: usize = 4096;
const MAX_POINTS: f64 = 1e7;
const ABSOLUTE_ZERO: f64 = -273.15;

/// Parses expanded deck lines into a validated circuit.
pub(crate) fn parse(lines: &[String], limits: Limits) -> Result<Circuit, String> {
    Parser::with(limits).run(lines, None)
}

/// Read the expanded temperature settings before validating model values,
/// which may themselves depend on the selected operating temperature.
pub(super) fn configured_temperature(lines: &[String]) -> Result<f64, String> {
    let mut parser = Parser::with(Limits::default());
    let (_, dots) = parser.scan(lines)?;
    let mut c = Circuit {
        temp: 27.,
        ..Circuit::default()
    };
    parser.settings(&mut c, &dots)?;
    Ok(c.temp)
}

pub(super) fn at_temperature(
    lines: &[String],
    temperature: f64,
    limits: Limits,
) -> Result<Circuit, String> {
    Parser::with(limits).run(lines, Some(temperature))
}

// ---------------------------------------------------------------------------
// Cards and tokens
// ---------------------------------------------------------------------------

/// One non-empty, lower-cased line with the byte span of each top-level token.
struct Card {
    line: usize,
    text: String,
    spans: Vec<(usize, usize)>,
}

impl Card {
    fn tok(&self, i: usize) -> &str {
        let (a, b) = self.spans[i];
        &self.text[a..b]
    }

    fn len(&self) -> usize {
        self.spans.len()
    }

    fn name(&self) -> &str {
        self.tok(0)
    }

    /// Raw text after token `i`, trimmed.
    fn after(&self, i: usize) -> &str {
        self.text[self.spans[i].1..].trim()
    }

    /// Tokens from `from` on, with `a = b`, `a= b` and `a =b` joined into `a=b`.
    fn glued(&self, from: usize) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for i in from..self.len() {
            let t = self.tok(i);
            if let Some(last) = out.last_mut() {
                if last.ends_with('=') || t.starts_with('=') {
                    last.push_str(t);
                    continue;
                }
            }
            out.push(t.to_string());
        }
        out
    }

    fn err(&self, msg: impl std::fmt::Display) -> String {
        format!("line {}: `{}`: {msg}", self.line, self.name())
    }
}

/// Splits on whitespace outside parentheses. Parentheses must balance.
fn split(text: &str) -> Result<Vec<(usize, usize)>, String> {
    let mut spans = Vec::new();
    let mut depth = 0usize;
    let mut start = None;
    for (i, c) in text.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth = depth
                    .checked_sub(1)
                    .ok_or_else(|| "unbalanced `)`".to_string())?
            }
            _ => {}
        }
        if c.is_ascii_whitespace() && depth == 0 {
            if let Some(s) = start.take() {
                spans.push((s, i));
            }
        } else if start.is_none() {
            start = Some(i);
        }
    }
    if depth != 0 {
        return Err("a `(` is never closed".into());
    }
    if let Some(s) = start {
        spans.push((s, text.len()));
    }
    Ok(spans)
}

pub(crate) fn num(s: &str) -> Result<f64, String> {
    match number(s) {
        Ok(v) if v.is_finite() => Ok(v),
        Ok(_) => Err(format!("`{s}` is not a finite number")),
        Err(e) => Err(format!("`{s}` is not a number ({e})")),
    }
}

fn positive(s: &str, what: &str) -> Result<f64, String> {
    let v = num(s)?;
    if v > 0.0 {
        Ok(v)
    } else {
        Err(format!("{what} must be greater than zero, got `{s}`"))
    }
}

fn count(s: &str, what: &str, max: f64) -> Result<f64, String> {
    count_within(s, what, max, Limits::Bounded)
}

/// A whole number from 1 up to `max`, which only a bounded run enforces. No
/// run accepts a count it cannot index.
fn count_within(s: &str, what: &str, max: f64, limits: Limits) -> Result<f64, String> {
    let v = num(s)?;
    if v >= 1.0 && v.fract() == 0.0 && v < usize::MAX as f64 && !limits.exceeds_f64(v, max) {
        Ok(v)
    } else {
        Err(format!(
            "{what} must be a whole number from 1 to {max}, got `{s}`"
        ))
    }
}

fn is_ident(s: &str, limits: Limits) -> bool {
    let mut c = s.chars();
    !limits.exceeds(s.len(), MAX_NAME_BYTES)
        && c.next().is_some_and(|c| c.is_ascii_lowercase() || c == '_')
        && c.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

fn name_char(c: char) -> bool {
    c.is_ascii_alphanumeric()
        || matches!(
            c,
            '_' | '.' | '#' | ':' | '~' | '-' | '+' | '@' | '/' | '!' | '%' | '[' | ']'
        )
}

fn valid_name(s: &str, limits: Limits) -> bool {
    !s.is_empty() && !limits.exceeds(s.len(), MAX_NAME_BYTES) && s.chars().all(name_char)
}

/// `name=value` with an identifier name and a finite numeric value.
pub(crate) fn kv(tok: &str, limits: Limits) -> Result<(String, f64), String> {
    let Some((k, v)) = tok.split_once('=') else {
        return Err(format!(
            "`{tok}` is not a `name=value` parameter (flags and bare words are not supported)"
        ));
    };
    if !is_ident(k, limits) {
        return Err(format!("`{k}` is not a valid parameter name in `{tok}`"));
    }
    if v.contains('=') {
        return Err(format!("`{tok}` has more than one `=`"));
    }
    // `version` is a text selector in ngspice, not a physical literal.
    let value = if k == "version" {
        crate::version_selector(v).ok_or_else(|| format!("`{v}` is not a number"))
    } else {
        num(v)
    };
    Ok((
        k.to_string(),
        value.map_err(|e| format!("parameter `{k}`: {e}"))?,
    ))
}

/// Splits a linear controlled source into its first `n` words and its gain.
/// Current outputs take multipliers after it. As in ngspice, the last one
/// counts, and none counts after a keyed gain.
fn gain(args: &[String], n: usize, letter: u8) -> Option<(&[String], Result<f64, String>)> {
    let (head, tail) = args.split_at_checked(n)?;
    let (first, rest) = tail.split_first()?;
    let known = rest.iter().all(|t| t.starts_with("m=")) && matches!(letter, b'g' | b'f');
    if head.iter().any(|t| t.contains('=')) || !(rest.is_empty() || known) {
        return None;
    }
    let (gain, m) = match first.strip_prefix("gain=") {
        Some(gain) => (gain, None),
        None => (
            first.as_str(),
            rest.last().and_then(|t| t.strip_prefix("m=")),
        ),
    };
    if gain.contains('=') {
        return None;
    }
    Some((head, num(gain).and_then(|g| Ok(g * m.map_or(Ok(1.), num)?))))
}

/// Takes the multipliers out of a current source. The last one counts.
fn multiplied(spec: &str) -> Result<(String, f64), String> {
    let mut rest = spec.trim_end().to_owned();
    let mut m = None;
    let mut end = rest.len();
    while let Some(at) = rest[..end].rfind("m=") {
        end = at;
        if !(at == 0 || rest[..at].ends_with(char::is_whitespace)) {
            continue;
        }
        let tail = rest[at + 2..].trim_start();
        let length = tail.find(char::is_whitespace).unwrap_or(tail.len());
        let (value, after) = tail.split_at(length);
        let value = num(value)?;
        rest = format!("{}{after}", rest[..at].trim_end());
        end = end.min(rest.len());
        m.get_or_insert(value);
    }
    Ok((rest, m.unwrap_or(1.)))
}

/// Splits tokens into leading positional words and trailing `name=value` pairs.
fn split_args(tokens: &[String], limits: Limits) -> Result<(Vec<&str>, Params), String> {
    let mut positional = Vec::new();
    let mut params = Params::new();
    for t in tokens {
        if t.contains('=') {
            let (k, v) = kv(t, limits)?;
            params.insert(k, v);
        } else if params.is_empty() {
            positional.push(t.as_str());
        } else {
            return Err(format!(
                "`{t}` follows a name=value parameter; positional fields must come first"
            ));
        }
    }
    Ok((positional, params))
}

/// Names the values of `ic=vds,vgs,vbs`, whose commas may be spaces by now.
fn initial_vector(args: &mut Vec<String>, letter: u8) {
    let names: &[&str] = match letter {
        b'm' => &["icvds", "icvgs", "icvbs"],
        b'j' | b'z' => &["icvds", "icvgs"],
        b'q' => &["icvbe", "icvce"],
        _ => return,
    };
    let Some(at) = args.iter().position(|a| a.starts_with("ic=")) else {
        return;
    };
    let more = args[at + 1..].iter().take_while(|a| !a.contains('='));
    let end = at + 1 + more.count();
    let text = args[at..end].join(" ").replace(',', " ");
    let values: Vec<_> = text["ic=".len()..].split_whitespace().collect();
    if (2..=names.len()).contains(&values.len()) {
        let named = names.iter().zip(values).map(|(n, v)| format!("{n}={v}"));
        args.splice(at..end, named.collect::<Vec<_>>());
    }
}

// ---------------------------------------------------------------------------
// Parser state
// ---------------------------------------------------------------------------

/// Numeric suffixes only. Exact dotted references remain legal names.
pub(super) fn bin_family(name: &str) -> Option<&str> {
    let (family, suffix) = name.rsplit_once('.')?;
    (!family.is_empty() && !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()))
        .then_some(family)
}

struct MosBin {
    name: String,
    lengths: [f64; 2],
    widths: [f64; 2],
}

impl MosBin {
    fn new(name: &str, p: &Params) -> Option<Self> {
        Some(Self {
            name: name.to_string(),
            lengths: [*p.get("lmin")?, *p.get("lmax")?],
            widths: [*p.get("wmin")?, *p.get("wmax")?],
        })
    }

    fn contains(&self, l: f64, w: f64) -> bool {
        // ngspice-42 accepts either endpoint within a nanometre.
        let fits = |v: f64, [lo, hi]: [f64; 2]| {
            (lo < v && v < hi) || (v - lo).abs() < 1e-9 || (v - hi).abs() < 1e-9
        };
        fits(l, self.lengths) && fits(w, self.widths)
    }
}

#[derive(Default)]
struct Parser {
    limits: Limits,
    warnings: Vec<String>,
    mixed: mixed::Netlist,
    xmodels: HashMap<String, mixed::XModel>,
    analog_models: HashMap<String, std::sync::Arc<crate::analog::CardModel>>,
    xnames: HashSet<String>,
    xline: usize,
    nodes: Vec<String>,
    index: HashMap<String, usize>,
    ground_used: bool,
    devices: Vec<Device>,
    device_lines: Vec<usize>,
    by_name: HashMap<String, usize>,
    models: HashMap<String, Model>,
    numerical: HashMap<String, std::sync::Arc<crate::cider::Spec>>,
    bins: HashMap<String, Vec<MosBin>>,
    scale: f64,
    wnflag: bool,
    pairs: HashSet<(String, String)>,
    extra: Vec<Device>, // further devices produced by the card just parsed (U lines)
}

impl mixed::Host for Parser {
    fn analog(&mut self, name: &str) -> Result<usize, String> {
        self.node(name)
    }
    fn digital(&mut self, name: &str) -> Result<usize, String> {
        if !valid_name(name, self.limits) {
            return Err(format!("invalid digital node {name}"));
        }
        if let Some(k) = self.mixed.dnodes.iter().position(|n| n == name) {
            return Ok(k);
        }
        let k = self.mixed.dnodes.len();
        if self.limits.exceeds(k + 1, 4096) {
            return Err("too many digital nodes".into());
        }
        self.mixed.dnodes.push(name.into());
        self.mixed.values.push(mixed::Dig::initial());
        Ok(k)
    }
    fn source(&mut self, _letter: u8, name: String, p: usize, n: usize) -> usize {
        let k = self.devices.len();
        self.ground_used |= p == 0 || n == 0;
        self.by_name.insert(name.clone(), k);
        self.device_lines.push(self.xline);
        self.devices.push(Device {
            name,
            nodes: vec![p, n],
            ..Default::default()
        });
        k
    }
    fn model(&self, name: &str) -> Option<mixed::XModel> {
        self.xmodels.get(name).cloned()
    }
}
impl Parser {
    fn with(limits: Limits) -> Self {
        Self {
            limits,
            ..Self::default()
        }
    }
    fn run(mut self, lines: &[String], temperature: Option<f64>) -> Result<Circuit, String> {
        if self.limits.exceeds(lines.len(), MAX_LINES) {
            return Err(format!(
                "the netlist has {} lines; the limit is {MAX_LINES}",
                lines.len()
            ));
        }
        self.nodes.push("0".into());
        self.index.insert("0".into(), 0);

        let (elements, dots) = self.scan(lines)?;
        let mut circuit = Circuit {
            temp: 27.,
            limits: self.limits,
            ..Circuit::default()
        };
        self.settings(&mut circuit, &dots)?;
        if let Some(t) = temperature {
            circuit.temp = t;
        }
        self.scale = circuit.options.get("scale").copied().unwrap_or(1.);
        self.wnflag = circuit.options.get("wnflag").copied().unwrap_or(0.) != 0.;
        let mut expanded_parameters = 0usize;
        for card in &elements {
            circuit.distributed |= card.name().starts_with(['o', 'p', 'u', 'y']);
            if self.limits.exceeds(self.devices.len() + 1, MAX_DEVICES) {
                return Err(format!("more than {MAX_DEVICES} devices"));
            }
            if card.name().starts_with('a') {
                self.xline = card.line;
                if !self.xnames.insert(card.name().into()) {
                    return Err(card.err("duplicate A-device"));
                }
                let (text, supply) =
                    if let Some((text, v)) = card.text.rsplit_once(" __bridge_vcc=") {
                        (text, Some(num(v)?))
                    } else {
                        (card.text.as_str(), None)
                    };
                let tokens = mixed::tokens(text).map_err(|e| card.err(e))?;
                if let Some(model) = tokens
                    .last()
                    .and_then(|n| self.analog_models.get(n))
                    .cloned()
                {
                    let blocks = crate::analog::instances(&tokens, &model, &mut self)
                        .map_err(|e| card.err(e))?;
                    let multi = blocks.len() > 1;
                    if multi
                        && matches!(*model, crate::analog::CardModel::Winding(_))
                        && !self.warnings.iter().any(|s| s.starts_with("LCOUPLE"))
                    {
                        self.warnings.push("LCOUPLE follows ngspice 47 AC flux polarity. Check phase against transient results or use K-coupled inductors.".into());
                    }
                    for (i, (k, block)) in blocks.into_iter().enumerate() {
                        let output = &mut self.devices[k];
                        self.by_name.remove(&output.name);
                        output.branch = output.name.starts_with('v').then_some(usize::MAX);
                        output.name = if !multi {
                            card.name().into()
                        } else {
                            format!("{}#i{}", card.name(), i + 1)
                        };
                        output.analog = Some(Box::new(block));
                        self.by_name.insert(output.name.clone(), k);
                    }
                } else {
                    let mut inst = mixed::parse_card(text, &mut self).map_err(|e| card.err(e))?;
                    inst.supply = supply;
                    self.mixed.insts.push(inst);
                }
                if self
                    .limits
                    .exceeds(self.mixed.insts.len() + self.devices.len(), MAX_DEVICES)
                {
                    return Err(card.err("too many devices"));
                }
                continue;
            }
            let device = self.element(card).map_err(|e| {
                if e.starts_with("line ") {
                    e
                } else {
                    card.err(e)
                }
            })?;
            if self
                .by_name
                .insert(device.name.clone(), self.devices.len())
                .is_some()
            {
                return Err(card.err("a device with this name already exists"));
            }
            expanded_parameters += device.model.params.len();
            if self.limits.exceeds(expanded_parameters, 524_288) {
                return Err(card.err("Expanded models exceed 524288 parameters"));
            }
            self.devices.push(device);
            self.device_lines.push(card.line);
            for device in std::mem::take(&mut self.extra) {
                if self
                    .by_name
                    .insert(device.name.clone(), self.devices.len())
                    .is_some()
                {
                    return Err(card.err("a device with this name already exists"));
                }
                self.devices.push(device);
                self.device_lines.push(card.line);
            }
        }
        if self.devices.is_empty() && self.mixed.active() && self.nodes.len() == 1 {
            // A private grounded branch gives all-digital decks an analog reference.
            self.nodes.push(String::new());
            mixed::Host::source(&mut self, b'v', "v#digital".into(), 1, 0);
        }
        if self.devices.is_empty() {
            return Err("the netlist contains no devices".into());
        }
        if !self.ground_used {
            return Err("no device is connected to ground: use node `0` explicitly".into());
        }
        self.mixed.real_nodes(&self.index)?;
        if self.mixed.dnodes.iter().any(|n| self.index.contains_key(n)) {
            let mut mixed = std::mem::take(&mut self.mixed);
            let index = self.index.clone();
            mixed.bridge(&mut self, &index)?;
            self.mixed = mixed;
            if self
                .limits
                .exceeds(self.mixed.insts.len() + self.devices.len(), MAX_DEVICES)
            {
                return Err("Too many devices after auto-bridging".into());
            }
        }
        self.resolve()?;
        self.mixed.index_currents();
        circuit.mixed = std::mem::take(&mut self.mixed);
        circuit.nodes = std::mem::take(&mut self.nodes);
        circuit.devices = std::mem::take(&mut self.devices);
        self.directives(&mut circuit, &dots)?;
        let tnom = circuit.options.get("tnom").copied().unwrap_or(27.);
        let mut mesh_size: usize = 0;
        for (d, line) in circuit.devices.iter_mut().zip(&self.device_lines) {
            // The global geometry scale acts on explicit instance dimensions,
            // independently of passive value multipliers and model defaults.
            if let Some(&scale) = circuit.options.get("scale") {
                let kind = d.name.as_bytes()[0];
                for (key, v) in d.params.iter_mut() {
                    match (kind, key.as_str()) {
                        (b'm', "ad" | "as") => *v *= scale * scale,
                        (b'm', "pd" | "ps") | (b'm' | b'r' | b'c', "w" | "l") => *v *= scale,
                        _ => continue,
                    }
                    if !v.is_finite() {
                        return Err(format!(
                            "line {line}: scaled geometry exceeds numeric range"
                        ));
                    }
                }
            }
            // Circuit geometry defaults are already in SI units and apply
            // only to the classic MOS models, after instance scaling.
            if matches!(d.model.kind.as_str(), "nmos" | "pmos") {
                let level = d.model.params.get("level").copied().unwrap_or(1.);
                if matches!(level, 1. | 2. | 3. | 6. | 9.) {
                    for (option, key) in [
                        ("defl", "l"),
                        ("defw", "w"),
                        ("defad", "ad"),
                        ("defas", "as"),
                        ("defm", "m"),
                    ] {
                        if key == "m" && level == 6. {
                            continue;
                        }
                        if let Some(&value) = circuit.options.get(option) {
                            d.params.entry(key.into()).or_insert(value);
                        }
                    }
                }
            }
            if let Some(spec) = self.numerical.get(&d.model_name) {
                if spec.dump || d.params.contains_key("save") || d.params.contains_key("cideric") {
                    circuit.warnings.push(format!("{} solves its numerical initial state in memory. CIDER checkpoint input and output are disabled",d.name));
                }
                mesh_size = mesh_size
                    .checked_add(spec.unknowns())
                    .ok_or_else(|| format!("line {line}: CIDER mesh size overflows"))?;
                if self.limits.exceeds(mesh_size, crate::sparse::MAX_SIZE) {
                    return Err(format!(
                        "line {line}: CIDER mesh exceeds circuit dimension limit"
                    ));
                }
                d.cider = Some(
                    spec.build(d, circuit.temp, tnom)
                        .map_err(|e| format!("line {line}: {e}"))?
                        .into(),
                );
            }
            passive::refresh_device(d, circuit.temp, tnom)
                .map_err(|e| format!("line {line}: {e}"))?;
        }
        if circuit.mixed.active()
            && circuit
                .analyses
                .iter()
                .any(|a| !matches!(a[0].as_str(), ".op" | ".tran"))
        {
            return Err("A-devices support .op and .tran".into());
        }
        if circuit.analyses.is_empty() {
            return Err(
                "no analysis requested: add one of .op .dc .ac .tran .noise .tf .sens .pz .disto"
                    .into(),
            );
        }
        circuit.warnings.append(&mut self.warnings);
        Ok(circuit)
    }

    /// Validates raw text, collects `.model` cards and sorts the rest into
    /// device cards and directive cards.
    fn scan(&mut self, lines: &[String]) -> Result<(Vec<Card>, Vec<Card>), String> {
        let mut elements = Vec::new();
        let mut dots = Vec::new();
        let mut total = 0usize;
        let mut ended = false;
        for (i, raw) in lines.iter().enumerate() {
            let line = i + 1;
            total = total.saturating_add(raw.len());
            if self.limits.exceeds(total, MAX_INPUT_BYTES) {
                return Err(format!(
                    "the netlist is larger than {MAX_INPUT_BYTES} bytes"
                ));
            }
            if self.limits.exceeds(raw.len(), MAX_LINE_BYTES) {
                return Err(format!(
                    "line {line}: {} bytes; the limit is {MAX_LINE_BYTES}",
                    raw.len()
                ));
            }
            if let Some(c) = raw
                .chars()
                .find(|c| !(c.is_ascii_graphic() || *c == ' ' || *c == '\t'))
            {
                return Err(format!(
                    "line {line}: character {c:?} is not allowed (ASCII text on one line only)"
                ));
            }
            let text = raw.trim().to_ascii_lowercase();
            if text.is_empty() || text.starts_with('*') {
                continue;
            }
            if ended {
                return Err(format!("line {line}: nothing may follow `.end`"));
            }
            if text.starts_with('+') {
                return Err(format!(
                    "line {line}: a `+` continuation was not joined to its card"
                ));
            }
            if let Some(c) = text.chars().find(|c| matches!(c, ';' | '$')) {
                return Err(format!(
                    "line {line}: `{c}` starts an inline comment, which is not supported"
                ));
            }
            let spans = split(&text).map_err(|e| format!("line {line}: {e}"))?;
            let card = Card { line, text, spans };
            if card.name().starts_with('.') {
                match card.name() {
                    ".model" => self.model(&card).map_err(|e| {
                        if e.starts_with("line ") {
                            e
                        } else {
                            card.err(e)
                        }
                    })?,
                    ".end" => {
                        if card.len() != 1 {
                            return Err(card.err("takes no arguments"));
                        }
                        ended = true;
                    }
                    _ => dots.push(card),
                }
            } else {
                elements.push(card);
            }
        }
        Ok((elements, dots))
    }

    // --- nodes ---------------------------------------------------------------

    fn node(&mut self, name: &str) -> Result<usize, String> {
        if !valid_name(name, self.limits) || name.contains('[') && !name.ends_with(']') {
            return Err(format!("`{name}` is not a valid node name"));
        }
        if let Some(&i) = self.index.get(name) {
            if i == 0 {
                self.ground_used = true;
            }
            return Ok(i);
        }
        if name.bytes().all(|b| matches!(b, b'0' | b'.' | b'+' | b'-')) && name.contains('0') {
            return Err(format!(
                "node `{name}` looks like ground but is not spelled `0`; write `0`"
            ));
        }
        if self.limits.exceeds(self.nodes.len() + 1, MAX_SIZE) {
            return Err(format!("more than {} nodes", MAX_SIZE - 1));
        }
        self.nodes.push(name.to_string());
        self.index.insert(name.to_string(), self.nodes.len() - 1);
        Ok(self.nodes.len() - 1)
    }

    fn nodes_of(&mut self, names: &[&str]) -> Result<Vec<usize>, String> {
        names.iter().map(|n| self.node(n)).collect()
    }

    // --- models --------------------------------------------------------------

    fn ignored(&mut self, model: &str, keys: Vec<String>) {
        self.warnings.extend(
            keys.iter()
                .map(|k| format!("{model}: unrecognized parameter {k} is ignored")),
        );
    }

    fn model(&mut self, card: &Card) -> Result<(), String> {
        const USAGE: &str = "expected `.model <name> <type> [(] <param>=<value> ... [)]`";
        if card.len() < 3 {
            return Err(USAGE.into());
        }
        let name = card.tok(1);
        if !valid_name(name, self.limits) || name.contains('=') {
            return Err(format!("`{name}` is not a valid model name"));
        }
        let rest = card.after(1);
        let end = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(rest.len());
        let (kind, tail) = rest.split_at(end);
        let mut tail = tail.trim();
        // VDMOS: `vdmos [nchan|pchan] (...)`, `vdmosn`, `vdmosp`. The channel
        // polarity selects the stored kind; datasheet annotations are dropped.
        let vdmos = matches!(kind, "vdmos" | "vdmosn" | "vdmosp");
        let mut pchan = kind == "vdmosp";
        if vdmos {
            for w in ["nchan", "pchan"] {
                if let Some(r) = tail.strip_prefix(w) {
                    if !r.starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_') {
                        pchan |= w == "pchan";
                        tail = r.trim_start();
                        break;
                    }
                }
            }
        }
        let body = match tail.strip_prefix('(') {
            Some(inner) => inner
                .strip_suffix(')')
                .ok_or_else(|| format!("{USAGE}: parentheses must enclose all parameters"))?,
            None => tail,
        };
        if body.contains('(') || body.contains(')') {
            return Err(format!("{USAGE}: unexpected parenthesis in parameter list"));
        }
        if self.xmodels.contains_key(name) || self.analog_models.contains_key(name) {
            return Err(format!("duplicate model {name}"));
        }
        if matches!(kind, "numd" | "nbjt" | "numbjt" | "numos" | "nbjt2") {
            if self.models.contains_key(name) {
                return Err(format!("duplicate model {name}"));
            }
            self.numerical.insert(
                name.into(),
                crate::cider::Spec::parse_with(body, kind, self.limits)?.into(),
            );
            self.models.insert(
                name.into(),
                Model {
                    kind: kind.into(),
                    params: Default::default(),
                },
            );
            return Ok(());
        }
        let mut ignored = Vec::new();
        if let Some(model) = crate::analog::model(kind, body, &mut ignored, self.limits)? {
            if self.models.contains_key(name) {
                return Err(format!("duplicate model {name}"));
            }
            self.analog_models
                .insert(name.into(), std::sync::Arc::new(model));
            self.ignored(name, ignored);
            return Ok(());
        }
        if mixed::is_model_kind(kind) || mixed::is_unsupported_kind(kind) {
            if self.models.contains_key(name) {
                return Err(format!("duplicate model {name}"));
            }
            self.xmodels
                .insert(name.into(), mixed::parse_model(kind, body, &mut ignored)?);
            self.ignored(name, ignored);
            return Ok(());
        }
        match kind {
            "d" | "npn" | "pnp" | "njf" | "pjf" | "nmos" | "pmos" | "sw" | "csw" | "ltra"
            | "urc" | "cpl" | "txl" | "r" | "c" | "l" | "vdmos" | "vdmosn" | "vdmosp" => {}
            "nmf" | "pmf" | "nhfet" | "phfet" => {}
            "lpnp" => return Err(format!("model type `{kind}` is not supported")),
            _ => return Err(format!("unknown model type `{kind}`")),
        }
        let mut params = Params::new();
        let mut compact = String::with_capacity(body.len());
        for c in body.chars() {
            compact.push(if c == ',' { ' ' } else { c });
        }
        let words: Vec<&str> = compact.split_whitespace().collect();
        let mut glued: Vec<String> = Vec::new();
        for w in words {
            match glued.last_mut() {
                Some(last) if last.ends_with('=') || w.starts_with('=') => last.push_str(w),
                _ => glued.push(w.to_string()),
            }
        }
        if vdmos {
            glued.retain(|w| {
                if matches!(w.as_str(), "nchan" | "pchan") {
                    pchan |= w == "pchan";
                    return false;
                }
                !["ron=", "vds=", "qg=", "mfg="]
                    .iter()
                    .any(|a| w.starts_with(a))
            });
        }
        let kind = if vdmos {
            if pchan {
                "vdmosp"
            } else {
                "vdmosn"
            }
        } else {
            kind
        };
        if matches!(kind, "cpl" | "txl") {
            params = crate::coupled::parameters(kind, &glued, self.limits)?;
            glued.clear();
        }
        // Legacy BSIM3SOI libraries can contain a positional RTH0
        // followed by an orphaned assignment. SPICE reads the first
        // number as the resistance, then skips the unnamed value.
        if matches!(kind, "nmos" | "pmos")
            && glued.iter().any(|token| {
                token
                    .strip_prefix("level=")
                    .is_some_and(|level| matches!(num(level), Ok(55. | 56. | 57.)))
            })
        {
            if let Some(i) = glued.iter().position(|token| token == "rth0") {
                if let Some((value, extra)) =
                    glued.get(i + 1).and_then(|token| token.split_once('='))
                {
                    if num(value).is_ok() && num(extra).is_ok() {
                        self.warnings.push(format!(
                            "{name}: using positional rth0={value}, ignoring unnamed value {extra}"
                        ));
                        glued[i] = format!("rth0={value}");
                        glued.remove(i + 1);
                    }
                }
            }
        }
        // INPfindVer dispatches HiSIMHV on the first version token.
        // Upstream model libraries can also carry a later version field.
        let high_voltage = matches!(kind, "nmos" | "pmos")
            && glued.iter().any(|t| {
                t.strip_prefix("level=")
                    .is_some_and(|v| num(v).ok() == Some(73.))
            });
        let mut loose = Vec::new();
        for t in &glued {
            if !t.contains('=') && lossy::is_flag(kind, t) {
                params.insert(t.clone(), 1.0);
                continue;
            }
            // BSIM3 3.2 has separate releases. Other dotted BSIM revisions
            // share their major/minor model equations.
            if matches!(kind, "nmos" | "pmos") {
                if let Some((release, patch)) =
                    t.strip_prefix("version=").and_then(|v| v.rsplit_once('.'))
                {
                    let release = match (release, patch) {
                        ("3.2", "2" | "3" | "4") => format!("{release}{patch}"),
                        // ngspice compares the whole text with each release.
                        (longer, _) if longer.starts_with("3.2.") => "3.2".into(),
                        _ => release.to_owned(),
                    };
                    if matches!(
                        release.as_str(),
                        "3.2"
                            | "3.22"
                            | "3.23"
                            | "3.24"
                            | "3.3"
                            | "4.0"
                            | "4.1"
                            | "4.2"
                            | "4.3"
                            | "4.4"
                            | "4.5"
                            | "4.6"
                            | "4.7"
                            | "4.8"
                    ) && patch.parse::<u16>().is_ok()
                    {
                        params.insert(
                            "version".into(),
                            crate::version_selector(&release)
                                .ok_or_else(|| format!("`{release}` is not a version"))?,
                        );
                        continue;
                    }
                }
            }
            if !t.contains('=') && !t.starts_with(|c: char| c.is_ascii_digit()) {
                loose.push(t.clone());
                continue;
            }
            let (k, v) = kv(t, self.limits)?;
            if high_voltage && k == "version" && params.contains_key("version") {
                self.warnings.push(format!(
                    "{name}: first version selects HiSIMHV, ignoring subsequent version={v}"
                ));
                continue;
            }
            if let Some(&old) = params.get(&k) {
                let same = if old == v { "identical " } else { "" };
                self.warnings.push(format!(
                    "{name}: repeated {same}model parameter, using {k}={v}"
                ));
            }
            for other in passive::spellings(kind, &k) {
                params.remove(other);
            }
            params.insert(k, v);
        }
        // ngspice ignores the keys its model does not know, with a warning.
        // Shared cards often contain keys of another family or simulator.
        let level = params.get("level").copied().unwrap_or(1.);
        let version = params.get("version").copied();
        let mut unused = semi::unrecognized(kind, level, version, params.keys());
        let transistor = matches!(kind, "nmos" | "pmos" | "npn" | "pnp" | "njf" | "pjf")
            || matches!(kind, "nmf" | "pmf") && level == 1.;
        if transistor && params.contains_key("m") && !unused.iter().any(|k| k == "m") {
            // The one instance key that ngspice does not take from a model.
            unused.push("m".into());
        }
        for key in &unused {
            params.remove(key);
        }
        for word in loose {
            if semi::unrecognized(kind, level, version, [&word]).is_empty() {
                kv(&word, self.limits)?;
            }
            unused.push(word);
        }
        self.ignored(name, unused);
        match kind {
            "sw" | "csw" => check_switch_model(kind, &params)?,
            "ltra" | "urc" => lossy::check_model_names(kind, &params)?,
            "r" | "c" | "l" => passive::check_model(kind, &mut params)?,
            _ => {}
        }
        // Model copies are retained by every instance. Bound that expansion
        // separately from the input byte count.
        if self.limits.exceeds(params.len(), 2048) {
            return Err("A model may have at most 2048 parameters".into());
        }
        if self.limits.exceeds(self.models.len() + 1, MAX_MODELS) {
            return Err(format!("more than {MAX_MODELS} models"));
        }
        if matches!(kind, "nmos" | "pmos")
            && matches!(params.get("level"), Some(8. | 49. | 14. | 54. | 68. | 73.))
        {
            if let Some(family) = bin_family(name) {
                if let Some(bin) = MosBin::new(name, &params) {
                    self.bins.entry(family.into()).or_default().push(bin);
                }
            }
        }
        let model = Model {
            kind: kind.to_string(),
            params,
        };
        if self.models.insert(name.to_string(), model).is_some() {
            return Err(format!("model `{name}` is defined twice"));
        }
        Ok(())
    }

    fn mos_model(
        &self,
        name: &str,
        kinds: &[&str],
        params: &mut Params,
    ) -> Result<(String, Model), String> {
        let selected_name = if self.models.contains_key(name) {
            name
        } else {
            let bins = self
                .bins
                .get(name)
                .ok_or_else(|| format!("no complete MOS geometry bins for model `{name}`"))?;
            let (Some(&l), Some(&w)) = (params.get("l"), params.get("w")) else {
                return Err(format!(
                    "binned model `{name}` needs explicit instance l and w"
                ));
            };
            let split = params.get("wnflag").map_or(self.wnflag, |v| *v != 0.);
            let nf = if split {
                params.get("nf").copied().unwrap_or(1.)
            } else {
                1.
            };
            if nf <= 0. {
                return Err("nf must be positive for width binning".into());
            }
            let (l, w) = (l * self.scale, w / nf * self.scale);
            // Later declarations take priority on shared edges and overlaps.
            let selected = bins
                .iter()
                .rev()
                .find(|bin| bin.contains(l, w))
                .ok_or_else(|| format!("no matching bin for model `{name}` at l={l:e} w={w:e}"))?;
            &selected.name
        };
        let mut model = self.lookup_model(selected_name, kinds)?;
        if matches!(model.kind.as_str(), "nmos" | "pmos") {
            // Geometry on an exact model is an instance default. The normal
            // instance pass applies scale once to defaults and overrides alike.
            for key in ["l", "w", "ad", "as", "pd", "ps", "nrd", "nrs", "nf"] {
                if let Some(value) = model.params.remove(key) {
                    params.entry(key.to_owned()).or_insert(value);
                }
            }
            if matches!(model.params.get("level"), Some(68. | 73.)) {
                for key in ["lmin", "lmax", "wmin", "wmax"] {
                    model.params.remove(key);
                }
                params.remove("wnflag");
            }
        }
        Ok((selected_name.into(), model))
    }

    fn lookup_model(&self, name: &str, kinds: &[&str]) -> Result<Model, String> {
        let Some(m) = self.models.get(name) else {
            return Err(format!("unknown model `{name}`"));
        };
        if kinds.contains(&m.kind.as_str()) {
            Ok(m.clone())
        } else {
            Err(format!(
                "model `{name}` is type `{}` but this device needs {}",
                m.kind,
                kinds
                    .iter()
                    .map(|k| format!("`{k}`"))
                    .collect::<Vec<_>>()
                    .join(" or ")
            ))
        }
    }

    // --- devices -------------------------------------------------------------

    fn element(&mut self, card: &Card) -> Result<Device, String> {
        let name = card.name();
        if !valid_name(name, self.limits)
            || !name.as_bytes()[0].is_ascii_lowercase()
            || name.contains('=')
        {
            return Err("is not a valid device name".into());
        }
        let mut d = Device {
            name: name.to_string(),
            ..Device::default()
        };
        let letter = name.as_bytes()[0];
        match letter {
            b'r' | b'c' | b'l' => self.two_terminal(card, letter, &mut d)?,
            b'k' => self.mutual(card, &mut d)?,
            b'v' | b'i' => self.independent(card, letter, &mut d)?,
            b'e' | b'g' => self.controlled_by_voltage(card, letter, &mut d)?,
            b'f' | b'h' => self.controlled_by_current(card, letter, &mut d)?,
            b'b' => self.behavioral(card, &mut d)?,
            b'd' | b'q' | b'j' | b'z' | b'm' => self.semiconductor(card, letter, &mut d)?,
            b's' | b'w' => self.switch(card, letter, &mut d)?,
            b't' => {
                let args = card.glued(1);
                let (names, line) = crate::line::parse(&args)?;
                let names: Vec<&str> = names.iter().map(String::as_str).collect();
                d.nodes = self.nodes_of(&names)?;
                d.line = line;
            }
            b'p' | b'y' => d = self.coupled_line(card, letter)?,
            b'o' => self.lossy_line(card, &mut d)?,
            b'u' => self.urc(card, &mut d)?,
            b'x' => {
                return Err("subcircuit calls must be flattened before parsing (unknown or unexpanded subcircuit)".into())
            }
            _ => return Err(format!("device type `{}` is not supported", letter as char)),
        }
        Ok(d)
    }

    fn coupled_line(&mut self, card: &Card, letter: u8) -> Result<Device, String> {
        let args = card.glued(1);
        let (pos, params) = split_args(&args, self.limits)?;
        let (model, ports) = pos.split_last().ok_or("Missing line model")?;
        let kinds: &[&str] = if letter == b'p' {
            &["cpl"]
        } else {
            &["txl", "cpl"]
        };
        let model = self.lookup_model(model, kinds)?;
        let terminals = self.nodes_of(ports)?;
        let limits = self.limits;
        let mut devices = crate::coupled::expand(
            card.name(),
            &model,
            &params,
            &terminals,
            &mut || {
                if limits.exceeds(self.nodes.len() + 1, MAX_SIZE) {
                    return Err("Too many line unknowns".into());
                }
                self.nodes.push(String::new());
                Ok(self.nodes.len() - 1)
            },
            limits,
        )?;
        if self
            .limits
            .exceeds(self.devices.len() + devices.len(), MAX_DEVICES)
        {
            return Err("Too many line sections".into());
        }
        let primary = devices.remove(0);
        self.extra = devices;
        Ok(primary)
    }

    fn two_terminal(&mut self, card: &Card, letter: u8, d: &mut Device) -> Result<(), String> {
        let args = card.glued(1);
        if args.len() < 3 {
            return Err(format!(
                "expected `<n+> <n-> <value>` or a model name, got {} fields",
                args.len()
            ));
        }
        d.nodes = self.nodes_of(&[args[0].as_str(), args[1].as_str()])?;
        passive::parse_fields(letter, &args[2..], &self.models, d, self.limits)?;
        if letter == b'l' && d.given.is_some_and(|x| x < 0.) {
            self.warnings.push(format!(
                "{} has negative inductance. Its model can supply energy.",
                d.name
            ));
        }
        if letter == b'l' && d.nodes[0] == d.nodes[1] {
            return Err("both terminals are the same node".into());
        }
        if let Some(&ic) = d.params.get("ic") {
            if letter == b'c' && !ic.is_finite() {
                return Err("`ic` must be finite".into());
            }
        }
        Ok(())
    }

    fn mutual(&mut self, card: &Card, d: &mut Device) -> Result<(), String> {
        let args = card.glued(1);
        if args.len() != 3 || args.iter().any(|a| a.contains('=')) {
            return Err("expected `k<name> <l1> <l2> <coupling>`".into());
        }
        let (a, b) = (args[0].as_str(), args[1].as_str());
        if a == b {
            return Err("couples an inductor to itself".into());
        }
        if !a.starts_with('l') || !b.starts_with('l') {
            return Err("can only couple inductors (names starting with `l`)".into());
        }
        let k = num(&args[2])?;
        let pair = if a < b { (a, b) } else { (b, a) };
        if !self.pairs.insert((pair.0.to_string(), pair.1.to_string())) {
            return Err(format!(
                "`{a}` and `{b}` are already coupled by another K card"
            ));
        }
        d.value = k;
        d.control = format!("{a} {b}");
        Ok(())
    }

    fn independent(&mut self, card: &Card, letter: u8, d: &mut Device) -> Result<(), String> {
        if card.len() < 3 {
            return Err("expected `<n+> <n-> [dc] <value> [ac ...] [waveform]`".into());
        }
        d.nodes = self.nodes_of(&[card.tok(1), card.tok(2)])?;
        if letter == b'v' && d.nodes[0] == d.nodes[1] {
            return Err("both terminals are the same node".into());
        }
        let source;
        let tokens = card.glued(3);
        let spec = if crate::rf::is_port(&tokens) {
            source = crate::rf::parse_port(tokens, d, letter)?;
            source.as_str()
        } else {
            card.after(2)
        };
        let (spec, m) = if letter == b'i' {
            multiplied(spec)?
        } else {
            (spec.to_owned(), 1.)
        };
        let spec = spec.as_str();
        d.source = if spec.trim().is_empty() {
            // An omitted port DC level must inherit its tone at t=0. Parsing
            // a synthetic "0" would override that bias even for nonlinear SP.
            if !d.params.contains_key("portnum") {
                self.warnings.push(format!(
                    "{}: no source value supplied, using DC 0",
                    card.name()
                ));
            }
            Source::default()
        } else {
            Source::parse_with(spec, self.limits)
                .map_err(|e| format!("source specification `{spec}`: {e}"))?
        };
        if m != 1. {
            d.source.multiply(m);
        }
        crate::rf::drive(d)?;
        if let Some(index) = d.source.limited_index() {
            self.warnings.push(format!(
                "{}: SFFM modulation index limited to {index}",
                d.name
            ));
        }
        if !d.source.dc.is_finite() {
            return Err("the DC value is not finite".into());
        }
        d.value = d.source.dc;
        Ok(())
    }

    fn controlled_by_voltage(
        &mut self,
        card: &Card,
        letter: u8,
        d: &mut Device,
    ) -> Result<(), String> {
        let args = card.glued(1);
        let split = gain(&args, 4, letter);
        if split.is_none() || args.iter().any(|a| a == "value" || a == "table") {
            refuse_forms(&args)?;
        }
        let (args, gain) = split.ok_or("expected `<n+> <n-> <nc+> <nc-> <gain>`")?;
        let names: Vec<&str> = args[..4].iter().map(String::as_str).collect();
        d.nodes = self.nodes_of(&names)?;
        d.value = gain?;
        if letter == b'e' && d.nodes[0] == d.nodes[1] {
            return Err("both output terminals are the same node".into());
        }
        Ok(())
    }

    fn controlled_by_current(
        &mut self,
        card: &Card,
        letter: u8,
        d: &mut Device,
    ) -> Result<(), String> {
        let args = card.glued(1);
        refuse_forms(&args)?;
        let (args, gain) = gain(&args, 3, letter).ok_or("expected `<n+> <n-> <vname> <gain>`")?;
        let names: Vec<&str> = args[..2].iter().map(String::as_str).collect();
        d.nodes = self.nodes_of(&names)?;
        d.control = args[2].clone();
        d.value = gain?;
        if letter == b'h' && d.nodes[0] == d.nodes[1] {
            return Err("both output terminals are the same node".into());
        }
        Ok(())
    }

    fn behavioral(&mut self, card: &Card, d: &mut Device) -> Result<(), String> {
        const USAGE: &str = "expected `<n+> <n-> v=<expression>` or `i=<expression>`";
        if card.len() < 4 {
            return Err(USAGE.into());
        }
        d.nodes = self.nodes_of(&[card.tok(1), card.tok(2)])?;
        let rest = card.after(2);
        let kind = rest.as_bytes()[0];
        let after_kind = rest[1..].trim_start();
        if !matches!(kind, b'v' | b'i') || !after_kind.starts_with('=') {
            return Err(USAGE.into());
        }
        let (body, tail) = crate::expand::split_trailing_params(&after_kind[1..]);
        let mut expr = body.trim();
        for (open, close) in [('{', '}'), ('\'', '\'')] {
            if expr.len() >= 2 && expr.starts_with(open) && expr.ends_with(close) {
                expr = expr[1..expr.len() - 1].trim();
                break;
            }
        }
        if expr.is_empty() {
            return Err("the expression is empty".into());
        }
        if expr.contains(['{', '}', '\'']) {
            return Err(format!(
                "expression `{expr}` still contains `{{`, `}}` or `'`; parameters must be substituted before parsing"
            ));
        }
        let mut depth = 0i32;
        for c in expr.chars() {
            depth += match c {
                '(' => 1,
                ')' => -1,
                _ => 0,
            };
            if depth < 0 {
                return Err(format!("unbalanced `)` in expression `{expr}`"));
            }
        }
        if depth != 0 {
            return Err(format!("unbalanced `(` in expression `{expr}`"));
        }
        if kind == b'v' && d.nodes[0] == d.nodes[1] {
            return Err("both terminals are the same node".into());
        }
        d.expr = expr.to_string();
        if !tail.is_empty() {
            let mut args = Params::new();
            for token in tail.split_whitespace() {
                let (key, value) = kv(token, self.limits)?;
                match key.as_str() {
                    "tc1" | "tc2" | "dtemp" => {}
                    "temp" if value > ABSOLUTE_ZERO => {}
                    "m" => {}
                    "reciproctc" | "reciprocm" if matches!(value, 0. | 1.) => {}
                    _ => return Err(format!("Invalid behavioral source parameter {token}")),
                }
                args.insert(key, value);
            }
            // asrcload.c measures both temperature coefficients from 27 C.
            let delta = if let Some(temp) = args.get("temp") {
                format!("({:e})", temp - 27.)
            } else {
                format!(
                    "(temper+({:e}))",
                    args.get("dtemp").copied().unwrap_or(0.) - 27.
                )
            };
            let tc1 = args.get("tc1").copied().unwrap_or_default();
            let tc2 = args.get("tc2").copied().unwrap_or_default();
            let m = args.get("m").copied().unwrap_or(1.);
            let factor = format!("(1+{delta}*(({tc1:e})+{delta}*({tc2:e})))");
            let op = |k| if args.get(k) == Some(&1.) { "/" } else { "*" };
            d.expr = format!(
                "({expr}){}{factor}{}{m:e}",
                op("reciproctc"),
                op("reciprocm")
            );
        }
        // `kind` is remembered through the branch assignment: only voltage
        // sources get one, so mark them with a placeholder that `resolve` fills.
        if kind == b'v' {
            d.branch = Some(usize::MAX);
        }
        Ok(())
    }

    fn semiconductor(&mut self, card: &Card, letter: u8, d: &mut Device) -> Result<(), String> {
        let mut args = card.glued(1);
        // A standalone OFF is a request for zero initial junction bias.
        // Only consume it after the model to preserve nodes called off.
        let min_fields = match letter {
            b'd' => 3,
            b'm' => 5,
            _ => 4,
        };
        let known = |a: &String| self.models.contains_key(a) || self.numerical.contains_key(a);
        let model = args.iter().skip(min_fields - 1).position(known);
        for arg in args.iter_mut().skip(min_fields + model.unwrap_or(0)) {
            if arg == "off" {
                *arg = "off=1".into();
            }
        }
        if letter == b'm' {
            // Thermal pins precede the VDMOS model, the enable flag follows it.
            if let Some(j) = args.iter().enumerate().skip(3).take(3).find_map(|(i, k)| {
                self.models
                    .get(k)
                    .filter(|m| matches!(m.kind.as_str(), "vdmosn" | "vdmosp"))
                    .map(|_| i)
            }) {
                for arg in &mut args[j + 1..] {
                    if arg == "thermal" || arg == "off" {
                        arg.push_str("=1");
                    }
                }
            }
            // TNODEOUT is an instance flag that follows the model.
            if let Some(model) = args
                .iter()
                .enumerate()
                .skip(4)
                .take(4)
                .find_map(|(j, name)| {
                    self.models
                        .get(name)
                        .filter(|m| matches!(m.params.get("level"), Some(10. | 57. | 58.)))
                        .map(|_| j)
                })
            {
                for arg in &mut args[model + 1..] {
                    if arg == "tnodeout" {
                        *arg = "tnodeout=1".into();
                    }
                }
            }
        }
        if matches!(letter, b'd' | b'q')
            && args
                .get(if letter == b'd' { 2 } else { 3 })
                .is_some_and(|m| self.numerical.contains_key(m))
            && args.last().is_some_and(|a| a == "save")
        {
            args.pop();
            args.push("save=1".into());
        }
        initial_vector(&mut args, letter);
        let (pos, mut params) = split_args(&args, self.limits)?;
        if letter == b'd' && params.remove("ic").is_some() {
            self.warnings.push(format!(
                "{}: ignoring `ic`, which has no effect on a diode in ngspice. Use .ic on its nodes",
                card.name()
            ));
        }
        let (node_count, kinds): (usize, &[&str]) = match letter {
            b'd' => (2, &["d", "numd"]),
            b'z' => (3, &["nmf", "pmf", "nhfet", "phfet"]),
            b'j' => (3, &["njf", "pjf"]),
            b'm' => (4, &["nmos", "pmos", "vdmosn", "vdmosp", "numos"]),
            _ => (3, &["npn", "pnp", "nbjt", "numbjt", "nbjt2"]),
        };
        let usage = || {
            format!(
                "expected {} node(s), a model name{} and optional name=value parameters",
                node_count,
                if letter == b'm' {
                    ""
                } else {
                    ", an optional positional area"
                }
            )
        };
        let mut node_count = node_count;
        let mut kinds = kinds;
        if letter == b'm'
            && (4..=6).contains(&pos.len())
            && self
                .models
                .get(pos[pos.len() - 1])
                .is_some_and(|m| matches!(m.kind.as_str(), "vdmosn" | "vdmosp"))
        {
            node_count = pos.len() - 1;
            kinds = &["vdmosn", "vdmosp"];
        }
        if letter == b'q' {
            // `q c b e model [area]` or `q c b e substrate model [area]`: as in
            // SPICE, a fourth field that names a model is the model.
            match pos.len() {
                4 => {}
                5 if self.models.contains_key(pos[3]) => {}
                6 | 7
                    if !self.models.contains_key(pos[4])
                        && self
                            .models
                            .get(pos[5])
                            .is_some_and(|m| matches!(m.params.get("level"), Some(4. | 9.))) =>
                {
                    node_count = 5
                }
                5 | 6 => node_count = 4,
                _ => return Err(usage()),
            }
        }
        if letter == b'm'
            && (6..=8).contains(&pos.len())
            && self
                .models
                .get(pos[pos.len() - 1])
                .is_some_and(|m| matches!(m.params.get("level"), Some(10. | 55. | 56. | 57. | 58.)))
        {
            // SOI body, contact and temperature pins follow the back gate.
            node_count = pos.len() - 1;
            kinds = &["nmos", "pmos"];
        }
        let model_at = node_count;
        let max_fields = if letter == b'm' {
            model_at + 1
        } else {
            model_at + 2
        };
        if pos.len() <= model_at || pos.len() > max_fields {
            return Err(usage());
        }
        d.nodes = self.nodes_of(&pos[..node_count])?;
        (d.model_name, d.model) = if letter == b'm' {
            self.mos_model(pos[model_at], kinds, &mut params)?
        } else {
            (
                pos[model_at].into(),
                self.lookup_model(pos[model_at], kinds)?,
            )
        };
        if node_count != 3 && matches!(d.model.kind.as_str(), "nbjt" | "numbjt" | "nbjt2") {
            return Err("NBJT requires collector, base and emitter".into());
        }
        if letter == b'm'
            && matches!(d.model.params.get("level"), Some(55. | 56. | 57.))
            && matches!(params.get("debug"), Some(-1. | 1.))
        {
            self.warnings.push(format!(
                "{}: BSIM3SOI debug file output is disabled.",
                d.name
            ));
        }
        // BSIM3SOI-FD terminates the bottom-interface displacement
        // current at ground when there is no explicit film node.
        if letter == b'm' && node_count == 4 && d.model.params.get("level") == Some(&55.) {
            d.nodes.push(0);
        }
        // Heat flows to the ambient reference independently of the
        // electrical nodes, including when the temperature pin is external.
        if letter == b'm'
            && matches!(
                d.model.params.get("level"),
                Some(10. | 55. | 56. | 57. | 58.)
            )
            && d.model.params.get("shmod") == Some(&1.)
        {
            d.nodes.push(0);
        }
        // The omitted bipolar substrate is grounded. Its junction carries gmin
        // even without a saturation current or a charge.
        if letter == b'q' && node_count == 3 && !matches!(d.model.kind.as_str(), "nbjt" | "nbjt2") {
            d.nodes.push(0);
        }
        if letter == b'm'
            && node_count >= 4
            && matches!(d.model.kind.as_str(), "vdmosn" | "vdmosp")
            && params.get("thermal") != Some(&1.)
        {
            // Without self heating ngspice leaves the thermal pins, often a
            // bulk pin of a former MOS card, unconnected.
            d.nodes.truncate(3);
        }
        if let Some(area) = pos.get(model_at + 1) {
            if params.contains_key("area") {
                return Err("`area` is given both as a field and as a parameter".into());
            }
            let v = num(area)
                .map_err(|e| format!("{e}; the field after the model name is the area"))?;
            params.insert("area".into(), v);
        }
        // Keep a standalone diode's explicit zero for gmin selection. The
        // physical model uses a negligible multiplier to keep its nodes connected.
        let diode = d.model.kind == "d";
        if !diode {
            if let Some(m) = params.get_mut("m").filter(|m| **m == 0.) {
                *m = crate::DISABLED_DEVICE_M;
            }
        }
        for key in ["area", "w", "l", "m"] {
            if let Some(&v) = params.get(key) {
                if v < 0.0 || (v == 0.0 && !(diode && key == "m")) {
                    return Err(format!("parameter `{key}` must be greater than zero"));
                }
            }
        }
        d.params = params;
        Ok(())
    }

    /// `o<name> <p1+> <p1-> <p2+> <p2-> <ltra model> [ic=v1,i1,v2,i2]`.
    fn lossy_line(&mut self, card: &Card, d: &mut Device) -> Result<(), String> {
        let args = card.glued(1);
        if args.len() < 5 || args[..5].iter().any(|a| a.contains('=')) {
            return Err(
                "expected `<p1+> <p1-> <p2+> <p2-> <model> [ic=<v1>,<i1>,<v2>,<i2>]`".into(),
            );
        }
        let names: Vec<&str> = args[..4].iter().map(String::as_str).collect();
        let mut nodes = self.nodes_of(&names)?;
        d.model = self.lookup_model(&args[4], &["ltra"])?;
        let ic = lossy::parse_ic(&args[5..])?;
        let line = lossy::Model::new(&d.model.params)?;
        // Port current unknowns, shown by ngspice as `<name>#i1` and `<name>#i2`.
        for port in ["i1", "i2"] {
            nodes.push(self.node(&format!("{}#{port}", d.name))?);
        }
        d.nodes = nodes;
        d.lossy = lossy::Line::new(line, ic);
        Ok(())
    }

    /// `u<name> <n1> <n2> <gnd> <urc model> l=<length> [n=<lumps>]`, expanded into
    /// the resistor and capacitor (or diode) ladder of ngspice.
    fn urc(&mut self, card: &Card, d: &mut Device) -> Result<(), String> {
        let args = card.glued(1);
        let (pos, params) = split_args(&args, self.limits)?;
        if pos.len() != 4 {
            return Err("expected `<n1> <n2> <gnd> <model> l=<length> [n=<lumps>]`".into());
        }
        if let Some(bad) = params.keys().find(|k| !matches!(k.as_str(), "l" | "n")) {
            return Err(format!("parameter `{bad}` is not supported on this device"));
        }
        let nodes = self.nodes_of(&pos[..3])?;
        let model = self.lookup_model(pos[3], &["urc"])?;
        let len = *params
            .get("l")
            .ok_or("the line length `l=` must be given")?;
        let ends = [nodes[0], nodes[1], nodes[2]];
        let mut made = lossy::urc(
            &d.name,
            ends,
            &model.params,
            len,
            params.get("n").copied(),
            &mut |name| self.node(name),
        )?;
        if self
            .limits
            .exceeds(self.devices.len() + made.len(), MAX_DEVICES)
        {
            return Err(format!("more than {MAX_DEVICES} devices"));
        }
        *d = made.remove(0);
        self.extra = made;
        Ok(())
    }

    fn switch(&mut self, card: &Card, letter: u8, d: &mut Device) -> Result<(), String> {
        let args = card.glued(1);
        let (kind, fields, usage) = if letter == b's' {
            ("sw", 5, "expected `<n+> <n-> <nc+> <nc-> <model>` [on|off]")
        } else {
            ("csw", 4, "expected `<n+> <n-> <vname> <model>` [on|off]")
        };
        if args.len() == fields + 1 {
            d.switch = match args[fields].as_str() {
                "on" => crate::switch::State::Start { on: true },
                "off" => crate::switch::State::Start { on: false },
                _ => return Err(usage.into()),
            };
        }
        if !(fields..=fields + 1).contains(&args.len()) || args.iter().any(|a| a.contains('=')) {
            return Err(usage.into());
        }
        let nodes: Vec<&str> = args[..fields - 1 - usize::from(letter == b'w')]
            .iter()
            .map(String::as_str)
            .collect();
        d.nodes = self.nodes_of(&nodes)?;
        if letter == b'w' {
            d.control = args[2].clone();
        }
        d.model = self.lookup_model(&args[fields - 1], &[kind])?;
        Ok(())
    }

    // --- cross references ----------------------------------------------------

    /// Checks controlling devices and couplings, assigns branches.
    fn resolve(&mut self) -> Result<(), String> {
        let at = |s: &Parser, i: usize, msg: String| {
            format!("line {}: `{}`: {msg}", s.device_lines[i], s.devices[i].name)
        };
        for i in 0..self.devices.len() {
            let d = &self.devices[i];
            match d.name.as_bytes()[0] {
                b'f' | b'h' | b'w' => {
                    let Some(&j) = self.by_name.get(&d.control) else {
                        let m = format!("controlling source `{}` does not exist", d.control);
                        return Err(at(self, i, m));
                    };
                    let source = &self.devices[j];
                    let voltage = source.name.starts_with(['v', 'e', 'h'])
                        || source.name.starts_with('b') && source.branch.is_some();
                    if !voltage {
                        let m =
                            format!("controlling device `{}` is not a voltage source", d.control);
                        return Err(at(self, i, m));
                    }
                }
                b'k' => {
                    for l in d.control.split(' ') {
                        if !self
                            .by_name
                            .get(l)
                            .is_some_and(|&j| self.devices[j].name.starts_with('l'))
                        {
                            let m = format!("`{l}` is not an inductor in this circuit");
                            return Err(at(self, i, m));
                        }
                    }
                }
                _ => {}
            }
        }
        let mut next = self.nodes.len();
        for d in &mut self.devices {
            let has = matches!(d.name.as_bytes()[0], b'v' | b'e' | b'h' | b'l' | b't')
                || (d.name.starts_with(['b', 'a']) && d.branch.is_some());
            d.branch = has.then(|| {
                next += 1;
                next - 1
            });
            if d.name.starts_with('t') {
                d.branch2 = Some(next);
                next += 1;
            }
        }
        if self.limits.exceeds(next, MAX_SIZE) {
            return Err(format!(
                "the circuit needs {next} unknowns ({} nodes and {} branches); the limit is {MAX_SIZE}",
                self.nodes.len(),
                next - self.nodes.len()
            ));
        }
        self.check_voltage_loops()?;
        self.check_coupling()
    }

    /// A loop made only of ideal voltage constraints is singular.
    fn check_voltage_loops(&self) -> Result<(), String> {
        let mut uf = UnionFind::new(self.nodes.len());
        for (i, d) in self.devices.iter().enumerate() {
            // Both numbered RF sources and XSPICE transmission lines have
            // finite port impedances in their branch equations.
            let port = d.name.starts_with('v') && d.params.contains_key("z0")
                || d.analog.as_ref().is_some_and(|a| a.has_port_impedance());
            let constrains = d.branch.is_some() && !d.name.starts_with(['l', 't']) && !port;
            if constrains && !uf.join(d.nodes[0], d.nodes[1]) {
                return Err(format!(
                    "line {}: `{}` closes a loop of voltage sources (V, E, H, B); the equations would be singular",
                    self.device_lines[i], d.name
                ));
            }
        }
        Ok(())
    }

    /// Like MUTtemp, diagnose non-passive systems without preventing DC
    /// analysis. An ideal transformer can be singular in isolation, yet
    /// well-posed once the windings are connected to external impedances.
    fn check_coupling(&mut self) -> Result<(), String> {
        let ks: Vec<&Device> = self
            .devices
            .iter()
            .filter(|d| d.name.starts_with('k') && d.value != 0.)
            .collect();
        if ks.is_empty() {
            return Ok(());
        }
        let mut uf = UnionFind::new(self.devices.len());
        let link = |k: &Device| -> (usize, usize) {
            let mut it = k.control.split(' ').map(|l| self.by_name[l]);
            (it.next().unwrap_or(0), it.next().unwrap_or(0))
        };
        for k in &ks {
            let (a, b) = link(k);
            uf.join(a, b);
        }
        let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
        for k in &ks {
            let (a, _) = link(k);
            let members = groups.entry(uf.find(a)).or_default();
            for l in k.control.split(' ') {
                let j = self.by_name[l];
                if !members.contains(&j) {
                    members.push(j);
                }
            }
        }
        'group: for members in groups.values() {
            let m = members.len();
            let mut a = vec![vec![0.0f64; m]; m];
            for (r, row) in a.iter_mut().enumerate() {
                row[r] = if self.devices[members[r]].given.is_some_and(|v| v < 0.) {
                    -1.0
                } else {
                    1.0
                };
            }
            for k in &ks {
                let (p, q) = link(k);
                if let (Some(r), Some(c)) = (
                    members.iter().position(|&x| x == p),
                    members.iter().position(|&x| x == q),
                ) {
                    a[r][c] = k.value;
                    a[c][r] = k.value;
                }
            }
            for i in 0..m {
                for j in 0..=i {
                    let mut s = a[i][j];
                    for (x, y) in a[i][..j].iter().zip(&a[j][..j]) {
                        s -= x * y;
                    }
                    if i == j {
                        if s <= 1e-12 {
                            let names: Vec<&str> = members
                                .iter()
                                .map(|&x| self.devices[x].name.as_str())
                                .collect();
                            self.warnings.push(format!(
                                "Inductance matrix not positive definite for {}. Check for ideal coupling or a non-passive model before interpreting the results.",
                                names.join(", ")
                            ));
                            continue 'group;
                        }
                        a[i][i] = s.sqrt();
                    } else {
                        a[i][j] = s / a[j][j];
                    }
                }
            }
        }
        Ok(())
    }

    // --- directives ----------------------------------------------------------

    fn settings(&self, c: &mut Circuit, dots: &[Card]) -> Result<(), String> {
        // Options and temperature first: `.save` depends on `savecurrents`.
        let mut temp_card = false;
        let mut temp_option = None;
        for card in dots {
            match card.name() {
                ".options" | ".option" | ".opt" => self
                    .options(c, card, &mut temp_option)
                    .map_err(|e| card.err(e))?,
                ".temp" => self
                    .temp(c, card, &mut temp_card)
                    .map_err(|e| card.err(e))?,
                _ => {}
            }
        }
        // `.temp` wins over the option.
        if let Some(temp) = temp_option.filter(|_| !temp_card) {
            c.temp = temp;
        }
        Ok(())
    }

    fn directives(&self, c: &mut Circuit, dots: &[Card]) -> Result<(), String> {
        let wrap = |card: &Card, r: Result<(), String>| {
            r.map_err(|e| {
                if e.starts_with("line ") {
                    e
                } else {
                    card.err(e)
                }
            })
        };
        // Infer an omitted output mode only when the applicable analyses
        // agree, regardless of whether they precede the output card.
        let mut modes = dots
            .iter()
            .map(|d| d.name())
            .filter(|n| matches!(*n, ".op" | ".tran" | ".dc" | ".ac"));
        let implicit_mode = modes
            .next()
            .filter(|first| modes.all(|s| s == *first))
            .map(|s| &s[1..]);
        for card in dots {
            let r = match card.name() {
                ".options" | ".option" | ".opt" | ".temp" => Ok(()),
                ".width" => {
                    let args = card.glued(1);
                    if args.is_empty() || args.iter().any(|arg| {
                        !matches!(arg.split_once('='), Some(("in" | "out", v)) if v.parse::<u32>().is_ok_and(|n| n > 0))
                    }) {
                        Err("expected .width in=<columns> or out=<columns>".into())
                    } else {
                        c.warnings.push("The .width directive has no effect on in-memory results.".into());
                        Ok(())
                    }
                }
                ".ic" => self.initial(card, &mut c.ic, &mut c.warnings),
                ".nodeset" => self.initial(card, &mut c.nodeset, &mut c.warnings),
                ".save" => self.save(c, card, dots),
                ".print" | ".plot"
                    if card.len() == 3
                        && (card.tok(2) == "all"
                            || card.tok(1) == "noise"
                                && matches!(
                                    card.tok(2),
                                    "v(inoise_spectrum)"
                                        | "v(onoise_spectrum)"
                                        | "inoise_spectrum"
                                        | "onoise_spectrum"
                                ))
                        && matches!(
                            card.tok(1),
                            "pz" | "tf" | "sens" | "noise" | "disto" | "sp"
                        ) =>
                {
                    // These plots already emit all their analysis-specific vectors.
                    if dots
                        .iter()
                        .any(|d| d.name().strip_prefix('.') == Some(card.tok(1)))
                    {
                        Ok(())
                    } else {
                        c.warnings
                            .push(card.err(format!("There is no .{} analysis", card.tok(1))));
                        Ok(())
                    }
                }
                ".print" | ".plot" => self.output_card(c, card, implicit_mode),
                ".four" | ".fourier" => self.fourier(c, card),
                ".meas" | ".measure" => {
                    if self
                        .limits
                        .exceeds(c.measures.len() + 1, measure::MAX_MEASURES)
                    {
                        Err(format!(
                            "more than {} .meas statements",
                            measure::MAX_MEASURES
                        ))
                    } else {
                        // One bad measurement does not stop the others.
                        match measure::Spec::parse(&card.text) {
                            Ok(m) => c.measures.push(m),
                            Err(e) => c.warnings.push(card.err(e)),
                        }
                        Ok(())
                    }
                }
                ".global" => self.global(card),
                ".op" | ".dc" | ".sp" | ".ac" | ".tran" | ".noise" | ".tf" | ".sens" | ".pz"
                | ".disto" | ".pss" => {
                    if self.limits.exceeds(c.analyses.len() + 1, MAX_ANALYSES) {
                        Err(format!("more than {MAX_ANALYSES} analyses"))
                    } else {
                        self.analysis(c, card).map(|a| c.analyses.push(a))
                    }
                }
                other => Err(unsupported_card(other)),
            };
            wrap(card, r)?;
        }
        // A deck can retain print cards for disabled analyses. Report
        // them, and do not add their signals to unrelated result sets.
        c.outputs.retain(|v| {
            let active = c.analyses.iter().any(|a| a[0] == v.analysis);
            if !active {
                c.warnings.push(format!(
                    "No {} analysis for output {}",
                    v.analysis, v.source
                ));
            }
            active
        });
        if !c.fourier.is_empty() || !c.outputs.is_empty() {
            if c.save.is_empty() {
                c.save.push("all".into());
            }
            for name in c
                .fourier
                .iter()
                .flat_map(|req| &req.signals)
                .chain(c.outputs.iter().map(|v| &v.source))
            {
                if !c.save.contains(name) {
                    if self.limits.exceeds(c.save.len() + 1, MAX_SAVES) {
                        return Err("Too many output vectors".into());
                    }
                    c.save.push(name.clone());
                }
            }
        }
        Ok(())
    }

    fn options(
        &self,
        c: &mut Circuit,
        card: &Card,
        temp_option: &mut Option<f64>,
    ) -> Result<(), String> {
        let args = card.glued(1);
        if args.is_empty() {
            return Ok(());
        }
        let mut seen = std::collections::HashSet::new();
        for a in &args {
            let (key, value) = match a.split_once('=') {
                Some((k, v)) => (k, Some(v)),
                None => (a.as_str(), None),
            };
            // ngspice keeps the first of a repeated key on one card. `scale`
            // belongs to its front end, which keeps the last.
            if !seen.insert(key) && key != "scale" {
                continue;
            }
            let out = match (key, value) {
                (
                    "autostop" | "savecurrents" | "acct" | "noinit" | "noacct" | "list" | "node",
                    None,
                ) => 1.0,
                ("bypass", Some("0" | "1")) if !self.numerical.is_empty() => {
                    c.warnings
                        .push("CIDER evaluates every Newton iteration without bypass".into());
                    continue;
                }
                ("post" | "trans" | "nopage", None) => {
                    c.warnings.push(format!(
                        "Returning in-memory results, ignoring output flag {key}"
                    ));
                    continue;
                }
                ("lvlcod", Some(v)) => {
                    let n = num(v)?;
                    if n.fract() != 0. {
                        return Err("lvlcod requires an integer".into());
                    }
                    c.warnings.push("lvlcod is obsolete and ignored".into());
                    continue;
                }
                ("scale" | "defl" | "defw" | "defm", Some(v)) => positive(v, key)?,
                ("defad" | "defas", Some(v)) => {
                    let area = num(v)?;
                    if area < 0. {
                        return Err(format!("{key} must not be negative"));
                    }
                    area
                }
                ("warn", None) => 1.,
                ("wnflag", Some(v)) => num(v)?,
                ("savecurrents", Some(_)) => {
                    return Err("`savecurrents` is a flag; write it without a value".into())
                }
                (_, None) => {
                    return Err(match key {
                        "gmin" | "reltol" | "abstol" | "vntol" | "itl1" | "tnom" | "temp"
                        | "method" => {
                            format!("option `{key}` needs a value: `{key}=<value>`")
                        }
                        _ => format!("option `{key}` is not supported"),
                    })
                }
                ("reltol", Some(v)) => {
                    let x = positive(v, "`reltol`")?;
                    if x >= 1.0 {
                        return Err("`reltol` must be below 1".into());
                    }
                    x
                }
                ("gmin", Some(v)) => {
                    let value = num(v)?;
                    if value < 0. {
                        return Err("gmin cannot be negative".into());
                    }
                    value
                }
                ("abstol", Some(v)) => positive(v, "`abstol`")?,
                ("vntol", Some(v)) => positive(v, "`vntol`")?,
                ("warn", Some("0")) => 0.,
                ("warn", Some("1")) => 1.,
                ("maxwarns", Some(v)) => count(v, key, 1000.)?,
                ("maxord", Some(v)) => count(v, "`maxord`", 6.)?,
                ("chgtol" | "trtol", Some(v)) => positive(v, key)?,
                ("xmu", Some(v)) => {
                    let x = num(v)?;
                    if !(0.0..1.0).contains(&x) {
                        return Err("xmu must be in [0,1)".into());
                    }
                    x
                }
                ("itl1" | "itl2" | "itl4", Some(v)) => count(v, key, 1000.0)?,
                ("pivrel", Some(v)) => {
                    let value = positive(v, key)?;
                    if value > 1. {
                        return Err("pivrel must be in (0,1]".into());
                    }
                    value
                }
                ("rshunt" | "cshunt" | "pivtol", Some(v)) => positive(v, key)?,
                ("tnom" | "temp", Some(v)) => {
                    let t = num(v)?;
                    if t <= ABSOLUTE_ZERO {
                        return Err(format!("`{key}` must be above absolute zero (-273.15 C)"));
                    }
                    t
                }
                ("method", Some("gear")) => 1.0,
                ("method", Some("trap" | "trapezoidal")) => 2.0,
                ("method", Some(v)) => {
                    return Err(format!("`method` must be `gear` or `trap`, got `{v}`"))
                }
                _ => return Err(format!("option `{key}` is not supported")),
            };
            if key == "temp" {
                *temp_option = Some(out);
            } else {
                c.options.insert(key.to_string(), out);
            }
        }
        Ok(())
    }

    fn temp(&self, c: &mut Circuit, card: &Card, seen: &mut bool) -> Result<(), String> {
        if card.len() < 2 {
            return Err(
                "expected exactly one temperature (use .dc temp for a temperature sweep)".into(),
            );
        }
        let before = std::mem::replace(seen, true).then_some(c.temp);
        for i in 1..card.len() {
            let t = num(card.tok(i))?;
            if t <= ABSOLUTE_ZERO {
                return Err("temperature must be above absolute zero (-273.15 C)".into());
            }
            c.temp = t;
        }
        if card.len() > 2 {
            // The ngspice batch parser expects a scalar. A numeric
            // list falls back to its default and does not run a sweep.
            c.temp = 27.;
            c.warnings.push("Multiple .temp values. Following ngspice 47, running once at 27 C. Use .dc temp for a temperature sweep.".into());
        }
        if before.is_some_and(|t| t != c.temp) {
            c.warnings.push(format!(
                "Several .temp cards. The last `.temp` applies, {} C",
                c.temp
            ));
        }
        Ok(())
    }

    fn initial(
        &self,
        card: &Card,
        into: &mut Params,
        warnings: &mut Vec<String>,
    ) -> Result<(), String> {
        let args = card.glued(1);
        if args.is_empty() {
            return Err("expected `v(<node>)=<value>`".into());
        }
        for a in &args {
            let compact = compact(a);
            let node = compact
                .strip_prefix("v(")
                .and_then(|r| r.split_once(")="))
                .ok_or_else(|| format!("`{a}` is not `v(<node>)=<value>`"))?;
            if node.0 == "0" {
                return Err("ground cannot be given an initial value".into());
            }
            if !self.index.contains_key(node.0) {
                warnings.push(card.err(format!("node `{}` does not exist", node.0)));
                continue;
            }
            let v = num(node.1)?;
            into.insert(node.0.to_string(), v);
        }
        Ok(())
    }

    fn global(&self, card: &Card) -> Result<(), String> {
        if card.len() < 2 || (1..card.len()).any(|i| !valid_name(card.tok(i), self.limits)) {
            return Err("expected node names".into());
        }
        Ok(())
    }

    fn output_card(
        &self,
        c: &mut Circuit,
        card: &Card,
        implicit_mode: Option<&str>,
    ) -> Result<(), String> {
        let usage =
            "Expected .print or .plot followed by op, ac, dc or tran and one or more vectors";
        if card.len() < 2 {
            return Err(usage.into());
        }
        let (mode, start) = if matches!(card.tok(1), "op" | "dc" | "ac" | "tran") {
            (card.tok(1), 2)
        } else {
            (implicit_mode.ok_or(usage)?, 1)
        };
        if card.len() == start {
            return Err(usage.into());
        }
        for i in start..card.len() {
            if self.limits.exceeds(c.outputs.len() + 1, MAX_SAVES) {
                return Err("Too many output vectors".into());
            }
            let mut name = compact(card.tok(i));
            if name != "all"
                && !name.ends_with("#branch")
                && (self.index.contains_key(&name) || c.mixed.has_node(&name))
            {
                name = format!("v({name})");
            }
            let v = match crate::output_card::Vector::parse(mode, &name).and_then(|v| {
                if v.source != "all" {
                    self.vector(c, &v.source, c.options.contains_key("savecurrents"))?;
                }
                Ok(v)
            }) {
                Ok(v) => v,
                Err(e) => {
                    c.warnings.push(card.err(e));
                    continue;
                }
            };
            if !c.outputs.contains(&v) {
                c.outputs.push(v);
            }
        }
        Ok(())
    }
    fn fourier(&self, c: &mut Circuit, card: &Card) -> Result<(), String> {
        if card.len() < 3 || self.limits.exceeds(c.fourier.len() + 1, MAX_ANALYSES) {
            return Err("Expected .four frequency signal ... within the analysis limit".into());
        }
        let frequency = num(card.tok(1))?;
        if frequency <= 0. {
            return Err(".four requires a positive frequency".into());
        }
        let mut signals = Vec::new();
        for i in 2..card.len() {
            let name = compact(card.tok(i));
            if let Err(e) = self.vector(c, &name, c.options.contains_key("savecurrents")) {
                c.warnings.push(card.err(e));
                continue;
            }
            if !signals.contains(&name) {
                signals.push(name);
            }
        }
        if !signals.is_empty() {
            c.fourier
                .push(crate::fourier::Request { frequency, signals });
        }
        Ok(())
    }

    fn save(&self, c: &mut Circuit, card: &Card, dots: &[Card]) -> Result<(), String> {
        if card.len() < 2 {
            return Err("expected `all` or vectors such as `v(out)`, `i(v1)`, `@r1[p]`".into());
        }
        let currents = c.options.contains_key("savecurrents");
        for i in 1..card.len() {
            let mut t = compact(card.tok(i));
            if let Some(dev) = t.strip_suffix("#branch") {
                t = format!("i({dev})");
            } else if c.mixed.has_node(&t) {
                t = format!("v({t})");
            }
            if t.starts_with('-')
                || t.starts_with("abs(")
                || t.rfind([')', ']'])
                    .is_some_and(|j| t[j + 1..].starts_with(['*', '/']))
            {
                let mut source = None;
                for mode in [".op", ".tran", ".dc", ".ac"] {
                    if dots.iter().any(|d| d.name() == mode) {
                        let request = crate::output_card::Vector::parse(&mode[1..], &t)?;
                        source = Some(request.source.clone());
                        if !c.outputs.contains(&request) {
                            if self.limits.exceeds(c.outputs.len() + 1, MAX_SAVES) {
                                return Err("Too many output vectors".into());
                            }
                            c.outputs.push(request);
                        }
                    }
                }
                t = source.ok_or("Saved expression requires OP, DC, AC or transient analysis")?;
            }
            if t != "all" {
                if let Err(e) = self.vector(c, &t, currents) {
                    c.warnings.push(card.err(e));
                    continue;
                }
            }
            if self.limits.exceeds(c.save.len() + 1, MAX_SAVES) {
                return Err(format!("more than {MAX_SAVES} saved vectors"));
            }
            if !c.save.contains(&t) {
                c.save.push(t);
            }
        }
        Ok(())
    }

    /// `t1#int1`, `t1#int2` (private nodes) and `t1#i1`, `t1#i2` (port currents).
    fn line_vector(&self, name: &str, current: bool) -> bool {
        let line = |dev: &str| dev.starts_with('t') && self.by_name.contains_key(dev);
        let suffixes: [&str; 2] = if current {
            ["#i1", "#i2"]
        } else {
            ["#int1", "#int2"]
        };
        suffixes
            .iter()
            .find_map(|s| name.strip_suffix(s))
            .is_some_and(line)
    }

    // Device voltages are allocated after directive parsing. The final
    // Circuit::node lookup checks the active model and geometry.
    fn device_vector(&self, c: &Circuit, node: &str) -> bool {
        let Some((name, pin)) = node.rsplit_once('#') else {
            return false;
        };
        let Some(&index) = self.by_name.get(name) else {
            return false;
        };
        let d = &c.devices[index];
        match (
            name.as_bytes().first(),
            d.model.params.get("level").copied(),
        ) {
            (Some(b'm'), Some(55. | 56.))
                if crate::semi::MosPoint::debug_fields(d).contains(&pin) =>
            {
                true
            }
            (Some(b'm'), Some(10. | 56. | 57. | 58.)) => pin == "body",
            (Some(b'm'), Some(68. | 73.)) if matches!(pin, "gate" | "dbody" | "body" | "sbody") => {
                true
            }
            (Some(b'm'), Some(73.)) => matches!(pin, "temp" | "qi_nqs" | "qb_nqs"),
            (Some(b'm'), Some(8. | 49. | 14. | 54.)) => matches!(
                pin,
                "gate" | "midgate" | "dbody" | "body" | "sbody" | "charge"
            ),
            (Some(b'q'), Some(8.)) => matches!(
                pin,
                "collci" | "basebp" | "emitei" | "basebi" | "subssi" | "dt" | "xf" | "xf1" | "xf2"
            ),
            _ => false,
        }
    }

    fn vector(&self, c: &Circuit, t: &str, savecurrents: bool) -> Result<(), String> {
        if c.mixed.is_trace(t) {
            return Ok(());
        }
        if let Some(inner) = t.strip_prefix("v(").and_then(|r| r.strip_suffix(')')) {
            let parts: Vec<&str> = inner.split(',').collect();
            if parts.len() > 2 {
                return Err(format!("`{t}` has more than two nodes"));
            }
            for p in parts {
                if !self.index.contains_key(p)
                    && !self.line_vector(p, false)
                    && !self.device_vector(c, p)
                {
                    return Err(format!("`{t}`: node `{p}` does not exist in the circuit"));
                }
            }
            Ok(())
        } else if let Some(inner) = t.strip_prefix("i(").and_then(|r| r.strip_suffix(')')) {
            if self.line_vector(inner, true) || crate::line::port_branch(c, inner).is_some() {
                return Ok(());
            }
            if c.mixed.currents.contains_key(inner) {
                return Ok(());
            }
            let Some(&j) = self.by_name.get(inner) else {
                return Err(format!("`{t}`: device `{inner}` does not exist"));
            };
            if c.devices[j].branch.is_none() && !savecurrents {
                return Err(format!(
                    "`{t}`: `{inner}` has no branch current; add `.options savecurrents` to save terminal currents"
                ));
            }
            Ok(())
        } else if let Some(body) = t.strip_prefix('@').and_then(|r| r.strip_suffix(']')) {
            let Some((dev, param)) = body.split_once('[') else {
                return Err(format!("`{t}` is not `@device[parameter]`"));
            };
            if !self.by_name.contains_key(dev) {
                return Err(format!("`{t}`: device `{dev}` does not exist"));
            }
            if param.is_empty()
                || !param
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
            {
                return Err(format!("`{t}`: `{param}` is not a parameter name"));
            }
            Ok(())
        } else {
            Err(format!(
                "`{t}` is not a supported vector: use `all`, `v(node)`, `v(a,b)`, `i(device)` or `@device[param]`"
            ))
        }
    }

    // --- analyses ------------------------------------------------------------

    fn analysis(&self, c: &Circuit, card: &Card) -> Result<Vec<String>, String> {
        let mut args: Vec<String> = card.glued(1).iter().map(|a| compact(a)).collect();
        // DC is the default sensitivity mode, including when named explicitly.
        if card.name() == ".sens" && args.len() == 2 && args[1] == "dc" {
            args.pop();
        }
        if args.iter().any(|a| a.contains('=')) {
            return Err("name=value arguments are not supported here".into());
        }
        let a: Vec<&str> = args.iter().map(String::as_str).collect();
        match card.name() {
            ".op" => {
                if !a.is_empty() {
                    return Err("takes no arguments".into());
                }
            }
            ".dc" => self.dc(&a)?,
            ".sp" if a.len() == 5 => {
                sweep(&a[..4], self.limits)?;
                if !matches!(a[4], "0" | "1") {
                    return Err("expected 0 or 1 for the SP noise flag".into());
                }
            }
            ".ac" | ".sp" => {
                if a.len() != 4 {
                    return Err("expected `dec|oct|lin <points> <fstart> <fstop>`".into());
                }
                sweep(&a, self.limits)?;
            }
            ".pss" => crate::pss::validate(&args)?,
            ".tran" => tran(&a)?,
            ".noise" => {
                if !(6..=7).contains(&a.len()) {
                    return Err("expected `v(<out>[,<ref>]) <source> dec|oct|lin <points> <fstart> <fstop> [<points per summary>]`".into());
                }
                if !a[0].starts_with("v(") {
                    return Err("the noise output must be a voltage `v(...)`".into());
                }
                self.output_spec(c,a[0])?;
                self.source_name(c,a[1])?;
                sweep(&a[2..6], self.limits)?;
                if let Some(p) = a.get(6) {
                    count_within(p, "points per summary", MAX_POINTS, self.limits)?;
                }
            }
            ".tf" => {
                if a.len() != 2 {
                    return Err("expected `<v(out) or i(vname)> <input source>`".into());
                }
                self.output_spec(c,a[0])?;
                self.source_name(c,a[1])?;
            }
            ".sens" => match a.len() {
                1 => self.output_spec(c,a[0])?,
                6 if a[1] == "ac" => {
                    self.output_spec(c,a[0])?;
                    sweep(&a[2..], self.limits)?;
                }
                _ => {
                    return Err("expected `<output> [dc]` or `<output> ac dec|oct|lin <points> <fstart> <fstop>`".into())
                }
            },
            ".pz" => {
                if a.len() != 6
                    || !matches!(a[4], "cur" | "vol")
                    || !matches!(a[5], "pol" | "zer" | "pz")
                {
                    return Err("expected `<n1> <n2> <n3> <n4> cur|vol pol|zer|pz`".into());
                }
                for n in &a[..4] {
                    if !self.index.contains_key(*n) {
                        return Err(format!("node `{n}` does not exist in the circuit"));
                    }
                }
            }
            ".disto" => {
                if !(4..=5).contains(&a.len()) {
                    return Err("expected `dec|oct|lin <points> <fstart> <fstop> [<f2/f1>]`".into());
                }
                sweep(&a[..4], self.limits)?;
                if let Some(r) = a.get(4) {
                    positive(r, "`f2/f1`")?;
                }
            }
            _ => return Err("unsupported analysis".into()),
        }
        let mut out = vec![card.name().to_string()];
        out.extend(args);
        Ok(out)
    }

    fn dc(&self, a: &[&str]) -> Result<(), String> {
        if a.is_empty() || !a.len().is_multiple_of(4) || a.len() > 8 {
            return Err(
                "expected `<source> <start> <stop> <step> [<source2> <start> <stop> <step>]`"
                    .into(),
            );
        }
        let mut seen = HashSet::new();
        for g in a.chunks(4) {
            if g[0] != "temp" && !self.by_name.contains_key(g[0]) {
                return Err(format!("sweep source `{}` does not exist", g[0]));
            }
            if !seen.insert(g[0]) {
                return Err(format!("`{}` is swept twice", g[0]));
            }
            let (start, stop, step) = (num(g[1])?, num(g[2])?, num(g[3])?);
            if g[0] == "temp" && start.min(stop) <= ABSOLUTE_ZERO {
                return Err("temperature sweep reaches absolute zero".into());
            }
            if step == 0.0 {
                return Err(format!("the step of `{}` is zero", g[0]));
            }
            if (stop - start) * step < 0.0 {
                return Err(format!(
                    "the step of `{}` points away from its stop value",
                    g[0]
                ));
            }
            if self.limits.bounded() && ((stop - start) / step).abs() >= 1_000_000. {
                return Err(format!(
                    "the sweep of `{}` has more than 1000000 points",
                    g[0]
                ));
            }
        }
        Ok(())
    }

    fn source_name(&self, c: &Circuit, name: &str) -> Result<(), String> {
        match self.by_name.get(name) {
            Some(&j) if matches!(c.devices[j].name.as_bytes()[0], b'v' | b'i') => Ok(()),
            Some(_) => Err(format!("`{name}` is not an independent source")),
            None => Err(format!("source `{name}` does not exist")),
        }
    }

    fn output_spec(&self, c: &Circuit, t: &str) -> Result<(), String> {
        if let Some(inner) = t.strip_prefix("v(").and_then(|r| r.strip_suffix(')')) {
            let parts: Vec<&str> = inner.split(',').collect();
            if parts.len() > 2 {
                return Err(format!("`{t}` has more than two nodes"));
            }
            for p in parts {
                if !self.index.contains_key(p) && !self.device_vector(c, p) {
                    return Err(format!("`{t}`: node `{p}` does not exist in the circuit"));
                }
            }
            Ok(())
        } else if let Some(inner) = t.strip_prefix("i(").and_then(|r| r.strip_suffix(')')) {
            match self.by_name.get(inner) {
                Some(&j) if c.devices[j].branch.is_some() => Ok(()),
                Some(_) => Err(format!("`{t}`: `{inner}` has no branch current")),
                None => Err(format!("`{t}`: device `{inner}` does not exist")),
            }
        } else {
            Err(format!(
                "`{t}` is not an output such as `v(out)` or `i(v1)`"
            ))
        }
    }
}

// ---------------------------------------------------------------------------
// Free helpers
// ---------------------------------------------------------------------------

fn compact(s: &str) -> String {
    s.chars().filter(|c| !c.is_ascii_whitespace()).collect()
}

fn refuse_forms(args: &[String]) -> Result<(), String> {
    for a in args {
        if a.starts_with("poly(")
            || matches!(a.as_str(), "poly" | "value" | "table" | "laplace" | "freq")
        {
            return Err(format!(
                "`{a}`: polynomial, table, value and Laplace controlled sources are not supported; use a B source"
            ));
        }
    }
    Ok(())
}

fn check_switch_model(kind: &str, params: &Params) -> Result<(), String> {
    let (threshold, hysteresis) = if kind == "sw" {
        ("vt", "vh")
    } else {
        ("it", "ih")
    };
    for (k, &v) in params {
        match k.as_str() {
            k if k == threshold || k == hysteresis => {}
            "ron" | "roff" => {
                if v <= 0.0 {
                    return Err(format!("`{k}` must be greater than zero"));
                }
            }
            _ => {
                return Err(format!(
                    "`{k}` is not a supported {kind} model parameter ({threshold}, {hysteresis}, ron, roff)"
                ))
            }
        }
    }
    Ok(())
}

fn unsupported_card(name: &str) -> String {
    match name {
        ".param" | ".func" | ".subckt" | ".ends" | ".if" | ".elseif" | ".else" | ".endif" => {
            format!("`{name}` must be processed by the preprocessor and cannot reach the parser")
        }
        ".control" | ".endc" | ".include" | ".inc" | ".lib" | ".hdl" | ".osdi" => {
            format!("`{name}` is not allowed")
        }
        ".probe" => {
            format!("`{name}` post-processing is not supported; use `.save`")
        }
        _ => format!("`{name}` is not a supported directive"),
    }
}

/// `dec|oct|lin <points> <start> <stop>`.
fn sweep(a: &[&str], limits: Limits) -> Result<(), String> {
    if a.len() != 4 || !matches!(a[0], "dec" | "oct" | "lin") {
        return Err("expected `dec|oct|lin <points> <fstart> <fstop>`".into());
    }
    count_within(a[1], "the number of points", MAX_POINTS, limits)?;
    let (start, stop) = (num(a[2])?, num(a[3])?);
    if a[0] == "lin" {
        if start < 0.0 {
            return Err("the start frequency must not be negative".into());
        }
    } else if start <= 0.0 {
        return Err("the start frequency of a logarithmic sweep must be greater than zero".into());
    }
    if stop < start {
        return Err("the stop frequency is below the start frequency".into());
    }
    Ok(())
}

fn tran(a: &[&str]) -> Result<(), String> {
    let nums = match a.last() {
        Some(&"uic") => &a[..a.len() - 1],
        _ => a,
    };
    if !(2..=4).contains(&nums.len()) {
        return Err("expected `<step> <stop> [<start> [<max step>]] [uic]`".into());
    }
    positive(nums[0], "the time step")?;
    let stop = positive(nums[1], "the stop time")?;
    if let Some(s) = nums.get(2) {
        let start = num(s)?;
        if start < 0.0 || start >= stop {
            return Err("the start time must be at least 0 and below the stop time".into());
        }
    }
    if let Some(m) = nums.get(3) {
        positive(m, "the maximum step")?;
    }
    Ok(())
}

struct UnionFind(Vec<usize>);

impl UnionFind {
    fn new(n: usize) -> Self {
        Self((0..n).collect())
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.0[x] != x {
            self.0[x] = self.0[self.0[x]];
            x = self.0[x];
        }
        x
    }

    /// Returns false when the two were already connected.
    fn join(&mut self, a: usize, b: usize) -> bool {
        let (a, b) = (self.find(a), self.find(b));
        if a == b {
            return false;
        }
        self.0[a] = b;
        true
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn deck(text: &str) -> Vec<String> {
        text.lines().map(String::from).collect()
    }

    fn ok(text: &str) -> Circuit {
        parse(&deck(text), crate::Limits::Bounded).unwrap_or_else(|e| panic!("{e}\n{text}"))
    }

    fn warns(text: &str, needle: &str) {
        let warnings = ok(text).warnings.join("\n");
        assert!(
            warnings.contains(needle),
            "`{warnings}` does not contain `{needle}`\n{text}"
        );
    }

    fn bad(text: &str, needle: &str) -> String {
        match parse(&deck(text), crate::Limits::Bounded) {
            Ok(_) => panic!("accepted:\n{text}"),
            Err(e) => {
                assert!(
                    e.contains(needle),
                    "`{e}` does not contain `{needle}`\n{text}"
                );
                e
            }
        }
    }

    /// A minimal valid deck with `extra` inserted.
    fn with(extra: &str) -> String {
        format!("v1 in 0 dc 1\nr1 in 0 1k\n{extra}\n.op")
    }

    #[test]
    fn divider_numbers_nodes_and_branches() {
        let c = ok("vdrive in 0 12\nrtop in out 2k\nrbottom out 0 3k\nrload out 0 6k\n.op\n.end");
        assert_eq!(c.nodes, ["0", "in", "out"]);
        assert_eq!(c.devices.len(), 4);
        assert_eq!(c.devices[0].nodes, [1, 0]);
        assert_eq!(c.devices[0].branch, Some(3));
        assert_eq!(c.devices[0].value, 12.0);
        assert_eq!(c.devices[1].nodes, [1, 2]);
        assert_eq!(c.devices[1].branch, None);
        assert!((c.devices[1].value - 2000.0).abs() < 1e-9);
        assert_eq!(c.analyses, [[".op"]]);
        assert_eq!(c.temp, 27.0);
        assert!(c.save.is_empty() && c.options.is_empty());
        assert_eq!(c.size(), 4);
    }

    #[test]
    fn branches_are_contiguous_in_deck_order() {
        let c = ok(
            "v1 a 0 1\nl1 a b 1m\ne1 c 0 b 0 2\nh1 d 0 v1 5\nb1 e 0 v=v(a)*2\nb2 f 0 i=v(a)\ni1 g 0 1\nr1 b 0 1\nr2 c 0 1\nr3 d 0 1\nr4 e 0 1\nr5 f 0 1\nr6 g 0 1\n.op",
        );
        let n = c.nodes.len();
        let branches: Vec<_> = c
            .devices
            .iter()
            .filter_map(|d| d.branch.map(|b| (d.name.as_str(), b)))
            .collect();
        assert_eq!(
            branches,
            [
                ("v1", n),
                ("l1", n + 1),
                ("e1", n + 2),
                ("h1", n + 3),
                ("b1", n + 4)
            ]
        );
        assert_eq!(c.size(), n + 5);
    }

    #[test]
    fn fixture_decks_after_expansion() {
        // rc, rlc, noise, tf, diode, mos, bjt, mixed and the flattened opamp.
        let c = ok("vstep in 0 pulse(0 1 1m 1n 1n 20m 40m)\nr1 in out 1k\nc1 out 0 1u\n.tran 10u 6m 0 10u\n.end");
        assert_eq!(c.analyses, [[".tran", "10u", "6m", "0", "10u"]]);
        let c = ok(
            "vdrive in 0 ac 1\nl1 in mid 1m\nc1 mid out 1u\nr1 out 0 10\n.ac lin 1001 3000 7000",
        );
        assert_eq!(c.analyses[0], [".ac", "lin", "1001", "3000", "7000"]);
        let c = ok("vdrive in 0 dc 0 ac 1\nr1 in out 1k\nr2 out 0 1k\n.temp 26.85\n.noise v(out) vdrive dec 5 10 10000");
        assert_eq!(c.temp, 26.85);
        assert_eq!(c.analyses[0][..3], [".noise", "v(out)", "vdrive"]);
        let c = ok("vin in 0 0\nr1 in out 1k\nr2 out 0 1k\n.tf v(out) vin");
        assert_eq!(c.analyses[0], [".tf", "v(out)", "vin"]);
        let c = ok("vdrive out 0 0.55\nd1 out 0 dtest\n.model dtest d(is=1e-12 n=1)\n.temp 26.85\n.options tnom=26.85\n.op\n.end");
        assert_eq!(c.devices[1].model.kind, "d");
        assert_eq!(c.devices[1].model.params["is"], 1e-12);
        assert_eq!(c.options["tnom"], 26.85);
        let c = ok("vdrain d 0 2\nvgate g 0 2\nm1 d g 0 0 ntest w=10u l=1u\n.model ntest nmos level=1 vto=1 kp=100u lambda=0\n.op");
        let m = &c.devices[2];
        assert_eq!(m.nodes, [1, 2, 0, 0]);
        assert_eq!(m.model.kind, "nmos");
        assert_eq!(m.model.params["level"], 1.0);
        assert!((m.params["w"] - 1e-5).abs() < 1e-20);
        assert_eq!(m.params["l"], 1e-6);
        let c = ok("vcc supply 0 5\nvb base 0 0\nrc supply out 1k\nq1 out base 0 np\n.model np npn (is=1e-15 bf=100)\n.dc vb 0 0.85 0.01");
        assert_eq!(c.devices[3].nodes.len(), 4);
        assert_eq!(c.analyses[0], [".dc", "vb", "0", "0.85", "0.01"]);
        let c = ok("vdrive in 0 1\nrtop out feedback 2k\nrbottom feedback 0 1k\neamp.x1 out 0 in feedback 100000\n.op");
        assert_eq!(c.devices[3].nodes, [2, 0, 1, 3]);
        assert_eq!(c.devices[3].value, 100000.0);
        let c = ok("v1 in 0 dc 3 ac 1 pulse(0 3 0.0001 1u 1u 2m 4m)\nr1 in out 1k\nd1 out 0 dm\n.model dm d(is=1e-14 n=1)\nc1 out 0 1n\n.options savecurrents\n.op\n.ac dec 5 10 100k\n.dc v1 0 3 0.1\n.tran 10u 1m\n.noise v(out) v1 dec 5 10 100k\n.end");
        assert_eq!(c.analyses.len(), 5);
        assert_eq!(c.devices[0].value, 3.0);
        assert_eq!(c.devices[0].source.ac.0, 1.0);
        assert_eq!(c.options["savecurrents"], 1.0);
    }

    /// ngspice 47 INPevaluate: digits as an integer, one `pow(10, e)`.
    fn inp(digits: f64, power: i32) -> f64 {
        digits * 10f64.powf(f64::from(power))
    }

    #[test]
    fn every_physical_literal_shares_one_scaling() {
        let c = ok("v1 in 0 pulse(0 1 15.8n 1.58e-8 158e-10 15.8Ns 1.58E+1n)
r1 in out 15.8k
c1 out 0 15.8p
m1 out in 0 0 nm w=15.8u l=1.58u
.model nm nmos(level=1 vto=.3 kp=15.8u tox=1.58e-8)
.tran 15.8n 158n
.op");
        let width = inp(158., -10);
        let source = &c.devices[0].source;
        assert_eq!(source.next_break(0., 1e-9, 1e-6), Some(width));
        assert_eq!(c.devices[1].value, inp(158., 2));
        assert_eq!(c.devices[2].value, inp(158., -13));
        let m = &c.devices[3];
        assert_eq!(m.params["w"], inp(158., -7));
        assert_eq!(m.params["l"], inp(158., -8));
        assert_eq!(m.model.params["vto"], inp(3., -1));
        assert_eq!(m.model.params["kp"], inp(158., -7));
        assert_eq!(m.model.params["tox"], inp(158., -10));
        assert_eq!(c.analyses[0], [".tran", "15.8n", "158n"]);
        assert_eq!(crate::number("15.8n").unwrap(), width);
        assert_eq!(crate::number("15.8Ns").unwrap(), width);
        // ngspice 47 reads an unsigned Fortran exponent and no signed one.
        assert_eq!(crate::number("1.58d2").unwrap(), inp(158., 0));
        assert_eq!(crate::number("1D3k").unwrap(), 1e6);
        // An exponent marker without digits counts as zero.
        for (text, want) in [
            ("1d", 1.),
            ("1dx", 1.),
            ("1dk", 1e3),
            ("1dm", 1e-3),
            ("1dmeg", 1e6),
            ("1e", 1.),
            ("1ek", 1e3),
            ("1e+k", 1e3),
            ("1e-", 1.),
        ] {
            assert_eq!(crate::number(text).unwrap(), want, "{text}");
        }
        assert!(crate::number("1d+3").is_err());
    }

    #[test]
    fn version_selectors_stay_exact_decimals() {
        for (text, want) in [
            ("3.3", 3.3),
            ("4.8", 4.8),
            ("4.8.2", 4.8),
            ("2.7", 2.7),
            ("280", 280.),
        ] {
            let c = ok(&format!(
                "v1 d 0 1\nm1 d d 0 0 nm w=1u l=1u\n.model nm nmos(level=54 version={text})\n.op"
            ));
            assert_eq!(c.devices[1].model.params["version"], want, "{text}");
        }
        let huge = "9".repeat(310);
        for text in ["3.3x", "3.", "-3.3", "1e0", huge.as_str()] {
            bad(
                &format!("v1 d 0 1\nm1 d d 0 0 nm w=1u l=1u\n.model nm nmos(version={text})\n.op"),
                "version",
            );
        }
    }

    #[test]
    fn mos_bins_use_explicit_scaled_geometry_and_finger_options() {
        let cards = ".model x.12 nmos(level=54 lmin=1u lmax=9u wmin=1u wmax=5u vth0=.5)
.model x.3 nmos(level=54 lmin=1u lmax=9u wmin=5u wmax=8u vth0=.9)";
        let threshold = |row: &str, settings: &str| {
            ok(&format!("m1 d g 0 0 {row}\n{cards}\n{settings}\n.op")).devices[0]
                .model
                .params["vth0"]
        };
        assert_eq!(threshold("x l=5 w=6", ".option scale=1u"), 0.9);
        assert_eq!(threshold("x l=5u w=6u nf=2 m=4", ""), 0.9);
        assert_eq!(threshold("x l=5u w=6u nf=2", ".option wnflag=1"), 0.5);
        assert_eq!(threshold("x l=5u w=6u nf=2 wnflag=1", ""), 0.5);
        assert_eq!(
            threshold("x l=5u w=6u nf=2 wnflag=0", ".option wnflag=1"),
            0.9
        );
        assert_eq!(threshold("x l=5u w=5u", ""), 0.9);
        assert_eq!(threshold("x l=5u w=4.9995u", ""), 0.9);
        assert_eq!(threshold("x l=5u w=4.998u", ""), 0.5);
        assert_eq!(threshold("x.12 l=3u w=8u", ""), 0.5);
        assert_eq!(
            threshold("x l=3u w=8u", ".model x nmos(level=54 vth0=.3)"),
            // INPevaluate: 3 * pow(10, -1), not the nearest double to 0.3.
            3. * 0.1
        );
        bad(
            &format!("m1 d g 0 0 x w=4u\n{cards}\n.option defl=3u\n.op"),
            "explicit",
        );
        bad(
            &format!("m1 d g 0 0 x l=3u w=8.002u\n{cards}\n.op"),
            "no matching bin",
        );
        bad(
            &format!("m1 d g 0 0 x l=3u w=5u nf=0 wnflag=1\n{cards}\n.op"),
            "nf",
        );
    }

    #[test]
    fn mos_bin_requires_numeric_suffix_and_four_bounds() {
        for card in [
            ".model x.a nmos(level=54 lmin=1u lmax=9u wmin=1u wmax=9u)",
            ".model x.2 nmos(level=54 lmin=1u lmax=9u wmin=1u)",
            ".model x.1 nmos(level=1 lmin=1u lmax=9u wmin=1u wmax=9u)",
        ] {
            bad(
                &format!("m1 d g 0 0 x w=3u l=3u\n{card}\n.op"),
                "no complete",
            );
        }
    }

    #[test]
    fn geometry_defaults_obey_precedence_and_scale() {
        let c = ok("m1 d g 0 0 mm w=3
m2 d g 0 0 mm
.model mm nmos(level=1 w=2)
.option scale=1u defl=2u defw=6u defm=3 defad=1p
.op");
        assert_eq!(c.devices[0].params["w"], 3e-6);
        assert_eq!(c.devices[1].params["w"], 2e-6);
        for d in &c.devices {
            assert_eq!(d.params["l"], 2e-6);
            assert_eq!(d.params["ad"], 1e-12);
            assert_eq!(d.params["m"], 3.);
        }
        let c = ok("v1 a 0 1\nr1 a 0 rr\nc1 a 0 cc\nl1 b 0 ll\nr2 a b 100
.model rr r(resistance=2k)
.model cc c(capacitance=2p)
.model ll l(inductance=2m)
.op");
        assert_eq!(c.devices[1].value, 2000.);
        assert_eq!(c.devices[2].value, 2e-12);
        assert_eq!(c.devices[3].value, 2e-3);
    }

    fn bin_op(netlist: &str) -> crate::Plot {
        crate::run(netlist, &std::sync::atomic::AtomicBool::new(false))
            .unwrap()
            .0
            .remove(0)
    }

    #[test]
    fn ngspice42_binning_regression() {
        // Diode-connected devices with equivalent exact and binned models.
        let plot = bin_op(
            "MOS geometry
* Labels may include \"quoted text\"
.model pair.1 nmos(level=54 version=4.8 vth0=.7 lmin=1u lmax=10u wmin=4.5u wmax=5.5u)
.model pair.2 nmos(level=54 version=4.8 vth0=.9 lmin=1u lmax=10u wmin=5.5u wmax=6.5u)
.model low nmos(level=54 version=4.8 vth0=.7)
.model high nmos(level=54 version=4.8 vth0=.9)
ia 0 a dc=5u
ib 0 b dc=5u
ic 0 c dc=6u
id 0 d dc=6u
ma a a 0 0 low w=5u l=5u
mb b b 0 0 pair w=5u l=5u
mc c c 0 0 high w=6u l=5u
md d d 0 0 pair w=6u l=5u
.op
.end",
        );
        let v = |key: &str| plot.traces.iter().find(|tr| tr.name == key).unwrap().values[0];
        assert!((v("v(a)") - 0.86935896706).abs() < 1e-6);
        assert!((v("v(c)") - 1.07166059447).abs() < 1e-6);
        assert_eq!(v("v(a)"), v("v(b)"));
        assert_eq!(v("v(c)"), v("v(d)"));
    }

    #[test]
    fn ngspice42_nested_mos_families() {
        let plot = bin_op(
            "lexical model scope
vd d 0 1
vg g 0 1.2
x1 d g outer wid=6u
x2 d g outer wid=3u
.subckt outer d g params: wid=5u
.model mm.12 nmos(level=54 lmin=1u lmax=9u wmin=1u wmax=5u vth0=.5)
.model mm.3 nmos(level=54 lmin=1u lmax=9u wmin=5u wmax=8u vth0=.9)
.subckt inner d g params: w0=5u
m1 d g 0 0 mm l=5u w={w0}
.ends inner
x3 d g inner w0={wid}
.ends outer
.op
.end",
        );
        let i = plot
            .traces
            .iter()
            .find(|tr| tr.name == "i(vd)")
            .unwrap()
            .values[0];
        assert!((i + 7.378604627575917e-5).abs() < 1e-12);
    }

    #[test]
    fn nested_dc_keeps_all_tokens() {
        let c =
            ok("v1 in 0 0\nv2 ref 0 0\nr1 in out 1k\nr2 out ref 1k\n.dc v1 0 2 1 v2 0 4 4\n.end");
        assert_eq!(
            c.analyses[0],
            [".dc", "v1", "0", "2", "1", "v2", "0", "4", "4"]
        );
    }

    #[test]
    fn case_comments_blank_lines_and_spacing() {
        let c =
            ok("* title comment\n\nV1 IN 0 DC 5\n  R1 In Out 1K  \nR2 OUT 0 1k\n* mid\n.OP\n.END");
        assert_eq!(c.nodes, ["0", "in", "out"]);
        assert_eq!(c.devices[1].name, "r1");
        assert_eq!(c.devices[1].value, 1000.0);
    }

    #[test]
    fn requires_ground_devices_and_analysis() {
        bad("v1 a b 1\nr1 a b 1k\n.op", "ground");
        bad("v1 a 00 1\nr1 a 0.0 1k\n.op", "looks like ground");
        bad("v1 in 0 1\nr1 in 0 1k", "no analysis");
        bad(".op", "no devices");
        bad("", "no devices");
    }

    #[test]
    fn passives_reject_bad_values_and_parameters() {
        for v in ["abc", "1k2", "{1k}", "inf", "nan", ""] {
            let e = parse(
                &deck(&with(&format!("r2 in 0 {v}"))),
                crate::Limits::Bounded,
            )
            .unwrap_err();
            assert!(e.starts_with("line 3:") && e.contains("r2"), "{v}: {e}");
        }
        bad(&with("c1 in 0 0"), "capacitance");
        bad(&with("c1 in 0 -1e400"), "number");
        let signed = ok(&with("c1 in 0 -1p"));
        assert_eq!(signed.device("c1").unwrap().value, -1e-12);
        bad(&with("l1 in 0 0"), "inductance");
        let signed = ok(&with("l2 in 0 -1u"));
        assert_eq!(signed.device("l2").unwrap().value, -1e-6);
        assert!(signed
            .warnings
            .iter()
            .any(|w| w.contains("negative inductance")));
        bad(
            &with("r2 in 0 1k tc3=1m"),
            "parameter `tc3` is not supported",
        );
        assert_eq!(ok(&with("r2 in 0 1k 2k")).devices[2].value, 2e3);
        bad(&with("r2 in 1k"), "expected");
        bad(&with("r2 in 0"), "expected");
        bad(
            &with("c1 in 0 1u area=2"),
            "parameter `area` is not supported",
        );
        bad(&with("c1 in 0 1u ic=zap"), "`ic`");
        bad(&with("l2 in in 1m"), "same node");
    }

    #[test]
    fn initial_conditions_on_c_and_l() {
        let c = ok(&with("c1 in 0 1u ic=0.5\nl1 in 0 1m ic = 2m"));
        assert_eq!(c.devices[2].params["ic"], 0.5);
        assert_eq!(c.devices[3].params["ic"], 2e-3);
        let c = ok(&with("c1 in 0 1u ic=1 ic=2"));
        assert_eq!(c.devices[2].params["ic"], 2.);
    }

    #[test]
    fn mutual_coupling() {
        let base = "v1 a 0 1\nl1 a 0 1m\nl2 b 0 4m\nr1 b 0 1k\n";
        let c = ok(&format!("{base}k1 l1 l2 0.5\n.op"));
        let k = &c.devices[4];
        assert_eq!((k.value, k.control.as_str()), (0.5, "l1 l2"));
        assert!(k.branch.is_none() && k.nodes.is_empty());
        let c = ok(&format!("{base}k1 l2 l1 -0.9\n.op"));
        assert_eq!(c.devices[4].value, -0.9);
        bad(&format!("{base}k1 l1 l3 0.5\n.op"), "not an inductor");
        bad(&format!("{base}k1 l1 r1 0.5\n.op"), "only couple inductors");
        bad(&format!("{base}k1 l1 l1 0.5\n.op"), "itself");
        for k in [1.0, -1.5] {
            let c = ok(&format!("{base}k1 l1 l2 {k}\n.op"));
            assert!(c
                .warnings
                .iter()
                .any(|w| w.contains("not positive definite")));
        }
        ok(&format!("{base}k1 l1 l2 0\n.op"));
        bad(&format!("{base}k1 l1 l2\n.op"), "expected");
        bad(&format!("{base}k1 l1 l2 x\n.op"), "not a number");
        bad(
            &format!("{base}k1 l1 l2 0.5\nk2 l2 l1 0.4\n.op"),
            "already coupled",
        );
        bad(&format!("{base}k1 l1 l2 0.5 0.6\n.op"), "expected");
    }

    #[test]
    fn warns_about_indefinite_coupling_even_when_each_pair_is_passive() {
        let base = "v1 a 0 1\nl1 a 0 1m\nl2 b 0 1m\nl3 c 0 1m\nr1 b 0 1\nr2 c 0 1\n";
        ok(&format!(
            "{base}k1 l1 l2 0.5\nk2 l2 l3 0.5\nk3 l1 l3 0.5\n.op"
        ));
        let c = ok(&format!(
            "{base}k1 l1 l2 0.9\nk2 l2 l3 0.9\nk3 l1 l3 -0.9\n.op"
        ));
        assert!(c
            .warnings
            .iter()
            .any(|w| w.contains("not positive definite")));
    }

    #[test]
    fn dependent_sources() {
        let c = ok("v1 in 0 1\ne1 o1 0 in 0 10\ng1 o2 0 in 0 1m\nf1 o3 0 v1 2\nh1 o4 0 v1 100\nr1 o1 0 1\nr2 o2 0 1\nr3 o3 0 1\nr4 o4 0 1\n.op");
        assert_eq!(c.devices[1].nodes, [2, 0, 1, 0]);
        assert_eq!(c.devices[1].value, 10.0);
        assert_eq!(c.devices[2].value, 1e-3);
        assert_eq!(c.devices[3].control, "v1");
        assert_eq!(c.devices[3].branch, None);
        assert!(c.devices[4].branch.is_some());
        let r = "v1 in 0 1\nr1 in 0 1\nr9 x 0 1\n";
        bad(&format!("{r}f1 x 0 vmissing 2\n.op"), "does not exist");
        bad(&format!("{r}f1 x 0 r1 2\n.op"), "not a voltage source");
        bad(
            &format!("{r}h1 x 0 g1 2\ng1 y 0 in 0 1\nr8 y 0 1\n.op"),
            "not a voltage source",
        );
        ok(&format!("{r}h1 x 0 e1 2\ne1 y 0 in 0 1\nr8 y 0 1\n.op"));
        bad(&format!("{r}e1 x 0 in 0\n.op"), "expected");
        bad(&format!("{r}e1 x 0 in 0 poly(1) 0 1\n.op"), "not supported");
        bad(&format!("{r}g1 x 0 value={{v(in)}}\n.op"), "expected");
        bad(&format!("{r}f1 x 0 poly(1) v1 0 1\n.op"), "not supported");
        bad(&format!("{r}f1 x 0 v1\n.op"), "expected");
        bad(&format!("{r}e1 x x in 0 1\n.op"), "same node");
        // controlling source may follow the controlled one
        ok(&format!("{r}f1 x 0 v2 2\nv2 y 0 0\nr7 y 0 1\n.op"));
    }

    #[test]
    fn independent_sources() {
        let c = ok("v1 in 0 dc 3 ac 2 90\ni1 in 0 pulse(1m 2m 0 1n 1n 1u 2u)\nr1 in 0 1\n.op");
        assert_eq!(c.devices[0].value, 3.0);
        assert_eq!(c.devices[0].source.ac, (2.0, 90.0));
        assert_eq!(c.devices[1].value, 1e-3);
        assert!(c.devices[1].branch.is_none());
        bad(
            "v1 in 0 bogus words\nr1 in 0 1\n.op",
            "source specification",
        );
        bad("v1 in\nr1 in 0 1\n.op", "expected");
        bad("v1 a a 1\nr1 a 0 1\n.op", "same node");
        bad(
            "v1 in 0 1\nv2 in 0 2\nr1 in 0 1\n.op",
            "loop of voltage sources",
        );
        bad(
            "v1 in 0 1\ne1 in 0 in 0 2\nr1 in 0 1\n.op",
            "loop of voltage sources",
        );
        // an inductor in parallel with a source is a DC matter, not rejected here
        ok("v1 in 0 1\nl1 in 0 1m\n.op");
    }

    #[test]
    fn behavioral_sources() {
        let c = ok("v1 in 0 1\nb1 o 0 v=v(in)*2+1\nb2 p 0 i = {i(v1) * 0.5}\nb3 q 0 v='v(in)'\nr1 o 0 1\nr2 p 0 1\nr3 q 0 1\n.op");
        assert_eq!(c.devices[1].expr, "v(in)*2+1");
        assert!(c.devices[1].branch.is_some());
        assert_eq!(c.devices[2].expr, "i(v1) * 0.5");
        assert!(c.devices[2].branch.is_none());
        assert_eq!(c.devices[3].expr, "v(in)");
        let ground = "v1 in 0 1\nr1 in 0 1\n";
        bad(&format!("{ground}b1 o 0 r=1\n.op"), "expected");
        bad(&format!("{ground}b1 o 0 v=\n.op"), "empty");
        bad(&format!("{ground}b1 o 0 v={{ }}\n.op"), "empty");
        bad(&format!("{ground}b1 o 0 v=v(in\n.op"), "never closed");
        bad(&format!("{ground}b1 o 0 v=v(in))\n.op"), "unbalanced");
        bad(&format!("{ground}b1 o 0 v={{x}}*{{y}}\n.op"), "substituted");
        bad(&format!("{ground}b1 o o v=1\n.op"), "same node");
        bad(&format!("{ground}b1 o 0 value=1\n.op"), "expected");
    }

    #[test]
    fn diode_models_and_parameters() {
        let head = "v1 a 0 1\n";
        let c = ok(&format!(
            "{head}d1 a 0 dm 2\nd2 a 0 dm area=3 m=2\n.model dm d (is=1e-14, n=1.1)\n.op"
        ));
        assert_eq!(c.devices[1].params["area"], 2.0);
        assert_eq!(c.devices[2].params["m"], 2.0);
        assert_eq!(c.devices[1].model.params["n"], 1.1);
        // model forms
        for m in [
            ".model dm d is=1e-14 n=1",
            ".model dm d(is=1e-14 n=1)",
            ".model dm d (is = 1e-14 n = 1)",
            ".model dm d",
            ".model dm d()",
        ] {
            ok(&format!("{head}d1 a 0 dm\n{m}\n.op"));
        }
        bad(&format!("{head}d1 a 0 nomodel\n.op"), "unknown model");
        bad(&format!("{head}d1 a 0\n.model dm d\n.op"), "expected");
        bad(
            &format!("{head}d1 a 0 dm 1 2\n.model dm d\n.op"),
            "expected",
        );
        let c = ok(&format!("{head}d1 a 0 dm off\n.model dm d\n.op"));
        assert_eq!(c.device("d1").unwrap().params["off"], 1.);
        bad(
            &format!("{head}d1 a 0 dm invalid\n.model dm d\n.op"),
            "area",
        );
        bad(
            &format!("{head}d1 a 0 dm area=1 2\n.model dm d\n.op"),
            "positional",
        );
        bad(&format!("{head}d1 a 0 dm 0\n.model dm d\n.op"), "area");
        bad(
            &format!("{head}d1 a 0 dm 1 area=1\n.model dm d\n.op"),
            "both",
        );
        bad(
            &format!("{head}d1 a 0 dm zz=\n.model dm d\n.op"),
            "not a number",
        );
        bad(
            &format!("{head}d1 a 0 dm 1=2\n.model dm d\n.op"),
            "valid parameter name",
        );
        bad(&format!("{head}d1 a 0 dm\n.model dm npn\n.op"), "needs `d`");
        bad(
            &format!("{head}d1 a 0 dm\n.model dm d\n.model dm d\n.op"),
            "twice",
        );
        let c = ok(&format!("{head}d1 a 0 dm\n.model dm d is=1 is=2\n.op"));
        assert_eq!(c.devices[1].model.params["is"], 2.);
        bad(
            &format!("{head}d1 a 0 dm\n.model dm d is\n.op"),
            "name=value",
        );
        bad(
            &format!("{head}d1 a 0 dm\n.model dm d is=x\n.op"),
            "not a number",
        );
        bad(
            &format!("{head}d1 a 0 dm\n.model dm d (is=1\n.op"),
            "never closed",
        );
        bad(
            &format!("{head}d1 a 0 dm\n.model dm d (is=1))\n.op"),
            "unbalanced",
        );
        bad(
            &format!("{head}d1 a 0 dm\n.model dm d is=1e-14 file=x\n.op"),
            "not a number",
        );
        bad(&format!("{head}d1 a 0 dm\n.model dm\n.op"), "expected");
        bad(
            &format!("{head}d1 a 0 dm\n.model dm frob\n.op"),
            "unknown model type",
        );
        bad(
            &format!("{head}d1 a 0 dm\n.model dm vdmos\n.op"),
            "needs `d`",
        );
        bad(
            &format!("{head}d1 a 0 dm\n.model dm d\n.model unused cpl len=1\n.op"),
            "CPL",
        );
    }

    #[test]
    fn bipolar_terminals_and_model_ambiguity() {
        let m = "\n.model qm npn is=1e-15\n.model pm pnp\n.op";
        let h = "v1 c 0 1\nr1 b 0 1\nr2 s 0 1\n";
        let c = ok(&format!("{h}q1 c b 0 qm{m}"));
        assert_eq!(c.devices[3].nodes, [1, 2, 0, 0]);
        let c = ok(&format!("{h}q1 c b 0 s qm{m}"));
        assert_eq!(c.devices[3].nodes.len(), 4);
        let c = ok(&format!("{h}q1 c b 0 qm 2{m}"));
        assert_eq!(c.devices[3].nodes, [1, 2, 0, 0]);
        assert_eq!(c.devices[3].params["area"], 2.0);
        let c = ok(&format!("{h}q1 c b 0 s qm 2 {m}"));
        assert_eq!(c.devices[3].params["area"], 2.0);
        let c = ok(&format!("{h}q1 c b 0 pm{m}"));
        assert_eq!(c.devices[3].model.kind, "pnp");
        bad(&format!("{h}q1 c b 0 s nomodel{m}"), "unknown model");
        bad(&format!("{h}q1 c b qm{m}"), "expected");
        bad(&format!("{h}q1 c b{m}"), "expected");
        bad(&format!("{h}q1 c b 0 s qm 2 3{m}"), "expected");
        bad(
            &format!("{h}q1 c b 0 lm\n.model lm lpnp\n.op"),
            "not supported",
        );
    }

    #[test]
    fn jfet_and_mosfet_forms() {
        let h = "v1 d 0 1\nv2 g 0 0\nr1 s 0 1\n";
        let c = ok(&format!(
            "{h}j1 d g s jm 2\n.model jm njf vto=-2 beta=1m\n.op"
        ));
        assert_eq!(c.devices[3].nodes.len(), 3);
        assert_eq!(c.devices[3].params["area"], 2.0);
        bad(
            &format!("{h}j1 d g s mm\n.model mm nmos\n.op"),
            "needs `njf` or `pjf`",
        );
        bad(&format!("{h}j1 d g jm\n.model jm njf\n.op"), "expected");
        bad(
            &format!("{h}j1 d g s jm\n.model jm nmf\n.op"),
            "needs `njf`",
        );
        let c = ok(&format!(
            "{h}m1 d g s 0 pm w = 5u l = 1u m=2\n.model pm pmos level=1\n.op"
        ));
        assert_eq!(c.devices[3].nodes.len(), 4);
        assert!((c.devices[3].params["w"] - 5e-6).abs() < 1e-20);
        bad(&format!("{h}m1 d g s pm\n.model pm pmos\n.op"), "expected");
        bad(
            &format!("{h}m1 d g s 0 pm 2\n.model pm pmos\n.op"),
            "expected",
        );
        bad(
            &format!("{h}m1 d g s 0 pm w=0 l=1u\n.model pm pmos\n.op"),
            "`w` must",
        );
        bad(
            &format!("{h}m1 d g s 0 pm w=-1u\n.model pm pmos\n.op"),
            "`w` must",
        );
        let c = ok(&format!(
            "{h}m1 d g s 0 pm w=1u l=1u off\n.model pm pmos\n.op"
        ));
        assert_eq!(c.device("m1").unwrap().params["off"], 1.);
        let c = ok(&format!(
            "{h}m1 d g s 0 pm off w=1u l=1u\n.model pm pmos\n.op"
        ));
        assert_eq!(c.device("m1").unwrap().params["off"], 1.);
        bad(
            &format!("{h}m1 d g s 0 pm w=1u l=1u unknown\n.model pm pmos\n.op"),
            "name=value",
        );
    }

    #[test]
    fn switches() {
        let h = "v1 in 0 1\nvc c 0 0.5\nr1 o 0 1\n";
        let c = ok(&format!("{h}s1 in o c 0 sw1\nw1 in o vc cm\n.model sw1 sw(vt=0.5 vh=0 ron=1 roff=1meg)\n.model cm csw it=1m ih=0 ron=2\n.op"));
        assert_eq!(c.devices[3].nodes, [1, 3, 2, 0]);
        assert_eq!(c.devices[3].model.kind, "sw");
        assert_eq!(c.devices[3].model.params["roff"], 1e6);
        assert_eq!(c.devices[4].control, "vc");
        assert_eq!(c.devices[4].nodes, [1, 3]);
        let m = |text: &str| format!("{h}s1 in o c 0 sw1\n{text}\n.op");
        ok(&m(".model sw1 sw vh=0.1"));
        bad(&m(".model sw1 sw ron=0"), "greater than zero");
        bad(&m(".model sw1 sw it=1"), "not a supported");
        bad(&m(".model sw1 sw bogus=1"), "not a supported");
        bad(&m(".model sw1 csw"), "needs `sw`");
        bad(
            &format!("{h}s1 in o c 0 sw1 maybe\n.model sw1 sw\n.op"),
            "on|off",
        );
        bad(&format!("{h}s1 in o c sw1\n.model sw1 sw\n.op"), "expected");
        bad(&format!("{h}w1 in o vc\n.model cm csw\n.op"), "expected");
        bad(
            &format!("{h}w1 in o vnone cm\n.model cm csw\n.op"),
            "does not exist",
        );
        bad(
            &format!("{h}w1 in o r1 cm\n.model cm csw ih=0\n.op"),
            "not a voltage source",
        );
        bad(
            &format!("{h}w1 in o vc cm unknown\n.model cm csw\n.op"),
            "expected",
        );
    }

    #[test]
    fn unsupported_and_unflattened_devices() {
        let h = "v1 a 0 1\nr1 a 0 1\n";
        bad(&format!("{h}x1 a 0 sub\n.op"), "flattened");
        bad(&format!("{h}y1 a 0 b 0 ymod\n.op"), "unknown model");
        bad(&format!("{h}a1 a 0 m\n.op"), "unknown model");
        bad(&format!("{h}n1 a 0 m\n.op"), "not supported");
        bad(&format!("{h}p1 a 0 m\n.op"), "unknown model");
        bad(&format!("{h}1abc a 0 1\n.op"), "valid device name");
        bad(&format!("{h}r1 a 0 1\n.op"), "already exists");
    }

    #[test]
    fn options() {
        let c = ok(&with(
            ".options reltol=1e-4 abstol=1p vntol=10u itl1=200 method=gear tnom=30 savecurrents",
        ));
        assert_eq!(c.options["reltol"], 1e-4);
        assert_eq!(c.options["abstol"], 1e-12);
        assert!((c.options["vntol"] - 1e-5).abs() < 1e-20);
        assert_eq!(c.options["itl1"], 200.0);
        assert_eq!(c.options["method"], 1.0);
        assert_eq!(c.options["tnom"], 30.0);
        assert_eq!(c.options["savecurrents"], 1.0);
        assert_eq!(c.temp, 27.0);
        let c = ok(&with(".option method = trap\n.opt temp=50"));
        assert_eq!(c.options["method"], 2.0);
        assert_eq!(c.temp, 50.0);
        assert_eq!(
            ok(&with(".options method=trapezoidal")).options["method"],
            2.0
        );
        ok(&with(".options"));
        bad(&with(".options maxord=7"), "maxord");
        ok(&with(".options gmin=1e-12"));
        bad(&with(".options gmin=-1p"), "negative");
        bad(&with(".options foo"), "not supported");
        bad(&with(".options reltol=0"), "greater than zero");
        bad(&with(".options reltol=1"), "below 1");
        bad(&with(".options reltol=x"), "not a number");
        bad(&with(".options reltol"), "needs a value");
        bad(&with(".options itl1=0"), "whole number");
        bad(&with(".options itl1=1.5"), "whole number");
        bad(&with(".options method=euler"), "gear");
        bad(&with(".options savecurrents=1"), "flag");
        bad(&with(".options tnom=-300"), "absolute zero");
        let c = ok(&with(".options reltol=1m reltol=2m temp=5 temp=6"));
        assert_eq!((c.options["reltol"], c.temp), (1e-3, 5.));
    }

    #[test]
    fn temperature_rules() {
        assert_eq!(ok(&with(".temp 85")).temp, 85.0);
        assert_eq!(ok(&with(".temp -40")).temp, -40.0);
        assert_eq!(ok(&with(".temp 50\n.options temp=50")).temp, 50.0);
        assert_eq!(ok(&with(".options temp=50\n.temp 50")).temp, 50.0);
        assert_eq!(ok(&with(".temp 50\n.options temp=60")).temp, 50.0);
        assert_eq!(ok(&with(".options temp=60\n.temp 50")).temp, 50.0);
        let list = ok(&with(".temp 27 50"));
        assert_eq!(list.temp, 27.);
        assert!(list
            .warnings
            .iter()
            .any(|w| w.contains("running once at 27 C")));
        bad(&with(".temp 27 hot"), "not a number");
        bad(&with(".temp 27 -300"), "absolute zero");
        bad(&with(".temp"), "exactly one");
        let last = ok(&with(".temp 28\n.temp 29"));
        assert_eq!(last.temp, 29.);
        assert!(last.warnings.iter().any(|w| w.contains("last `.temp`")));
        bad(&with(".temp hot"), "not a number");
        bad(&with(".temp -273.15"), "absolute zero");
    }

    #[test]
    fn initial_conditions_and_nodesets() {
        let c = ok(&with(".ic v(in)=0.5\n.nodeset v(in) = 2"));
        assert_eq!(c.ic["in"], 0.5);
        assert_eq!(c.nodeset["in"], 2.0);
        warns(&with(".ic v(nowhere)=1"), "does not exist");
        bad(&with(".ic v(0)=1"), "ground");
        bad(&with(".ic in=1"), "v(<node>)");
        bad(&with(".ic v(in)"), "v(<node>)");
        assert_eq!(ok(&with(".ic v(in)=1 v(in)=2")).ic["in"], 2.);
        warns(&with(".ic v(in,0)=1"), "does not exist");
        bad(&with(".nodeset"), "expected");
        bad(&with(".ic v(in)=x"), "not a number");
    }

    #[test]
    fn save_vectors() {
        let c = ok(&with(".save all @r1[p] v(in) v(in, 0) i(v1) v(in)"));
        assert_eq!(c.save, ["all", "@r1[p]", "v(in)", "v(in,0)", "i(v1)"]);
        assert!(ok(&with("")).save.is_empty());
        bad(&with(".save"), "expected");
        warns(&with(".save v(nowhere)"), "does not exist");
        warns(&with(".save v(a,b,c)"), "more than two");
        warns(&with(".save i(nowhere)"), "does not exist");
        warns(&with(".save i(r1)"), "savecurrents");
        ok(&with(".options savecurrents\n.save i(r1)"));
        ok(&format!("{}\n.options savecurrents", with(".save i(r1)")));
        warns(&with(".save @nowhere[p]"), "does not exist");
        warns(&with(".save @r1[]"), "parameter name");
        warns(&with(".save @r1"), "supported vector");
        warns(&with(".save out"), "supported vector");
        warns(&with(".save v(in)>file"), "supported vector");
    }

    #[test]
    fn analysis_arguments() {
        let ok_all = [
            ".op",
            ".dc v1 0 1 0.1",
            ".dc v1 1 0 -0.5",
            ".ac dec 10 1 1meg",
            ".ac oct 3 10 80",
            ".ac lin 5 0 100",
            ".tran 1u 1m",
            ".tran 1u 1m 0 1u uic",
            ".tran 1u 1m 100u",
            ".tran 1u 1m uic",
            ".noise v(in) v1 dec 5 10 1k",
            ".noise v(in,0) v1 lin 5 10 1k 2",
            ".tf v(in) v1",
            ".tf i(v1) v1",
            ".sens v(in)",
            ".sens v(in) dc",
            ".sens i(v1)",
            ".sens v(in) ac dec 5 1 1k",
            ".pz in 0 in 0 vol pz",
            ".pz in 0 in 0 cur pol",
            ".disto dec 10 1k 100k",
            ".disto dec 10 1k 100k 0.9",
        ];
        for a in ok_all {
            let c = ok(&format!("v1 in 0 1\nr1 in 0 1k\n{a}"));
            assert_eq!(c.analyses.len(), 1, "{a}");
            assert_eq!(c.analyses[0][0], a.split(' ').next().unwrap());
        }
        ok(&with(".global vdd"));
        let c = ok("v1 in 0 1\nr1 in 0 1k\n.tf v( in , 0 ) v1\n.tran 1u 1m uic");
        assert_eq!(c.analyses[0], [".tf", "v(in,0)", "v1"]);
        assert_eq!(c.analyses[1].last().unwrap(), "uic");
        let wrong = [
            (".op now", "no arguments"),
            (".dc", "expected"),
            (".dc v1 0 1", "expected"),
            (".dc v1 0 1 0", "zero"),
            (".dc v1 0 1 -0.1", "away"),
            (".dc v1 0 1 1u", "points"),
            (".dc nope 0 1 1", "does not exist"),
            (".dc v1 0 1 1 v1 0 1 1", "twice"),
            (".dc dec v1 0 1 10", "expected"),
            (".dc temp -300 100 10", "absolute zero"),
            (".dc v1 0 x 1", "not a number"),
            (".ac", "expected"),
            (".ac dec 10 1", "expected"),
            (".ac log 10 1 10", "expected"),
            (".ac dec 0 1 10", "points"),
            (".ac dec 2.5 1 10", "points"),
            (".ac dec 10 0 10", "greater than zero"),
            (".ac lin 10 -1 10", "negative"),
            (".ac dec 10 10 1", "below"),
            (".tran 1u", "expected"),
            (".tran 0 1m", "greater than zero"),
            (".tran 1u -1m", "greater than zero"),
            (".tran 1u 1m 2m", "start time"),
            (".tran 1u 1m 0 0", "maximum step"),
            (".tran 1u 1m 0 1u 1u", "expected"),
            (".tran 1u 1m foo", "not a number"),
            (".noise v(in) v1 dec 5 10", "expected"),
            (".noise i(v1) v1 dec 5 10 1k", "voltage"),
            (".noise v(zz) v1 dec 5 10 1k", "does not exist"),
            (".noise v(in) r1 dec 5 10 1k", "not an independent"),
            (".noise v(in) zz dec 5 10 1k", "does not exist"),
            (".noise v(in) v1 dec 5 10 1k 0", "points per summary"),
            (".tf v(in)", "expected"),
            (".tf i(r1) v1", "no branch"),
            (".tf v(in) r1", "not an independent"),
            (".tf out v1", "not an output"),
            (".sens", "expected"),
            (".sens v(in) dc extra", "expected"),
            (".sens v(in) r1", "expected"),
            (".pz in 0 in vol pz", "expected"),
            (".pz in 0 in 0 volt pz", "expected"),
            (".pz in 0 in zz vol pz", "does not exist"),
            (".disto dec 10 1k", "expected"),
            (".disto dec 10 1k 100k -1", "greater than zero"),
        ];
        for (a, needle) in wrong {
            bad(&format!("v1 in 0 1\nr1 in 0 1k\n{a}"), needle);
        }
        let many: String = (0..17).map(|_| ".op\n").collect();
        bad(&format!("v1 in 0 1\nr1 in 0 1k\n{many}"), "more than 16");
    }

    #[test]
    fn unknown_and_unsafe_directives() {
        for (card, needle) in [
            (".param x=1", "preprocessor"),
            (".subckt a b", "preprocessor"),
            (".func f(x) {x}", "preprocessor"),
            (".include foo", "not allowed"),
            (".control", "not allowed"),
            (".width out=no", "expected .width"),
            (".frobnicate", "not a supported"),
            (".end now", "no arguments"),
        ] {
            bad(&with(card), needle);
        }
        bad(&with(".end\nr9 in 0 1"), "nothing may follow");
        bad(&with(".end\n.op"), "nothing may follow");
        ok(&format!("{}\n.end\n\n* trailing comment", with("")));
    }

    #[test]
    fn hostile_text_is_refused_not_crashed() {
        bad(&with("r2 in 0 1k ; comment"), "inline comment");
        bad(&with("r2 in 0 1k $ comment"), "inline comment");
        ok(&with("r2 in 0 1k\r")); // CRLF line ending
        bad(&with("+ continuation"), "continuation");
        bad(&with("r2 in 0 (1k"), "never closed");
        bad(&with("r2 in 0 1k)"), "unbalanced");
        bad(&with("r2 in 0 \u{3bc}1"), "ASCII");
        bad(&with("r2 in 0 1k\u{0}"), "not allowed");
        bad(&with("r2 in\n0 1k"), "expected");
        bad(&with("r2 in 0 1k\u{7f}"), "not allowed");
        bad(&with("r2 in `id` 1k"), "valid node");
        bad(&with("r2 in a=b 1k"), "not a valid node name");
        bad(&with("r2 in a\\b 1k"), "valid node");
    }

    #[test]
    fn names_past_the_bounded_length_parse_only_unbounded() {
        let long = "n".repeat(MAX_NAME_BYTES + 1);
        let parse_open = |text: &str| parse(&deck(text), crate::Limits::Unbounded);
        let node = format!("v1 {long} 0 dc 1\nr1 {long} 0 1k\n.op");
        bad(&node, "not a valid node name");
        assert_eq!(parse_open(&node).unwrap().nodes, ["0", long.as_str()]);
        let device = format!("v1 in 0 dc 1\nr{long} in 0 1k\n.op");
        bad(&device, "valid device name");
        assert_eq!(parse_open(&device).unwrap().devices.len(), 2);
        let model = format!("v1 in 0 dc 1\nr1 in 0 1k\n.model {long} d\n.op");
        bad(&model, "not a valid model name");
        parse_open(&model).unwrap();
        let global = format!("v1 in 0 dc 1\nr1 in 0 1k\n.global {long}\n.op");
        bad(&global, "expected node names");
        parse_open(&global).unwrap();
        let key = format!("{long}=1");
        assert!(kv(&key, crate::Limits::Bounded).is_err());
        assert_eq!(kv(&key, crate::Limits::Unbounded).unwrap(), (long, 1.));
        // Unbounded names still obey the syntax.
        assert!(parse_open("v1 a`b 0 dc 1\n.op").is_err());
        assert!(kv("1x=1", crate::Limits::Unbounded).is_err());
    }

    #[test]
    fn resource_limits() {
        let long = format!("r2 in 0 {}", "1".repeat(MAX_LINE_BYTES));
        bad(&with(&long), "the limit");
        let mut text = String::from("v1 n0 0 1\n");
        for i in 0..MAX_DEVICES {
            text.push_str(&format!("r{i} n{} n{} 1\n", i % 400, (i + 1) % 400));
        }
        bad(&format!("{text}.op"), "more than 4096 devices");
        let mut text = String::from("v1 n0 0 1\n");
        for i in 0..MAX_SIZE - 1 {
            text.push_str(&format!("r{i} n{i} n{} 1\n", i + 1));
        }
        bad(&format!("{text}.op"), "more than 4095 nodes");
        let mut text = String::from("v1 n0 0 1\n");
        for i in 1..=MAX_SIZE / 2 {
            text.push_str(&format!("l{i} n{i} 0 1m\n"));
        }
        bad(&format!("{text}.op"), "unknowns");
        let mut text = String::from("v1 n0 0 1\nr1 n0 0 1\n");
        for i in 0..MAX_MODELS + 1 {
            text.push_str(&format!(".model m{i} d\n"));
        }
        bad(&format!("{text}.op"), "more than 4096 models");
        let many: Vec<String> = (0..MAX_LINES + 1).map(|_| String::new()).collect();
        assert!(parse(&many, crate::Limits::Bounded)
            .unwrap_err()
            .contains("lines"));
        let big = vec!["*".repeat(MAX_LINE_BYTES); MAX_INPUT_BYTES / MAX_LINE_BYTES + 2];
        assert!(parse(&big, crate::Limits::Bounded)
            .unwrap_err()
            .contains("larger"));
        let saves: String = (0..MAX_SAVES + 1)
            .map(|i| format!(".save @r1[p{i}]\n"))
            .collect();
        bad(&with(&saves), "more than 4096");
        let deep = format!("r2 in 0 {}1{}", "(".repeat(100_000), ")".repeat(100_000));
        assert!(parse(&deck(&with(&deep)), crate::Limits::Bounded).is_err());
    }

    #[test]
    fn mutated_decks_never_panic() {
        let seed = "v1 in 0 dc 1 ac 1 pulse(0 1 1m 1n 1n 1m 2m)\nr1 in out 1k\nc1 out 0 1u ic=0\nl1 out x 1m\nk1 l1 l2 0.5\nl2 y 0 1m\nd1 x 0 dm\nq1 x out 0 qm\nm1 x out 0 0 nm w=1u l=1u\nj1 x out 0 jm\ns1 x 0 in 0 sm\nw1 x 0 v1 cm\ne1 y 0 in 0 2\nf1 y 0 v1 3\nb1 z 0 v=v(in)*2\nr2 z 0 1\n.model dm d(is=1e-14)\n.model qm npn is=1e-15\n.model nm nmos level=1\n.model jm njf\n.model sm sw vt=1\n.model cm csw it=1m\n.options reltol=1e-4\n.temp 30\n.ic v(out)=1\n.save all v(out) i(v1)\n.tran 1u 1m\n.ac dec 5 1 1k\n.dc v1 0 1 0.1\n.noise v(out) v1 dec 5 1 1k\n.tf v(out) v1\n.pz in 0 out 0 vol pz\n.sens v(out)\n.disto dec 5 1 1k";
        ok(seed);
        let bytes = seed.as_bytes().to_vec();
        let alphabet = b" =().,{}'*+-.e0123456789abdklmqrvwxz\t";
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let (mut accepted, mut rejected) = (0, 0);
        for _ in 0..4000 {
            let mut b = bytes.clone();
            for _ in 0..1 + next() % 4 {
                let at = (next() % b.len() as u64) as usize;
                match next() % 3 {
                    0 => b[at] = alphabet[(next() % alphabet.len() as u64) as usize],
                    1 => {
                        b.remove(at);
                    }
                    _ => b.insert(at, alphabet[(next() % alphabet.len() as u64) as usize]),
                }
            }
            let text = String::from_utf8(b).unwrap();
            match parse(&deck(&text), crate::Limits::Bounded) {
                Ok(c) => {
                    accepted += 1;
                    let n = c.nodes.len();
                    let mut expect = n;
                    for d in &c.devices {
                        if let Some(br) = d.branch {
                            assert_eq!(br, expect);
                            expect += 1;
                        }
                        assert!(d.nodes.iter().all(|&i| i < n));
                    }
                    assert_eq!(c.size(), expect);
                }
                Err(e) => {
                    rejected += 1;
                    assert!(!e.is_empty());
                }
            }
        }
        assert!(accepted > 0 && rejected > 0);
    }
}
