//! In-process SPICE circuit simulation. The host supplies netlists and model text.
//!
//! Start with [`run`] for a bounded simulation, or [`run_with_progress`] for
//! typed failures and cooperative cancellation. See [`Plot`] for output data.
//!
//! # Example
//! ```rust
//! use std::sync::atomic::AtomicBool;
//!
//! fn main() -> Result<(), String> {
//!     let deck = "Voltage divider
//! V1 in 0 5
//! R1 in out 1k
//! R2 out 0 1k
//! .op
//! .end";
//!     let cancel = AtomicBool::new(false);
//!     let (plots, log) = tokito_spice::run(deck, &cancel)?;
//!     let output = plots[0].traces.iter()
//!         .find(|t| t.name == "v(out)").ok_or("missing output")?;
//!     assert!((output.values[0] - 2.5).abs() < 1e-6);
//!     println!("{} V", output.values[0]);
//!     eprintln!("{log}");
//!     Ok(())
//! }
//! ```
//!
#![forbid(unsafe_code)]
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};
#[cfg(feature = "profile")]
pub mod profile;
macro_rules! timed {
    ($name:expr) => {
        #[cfg(feature = "profile")]
        let _timer = crate::profile::timed($name);
    };
}
macro_rules! count {
    ($name:expr) => {
        #[cfg(feature = "profile")]
        crate::profile::count($name);
    };
}
mod analog;
mod analysis;
mod asrc;
mod behavior;
mod cider;
mod context;
pub use context::{run_with_progress, run_with_progress_and_limits, Phase, Progress, Stop};
mod control;
mod coupled;
mod disto;
mod dynamic;
mod expand;
mod expr;
mod fourier;
mod library;
pub use library::{import_libraries, import_libraries_with};
mod limits;
pub use limits::Limits;
mod line;
mod lossy;
mod matrix;
mod measure;
mod mixed;
mod operating;
mod output_card;
mod parse;
mod passive;
mod probe;
mod pss;
mod pz;
mod rf;
mod semi;
mod small;
mod source;
mod sparse;
mod switch;
mod system;
mod tran;
mod variation;
use analysis::*;
use system::*;
pub use variation::{monte_carlo, monte_carlo_with};
mod params;
use params::Params;

const DISABLED_DEVICE_M: f64 = 1e-200;

#[derive(Debug, Clone, Default)]
struct Model {
    kind: String,
    params: Params,
}
#[derive(Debug, Clone, Default)]
struct Device {
    cider: Option<std::sync::Arc<cider::Mesh>>,
    analog: Option<Box<analog::Block>>,
    bjt_phase: Option<Box<semi::phase::History>>,
    meyer_state: Option<Box<semi::Meyer>>,
    prepared: Option<semi::Binding>,
    soi_temperature: Option<f64>, // accepted BSIM3SOI temperature for the next film potential
    gmin: f64,                    // effective per-instance parallel junction conductance
    switch: switch::State,
    internal: usize,        // trailing private semiconductor terminals in nodes
    name: String,           // first ascii character defines type, e.g. "r1", "e.x1.amp"
    nodes: Vec<usize>,      // SPICE order
    value: f64,             // R C L, controlled source gain, K coupling, V/I DC source level
    branch: Option<usize>,  // V E H L T and B voltage only
    branch2: Option<usize>, // second port current of a T line
    line: line::Line,       // T line only
    control: String,        // F/H and W controlling V name. K names separated by space.
    model_name: String,     // resolved semiconductor card, including lexical scope and bin
    model: Model,           // model type + params for d q j m s w
    params: Params,         // instance overrides e.g. w,l,area,ic
    source: source::Source, // independent sources only
    expr: String,           // B source expression
    txl: bool,              // Y (TXL) line only
    bundle: Option<Box<coupled::Bundle>>, // P (CPL) line only
    lossy: lossy::Line,     // O (LTRA) lossy line only
    behave: Option<std::sync::Arc<asrc::Behave>>, // resolved B source references
    given: Option<f64>,     // R C L value on the card before temperature, scale and m
    initial: Option<Vec<f64>>, // voltages of `nodes` that a uic start gives a semiconductor
}
impl Device {
    /// Voltages of the terminals at the unknowns `x`.
    fn local(&self, x: &[f64]) -> Vec<f64> {
        let at_nodes = || self.nodes.iter().map(|&i| x[i]).collect();
        self.initial.clone().unwrap_or_else(at_nodes)
    }
}
#[derive(Debug, Clone, Default)]
struct Circuit {
    limits: Limits,
    distributed: bool, // includes URC ladders after expansion
    warnings: Vec<String>,
    dynamic: Vec<dynamic::State>, // private behavioural states following branch currents
    outputs: Vec<output_card::Vector>,
    fourier: Vec<fourier::Request>,
    mixed: mixed::Netlist,
    nodes: Vec<String>, // ["0", ...]
    // Solver states represented as scaled differences from a local reference.
    readbacks: std::collections::BTreeMap<usize, (usize, f64)>,
    external_nodes: usize, // before device equations and hidden state are allocated
    devices: Vec<Device>,
    analyses: Vec<Vec<String>>, // e.g. [".dc","vin","0","1","1m"]
    save: Vec<String>, // save vectors e.g. ["all","@r1[p]"], empty denotes all normal signals
    temp: f64,         // default 27.0
    options: Params,   // numerical .options, method gear=1 trap=2
    ic: Params,
    nodeset: Params, // node name -> volts
    time: f64,
    frequency: f64, // `hertz` while an operating point is linearized, else 0
    measures: Vec<measure::Spec>, // .meas statements in deck order
}
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Plot {
    pub name: String,
    pub axis: String,
    pub x: Vec<f64>,
    pub traces: Vec<Trace>,
}
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Trace {
    pub name: String,
    pub unit: String,
    pub values: Vec<f64>,
}
#[derive(Debug, Clone)]
struct Linear {
    g: Vec<Vec<f64>>,
    c: Vec<Vec<f64>>,
    lines: Vec<line::AcStamp>, // T lines: their G part is the DC through connection
    coupled: Vec<coupled::AcBundle>,
    lossy: Vec<lossy::AcLine>, // O lines: their port rows are frequency dependent
    hfet: Vec<semi::hfet::Dispersion>,
    xfer: Vec<analog::TransferStamp>,
} // G+sC, ground identity row already set
/// ngspice 47 `INPevaluate` for one complete token. Every physical literal
/// (model coefficients, geometry, analysis times, source values) goes
/// through this one routine, so rounding is that of ngspice: the digits
/// accumulate in a double as `(10 m + c) - '0'`, then one `pow(10, e)`
/// carries the decimal point, the explicit exponent and the engineering
/// prefix together. Tokens ngspice would silently truncate (a tail that is
/// not letters, an unterminated exponent) stay errors. A Fortran `d` exponent
/// takes no sign, as in ngspice, and without digits it is an ignored unit.
fn parse_number(s: &str) -> Option<f64> {
    let bytes = s.as_bytes();
    let negative = bytes.first() == Some(&b'-');
    let mut i = usize::from(matches!(bytes.first(), Some(b'+' | b'-')));
    let digits = |from: usize| {
        bytes[from..]
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count()
    };
    let mut significand = 0.;
    let mut decimals = 0i64;
    let mut count = 0;
    let mut accumulate = |range: std::ops::Range<usize>| {
        for &ch in &bytes[range] {
            significand = (10. * significand + f64::from(ch)) - f64::from(b'0');
        }
    };
    let whole = digits(i);
    accumulate(i..i + whole);
    i += whole;
    count += whole;
    if bytes.get(i) == Some(&b'.') {
        i += 1;
        let fraction = digits(i);
        accumulate(i..i + fraction);
        decimals = fraction as i64;
        i += fraction;
        count += fraction;
    }
    if count == 0 {
        return None;
    }
    let mut exponent = 0i64;
    if let Some(marker @ (b'e' | b'E' | b'd' | b'D')) = bytes.get(i) {
        let start = i + 1;
        i = start;
        if matches!(bytes.get(start), Some(b'+' | b'-')) {
            // ngspice splits a card at the sign of a Fortran exponent.
            if matches!(marker, b'd' | b'D') {
                return None;
            }
            i += 1;
        }
        let end = i + digits(i);
        // ngspice reads an exponent without digits as zero.
        if end > i {
            // An exponent that does not fit ngspice's int is not a number.
            exponent = i64::from(s[start..end].parse::<i32>().ok()?);
        }
        i = end;
    }
    let suffix = s[i..].to_ascii_lowercase();
    if !suffix.bytes().all(|b| b.is_ascii_alphabetic()) {
        return None;
    }
    let prefix = if suffix.starts_with("meg") {
        6
    } else if suffix.starts_with("mil") {
        significand *= 25.4;
        -6
    } else {
        match suffix.as_bytes().first() {
            Some(b't') => 12,
            Some(b'g') => 9,
            Some(b'k') => 3,
            Some(b'm') => -3,
            Some(b'u') => -6,
            Some(b'n') => -9,
            Some(b'p') => -12,
            Some(b'f') => -15,
            Some(b'a') => -18,
            _ => 0,
        }
    };
    let magnitude = significand * 10f64.powf((exponent + prefix - decimals) as f64);
    let value = if negative { -magnitude } else { magnitude };
    value.is_finite().then_some(value)
}

/// A model-version selector such as `3.3` or `2.7`. ngspice keeps it as text
/// and compares strings, so it must keep its exact decimal value instead of
/// the rounded `INPevaluate` product (`33 * 0.1` is not `3.3`). A version
/// computed by a parameter expression carries that rounding, so drop it.
pub(crate) fn version_selector(s: &str) -> Option<f64> {
    let plain = |part: &str| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit());
    let (whole, fraction) = s.split_once('.').map_or((s, None), |(w, f)| (w, Some(f)));
    let exact: f64 = (plain(whole) && fraction.is_none_or(plain)).then(|| s.parse().ok())??;
    format!("{exact:.12e}")
        .parse()
        .ok()
        .filter(|v: &f64| v.is_finite())
}

fn number(s: &str) -> Result<f64, String> {
    parse_number(s)
        .filter(|n| n.is_finite())
        .ok_or_else(|| format!("Expected a finite SPICE number, got {s}"))
}
impl Circuit {
    // Keep private voltages before branch-current unknowns so the MNA
    // convergence tests apply voltage tolerances and gmin to these rows.
    fn allocate_internal_nodes(&mut self) -> Result<(), String> {
        let tnom = self.options.get("tnom").copied().unwrap_or(27.);
        let external = self.nodes.len();
        self.external_nodes = external;
        let noise = self
            .analyses
            .iter()
            .any(|a| a[0] == ".noise" || (a[0] == ".sp" && a.get(5).is_some_and(|s| s == "1")));
        for d in &mut self.devices {
            if let Some(a) = &mut d.analog {
                a.allocate(&mut self.nodes, self.limits)?;
                continue;
            }
            if line::is_line(d) {
                if self.limits.exceeds(self.nodes.len() + 2, sparse::MAX_SIZE) {
                    return Err("Too many internal nodes (4096 unknowns maximum)".into());
                }
                d.internal = 2;
                for port in ["int1", "int2"] {
                    d.nodes.push(self.nodes.len());
                    self.nodes.push(format!("{}#{port}", d.name));
                }
                continue;
            }
            if !matches!(d.name.as_bytes()[0], b'd' | b'q' | b'j' | b'z' | b'm') {
                continue;
            }
            if (d.name.starts_with('z') && matches!(d.model.params.get("level"), Some(5. | 6.)))
                || d.name.starts_with('m')
                    && matches!(d.model.kind.as_str(), "nmos" | "pmos")
                    && matches!(
                        d.model.params.get("level").copied().unwrap_or(1.),
                        1. | 2. | 3. | 6. | 9.
                    )
            {
                d.meyer_state = Some(Box::default());
            }
            // BSIM4 thermal partitioning needs both series branches even
            // when the instance specifies no sheet resistance.
            if noise
                && d.name.starts_with('m')
                && matches!(d.model.params.get("level"), Some(14. | 54.))
            {
                d.params.insert("$noise".into(), 1.);
            }
            let m = d.params.get("m").copied().unwrap_or(1.);
            // A standalone diode adds one numerical shunt after scaling its
            // physical current. Keep the negligible shunt for a disabled diode.
            let gmin_scale = match (d.model.kind.as_str(), m) {
                ("d", 0.) => DISABLED_DEVICE_M,
                ("d", _) => 1.,
                _ => m,
            };
            d.gmin = self.options.get("gmin").copied().unwrap_or(1e-12) * gmin_scale;
            if let Some(mesh) = &d.cider {
                d.internal = mesh.unknowns();
                if self
                    .limits
                    .exceeds(self.nodes.len() + d.internal, sparse::MAX_SIZE)
                {
                    return Err("CIDER mesh exceeds the circuit dimension limit".into());
                }
                for _ in 0..d.internal {
                    d.nodes.push(self.nodes.len());
                    self.nodes.push(String::new());
                }
                continue;
            }
            let first = self.nodes.len();
            let layout = semi::internal_labels(d, self.temp, tnom, |index, reference, scale| {
                let node = d
                    .nodes
                    .get(reference)
                    .copied()
                    .unwrap_or_else(|| first + (reference - d.nodes.len()));
                self.readbacks.insert(first + index, (node, scale));
            })?;
            let labels = layout.labels;
            let count = labels.len();
            if self
                .limits
                .exceeds(self.nodes.len() + count, sparse::MAX_SIZE)
            {
                return Err("Too many internal semiconductor nodes (4096 unknowns maximum)".into());
            }
            d.internal = count;
            for label in labels {
                if !label.is_empty() && self.nodes.contains(&label) {
                    return Err(format!(
                        "Internal device signal conflicts with node {label}"
                    ));
                }
                d.nodes.push(self.nodes.len());
                self.nodes.push(label);
            }
            d.prepared = layout
                .binding
                .map(|core| semi::bind(d, core, self.temp, tnom).into());
        }
        let shift = self.nodes.len() - external;
        for d in &mut self.devices {
            for branch in [&mut d.branch, &mut d.branch2].into_iter().flatten() {
                *branch += shift;
            }
        }
        Ok(())
    }
    fn size(&self) -> usize {
        self.nodes.len()
            + self.dynamic.len()
            + self
                .devices
                .iter()
                .map(|d| usize::from(d.branch.is_some()) + usize::from(d.branch2.is_some()))
                .sum::<usize>()
    }
    fn device(&self, name: &str) -> Result<&Device, String> {
        self.devices
            .iter()
            .find(|d| d.name == name)
            .ok_or_else(|| format!("Unknown device {name}"))
    }
    fn readback(&self, node: usize) -> (usize, f64) {
        self.readbacks.get(&node).copied().unwrap_or((0, 1.))
    }
    fn node(&self, name: &str) -> Result<usize, String> {
        self.nodes
            .iter()
            .position(|n| !n.is_empty() && n == name)
            .ok_or_else(|| format!("Unknown node {name}"))
    }
}
struct Budget<'a> {
    context: context::Context<'a>,
    cancel: &'a AtomicBool,
    limits: Limits,
    start: Instant,
    work: usize,
    left: usize,
    /// What the user should know about a result.
    notes: Vec<String>,
}
impl Budget<'_> {
    fn tick(&mut self, n: usize) -> Result<(), String> {
        self.poll()?;
        if !self.limits.bounded() {
            return Ok(());
        }
        if self.start.elapsed().as_secs() >= TIME_LIMIT_SECS {
            return Err(self.resource(n, TIMEOUT));
        }
        let Some(left) = self.work.checked_sub(n) else {
            self.work = 0;
            return Err(self.resource(n, WORK_LIMIT));
        };
        self.work = left;
        Ok(())
    }
    fn output(&mut self, n: usize) -> Result<(), String> {
        if self.limits.bounded() {
            self.left = self
                .left
                .checked_sub(n)
                .ok_or_else(|| self.resource(n, "Simulation exceeds eight million values"))?;
        }
        self.tick(1)
    }
}
const TIME_LIMIT_SECS: u64 = 60;
#[cfg(test)]
fn new_budget(cancel: &AtomicBool) -> Budget<'_> {
    budget_with(cancel, Limits::Bounded)
}
fn budget_with(cancel: &AtomicBool, limits: Limits) -> Budget<'_> {
    Budget {
        context: Default::default(),
        cancel,
        limits,
        start: Instant::now(),
        work: 8_000_000_000u64.min(usize::MAX as u64) as usize,
        left: 8_000_000,
        notes: Vec::new(),
    }
}

/// Largest self-contained deck accepted by the engine, including comments.
pub const MAX_DECK_BYTES: usize = 1 << 20;

/// Execute all requested analyses on one immutable deck under the fixed
/// [`Limits::Bounded`] ceilings. No partial results are returned on
/// cancellation, failed convergence or unsupported input.
pub fn run(deck: &str, cancel: &AtomicBool) -> Result<(Vec<Plot>, String), String> {
    run_with(deck, cancel, Limits::Bounded)
}

/// [`run`] under a policy the caller chooses. Deck text cannot change it.
pub fn run_with(
    deck: &str,
    cancel: &AtomicBool,
    limits: Limits,
) -> Result<(Vec<Plot>, String), String> {
    let mut stream = variation::Stream::new(1)?;
    simulate(deck, &mut budget_with(cancel, limits), &mut stream)
}

/// The wall-clock ceiling of [`Limits::Bounded`], distinguished from
/// cancellation or a numerical failure.
pub const TIMEOUT: &str = "Simulation exceeded 60 seconds.";

fn simulate(
    deck: &str,
    b: &mut Budget<'_>,
    stream: &mut variation::Stream,
) -> Result<(Vec<Plot>, String), String> {
    b.context.running = true;
    let result = simulate_inner(deck, b, stream);
    b.context.running = false;
    if result.is_ok() {
        b.poll()?;
    }
    result
}

fn simulate_inner(
    deck: &str,
    b: &mut Budget<'_>,
    stream: &mut variation::Stream,
) -> Result<(Vec<Plot>, String), String> {
    b.phase(Phase::Read)?;
    timed!("setup");
    b.tick(1)?;
    if b.limits.exceeds(deck.len(), MAX_DECK_BYTES) {
        return Err("Deck exceeds 1 MiB. Remove unused models.".into());
    }
    // Normalize the two common Unicode micro signs before byte-indexing.
    let normalized;
    let deck = if deck.contains(['µ', 'μ']) {
        normalized = deck.replace(['µ', 'μ'], "u");
        normalized.as_str()
    } else {
        deck
    };
    for (index, line) in deck.lines().enumerate() {
        let n = index + 1;
        if b.limits.exceeds(n, 20_000) {
            return Err("Deck exceeds 20000 lines.".into());
        }
        if b.limits.exceeds(line.len(), 4096) {
            return Err(format!(
                "Line {n} exceeds 4096 bytes. Split it with a + continuation line."
            ));
        }
        if !line.is_ascii() || line.bytes().any(|ch| ch.is_ascii_control() && ch != b'\t') {
            return Err(format!("Line {n} contains non-ASCII or control characters. Use plain ASCII and u for micro."));
        }
    }
    b.phase(Phase::Expand)?;
    let (deck, control) = control::prepare(deck, b)?;
    let mut template = expand::Template::new(&deck, b)?;
    // Each temperature point must see the same Monte Carlo realization.
    let initial_stream = stream.clone();
    let has_temper = deck.to_ascii_lowercase().contains("temper");
    let ambient = if has_temper {
        let (settings, _) = template.bind(b, Some(&mut initial_stream.clone()), None)?;
        parse::configured_temperature(&settings)?
    } else {
        27.
    };
    b.phase(Phase::Bind)?;
    let (lines, uses_temperature) = template.bind(b, Some(stream), Some(ambient))?;

    // Control commands execute after parameter expansion.
    let mut seeded = control.seed.map(variation::Stream::new).transpose()?;
    let stream = seeded.as_mut().unwrap_or(stream);
    let limits = b.limits;
    let setup = |lines: &[String], temperature: Option<f64>| -> Result<Circuit, String> {
        let mut c = if let Some(t) = temperature {
            parse::at_temperature(lines, t, limits)?
        } else {
            parse::parse(lines, limits)?
        };
        if !c.fourier.is_empty() && !c.analyses.iter().any(|a| a[0] == ".tran") {
            return Err(".four requires a .tran analysis".into());
        }
        c.allocate_internal_nodes()?;
        analog::resolve(&mut c)?;
        behavior::resolve(&mut c)?;
        measure::prepare(&mut c)?;
        if c.size() < 2 || c.analyses.is_empty() {
            return Err("Use at least 2 unknowns and 1 analysis.".into());
        }
        if limits.exceeds(c.size(), sparse::MAX_SIZE)
            || limits.exceeds(c.devices.len(), 4096)
            || limits.exceeds(c.analyses.len(), 16)
        {
            return Err("Use 2–4096 unknowns, at most 4096 devices and 1–16 analyses.".into());
        }
        if c.devices
            .iter()
            .any(|d| line::is_line(d) || d.lossy.is_line() || d.bundle.is_some())
            && c.analyses
                .iter()
                .any(|a| matches!(a.first().map(String::as_str), Some(".pz" | ".disto")))
        {
            return Err("Transmission lines are not supported by .pz and .disto".into());
        }
        if limits.exceeds(c.save.len(), 4096) {
            return Err("Too many saved vectors".into());
        }
        Ok(c)
    };
    let original = setup(&lines, None)?;
    let c = &original;
    let mut plots = Vec::new();
    let mut report = String::new();
    for warning in template.warnings.iter().chain(&c.warnings) {
        report.push_str("Warning: ");
        report.push_str(warning);
        report.push('\n');
    }
    let accounting = !c.options.contains_key("noacct");
    if c.options.contains_key("list") {
        report.push_str("Expanded circuit\n");
        for line in &lines {
            report.push_str(line);
            report.push('\n');
        }
    }
    if c.options.contains_key("node") {
        report.push_str("Node connections\n");
        let mut connections = vec![Vec::new(); c.nodes.len()];
        for d in &c.devices {
            for &node in &d.nodes {
                connections[node].push(d.name.as_str());
            }
        }
        for (name, devices) in c.nodes.iter().zip(connections) {
            if !name.is_empty() {
                report.push_str(&format!("{name}  {}\n", devices.join(" ")));
            }
        }
    }
    let width = original.analyses.len();
    let unedited = control::State::default();
    for i in 0..control.count(width, limits)? {
        b.context.progress = Progress {
            analysis: i + 1,
            ..Default::default()
        };
        b.phase(Phase::Analysis)?;
        let state = control.state(i, width).unwrap_or(&unedited);
        template.configure(state, b)?;
        let edited;
        let mut dynamic_temperature = uses_temperature;
        let c = if state.parameters.is_empty()
            && state.temperature.is_none()
            && state.changes.is_empty()
        {
            &original
        } else {
            // Rebinding replays the initial parameter RNG without consuming
            // the stream used for analysis noise or subsequent realizations.
            let cards =
                if !state.parameters.is_empty() || (state.temperature.is_some() && has_temper) {
                    let temp = if let Some(value) = state.temperature {
                        value
                    } else if has_temper {
                        let (settings, _) =
                            template.bind(b, Some(&mut initial_stream.clone()), None)?;
                        parse::configured_temperature(&settings)?
                    } else {
                        ambient
                    };
                    let (bound, dynamic) =
                        template.bind(b, Some(&mut initial_stream.clone()), Some(temp))?;
                    dynamic_temperature = dynamic;
                    bound
                } else {
                    let mut cards = lines.clone();
                    for change in &state.changes {
                        b.tick(cards.len())?;
                        change.apply(&mut cards, b)?;
                    }
                    cards
                };
            edited = setup(&cards, state.temperature)?;
            if edited.analyses.len() != width
                || edited
                    .analyses
                    .iter()
                    .zip(&original.analyses)
                    .any(|(a, b)| a.first() != b.first())
            {
                return Err("Control edits changed the list of analyses".into());
            }
            for warning in &edited.warnings {
                report.push_str(&format!("Warning: {warning}\n"));
            }
            report.push_str(&format!(
                "Analysis {} applies {} numeric alterations at {} °C.\n",
                i + 1,
                state.parameters.len() + state.changes.len(),
                edited.temp
            ));
            &edited
        };
        let a = &c.analyses[i % width];
        let rebinding = dynamic_temperature.then_some((&template, &initial_stream));
        b.tick(1)?;
        let (kind, args) = a.split_first().ok_or("Missing analysis")?;
        if b.limits.exceeds(c.size(), matrix::MAX_DIM)
            && !matches!(
                kind.as_str(),
                ".op" | ".sp" | ".ac" | ".tran" | ".dc" | ".tf" | ".noise" | ".pz"
            )
            && !(kind == ".sens" && args.len() == 1)
        {
            return Err(format!(
                "{kind} supports at most {} unknowns",
                matrix::MAX_DIM
            ));
        }
        let started = Instant::now();
        timed!("analysis");
        let batch = match kind.as_str() {
            ".op" if args.is_empty() => vec![operating(c, b, &mut report)?],
            ".dc" => dc(c, args, b, rebinding, &mut report)?,
            ".ac" => vec![ac(c, args, b)?],
            ".sp" => vec![rf::run(c, args, b, &mut report)?],
            ".pss" => pss::run(c, args, b, stream, &mut report)?,
            ".tran" => vec![tran::run_seeded(
                c,
                args,
                b,
                stream,
                control.listing(i, width, c, &mut report)?,
            )?],
            ".tf" | ".sens" | ".noise" => small::run(c, a, b)?,
            ".pz" => vec![pz::run(c, args, b, &mut report)?],
            ".disto" => disto::run(c, args, b)?,
            _ => return Err(format!("Invalid analysis {}", a.join(" "))),
        };
        b.phase(Phase::Postprocess)?;
        timed!("postprocess");
        let mut batch = batch;
        template.instruments.labels(&mut batch);
        let mut notes = std::mem::take(&mut b.notes);
        notes.dedup();
        for note in notes {
            report.push_str(&format!("Warning: {}: {note}\n", a.join(" ")));
        }
        control.apply(i, c.analyses.len(), kind, &mut batch, b, &mut report)?;
        let measured = measure::apply(c, kind, &batch, b, &mut report)?;
        output_card::apply(c, kind, &mut batch, b)?;
        if kind == ".tran" {
            for request in &c.fourier {
                let spectra = fourier::analyze(request, &batch[0], b)?;
                batch.extend(spectra);
            }
        }
        batch.extend(measured);
        if batch.is_empty() || b.limits.exceeds(plots.len() + batch.len(), 512) {
            return Err("Expected 1–512 plots.".into());
        }
        let samples = batch.iter().map(|plot| plot.x.len()).sum::<usize>();
        if accounting {
            report.push_str(&format!(
                "{} · {} plots · {} samples · {:.3} s\n",
                a.join(" "),
                batch.len(),
                samples,
                started.elapsed().as_secs_f64()
            ));
        }
        for p in batch {
            if p.x.is_empty()
                || p.traces.is_empty()
                || p.x.iter().any(|v| !v.is_finite())
                || p.traces
                    .iter()
                    .any(|t| t.values.len() != p.x.len() || t.values.iter().any(|v| !v.is_finite()))
            {
                return Err(format!("Invalid or empty results for {}", p.name));
            }
            plots.push(p)
        }
    }
    b.tick(1)?;
    let log = if !accounting {
        report
    } else {
        format!(
            "Tokito SPICE · {} devices · {} nodes · {} °C\n{} plots in {:.3} s\n{report}",
            c.devices.len(),
            c.nodes.len(),
            c.temp,
            plots.len(),
            b.start.elapsed().as_secs_f64()
        )
    };
    Ok((plots, log))
}

const WORK_LIMIT: &str = "Simulation work limit exceeded";

#[cfg(test)]
mod acceptance;
#[cfg(test)]
mod behavior_tests;
#[cfg(test)]
mod line_fixtures;
#[cfg(test)]
mod line_tests;
#[cfg(test)]
mod lossy_tests;
#[cfg(test)]
mod nonlinear_tests;
#[cfg(test)]
mod passive_tests;

#[test]
fn unbounded_runs_skip_time_work_and_output_ceilings_but_not_cancellation() {
    let cancel = AtomicBool::new(false);
    let mut bounded = new_budget(&cancel);
    let charge = bounded.work;
    bounded.tick(charge).unwrap();
    assert_eq!(bounded.tick(1).unwrap_err(), WORK_LIMIT);
    let mut open = budget_with(&cancel, Limits::Unbounded);
    open.work = 0;
    open.left = 0;
    open.tick(usize::MAX).unwrap();
    open.output(usize::MAX).unwrap();
    cancel.store(true, Ordering::Relaxed);
    assert_eq!(open.tick(0).unwrap_err(), "Simulation cancelled.");
}
