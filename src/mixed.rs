//! XSPICE digital A-devices and analog bridges for operating points and transients.
//! Time steps end at scheduled transitions. The event queue, flip-flops and
//! DAC ramps advance only after the analog solver accepts a step.

mod auto;
mod bidi;
mod listing;
pub(crate) use listing::Listing;
mod models;
mod reals;
mod stateful;
mod tables;
use super::*;
use std::collections::{BTreeMap, VecDeque};

// ---------------------------------------------------------------------------
// Digital values
// ---------------------------------------------------------------------------

pub(crate) const ZERO: u8 = 0;
pub(crate) const ONE: u8 = 1;
pub(crate) const UNKNOWN: u8 = 2;
pub(crate) const STRONG: u8 = 0;
pub(crate) const RESISTIVE: u8 = 1;
pub(crate) const HIZ: u8 = 2;
pub(crate) const UNDET: u8 = 3;

/// A digital node value: state (0 1 U) and strength.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) struct Dig {
    pub s: u8,
    pub k: u8,
}

impl Dig {
    fn invert(self) -> Self {
        Self {
            s: match self.s {
                ZERO => ONE,
                ONE => ZERO,
                s => s,
            },
            k: self.k,
        }
    }
    /// Value of a node nobody has driven yet (`idn_digital_initialize`).
    pub(crate) fn initial() -> Self {
        Self { s: ZERO, k: UNDET }
    }
}

/// Strong drivers outrank weak and high-impedance ones. An uncertain
/// strength can contend with any driver, but cannot override it.
fn combine(a: Dig, b: Dig) -> Dig {
    if a.k != b.k && a.k != UNDET && b.k != UNDET {
        return if a.k < b.k { a } else { b };
    }
    Dig {
        s: if a.s == b.s { a.s } else { UNKNOWN },
        k: if a.k == STRONG || b.k == STRONG {
            STRONG
        } else {
            a.k.max(b.k)
        },
    }
}

/// Printable value of the digital state in plots (`idn_digital_plot_val`).
fn plot_value(s: u8) -> f64 {
    match s {
        ZERO => 0.,
        ONE => 1.,
        _ => 0.5,
    }
}

// ---------------------------------------------------------------------------
// Model families
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Fdiv,
    Pwm,
    OpenC,
    OpenE,
    Ram,
    Stimulus,
    State,
    Osc,
    Lut,
    Genlut,
    Bidi,
    DToReal,
    RealToV,
    RealGain,
    RealDelay,
    And,
    Nand,
    Or,
    Nor,
    Xor,
    Xnor,
    Buffer,
    Inverter,
    Tristate,
    Pullup,
    Pulldown,
    Adc,
    Dac,
    Dff,
    Jkff,
    Srff,
    Tff,
    Dlatch,
    Srlatch,
}

impl Kind {
    fn from_name(n: &str) -> Option<Self> {
        Some(match n {
            "d_fdiv" => Self::Fdiv,
            "d_pwm" => Self::Pwm,
            "d_open_c" => Self::OpenC,
            "d_open_e" => Self::OpenE,
            "d_ram" => Self::Ram,
            "d_source" => Self::Stimulus,
            "d_state" => Self::State,
            "d_osc" => Self::Osc,
            "d_lut" => Self::Lut,
            "d_genlut" => Self::Genlut,
            "bidi_bridge" => Self::Bidi,
            "d_to_real" => Self::DToReal,
            "real_to_v" => Self::RealToV,
            "real_gain" => Self::RealGain,
            "real_delay" => Self::RealDelay,
            "d_and" => Self::And,
            "d_nand" => Self::Nand,
            "d_or" => Self::Or,
            "d_nor" => Self::Nor,
            "d_xor" => Self::Xor,
            "d_xnor" => Self::Xnor,
            "d_buffer" => Self::Buffer,
            "d_inverter" => Self::Inverter,
            "d_tristate" => Self::Tristate,
            "d_pullup" => Self::Pullup,
            "d_pulldown" => Self::Pulldown,
            "adc_bridge" => Self::Adc,
            "dac_bridge" => Self::Dac,
            "d_dff" => Self::Dff,
            "d_jkff" => Self::Jkff,
            "d_srff" => Self::Srff,
            "d_tff" => Self::Tff,
            "d_dlatch" => Self::Dlatch,
            "d_srlatch" => Self::Srlatch,
            _ => return None,
        })
    }
    fn is_gate(self) -> bool {
        matches!(
            self,
            Self::And | Self::Nand | Self::Or | Self::Nor | Self::Xor | Self::Xnor
        )
    }
    fn is_flipflop(self) -> bool {
        matches!(self, Self::Dff | Self::Jkff | Self::Srff | Self::Tff)
    }
    fn is_latch(self) -> bool {
        matches!(self, Self::Dlatch | Self::Srlatch)
    }
}

/// Port types of `%` modifiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pt {
    D,
    Real,
    V,
    Vd,
    I,
    Id,
    Vnam,
}

impl Pt {
    fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "real" => Self::Real,
            "d" => Self::D,
            "v" => Self::V,
            "vd" => Self::Vd,
            "i" => Self::I,
            "id" => Self::Id,
            "vnam" => Self::Vnam,
            _ => return None,
        })
    }
}

struct ConnSpec {
    name: &'static str,
    output: bool,
    default: Pt,
    allowed: &'static [Pt],
    vector: bool,
    null_ok: bool,
    min: usize,
}

const DIG: &[Pt] = &[Pt::D];
const ANA_IN: &[Pt] = &[Pt::V, Pt::Vd, Pt::I, Pt::Id, Pt::Vnam];
const ANA_OUT: &[Pt] = &[Pt::V, Pt::Vd, Pt::I, Pt::Id];

const fn dc(name: &'static str, output: bool, vector: bool, null_ok: bool, min: usize) -> ConnSpec {
    ConnSpec {
        name,
        output,
        default: Pt::D,
        allowed: DIG,
        vector,
        null_ok,
        min,
    }
}

fn conns(kind: Kind) -> Vec<ConnSpec> {
    let ff_tail = || {
        vec![
            dc("set", false, false, true, 0),
            dc("reset", false, false, true, 0),
            dc("out", true, false, true, 0),
            dc("nout", true, false, true, 0),
        ]
    };
    let real_pin = |output| ConnSpec {
        default: Pt::Real,
        allowed: &[Pt::Real],
        ..dc(if output { "out" } else { "in" }, output, false, false, 1)
    };
    let mut v = match kind {
        Kind::Bidi => vec![
            ConnSpec {
                name: "a",
                output: false,
                default: Pt::V,
                allowed: &[Pt::V, Pt::Vd],
                vector: true,
                null_ok: false,
                min: 1,
            },
            dc("d", true, true, false, 1),
            dc("dir", false, true, true, 0),
        ],
        Kind::DToReal => vec![
            dc("in", false, false, false, 1),
            dc("enable", false, false, true, 0),
            real_pin(true),
        ],
        Kind::RealGain => vec![real_pin(false), real_pin(true)],
        Kind::RealDelay => vec![
            real_pin(false),
            dc("clk", false, false, false, 1),
            real_pin(true),
        ],
        Kind::RealToV => vec![
            real_pin(false),
            ConnSpec {
                name: "out",
                output: true,
                default: Pt::V,
                allowed: ANA_OUT,
                vector: false,
                null_ok: false,
                min: 1,
            },
        ],
        Kind::Lut | Kind::Genlut => vec![
            dc("in", false, true, false, 1),
            dc("out", true, kind == Kind::Genlut, false, 1),
        ],
        Kind::Osc | Kind::Pwm => vec![
            ConnSpec {
                name: "cntl_in",
                output: false,
                default: Pt::V,
                allowed: ANA_OUT,
                vector: false,
                null_ok: false,
                min: 1,
            },
            dc("out", true, false, false, 1),
        ],
        Kind::And | Kind::Nand | Kind::Or | Kind::Nor | Kind::Xor | Kind::Xnor => vec![
            dc("in", false, true, false, 2),
            dc("out", true, false, false, 0),
        ],
        Kind::Stimulus => vec![dc("out", true, true, false, 1)],
        Kind::State => vec![
            dc("in", false, true, true, 1),
            dc("clk", false, false, false, 1),
            dc("reset", false, false, true, 1),
            dc("out", true, true, false, 1),
        ],
        Kind::Ram => vec![
            dc("data_in", false, true, false, 1),
            dc("data_out", true, true, false, 1),
            dc("address", false, true, false, 1),
            dc("write_en", false, false, false, 1),
            dc("select", false, true, false, 1),
        ],
        Kind::Fdiv | Kind::OpenC | Kind::OpenE | Kind::Buffer | Kind::Inverter => vec![
            dc("in", false, false, false, 0),
            dc("out", true, false, false, 0),
        ],
        Kind::Tristate => vec![
            dc("in", false, false, false, 0),
            dc("enable", false, false, false, 0),
            dc("out", true, false, false, 0),
        ],
        Kind::Pullup | Kind::Pulldown => vec![dc("out", true, false, false, 0)],
        Kind::Adc => vec![
            ConnSpec {
                name: "in",
                output: false,
                default: Pt::V,
                allowed: ANA_IN,
                vector: true,
                null_ok: false,
                min: 1,
            },
            dc("out", true, true, false, 1),
        ],
        Kind::Dac => vec![
            dc("in", false, true, false, 1),
            ConnSpec {
                name: "out",
                output: true,
                default: Pt::V,
                allowed: ANA_OUT,
                vector: true,
                null_ok: false,
                min: 1,
            },
        ],
        Kind::Dff => {
            let mut v = vec![
                dc("data", false, false, false, 0),
                dc("clk", false, false, false, 0),
            ];
            v.extend(ff_tail());
            v
        }
        Kind::Jkff => {
            let mut v = vec![
                dc("j", false, false, false, 0),
                dc("k", false, false, false, 0),
                dc("clk", false, false, false, 0),
            ];
            v.extend(ff_tail());
            v
        }
        Kind::Srff => {
            let mut v = vec![
                dc("s", false, false, false, 0),
                dc("r", false, false, false, 0),
                dc("clk", false, false, false, 0),
            ];
            v.extend(ff_tail());
            v
        }
        Kind::Tff => {
            let mut v = vec![
                dc("t", false, false, false, 0),
                dc("clk", false, false, false, 0),
            ];
            v.extend(ff_tail());
            v
        }
        Kind::Dlatch => {
            let mut v = vec![
                dc("data", false, false, false, 0),
                dc("enable", false, false, false, 0),
            ];
            v.extend(ff_tail());
            v
        }
        Kind::Srlatch => {
            let mut v = vec![
                dc("s", false, false, false, 0),
                dc("r", false, false, false, 0),
                dc("enable", false, false, false, 0),
            ];
            v.extend(ff_tail());
            v
        }
    };
    v.shrink_to_fit();
    v
}

#[derive(Clone, Copy, PartialEq)]
enum Ty {
    Real,
    Int,
    Bool,
    Str,
}

struct ParamSpec {
    name: &'static str,
    ty: Ty,
    def: f64,
    lo: Option<f64>,
    hi: Option<f64>,
}

const fn real(name: &'static str, def: f64, lo: Option<f64>) -> ParamSpec {
    ParamSpec {
        name,
        ty: Ty::Real,
        def,
        lo,
        hi: None,
    }
}

const DELAY: Option<f64> = Some(1e-12);

fn params(kind: Kind) -> Vec<ParamSpec> {
    let family = ParamSpec {
        name: "family",
        ty: Ty::Str,
        def: 0.,
        lo: None,
        hi: None,
    };
    let inertial = ParamSpec {
        name: "inertial_delay",
        ty: Ty::Bool,
        def: 0.,
        lo: None,
        hi: None,
    };
    let ic = ParamSpec {
        name: "ic",
        ty: Ty::Int,
        def: 0.,
        lo: Some(0.),
        hi: Some(2.),
    };
    let rf = || {
        vec![
            real("rise_delay", 1e-9, DELAY),
            real("fall_delay", 1e-9, DELAY),
        ]
    };
    match kind {
        Kind::Bidi => bidi::params(),
        Kind::DToReal => vec![
            real("zero", 0., None),
            real("one", 1., None),
            real("delay", 1e-9, Some(1e-15)),
        ],
        Kind::RealGain => vec![
            real("gain", 1., None),
            real("in_offset", 0., None),
            real("out_offset", 0., None),
            real("ic", 0., None),
            real("delay", 1e-9, None),
        ],
        Kind::RealDelay => vec![real("delay", 1e-9, Some(1e-15))],
        Kind::RealToV => vec![
            real("gain", 1., None),
            real("transition_time", 1e-9, Some(1e-15)),
        ],
        Kind::Lut | Kind::Genlut => vec![],
        Kind::Fdiv => {
            let mut v = rf();
            v.extend([
                ParamSpec {
                    name: "div_factor",
                    ty: Ty::Int,
                    def: 2.,
                    lo: Some(1.),
                    hi: None,
                },
                ParamSpec {
                    name: "high_cycles",
                    ty: Ty::Int,
                    def: 1.,
                    lo: Some(1.),
                    hi: None,
                },
                ParamSpec {
                    name: "i_count",
                    ty: Ty::Int,
                    def: 0.,
                    lo: Some(0.),
                    hi: None,
                },
                real("freq_in_load", 1e-12, None),
            ]);
            v
        }
        Kind::Stimulus => vec![real("input_load", 1e-12, None)],
        Kind::State => vec![
            real("clk_delay", 1e-9, DELAY),
            real("reset_delay", 1e-9, DELAY),
            ParamSpec {
                name: "reset_state",
                ty: Ty::Int,
                def: 0.,
                lo: Some(0.),
                hi: None,
            },
            real("input_load", 1e-12, None),
            real("clk_load", 1e-12, None),
            real("reset_load", 1e-12, None),
        ],
        Kind::Ram => vec![
            ParamSpec {
                name: "select_value",
                ty: Ty::Int,
                def: 1.,
                lo: Some(0.),
                hi: Some(32767.),
            },
            ParamSpec { def: 2., ..ic },
            real("read_delay", 100e-9, DELAY),
            real("data_load", 1e-12, None),
            real("address_load", 1e-12, None),
            real("select_load", 1e-12, None),
            real("enable_load", 1e-12, None),
        ],
        Kind::OpenC | Kind::OpenE => vec![
            real("open_delay", 1e-9, DELAY),
            real(
                if kind == Kind::OpenC {
                    "fall_delay"
                } else {
                    "rise_delay"
                },
                1e-9,
                DELAY,
            ),
            real("input_load", 1e-12, None),
            family,
            inertial,
        ],
        Kind::Osc | Kind::Pwm => vec![
            real("rise_delay", 1e-9, Some(0.)),
            real("fall_delay", 1e-9, Some(0.)),
            if kind == Kind::Pwm {
                real("frequency", 1e6, Some(1e-6))
            } else {
                ParamSpec {
                    name: "duty_cycle",
                    ty: Ty::Real,
                    def: 0.5,
                    lo: Some(1e-6),
                    hi: Some(0.999999),
                }
            },
            ParamSpec {
                name: "init_phase",
                ty: Ty::Real,
                def: 0.,
                lo: Some(-180.),
                hi: Some(360.),
            },
        ],
        Kind::And | Kind::Nand | Kind::Or | Kind::Nor | Kind::Xor | Kind::Xnor => {
            let mut v = rf();
            v.extend([real("input_load", 1e-12, None), family, inertial]);
            v
        }
        Kind::Buffer | Kind::Inverter => {
            let mut v = rf();
            v.extend([real("input_load", 1e-12, None), family, inertial]);
            v
        }
        Kind::Tristate => vec![
            real("delay", 1e-9, DELAY),
            real("input_load", 1e-12, None),
            real("enable_load", 1e-12, None),
            inertial,
            family,
        ],
        Kind::Pullup | Kind::Pulldown => vec![real("load", 1e-12, None)],
        Kind::Adc => {
            let mut v = vec![real("in_low", 0.1, None), real("in_high", 0.9, None)];
            v.extend(rf());
            v.push(family);
            v
        }
        Kind::Dac => vec![
            real("out_low", 0., None),
            real("out_high", 1., None),
            real("out_undef", 0.5, None),
            real("input_load", 1e-12, None),
            real("t_rise", 1e-9, DELAY),
            real("t_fall", 1e-9, DELAY),
        ],
        Kind::Dff | Kind::Jkff | Kind::Srff | Kind::Tff => {
            let mut v = vec![
                real("clk_delay", 1e-9, DELAY),
                real("set_delay", 1e-9, DELAY),
                real("reset_delay", 1e-9, DELAY),
                ic,
            ];
            v.extend(rf());
            let load = match kind {
                Kind::Dff => "data_load",
                Kind::Jkff => "jk_load",
                Kind::Srff => "sr_load",
                _ => "t_load",
            };
            v.extend([
                real(load, 1e-12, None),
                real("clk_load", 1e-12, None),
                real("set_load", 1e-12, None),
                real("reset_load", 1e-12, None),
            ]);
            v
        }
        Kind::Dlatch | Kind::Srlatch => {
            let first = if kind == Kind::Dlatch {
                "data_delay"
            } else {
                "sr_delay"
            };
            let load = if kind == Kind::Dlatch {
                "data_load"
            } else {
                "sr_load"
            };
            let mut v = vec![
                real(first, 1e-9, DELAY),
                real("enable_delay", 1e-9, DELAY),
                real("set_delay", 1e-9, DELAY),
                real("reset_delay", 1e-9, DELAY),
                ic,
            ];
            v.extend(rf());
            v.extend([
                real(load, 1e-12, None),
                real("enable_load", 1e-12, None),
                real("set_load", 1e-12, None),
                real("reset_load", 1e-12, None),
            ]);
            v
        }
    }
}

/// Parsed `.model` card of a code model.
#[derive(Clone, Debug)]
pub(crate) struct XModel {
    pub kind: Kind,
    /// Parameters given on the card (limits already applied).
    pub given: BTreeMap<String, f64>,
    data: models::Data,
}

pub(crate) fn is_model_kind(name: &str) -> bool {
    Kind::from_name(name).is_some()
}

/// Names of upstream code models that exist in ngspice but are not modelled.
pub(crate) fn is_unsupported_kind(name: &str) -> bool {
    matches!(name, "d_process" | "d_cosim")
}

pub(super) fn fields(body: &str) -> Result<Vec<(String, String)>, String> {
    let text = body.replace(',', " ");
    let b = text.as_bytes();
    let mut i = 0;
    let mut pairs = Vec::new();
    while i < b.len() {
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= b.len() {
            break;
        }
        let start = i;
        while i < b.len() && b[i] != b'=' && !b[i].is_ascii_whitespace() {
            i += 1;
        }
        let key = text[start..i].to_string();
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= b.len() || b[i] != b'=' {
            return Err(format!("`{key}` is not a `name=value` parameter"));
        }
        i += 1;
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= b.len() {
            return Err(format!("parameter `{key}` has no value"));
        }
        let value = if b[i] == b'[' {
            let end = text[i..]
                .find(']')
                .ok_or_else(|| format!("parameter `{key}`: missing `]`"))?;
            let v = text[i..i + end + 1].to_string();
            i += end + 1;
            v
        } else if b[i] == b'"' {
            let end = text[i + 1..]
                .find('"')
                .ok_or_else(|| format!("parameter `{key}`: missing closing quote"))?;
            let v = text[i + 1..i + 1 + end].to_string();
            i += end + 2;
            v
        } else {
            let s = i;
            while i < b.len() && !b[i].is_ascii_whitespace() {
                i += 1;
            }
            text[s..i].to_string()
        };
        pairs.push((key, value));
    }
    Ok(pairs)
}

/// Parses `name=value` pairs of a code model card. Parameters the model does
/// not have go to `ignored`, as ngspice only warns about them.
pub(crate) fn parse_model(
    kind_name: &str,
    body: &str,
    ignored: &mut Vec<String>,
) -> Result<XModel, String> {
    let kind = Kind::from_name(kind_name)
        .ok_or_else(|| format!("code model `{kind_name}` is not supported by this simulator"))?;
    let specs = params(kind);
    let mut given = BTreeMap::new();
    let mut data = models::Data::default();
    for (key, value) in fields(body)? {
        if data.field(kind, &key, &value)? {
            continue;
        }
        let Some(spec) = specs.iter().find(|p| p.name == key) else {
            ignored.push(key);
            continue;
        };
        if given.contains_key(&key) {
            return Err(format!("parameter `{key}` is given twice"));
        }
        let mut v = match spec.ty {
            Ty::Str => {
                given.insert(key, 0.);
                continue;
            }
            Ty::Bool => match value.as_str() {
                "t" | "true" | "1" => 1.,
                "f" | "false" | "0" => 0.,
                _ => return Err(format!("parameter `{key}`: bad boolean value `{value}`")),
            },
            Ty::Int => {
                let n = number(&value)
                    .map_err(|_| format!("parameter `{key}`: bad integer value `{value}`"))?;
                (n + 0.5).floor()
            }
            Ty::Real => number(&value)
                .map_err(|_| format!("parameter `{key}`: bad real value `{value}`"))?,
        };
        if spec.ty != Ty::Bool {
            if let Some(lo) = spec.lo {
                v = v.max(lo);
            }
            if let Some(hi) = spec.hi {
                v = v.min(hi);
            }
        }
        given.insert(key, v);
    }
    data.validate(kind)?;
    Ok(XModel { kind, given, data })
}

// ---------------------------------------------------------------------------
// Instances
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) struct PortSpec {
    pub ty: Pt,
    /// Digital node index or positive analog node.
    pub node: usize,
    /// Negative analog node.
    pub neg: usize,
    pub inv: bool,
    /// Internal V or I source (analog outputs, `%i` inputs).
    pub dev: Option<usize>,
    /// Controlling source of a `%vnam` input.
    pub vnam: String,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ConnData {
    pub null: bool,
    pub ports: Vec<PortSpec>,
}

#[derive(Clone, Debug)]
pub(crate) struct Inst {
    pub name: String,
    pub kind: Kind,
    pub supply: Option<f64>,
    pub given: BTreeMap<String, f64>,
    data: models::Data,
    pub conns: Vec<ConnData>,
}

impl Inst {
    fn p(&self, name: &str) -> f64 {
        if let Some(v) = self.given.get(name) {
            return *v;
        }
        params(self.kind)
            .iter()
            .find(|s| s.name == name)
            .map_or(0., |s| s.def)
    }
    fn has(&self, name: &str) -> bool {
        self.given.contains_key(name)
    }
}

/// All A-devices of a circuit.
#[derive(Clone, Debug, Default)]
pub(crate) struct Netlist {
    pub values: Vec<Dig>,
    pub dnodes: Vec<String>,
    pub insts: Vec<Inst>,
    real: BTreeMap<usize, f64>,
    pub currents: BTreeMap<String, usize>,
    bidi: Vec<auto::Bidi>,
}

impl Netlist {
    pub(crate) fn index_currents(&mut self) {
        self.attach_bridges();
        for inst in &self.insts {
            if !matches!(inst.kind, Kind::Dac | Kind::RealToV) {
                continue;
            }
            for (i, p) in inst.conns[1].ports.iter().enumerate() {
                if let Some(dev) = p.dev.filter(|_| matches!(p.ty, Pt::V | Pt::Vd)) {
                    if i == 0 {
                        self.currents.insert(inst.name.clone(), dev);
                    }
                    if inst.conns[1].ports.len() > 1 {
                        self.currents
                            .insert(format!("{}#i{}", inst.name, i + 1), dev);
                    }
                }
            }
        }
    }
    pub(crate) fn active(&self) -> bool {
        !self.insts.is_empty()
    }
    pub(crate) fn has_node(&self, name: &str) -> bool {
        self.dnodes.iter().any(|n| n == name)
    }
    /// Is `v(node)` a digital trace?
    pub(crate) fn is_trace(&self, name: &str) -> bool {
        name.strip_prefix("v(")
            .and_then(|s| s.strip_suffix(')'))
            .is_some_and(|n| self.has_node(n))
    }
}

/// Callbacks the parser offers to the card reader.
pub(crate) trait Host {
    fn analog(&mut self, name: &str) -> Result<usize, String>;
    fn digital(&mut self, name: &str) -> Result<usize, String>;
    /// Adds an internal source `V` (`'v'`) or `I` (`'i'`) between two nodes.
    fn source(&mut self, letter: u8, name: String, p: usize, n: usize) -> usize;
    fn model(&self, name: &str) -> Option<XModel>;
}

pub(crate) fn tokens(text: &str) -> Result<Vec<String>, String> {
    // Parentheses only group port terminals. Brackets still identify
    // vectors and the port type determines how many nodes it consumes.
    let mut open = None;
    for (i, byte) in text.bytes().enumerate() {
        match byte {
            b'(' if open.is_none() => open = Some(i + 1),
            b')' if open.is_some() => {
                let group = &text[open.take().unwrap()..i];
                if group.split(',').any(|s| s.trim().is_empty()) {
                    return Err("Empty connection in A-device port".into());
                }
            }
            b'(' | b')' => return Err("Unbalanced A-device connection group".into()),
            _ => {}
        }
    }
    if open.is_some() {
        return Err("Unclosed A-device connection group".into());
    }
    Ok(text
        .replace(['(', ')', ','], " ")
        .replace('[', " [ ")
        .replace(']', " ] ")
        .replace('%', " %")
        .split_whitespace()
        .map(str::to_string)
        .collect())
}

/// Reads an `A` card (`aname <connections> <model>`).
pub(crate) fn parse_card(text: &str, host: &mut dyn Host) -> Result<Inst, String> {
    let toks = tokens(text)?;
    if toks.len() < 3 {
        return Err("expected `a<name> <connections> <model>`".into());
    }
    let name = toks[0].clone();
    let model_name = toks[toks.len() - 1].clone();
    let model = host
        .model(&model_name)
        .ok_or_else(|| format!("unknown model `{model_name}`"))?;
    let mut toks = toks;
    if model.kind == Kind::Bidi {
        // G and GD sense voltage and contribute current directly
        // through the bridge stamp. No branch unknown is needed.
        for t in &mut toks {
            match t.as_str() {
                "%g" => *t = "%v".into(),
                "%gd" => *t = "%vd".into(),
                "%v" | "%vd" => return Err("bidi_bridge requires g or gd".into()),
                _ => {}
            }
        }
    }
    let spec = conns(model.kind);
    let conns_out = connections(&toks, &spec, host)?;
    let mut inst = Inst {
        name,
        kind: model.kind,
        given: model.given,
        data: model.data,
        conns: conns_out,
        supply: None,
    };
    check_widths(&inst)?;
    inst.bind_tables()?;
    Ok(inst)
}

/// Time sources have no input. Delay places its optional control after
/// the output. Normalize both layouts to inputs followed by output.
pub(super) fn timed_ports(
    toks: &[String],
    host: &mut dyn Host,
    delay: bool,
) -> Result<Vec<ConnData>, String> {
    let port = |name, output, allowed, null_ok| ConnSpec {
        name,
        output,
        default: Pt::V,
        allowed,
        vector: false,
        null_ok,
        min: 1,
    };
    if !delay {
        return connections(toks, &[port("out", true, ANA_OUT, false)], host);
    }
    let mut conns = connections(
        toks,
        &[
            port("in", false, &[Pt::V, Pt::Vd, Pt::Vnam], false),
            port("out", true, &[Pt::V, Pt::Vd], false),
            port("cntrl", false, ANA_OUT, true),
        ],
        host,
    )?;
    conns.swap(1, 2);
    Ok(conns)
}

pub(super) fn analog_ports(
    toks: &[String],
    host: &mut dyn Host,
    vector: bool,
    inputs: usize,
    allow_vnam: bool,
) -> Result<Vec<ConnData>, String> {
    let port = |output| ConnSpec {
        name: if output { "out" } else { "in" },
        output,
        default: Pt::V,
        allowed: if output || !allow_vnam {
            ANA_OUT
        } else {
            ANA_IN
        },
        vector: vector && !output,
        null_ok: false,
        min: if vector && !output { 2 } else { 1 },
    };
    let mut spec = vec![port(false)];
    for _ in 1..inputs {
        spec.push(port(false));
    }
    spec.push(port(true));
    connections(toks, &spec, host)
}

fn connections(
    toks: &[String],
    spec: &[ConnSpec],
    host: &mut dyn Host,
) -> Result<Vec<ConnData>, String> {
    let name = &toks[0];
    let mut conns_out: Vec<ConnData> = Vec::new();
    let body = &toks[1..toks.len() - 1];
    let mut pos = 0;
    for (ci, cs) in spec.iter().enumerate() {
        if pos >= body.len() {
            if ci == 0 || !cs.null_ok {
                return Err(
                    "encountered end of line before all required connections were found".into(),
                );
            }
            conns_out.push(ConnData {
                null: true,
                ports: Vec::new(),
            });
            continue;
        }
        let mut ty = cs.default;
        // Optional `%type` before the connection.
        if let Some(t) = body[pos].strip_prefix('%') {
            let t = if t.is_empty() {
                pos += 1;
                body.get(pos).ok_or("`%` without a port type")?.as_str()
            } else {
                t
            };
            ty = Pt::parse(t).ok_or_else(|| format!("unknown port type `{t}`"))?;
            if !cs.allowed.contains(&ty) {
                return Err(format!(
                    "port type `{t}` is not allowed on connection `{}`",
                    cs.name
                ));
            }
            pos += 1;
        }
        if pos >= body.len() {
            return Err(
                "encountered end of line before all required connections were found".into(),
            );
        }
        if body[pos] == "null" {
            if !cs.null_ok {
                return Err(format!("`null` is not allowed on connection `{}`", cs.name));
            }
            pos += 1;
            conns_out.push(ConnData {
                null: true,
                ports: Vec::new(),
            });
            continue;
        }
        let mut data = ConnData::default();
        let read_port =
            |tok: &str, pos: &mut usize, ty: Pt, ci: usize, pi: usize, host: &mut dyn Host| {
                read_port(tok, pos, ty, cs, ci, pi, name, host, body)
            };
        if cs.vector {
            if body[pos] != "[" {
                return Err(format!(
                    "missing `[`, an array connection was expected for `{}`",
                    cs.name
                ));
            }
            pos += 1;
            let mut pi = 0;
            loop {
                let Some(tok) = body.get(pos).cloned() else {
                    return Err("missing `]` in array connection".into());
                };
                if tok == "]" {
                    pos += 1;
                    break;
                }
                if let Some(t) = tok.strip_prefix('%') {
                    let t = if t.is_empty() {
                        pos += 1;
                        body.get(pos).ok_or("`%` without a port type")?.as_str()
                    } else {
                        t
                    };
                    ty = Pt::parse(t).ok_or_else(|| format!("unknown port type `{t}`"))?;
                    if !cs.allowed.contains(&ty) {
                        return Err(format!(
                            "port type `{t}` is not allowed on connection `{}`",
                            cs.name
                        ));
                    }
                    pos += 1;
                    continue;
                }
                if tok == "[" {
                    return Err("arrays of arrays are not allowed".into());
                }
                if tok == "null" {
                    return Err("`null` is not allowed inside an array connection".into());
                }
                let port = read_port(&tok, &mut pos, ty, ci, pi, host)?;
                data.ports.push(port);
                pi += 1;
            }
            if data.ports.len() < cs.min.max(1) {
                return Err(format!(
                    "connection `{}` needs at least {} port(s)",
                    cs.name,
                    cs.min.max(1)
                ));
            }
        } else {
            let tok = body[pos].clone();
            if tok == "[" || tok == "]" {
                return Err(format!("scalar connection `{}` expected", cs.name));
            }
            let port = read_port(&tok, &mut pos, ty, ci, 0, host)?;
            data.ports.push(port);
        }
        conns_out.push(data);
    }
    if pos != body.len() {
        return Err(format!(
            "unexpected `{}` after the last connection",
            body[pos]
        ));
    }
    Ok(conns_out)
}

#[allow(clippy::too_many_arguments)]
fn read_port(
    tok: &str,
    pos: &mut usize,
    ty: Pt,
    cs: &ConnSpec,
    ci: usize,
    pi: usize,
    inst: &str,
    host: &mut dyn Host,
    body: &[String],
) -> Result<PortSpec, String> {
    *pos += 1;
    let mut port = PortSpec {
        ty,
        node: 0,
        neg: 0,
        inv: false,
        dev: None,
        vnam: String::new(),
    };
    let analog_pair =
        |tok: &str, pos: &mut usize, host: &mut dyn Host| -> Result<(usize, usize), String> {
            let p = host.analog(tok)?;
            let nt = body
                .get(*pos)
                .filter(|t| !matches!(t.as_str(), "[" | "]") && !t.starts_with('%'))
                .ok_or("a differential port needs two nodes")?;
            *pos += 1;
            let n = host.analog(nt)?;
            Ok((p, n))
        };
    match ty {
        Pt::Real => {
            if tok.starts_with('~') || tok == "0" {
                return Err("invalid real node".into());
            }
            port.node = host.digital(tok)?;
        }
        Pt::D => {
            let (name, inv) = match tok.strip_prefix('~') {
                Some(n) => (n, true),
                None => (tok, false),
            };
            if name == "0" {
                return Err("ground cannot be used as a digital node".into());
            }
            port.node = host.digital(name)?;
            port.inv = inv;
        }
        Pt::V | Pt::I => {
            port.node = host.analog(tok)?;
            port.neg = 0;
        }
        Pt::Vd | Pt::Id => {
            let (p, n) = analog_pair(tok, pos, host)?;
            port.node = p;
            port.neg = n;
        }
        Pt::Vnam => {
            port.vnam = tok.to_string();
        }
    }
    if cs.output {
        match ty {
            Pt::V | Pt::Vd => {
                let dev = host.source(
                    b'v',
                    format!("v{inst}#branch_{ci}_{pi}"),
                    port.node,
                    port.neg,
                );
                port.dev = Some(dev);
            }
            Pt::I | Pt::Id => {
                let dev = host.source(b'i', format!("i{inst}#out_{ci}_{pi}"), port.node, port.neg);
                port.dev = Some(dev);
            }
            _ => {}
        }
    } else if matches!(ty, Pt::I | Pt::Id) {
        let dev = host.source(b'v', format!("v{inst}#in_{ci}_{pi}"), port.node, port.neg);
        port.dev = Some(dev);
    }
    Ok(port)
}

fn check_widths(inst: &Inst) -> Result<(), String> {
    let n = |c: usize| inst.conns[c].ports.len();
    match inst.kind {
        Kind::Bidi if n(0) != n(1) => return Err("bidi_bridge requires matching bus widths".into()),
        Kind::Ram if n(0) != n(1) => return Err("d_ram data bus widths must match".into()),
        Kind::Ram if n(2) > usize::BITS as usize || n(4) > 16 => {
            return Err("d_ram address or select bus too wide".into())
        }
        Kind::Lut | Kind::Genlut if n(0) > 30 => {
            return Err("Digital LUT supports up to 30 input bits".into())
        }
        Kind::Adc => {
            let (i, o) = (n(0), n(1));
            if i != o && i != 1 {
                return Err(format!("{i} input ports with {o} outputs"));
            }
        }
        Kind::Dac => {
            let (i, o) = (n(0), n(1));
            if i != o && o != 1 {
                return Err(format!("{i} input ports with {o} outputs"));
            }
        }
        _ => {}
    }
    Ok(())
}

impl Netlist {
    pub(crate) fn trace(&self, name: &str) -> Option<f64> {
        let node = name.strip_prefix("v(")?.strip_suffix(')')?;
        self.dnodes.iter().position(|n| n == node).map(|i| {
            self.real
                .get(&i)
                .copied()
                .unwrap_or_else(|| plot_value(self.values[i].s))
        })
    }
}

impl PortSpec {
    fn read(&self, values: &[Dig]) -> u8 {
        let v = values[self.node];
        // The inverse node is populated on the first actual event.
        if self.inv && v != Dig::initial() {
            v.invert().s
        } else {
            v.s
        }
    }
    fn analog(&self, c: &Circuit, x: &[f64]) -> Result<f64, String> {
        let dev = match self.ty {
            Pt::Vnam => c.device(&self.vnam)?,
            Pt::I | Pt::Id => &c.devices[self.dev.unwrap()],
            _ => return Ok(x[self.node] - x[self.neg]),
        };
        Ok(x[dev
            .branch
            .ok_or("ADC current input needs a voltage source")?])
    }
}

#[derive(Clone)]
struct Driver {
    inv: bool,
    node: usize,
    now: Dig,
    queue: VecDeque<(f64, Dig)>,
    limits: crate::Limits,
}
impl Driver {
    fn target(&self) -> Dig {
        self.queue.back().map_or(self.now, |v| v.1)
    }
    fn post(&mut self, time: f64, value: Dig, delay: f64, inertial: bool) -> Result<(), String> {
        if time == 0. {
            self.now = value;
            return Ok(());
        }
        if value == self.target() {
            return Ok(());
        }
        let due = time + delay;
        if !due.is_finite() || due <= time {
            return Err("digital delay outside time resolution".into());
        }
        if inertial {
            self.queue.clear();
        }
        while self.queue.back().is_some_and(|e| e.0 >= due) {
            self.queue.pop_back();
        }
        if self.target() != value {
            if self.limits.exceeds(self.queue.len() + 1, 8192) {
                return Err(
                    "digital event queue exceeded 8192 pending transitions per driver".into(),
                );
            }
            self.queue.push_back((due, value));
        }
        Ok(())
    }
}
#[derive(Default, Clone)]
struct Ramp {
    dev: usize,
    start: f64,
    end: f64,
    from: f64,
    to: f64,
    real_gain: Option<f64>,
}
impl Ramp {
    fn at(&self, t: f64) -> f64 {
        let y = self.raw(t);
        let Some(g) = self.real_gain else { return y };
        // real_to_v scales the increment during a transition and the
        // entire level at either endpoint (ngspice 47).
        if self.start < t && t < self.end {
            self.from + (y - self.from) * g
        } else {
            y * g
        }
    }
    fn raw(&self, t: f64) -> f64 {
        if t >= self.end {
            self.to
        } else {
            self.from + (self.to - self.from) * (t - self.start) / (self.end - self.start)
        }
    }
    fn update(&mut self, inst: &Inst, t: f64, target: f64) {
        if t != 0. && target == self.to {
            return;
        }
        let from = self.at(t);
        let span = (inst.p("out_high") - inst.p("out_low")).abs();
        let duration = if t == 0. || span == 0. {
            0.
        } else {
            (target - from).abs() / span * inst.p(if target > from { "t_rise" } else { "t_fall" })
        };
        *self = Self {
            dev: self.dev,
            start: t,
            end: t + duration,
            from,
            to: target,
            real_gain: None,
        };
    }
}
#[derive(Clone)]
struct Memory {
    outputs: Vec<Driver>,
    q: u8,
    clock: u8,
    ramps: Vec<Ramp>,
    bits: Vec<u8>,
    last_edge: f64,
    wake: Option<(f64, f64)>,
    period: f64,
    duty: f64,
    count: usize,
    ram: Option<stateful::Words>,
    real: Option<reals::Driver>,
}
fn not(s: u8) -> u8 {
    Dig { s, k: STRONG }.invert().s
}

impl Inst {
    fn logic(
        &self,
        values: &[Dig],
        real: &BTreeMap<usize, f64>,
        mem: &mut Memory,
        t: f64,
    ) -> Result<(), String> {
        use Kind::*;
        let input = |i: usize| self.conns[i].ports.first().map_or(ZERO, |p| p.read(values));
        let mut delay = 0.;
        let mut strength = STRONG;
        let value = match self.kind {
            Bidi => return self.bridge_outputs(values, mem, t),
            DToReal | RealToV | RealGain | RealDelay => {
                return self.real_event(values, real, mem, t)
            }
            Lut | Genlut => return self.lookup(values, mem, t),
            Stimulus => return self.stimulus(mem),
            State => return self.state_event(values, mem, t),
            Ram => return self.memory_event(values, mem, t),
            Fdiv => return self.divide(input(0), mem, t),
            OpenC | OpenE => {
                let s = input(0);
                strength = match (self.kind, s) {
                    (_, UNKNOWN) => UNDET,
                    (OpenC, ONE) | (OpenE, ZERO) => HIZ,
                    _ => STRONG,
                };
                s
            }
            Pwm | Osc | Adc => return Ok(()),
            Dac => {
                let inputs = &self.conns[0].ports;
                let lo = self.p("out_low");
                let hi = self.p("out_high");
                let mid = if self.has("out_low") && self.has("out_high") && !self.has("out_undef") {
                    (lo + hi) * 0.5
                } else {
                    self.p("out_undef")
                };
                let multi = inputs.len() != mem.ramps.len();
                for (j, ramp) in mem.ramps.iter_mut().enumerate() {
                    let v = if multi {
                        let fraction = inputs
                            .iter()
                            .rev()
                            .fold(0., |s, p| (s + plot_value(p.read(values))) * 0.5);
                        lo + (hi - lo) * fraction
                    } else {
                        [lo, hi, mid][inputs[j].read(values) as usize]
                    };
                    ramp.update(self, t, v);
                }
                return Ok(());
            }
            Pullup | Pulldown => {
                strength = RESISTIVE;
                u8::from(self.kind == Pullup)
            }
            Tristate => {
                strength = match input(1) {
                    ZERO => HIZ,
                    ONE => STRONG,
                    _ => UNDET,
                };
                input(0)
            }
            Buffer => input(0),
            Inverter => not(input(0)),
            kind if kind.is_gate() => {
                let mut bits = self.conns[0].ports.iter().map(|p| p.read(values));
                let raw = match kind {
                    And | Nand => bits.fold(ONE, |a, b| {
                        if a == ZERO || b == ZERO {
                            ZERO
                        } else {
                            a.max(b)
                        }
                    }),
                    Or | Nor => bits.fold(
                        ZERO,
                        |a, b| if a == ONE || b == ONE { ONE } else { a.max(b) },
                    ),
                    _ => bits
                        .try_fold(ZERO, |a, b| (b != UNKNOWN).then_some(a ^ b))
                        .unwrap_or(UNKNOWN),
                };
                if matches!(kind, Nand | Nor | Xnor) {
                    not(raw)
                } else {
                    raw
                }
            }
            kind => {
                let clk = self.conns.len() - 5;
                let (clock, set, reset) = (input(clk), input(clk + 1), input(clk + 2));
                let edge = mem.clock != ONE && clock == ONE;
                let active = if kind.is_latch() {
                    clock == ONE
                } else {
                    t > 0. && edge
                };
                if set == ONE || reset == ONE {
                    delay = self.p(if set == ONE {
                        "set_delay"
                    } else {
                        "reset_delay"
                    });
                    mem.q = match (set == ONE, reset == ONE) {
                        (true, false) => ONE,
                        (false, true) => ZERO,
                        _ => UNKNOWN,
                    };
                } else if active {
                    delay = self.p(if kind.is_flipflop() {
                        "clk_delay"
                    } else if edge {
                        "enable_delay"
                    } else if kind == Dlatch {
                        "data_delay"
                    } else {
                        "sr_delay"
                    });
                    mem.q = match kind {
                        Dff | Dlatch => input(0),
                        Tff => match input(0) {
                            ZERO => mem.q,
                            ONE => not(mem.q),
                            _ => UNKNOWN,
                        },
                        _ => match (input(0), input(1)) {
                            (ZERO, ZERO) => mem.q,
                            (ONE, ZERO) => ONE,
                            (ZERO, ONE) => ZERO,
                            (ONE, ONE) if kind == Jkff => not(mem.q),
                            _ => UNKNOWN,
                        },
                    };
                }
                mem.clock = clock;
                mem.q
            }
        };
        let invert_first = (self.kind.is_latch() || self.kind.is_flipflop())
            && self.conns[self.conns.len() - 2].null;
        for (j, driver) in mem.outputs.iter_mut().enumerate() {
            let s = if invert_first || j == 1 {
                not(value)
            } else {
                value
            };
            let rising = s == ONE || s == UNKNOWN && driver.target().s == ZERO;
            let edge = match (self.kind, rising) {
                (Tristate, _) => "delay",
                (OpenC, true) | (OpenE, false) => "open_delay",
                (_, true) => "rise_delay",
                (_, false) => "fall_delay",
            };
            driver.post(
                t,
                Dig { s, k: strength },
                delay + self.p(edge),
                self.p("inertial_delay") != 0.,
            )?;
        }
        Ok(())
    }
    fn sample(&self, c: &Circuit, x: &[f64], mem: &mut Memory, t: f64) -> Result<(), String> {
        let (lo, hi) = (self.p("in_low"), self.p("in_high"));
        let inputs = &self.conns[0].ports;
        let multi = inputs.len() != mem.outputs.len();
        let mut fraction = 0.;
        if multi {
            if lo == hi {
                return Err(format!(
                    "{}: multi-bit ADC needs distinct thresholds",
                    self.name
                ));
            }
            fraction = ((inputs[0].analog(c, x)? - lo) / (hi - lo)).clamp(0., 1.);
        }
        for (j, d) in mem.outputs.iter_mut().enumerate() {
            let old = d.target().s;
            let s = if multi {
                let bit = u8::from(fraction >= 0.5);
                fraction = fraction * 2. - f64::from(bit);
                bit
            } else {
                let v = inputs[j].analog(c, x)?;
                if self.has("$auto") {
                    u8::from(v > hi)
                } else if v >= hi.max(lo) {
                    ONE
                } else if v <= hi.min(lo) {
                    ZERO
                } else if lo > hi {
                    old
                } else {
                    UNKNOWN
                }
            };
            let delay = if s == ONE || s == UNKNOWN && old == ZERO {
                "rise_delay"
            } else {
                "fall_delay"
            };
            d.post(t, Dig { s, k: STRONG }, self.p(delay), false)?;
        }
        Ok(())
    }
}

#[derive(Clone)]
pub(crate) struct Events {
    state: Vec<Memory>,
    first_step: bool,
    limits: crate::Limits,
}

impl Events {
    pub(crate) fn new(c: &Circuit) -> Self {
        let state = c
            .mixed
            .insts
            .iter()
            .map(|inst| {
                let mut m = Memory {
                    q: inst.p("ic") as u8,
                    clock: ZERO,
                    outputs: vec![],
                    ramps: vec![],
                    bits: vec![],
                    last_edge: 0.,
                    real: None,
                    wake: None,
                    period: 0.,
                    duty: 0.,
                    count: 0,
                    ram: None,
                };
                for (spec, conn) in conns(inst.kind).iter().zip(&inst.conns) {
                    if !spec.output {
                        continue;
                    }
                    for p in &conn.ports {
                        if p.ty == Pt::Real {
                            m.real = Some(reals::Driver::new(p.node, c.limits));
                        } else if let Some(dev) = p.dev {
                            m.ramps.push(Ramp {
                                dev,
                                ..Default::default()
                            })
                        } else {
                            m.outputs.push(Driver {
                                inv: p.inv,
                                node: p.node,
                                now: Dig::initial(),
                                queue: VecDeque::new(),
                                limits: c.limits,
                            });
                        }
                    }
                }
                m
            })
            .collect();
        Self {
            state,
            first_step: true,
            limits: c.limits,
        }
    }
    /// Resolve simultaneous transitions before evaluating the fanout.
    fn resolve(&self, values: &mut [Dig]) -> bool {
        let mut next = vec![None; values.len()];
        for m in &self.state {
            for d in &m.outputs {
                let slot = &mut next[d.node];
                let driven = if d.inv { d.now.invert() } else { d.now };
                *slot = Some(slot.map_or(driven, |a| combine(a, driven)));
            }
        }
        let mut changed = false;
        for (n, v) in values.iter_mut().zip(next) {
            if let Some(v) = v {
                changed |= *n != v;
                *n = v;
            }
        }
        changed
    }
    pub(crate) fn start(
        &mut self,
        c: &mut Circuit,
        b: &mut Budget<'_>,
        mut solve: impl FnMut(&Circuit, &mut Budget<'_>) -> Result<Vec<f64>, String>,
    ) -> Result<Vec<f64>, String> {
        for _ in 0..128 {
            b.tick(self.state.len() + 1)?;
            let x = solve(c, b)?;
            for (i, m) in c.mixed.insts.iter().zip(&mut self.state) {
                if i.kind == Kind::Adc {
                    i.sample(c, &x, m, 0.)?;
                } else if i.kind == Kind::Bidi {
                    i.sense_bridge(&c.mixed.values, m, &x, 0.)?;
                } else if matches!(i.kind, Kind::Osc | Kind::Pwm) {
                    i.clock(c, &x, m, 0.)?;
                }
            }
            self.resolve(&mut c.mixed.values);
            for _ in 0..=self.state.len() + 1 {
                b.tick(self.state.len() + 1)?;
                for (i, m) in c.mixed.insts.iter().zip(&mut self.state) {
                    i.logic(&c.mixed.values, &c.mixed.real, m, 0.)?;
                }
                if !(self.resolve(&mut c.mixed.values) | self.resolve_real(&mut c.mixed.real)?) {
                    let changed = self
                        .state
                        .iter()
                        .flat_map(|m| &m.ramps)
                        .any(|r| r.at(0.) != c.devices[r.dev].value);
                    if !changed {
                        for b in &mut c.mixed.bidi {
                            b.change(&self.state, &c.mixed.values, 0., self.limits)?;
                        }
                        return Ok(x);
                    }
                    self.drive(c, 0.);
                    break;
                }
            }
        }
        Err("Mixed-signal operating point did not settle".into())
    }
    pub(crate) fn drive(&self, c: &mut Circuit, t: f64) {
        for r in self.state.iter().flat_map(|m| &m.ramps) {
            c.devices[r.dev].value = r.at(t);
        }
    }
    pub(crate) fn pending(&self) -> f64 {
        self.state
            .iter()
            .flat_map(|m| &m.outputs)
            .filter_map(|d| d.queue.front().map(|v| v.0))
            .chain(self.state.iter().filter_map(|m| m.wake.map(|v| v.0)))
            .chain(
                self.state
                    .iter()
                    .filter_map(|m| m.real.as_ref()?.queue.front().map(|v| v.0)),
            )
            .fold(f64::INFINITY, f64::min)
    }
    /// Advance discrete events in time order. A change at a DAC input
    /// forces an analog knot. Digital-only edges need no analog solve.
    fn advance(
        &mut self,
        insts: &[Inst],
        values: &mut [Dig],
        real: &mut BTreeMap<usize, f64>,
        bridges: &mut [auto::Bidi],
        until: f64,
        b: &mut Budget<'_>,
    ) -> Result<Option<(f64, bool)>, String> {
        let mut last = None;
        let mut iterations = 0usize;
        loop {
            let due = self.pending();
            if last == Some(due) {
                iterations += 1;
                if iterations > insts.len() + 1 {
                    return Err("zero-delay real feedback failed to settle".into());
                }
            } else {
                iterations = 0;
                last = Some(due);
            }

            if !due.is_finite() || due > until {
                return Ok(None);
            }
            b.tick(self.state.len() + 1)?;
            for (i, m) in insts.iter().zip(&mut self.state) {
                if let Some((_, time)) = m.wake.filter(|w| w.0 == due) {
                    m.wake = None;
                    m.last_edge = time;
                    let d = &mut m.outputs[0];
                    d.queue.push_back((
                        time,
                        Dig {
                            s: not(m.clock),
                            k: STRONG,
                        },
                    ));
                }
                if let Some(r) = &mut m.real {
                    r.apply(due);
                }
                for d in &mut m.outputs {
                    if let Some((_, state)) = d.queue.pop_front_if(|e| e.0 == due) {
                        d.now = state;
                        if matches!(i.kind, Kind::Osc | Kind::Pwm) {
                            // Digital-only fanout may run through several periods
                            // before the next analog solution updates the control.
                            m.clock = d.now.s;
                            let duty = m.duty;
                            let width = m.period * if d.now.s == ONE { duty } else { 1. - duty };
                            if due + width <= due {
                                return Err("digital clock period outside time resolution".into());
                            }
                            m.wake = Some((due + 0.8 * width, due + width));
                        }
                    }
                }
            }
            let changed = self.resolve(values) | self.resolve_real(real)?;
            let mut edge = false;
            for bridge in bridges.iter_mut() {
                edge |= bridge.change(&self.state, values, due, self.limits)?;
            }
            if changed {
                for (inst, mem) in insts.iter().zip(&mut self.state) {
                    inst.logic(values, real, mem, due)?;
                }
                if self
                    .state
                    .iter()
                    .zip(insts)
                    .filter(|(_, i)| i.kind == Kind::Dac)
                    .flat_map(|(m, _)| &m.ramps)
                    .any(|r| r.start == due)
                {
                    return Ok(Some((due, true)));
                }
            }
            if edge {
                return Ok(Some((due, false)));
            }
        }
    }
    /// A rejected Newton step must leave the event queues untouched.
    pub(crate) fn breakpoint(
        &self,
        c: &Circuit,
        until: f64,
        b: &mut Budget<'_>,
    ) -> Result<Option<(f64, bool)>, String> {
        if self.pending() > until {
            return Ok(None);
        }
        self.clone().advance(
            &c.mixed.insts,
            &mut c.mixed.values.clone(),
            &mut c.mixed.real.clone(),
            &mut c.mixed.bidi.clone(),
            until,
            b,
        )
    }
    pub(crate) fn accept(
        &mut self,
        c: &mut Circuit,
        x: &[f64],
        t: f64,
        b: &mut Budget<'_>,
    ) -> Result<(), String> {
        if self.state.is_empty() {
            return Ok(());
        }
        b.tick(self.state.len())?;
        for bridge in &mut c.mixed.bidi {
            bridge.commit(t, x);
        }
        self.advance(
            &c.mixed.insts,
            &mut c.mixed.values,
            &mut c.mixed.real,
            &mut c.mixed.bidi,
            t,
            b,
        )?;
        // ADC inputs are sampled on accepted analog timepoints.
        for (i, m) in c.mixed.insts.iter().zip(&mut self.state) {
            if i.kind == Kind::Adc {
                i.sample(c, x, m, t)?;
            } else if matches!(i.kind, Kind::Osc | Kind::Pwm) {
                i.clock(c, x, m, t)?;
            } else if i.kind == Kind::Bidi {
                i.sense_bridge(&c.mixed.values, m, x, t)?;
            } else if i.kind == Kind::RealToV && !self.first_step {
                i.restart(&mut m.ramps[0], t, c.mixed.real[&i.conns[0].ports[0].node])?;
            }
        }
        // ngspice skips the hybrid callback on its first accepted step.
        self.first_step = false;
        if self.pending() <= t {
            self.advance(
                &c.mixed.insts,
                &mut c.mixed.values,
                &mut c.mixed.real,
                &mut c.mixed.bidi,
                t,
                b,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn simulate(deck: &str) -> Plot {
        run(deck, &AtomicBool::new(false)).unwrap().0.remove(0)
    }
    fn values<'a>(p: &'a Plot, name: &str) -> &'a [f64] {
        &p.traces.iter().find(|t| t.name == name).unwrap().values
    }
    fn edges(p: &Plot, name: &str) -> Vec<f64> {
        let y = values(p, name);
        y.windows(2)
            .enumerate()
            .filter_map(|(j, s)| {
                if (s[0] < 2.5) == (s[1] < 2.5) {
                    return None;
                }
                Some((p.x[j] + (p.x[j + 1] - p.x[j]) * (2.5 - s[0]) / (s[1] - s[0])) * 1e9)
            })
            .collect()
    }
    const LOGIC: &str = "digital chain
v1 a 0 0
v2 b 0 5
v3 u 0 1.5
a0 [a b u] [d0 d1 dx] adc
.model adc adc_bridge(in_low=1 in_high=2)
a1 [d1 dx] x1 and
a2 [d0 dx] x2 and
a3 [d1 dx] x3 or
a4 [d0 d1] x4 xor
a5 [d1 d1] x5 nand
a6 [d0 d0] x6 nor
a7 [d1 d1] x7 xnor
a8 d0 d0 x8 tri
a9 x8 pull
a10 [x1 x2 x3 x4 x5 x6 x7 x8] [y1 y2 y3 y4 y5 y6 y7 y8] dac
.model and d_and
.model or d_or
.model xor d_xor
.model nand d_nand
.model nor d_nor
.model xnor d_xnor
.model tri d_tristate
.model pull d_pullup
.model dac dac_bridge(out_low=0 out_high=5 out_undef=2.5)
.op
.end";
    const DFF: &str = "D flip-flop rising edge and reset
vd d 0 5
vc clk 0 pulse(0 5 10n 1n 1n 10n 40n)
vr reset 0 pulse(0 5 30n 1n 1n 10n 80n)
a1 [d clk reset] [data clock clr] adc
.model adc adc_bridge(in_low=1 in_high=2 rise_delay=1n fall_delay=1n)
a2 data clock null clr q qn ff
.model ff d_dff(ic=0 clk_delay=2n reset_delay=3n rise_delay=1n fall_delay=1n)
a3 [q qn] [y yn] dac
.model dac dac_bridge(out_low=0 out_high=5 t_rise=2n t_fall=2n)
.tran 0.1n 70n
.end";
    const INERTIAL: &str = "inertial
v1 a 0 pwl(0 0 1n 0 1.1n 5 5n 5 5.1n 0 9n 0 9.1n 5 20n 5)
abr1 [a] [da] adc1
.model adc1 adc_bridge(in_low=1.0 in_high=2.0 rise_delay=1p fall_delay=1p)
ainv da dout inv1
.model inv1 d_inverter(rise_delay=3n fall_delay=3n inertial_delay=true)
abr2 [dout] [y] dac1
.model dac1 dac_bridge(out_low=0 out_high=5 t_rise=0.1n t_fall=0.1n)
rl y 0 1k
.tran 0.1n 20n";
    const AND: &str = "adc dac and test
v1 a 0 pwl(0 0 1u 0 1.1u 5 3u 5 3.1u 0 6u 0)
v2 b 0 pulse(0 5 0.5u 10n 10n 2u 4u)
abr1 [a b] [da db] adc1
.model adc1 adc_bridge(in_low=1.0 in_high=2.0 rise_delay=1n fall_delay=2n)
aand1 [da db] dout and1
.model and1 d_and(rise_delay=10n fall_delay=20n input_load=0.5p)
abr2 [dout] [y] dac1
.model dac1 dac_bridge(out_low=0.2 out_high=4.8 out_undef=2.5 t_rise=10n t_fall=20n)
rl y 0 1k
.tran 10n 6u";

    #[test]
    fn logic_undefined_and_resistive_pull() {
        let plot = simulate(LOGIC);
        for (k, v) in [2.5, 0., 5., 5., 0., 5., 5., 5.].iter().enumerate() {
            assert!((values(&plot, &format!("v(y{})", k + 1))[0] - v).abs() < 1e-9);
        }
    }

    #[test]
    fn ngspice_42_bridge_timing() {
        // Midpoint crossings measured with ngspice-42, in ns. The reference
        // samples ADC thresholds on its adaptive analog grid.
        for (deck, reference, tol) in [
            (AND, vec![1043., 2549.], 10.),
            (DFF, vec![15.45, 36.45, 55.45], 0.2),
            (INERTIAL, vec![4.121, 8.151, 12.121], 0.04),
        ] {
            let plot = simulate(deck);
            let times = edges(&plot, "v(y)");
            assert_eq!(times.len(), reference.len(), "{deck} {times:?}");
            for (got, expected) in times.iter().zip(reference) {
                assert!(
                    (got - expected).abs() <= tol,
                    "{deck} {times:?} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn digital_save_and_feedback() {
        let plot=simulate("digital only\nap a pu\nai a b inv\n.model pu d_pullup\n.model inv d_inverter\n.save a v(b)\n.op");
        assert_eq!(values(&plot, "v(a)"), [1.]);
        assert_eq!(values(&plot, "v(b)"), [0.]);
        let deck="feedback\nain [out] [d] adc\naout [d] [out] dac\n.model adc adc_bridge\n.model dac dac_bridge(out_low=0.25 out_high=1)\n.op";
        assert!((values(&simulate(deck), "v(out)")[0] - 0.625).abs() < 1e-12);
    }

    #[test]
    fn inverted_outputs_and_dac_port_currents() {
        let plot = simulate(
            "inverted digital output
v1 a 0 0
a0 [a] [d] adc
a1 d y inv
a2 d ~z inv
adac [y z] [p q] dac
rp p 0 1k
rq q 0 2k
.model adc adc_bridge
.model inv d_inverter
.model dac dac_bridge(out_low=0 out_high=1)
.save v(p) v(q) i(adac) i(adac#i1) i(adac#i2)
.op
.end",
        );
        for (name, expected) in [
            ("v(p)", 1.),
            ("v(q)", 0.),
            ("i(adac)", -0.001),
            ("i(adac#i1)", -0.001),
            ("i(adac#i2)", 0.),
        ] {
            assert!((values(&plot, name)[0] - expected).abs() < 1e-12, "{name}");
        }
    }

    #[test]
    fn auto_bridge_local_supplies() {
        let plot = simulate(
            "Level shift by auto-bridges with different VCCs.
.param vcc=5
.subckt buffer in out vcc=3
abuf in out buf
.ends
.model buf d_buffer
vin in 0 sin(1.5 1.5 100k)
xb1 in mid buffer
xb2 mid out buffer vcc=6
rload out 0 10k
.tran 100n 30u
.end",
        );
        // ngspice 47 treats exactly half the input supply as low.
        let y = values(&plot, "v(out)");
        assert_eq!(&y[..5], &[0., 0., 0., 0., 6.]);
        assert!((values(&plot, "i(auto_dac3)")[4] + 0.0006).abs() < 1e-12);
    }
    #[test]
    fn bidirectional_driver_current_limit_and_load() {
        let plot = simulate(
            "bidirectional
v1 src 0 3
v2 en 0 3
a1 src en bus tri
a2 bus out buf
rload bus 0 1k
.model tri d_tristate
.model buf d_buffer
.tran 1n 10n
.end",
        );
        let y = values(&plot, "v(bus)");
        // ngspice 47 starts current-limited and settles as a 20 ohm driver.
        for (got, want) in
            y.iter()
                .zip([0., 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 1.8247058823529414])
        {
            assert!((got - want).abs() < 1e-12);
        }
        assert!((y.last().unwrap() - 3.3 / 1.02).abs() < 1e-12);
    }

    #[test]
    fn lut_half_adder_with_input_and_output_delays() {
        let p = simulate(
            r#"half adder
va a 0 pulse(0 1 5n 1n 1n 12n 24n)
vb b 0 pulse(0 1 10n 1n 1n 6n 24n)
adc [a b] [da db] convert
.model convert adc_bridge(in_low=.25 in_high=.75)
ah [da db] [s c] half
.model half d_genlut(input_delay=[100p 200p] rise_delay=[1n 2n] fall_delay=[2n 3n] table_values "01100001")
am [da db] x product
.model product d_lut(table_values="0001")
adac [s c x] [sum carry check] out
.model out dac_bridge(out_low=0 out_high=1 t_rise=1n t_fall=1n)
.tran .1n 30n
.end"#,
        );
        let at = |v: &str, t: f64| values(&p, v)[p.x.partition_point(|x| *x < t * 1e-9)];
        for (t, s, c) in [(0., 0., 0.), (12., 1., 0.), (17., 0., 1.), (25., 0., 0.)] {
            assert_eq!(at("v(sum)", t), s);
            assert_eq!(at("v(carry)", t), c);
        }
        // The single-output LUT omits the carry output's 200 ps input delay.
        assert!(at("v(check)", 13.2) > 0.8);
        assert!(at("v(carry)", 13.2) < 0.01);
    }

    #[test]
    fn ngspice_47_digital_clock_sweep() {
        let p = simulate(
            r#"clock
v1 control 0 pwl(0 0 1 1)
ac control y clock
.model clock d_osc(cntl_array=[0 1] freq_array=[1 8])
ad [y] [out] dac
.model dac dac_bridge(out_low=.5 out_high=4.5 t_rise=1u t_fall=2u)
.tran .01 1
.end"#,
        );
        let edges = values(&p, "v(out)")
            .windows(2)
            .zip(&p.x)
            .filter_map(|(w, x)| (w[0] != w[1]).then_some(*x))
            .collect::<Vec<_>>();
        let reference = [
            0.22628530050687906,
            0.3738215729564833,
            0.49253704277658716,
            0.5930848412708151,
            0.6822655470448303,
            0.7634230632049092,
            0.8377287349311411,
            0.9067028035821374,
            0.9719606011663959,
        ];
        assert_eq!(edges.len(), reference.len());
        for (x, y) in edges.into_iter().zip(reference) {
            assert!((x - y).abs() < 1e-13);
        }
    }

    #[test]
    fn real_driver_sum_and_sampled_gain() {
        let p = simulate(
            r#"summing delayed real nodes
vin in 0 pulse(0 1 5n 1n 1n 10n 25n)
adc [in] [clk] adc
.model adc adc_bridge(in_low=.3 in_high=.7)
a0 clk null signal convert
.model convert d_to_real(zero=-1 one=1)
again signal staged amp
.model amp real_gain(gain=2)
again2 signal staged amp
adelay staged clk saved hold
.model hold real_delay(delay=2n)
aout saved out monitor
.model monitor real_to_v(gain=1.5 transition_time=2n)
r1 out 0 1k
.tran .2n 40n
.end"#,
        );
        let out = values(&p, "v(out)");
        assert!((out[57] + 0.6).abs() < 1e-10);
        assert!((out[58] + 0.94).abs() < 1e-10);
        assert!((out.last().unwrap() + 4.).abs() < 1e-6);
    }

    #[test]
    fn ngspice_47_pwm_and_divider() {
        let p = simulate(
            r#"PWM and divider
vin in 0 0
ap in p pw
.model pw d_pwm(cntl_array=[-1 1] dc_array=[.1 .4] frequency=10meg init_phase=0)
af p f fd
.model fd d_fdiv(div_factor=3 high_cycles=2 i_count=1 rise_delay=2n fall_delay=4n)
adac [p f ~p] [out div inv] dac1
.model dac1 dac_bridge(out_low=0 out_high=5 out_undef=2.5 t_rise=2n t_fall=2n)
.tran 1n 490n
.end"#,
        );
        assert_eq!(values(&p, "v(inv)")[0], 0.);
        assert_eq!(*values(&p, "v(div)").first().unwrap(), 5.);
        for (name, want) in [
            (
                "v(out)",
                &[76., 101., 176., 201., 276., 301., 376., 401., 476.][..],
            ),
            ("v(div)", &[180., 278., 480.][..]),
        ] {
            let got = edges(&p, name);
            assert_eq!(got.len(), want.len());
            for (a, b) in got.iter().zip(want) {
                assert!((a - b).abs() < 1e-7);
            }
        }
    }

    #[test]
    fn ngspice_47_ram_writes_releases_and_recalls() {
        let p = simulate(
            r#"RAM
vsel sel 0 1
vdata data 0 1
vwe we 0 pulse(0 1 10n 1n 1n 10n 100n)
va addr 0 pulse(0 1 30n 1n 1n 10n 100n)
ain [data we addr sel] [d w a s] adc
.model adc adc_bridge(in_low=.5 in_high=.5)
ar [d] [q] [a] w [s] ram
.model ram d_ram(ic=0 read_delay=2n)
ap q pull
.model pull d_pulldown
adac [q] [out] dac1
.model dac1 dac_bridge(out_low=0 out_high=5 out_undef=2.5 t_rise=2n t_fall=2n)
.tran .1n 60n
.end"#,
        );
        let got = edges(&p, "v(out)");
        assert_eq!(got.len(), 3);
        for (a, b) in got.iter().zip([25.55, 34.55, 45.55]) {
            assert!((a - b).abs() < 1e-7);
        }
    }

    #[test]
    fn open_outputs_release_their_buses() {
        let deck = r#"open drives
vin in 0 pulse(0 1 10n 1n 1n 20n 50n)
ain [in] [i] adc
.model adc adc_bridge(in_low=.2 in_high=.8)
ac i c cm
ae i e em
.model cm d_open_c(open_delay=4n fall_delay=1n)
.model em d_open_e(open_delay=2n rise_delay=3n)
ap c p
aq e q
.model p d_pullup
.model q d_pulldown
adac [c e] [oc oe] dac1
.model dac1 dac_bridge(out_low=0 out_high=1 out_undef=.5 t_rise=1n t_fall=1n)
.tran .1n 105n
.end"#;
        let p = simulate(deck);
        let at =
            |p: &Plot, name: &str, t: f64| values(p, name)[p.x.partition_point(|x| *x < t * 1e-9)];
        assert_eq!(at(&p, "v(oc)", 15.), 0.);
        assert!(at(&p, "v(oe)", 15.) > 0.55);
        assert_eq!(at(&p, "v(oc)", 17.), 1.);
        let p = simulate(&deck.replace("ap c p", "ap c q").replace("aq e q", "aq e p"));
        for t in [0., 20., 40.] {
            assert_eq!(at(&p, "v(oc)", t), 0.);
            assert_eq!(at(&p, "v(oe)", t), 1.);
        }
    }

    #[test]
    fn ngspice_47_real_gain_zero_delay_and_startup() {
        let p = simulate(
            r#"sampled
vin in 0 pulse(0 1 5n 1n 1n 10n 25n)
adc [in] [clk] adc
.model adc adc_bridge(in_low=.3 in_high=.7)
a0 clk null signal convert
.model convert d_to_real(zero=-1 one=1)
again signal staged amp
.model amp real_gain(gain=2 ic=.3 delay=0)
again2 signal staged amp
aout2 signal out2 monitor
aout staged out monitor
.model monitor real_to_v(gain=1.5 transition_time=2n)
r1 out 0 1k
.tran .2n 40n
.end"#,
        );
        let out = values(&p, "v(out)");
        let input = values(&p, "v(out2)");
        assert_eq!(&input[..4], &[-1.5, -1.5, -1.5, -1.]);
        for (i, v) in [
            (0, 0.9),
            (2, 0.9),
            (3, 0.6),
            (60, 2.714237490451001),
            (130, -2.875875395352738),
        ] {
            assert!((out[i] - v).abs() < 1e-10);
        }
    }
    #[test]
    fn ngspice_47_mixed_rc_crossings_and_override() {
        let deck = r#"real RC
v1 a 0 pulse(0 1 2u 1u 1u 10u 30u)
a1 [a] [d] digitize
.model digitize adc_bridge(in_low=.5 in_high=.5 rise_delay=20n fall_delay=10n)
a2 d null data rdriver
.model rdriver d_to_real(zero=0 one=1 delay=100n)
a3 data src convert
.model convert real_to_v(transition_time=500n)
r1 src v 1k
c1 v 0 3n
.tran 1u 30u
.end"#;
        let cases = [
            ("", 82, [5.365466674311305e-6, 1.6209844098642688e-5]),
            (
                ".options reltol=1e-4",
                115,
                [5.402977630659407e-6, 1.6280836569166256e-5],
            ),
        ];
        for (option, count, want) in cases {
            let p = simulate(&deck.replace(".tran", &format!("{option}\n.tran")));
            assert_eq!(p.x.len(), count);
            let crossings: Vec<_> = values(&p, "v(v)")
                .windows(2)
                .zip(p.x.windows(2))
                .filter_map(|(v, t)| {
                    if (v[0] < 0.5) == (v[1] < 0.5) {
                        return None;
                    }
                    Some(t[0] + (0.5 - v[0]) * (t[1] - t[0]) / (v[1] - v[0]))
                })
                .collect();
            assert_eq!(crossings.len(), 2);
            for (got, expected) in crossings.iter().zip(want) {
                assert!((got - expected).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn weak_bridge_slew_into_a_high_impedance_load() {
        let p = simulate(
            r#"initial
ap q pull
.model pull d_pullup
ab [out] [q] null br
.model br bidi_bridge(direction=0 t_rise=1n t_fall=3n)
r1 out 0 100k
.tran .1n 8n
.end"#,
        );
        // The pull-up and load form a 10k/100k divider once settled.
        let out = values(&p, "v(out)");
        assert!((out.last().unwrap() - 3.).abs() < 1e-10);
        assert!(out.windows(2).all(|s| s[1] >= s[0] - 1e-10));
        for corner in [1.0001e-9, 3.0003e-9] {
            assert!(p.x.iter().any(|t| (t - corner).abs() < 1e-18));
        }
    }

    #[test]
    fn explicit_bidirectional_bridge_loaded_outputs() {
        let deck = r#"Bidirectional pins
vin in 0 pulse(0 3.3 5n 1n 1n 15n 30n)
aa [in] [i] brin
.model brin adc_bridge(in_low=1 in_high=2)
ab [out] [i] null br
.model br bidi_bridge(direction=0 out_high=3.3 t_rise=2n t_fall=1n)
rl out 0 1k
ac %g[in] [q] null br2
.model br2 bidi_bridge(direction=1 in_low=1 in_high=2 rise_delay=2n fall_delay=3n)
ad [q] [sense] dac
.model dac dac_bridge(out_high=3.3 t_rise=1n t_fall=1n)
.tran .1n 40n
.end"#;
        for (load, high) in [("1k", 3.235294117647059), ("40", 0.8)] {
            let p = simulate(&deck.replace("rl out 0 1k", &format!("rl out 0 {load}")));
            let at = |name: &str, t: f64| values(&p, name)[p.x.partition_point(|x| *x < t * 1e-9)];
            // The ADC enters unknown and then high before the first
            // slew finishes. Both permanent corners must survive.
            for corner in [7.3501e-9, 8.6502e-9] {
                assert!(p.x.iter().any(|t| (t - corner).abs() < 1e-18));
            }
            assert!((at("v(out)", 12.) - high).abs() < 1e-7);
            assert!((at("v(sense)", 12.) - 3.3).abs() < 1e-7);
            assert!(at("v(out)", 25.).abs() < 1e-7);
        }
        let diff = deck
            .replace("ab [out]", "ab %gd[out ref]")
            .replace("rl out 0 1k", "rl out ref 1k\nvr ref 0 1");
        let p = simulate(&diff);
        assert!((values(&p, "v(out)").last().unwrap() - 4.235294117647059).abs() < 1e-7);
    }
    #[test]
    fn bidirectional_direction_pin_and_resistive_driver() {
        let p = simulate(
            r#"switched bridge
vctl c 0 pulse(0 1 5n 1n 1n 10n 25n)
vbus ext 0 3.3
rl out ext 1k
aa [c] [d] ad
.model ad adc_bridge(in_low=.5 in_high=.5)
ap io pull
.model pull d_pulldown
ab [out] [io] [d] br
.model br bidi_bridge(out_high=3.3 in_low=1 in_high=2)
as [io] [sense] da
.model da dac_bridge(out_high=3.3 t_rise=1n t_fall=1n)
.tran .1n 30n
.end"#,
        );
        let at = |name: &str, t: f64| values(&p, name)[p.x.partition_point(|x| *x < t * 1e-9)];
        for (t, v, q) in [(4., 3., 0.), (13., 3.3, 3.3), (25., 3., 0.)] {
            assert!((at("v(out)", t) - v).abs() < 1e-7);
            assert!((at("v(sense)", t) - q).abs() < 1e-7);
        }
    }

    #[test]
    fn invalid_event_models_fail() {
        for deck in [
            "bad bridge width
r1 in 0 1k
ab [in] [a b] null br
.model br bidi_bridge
.op",
            "mismatched bridge port type
r1 in 0 1k
ab %i[in] [a] null br
.model br bidi_bridge
.op",
            "nonmonotonic PWM
v1 in 0 1
ac in q clk
.model clk d_pwm(cntl_array=[1 0])
.op",
            "mismatched PWM
v1 in 0 1
ac in q clk
.model clk d_pwm(dc_array=[.1 .2 .3])
.op",
            "mismatched RAM
v1 in 0 1
ar [i j] [o] [a] w [s] ram
.model ram d_ram
.op",
            "mismatch
v1 in 0 1
ac in q clk
.model clk d_osc(cntl_array=[0 0])
.op",
            "lut
v1 in 0 1
a2 [in] out f
.model f d_lut
.op",
            "type clash
v1 in 0 1
a1 x in x model
.model model d_to_real
.op",
        ] {
            assert!(run(deck, &AtomicBool::new(false)).is_err());
        }
    }
}

#[cfg(test)]
mod event_queue_limits {
    use super::*;
    use crate::Limits;

    fn driver(limits: Limits) -> Driver {
        Driver {
            inv: false,
            node: 0,
            now: Dig::initial(),
            queue: VecDeque::new(),
            limits,
        }
    }
    /// Alternating values with one delay, so no event supersedes another.
    fn flood(d: &mut Driver, events: usize) -> Result<(), String> {
        for k in 1..=events {
            let s = if k % 2 == 1 { ONE } else { ZERO };
            d.post(k as f64, Dig { s, k: STRONG }, 1e9, false)?;
        }
        Ok(())
    }

    #[test]
    fn pending_transitions_are_capped_only_when_bounded() {
        let mut bounded = driver(Limits::Bounded);
        flood(&mut bounded, 8192).unwrap();
        assert_eq!(bounded.queue.len(), 8192);
        let error = flood(&mut driver(Limits::Bounded), 8193).unwrap_err();
        assert!(error.contains("8192"), "{error}");
        let mut open = driver(Limits::Unbounded);
        flood(&mut open, 50_000).unwrap();
        assert_eq!(open.queue.len(), 50_000);
    }

    #[test]
    fn unbounded_events_still_reject_invalid_times() {
        let mut open = driver(Limits::Unbounded);
        let high = Dig { s: ONE, k: STRONG };
        assert!(open.post(1., high, f64::NAN, false).is_err());
        assert!(open.post(1., high, 0., false).is_err());
        assert!(open.post(1., high, f64::INFINITY, false).is_err());
    }
}
