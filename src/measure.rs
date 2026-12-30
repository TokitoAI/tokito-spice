//! `.meas` / `.measure` post-processing of finished `.tran`, `.ac` and `.dc` analyses.
//!
//! The statements follow ngspice's `measure.c` / `com_measure2.c`, including their sampling
//! rules (no resampling: crossings and `at=` values are linear interpolations between
//! stored points, `min`/`max` pick stored points, `avg` and `rms`/`integ` integrate the
//! stored points with the same trapezoid / Simpson mix). Supported forms:
//!
//! ```text
//! .meas <tran|ac|dc|sp> name trig <vec> [val=v] [td=t] [cross|rise|fall=n|last] [at=x]
//!                           targ <vec> [val=v] [td=t] [cross|rise|fall=n|last] [at=x]
//! .meas <an> name when <vec>=<value|vec> [td=] [from=] [to=] [cross|rise|fall=n|last]
//! .meas <an> name find <vec> when <vec>=<value|vec> [td=] [from=] [to=] [cross|rise|fall=n|last]
//! .meas <an> name find <vec> at=x
//! .meas <an> name {avg|min|max|min_at|max_at|pp|rms|integ} <vec> [from=] [to=]
//! .meas <an> name param='expression'      (also `expr=`)
//! ```
//!
//! `delay` is a synonym of `trig`. Vectors are the saved `v(..)`, `i(..)` and `@dev[..]`
//! traces of the analysis (vectors named by a measurement are added to a non-empty `.save`);
//! `par('expr')` builds a vector from an expression over saved vectors (`.tran` and `.dc`).
//! In `.ac` plots `vm() vp() vr() vi() vdb()` select magnitude, phase, real part, imaginary
//! part or dB, and a plain `v()` or `i()` is the real part, as in ngspice. `vp()` is in
//! radians like ngspice's measurements (the plotted phase traces are in degrees).
//! `.sp` plots work the same way on their magnitude / phase trace pairs, so `vdb(s_2_1)`
//! or `vm(y_1_1)` select the S, Y and Z parameters and `vm(out)` a probed node.
//!
//! Results of one analysis become one single-point [`Plot`] named `Measurements · <an>`.
//! Units: times / frequencies / sweep values carry the axis unit, vector statistics the
//! unit of the vector (`rad` for `vp`, `dB` for `vdb`), `integ` the product, and `param`
//! results (and `par()` vectors) take the common unit of their operands when these are only
//! added, subtracted or scaled by constants, and are otherwise dimensionless.
//!
//! Deliberate differences from ngspice, all of them refusals instead of invented numbers:
//! a numerical event outside the data (no such crossing, `at=` beyond the sweep, a window
//! without samples, a `param` that reads such a result) is reported as
//! `Warning: .meas <an> <name> failed: ...` in the run report, as ngspice prints `failed`;
//! the statement gets no trace and the other measurements and all waveforms are kept.
//! `min`/`max`/`avg` over a window without samples fail instead of reporting 0. Faults
//! still fail the whole run: bad syntax, unknown vectors or names, `deriv`/`err*`,
//! non-finite results and budget or cancellation errors. A `.meas` without a matching
//! analysis is an error; `td` is accepted but, as in ngspice, only used by `trig`, `targ`
//! and `when`.
use crate::{expr, expr::Numbers, Budget, Circuit, Plot, Trace};
use std::collections::{HashMap, HashSet};

pub(crate) const MAX_MEASURES: usize = 1024;
const UNSET: f64 = 1e99;
const LAST: i32 = -2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Tran,
    Ac,
    Dc,
    Sp,
}

impl Kind {
    fn parse(s: &str) -> Option<Kind> {
        match s {
            "tran" => Some(Kind::Tran),
            "ac" => Some(Kind::Ac),
            "dc" => Some(Kind::Dc),
            "sp" => Some(Kind::Sp),
            _ => None,
        }
    }
    fn name(self) -> &'static str {
        match self {
            Kind::Tran => "tran",
            Kind::Ac => "ac",
            Kind::Dc => "dc",
            Kind::Sp => "sp",
        }
    }
    /// Plots that store each complex vector as a magnitude and a `phase(..)` trace.
    fn complex(self) -> bool {
        matches!(self, Kind::Ac | Kind::Sp)
    }
}

/// A statement that produced no number. `Range` is a numerical event outside the data; it
/// is reported as a warning and the run goes on. `Hard` is a fault that fails the run.
#[derive(Debug)]
enum Failure {
    Range(String),
    Hard(String),
}

impl From<String> for Failure {
    fn from(e: String) -> Self {
        Failure::Hard(e)
    }
}

impl From<&str> for Failure {
    fn from(e: &str) -> Self {
        Failure::Hard(e.into())
    }
}

impl Failure {
    fn out_of_interval() -> Self {
        Failure::Range("out of interval".into())
    }
    fn context(self, prefix: &str) -> Self {
        match self {
            Failure::Range(e) => Failure::Range(format!("{prefix}: {e}")),
            Failure::Hard(e) => Failure::Hard(format!("{prefix}: {e}")),
        }
    }
    fn message(self) -> String {
        match self {
            Failure::Range(e) | Failure::Hard(e) => e,
        }
    }
}

/// One trig / targ / when / find / statistic clause (ngspice's `struct measure`).
#[derive(Debug, Clone)]
struct M {
    vec: Option<String>,
    /// Right-hand vector of `when a=b`.
    vec2: Option<String>,
    /// `vm vp vr vi vdb` selector character of an AC vector (0 = none).
    ty: u8,
    rise: i32,
    fall: i32,
    cross: i32,
    val: f64,
    td: f64,
    from: f64,
    to: f64,
    at: f64,
}

impl M {
    fn new(kind: Kind, val: f64) -> M {
        M {
            vec: None,
            vec2: None,
            ty: 0,
            rise: -1,
            fall: -1,
            cross: -1,
            val,
            td: 0.0,
            from: if kind == Kind::Dc { -UNSET } else { 0.0 },
            to: if kind == Kind::Dc { UNSET } else { 0.0 },
            at: UNSET,
        }
    }
    fn no_event(&self) -> bool {
        self.rise == -1 && self.fall == -1 && self.cross == -1 && self.at == UNSET
    }
}

#[derive(Debug, Clone)]
enum Op {
    Delay(Box<(M, M)>),
    Find(M, Option<M>),
    When(M),
    Integ(M),
    Rms(M),
    Avg(M),
    Min(M),
    Max(M),
    MinAt(M),
    MaxAt(M),
    Pp(M),
    Param(String),
}

#[derive(Debug, Clone)]
pub(crate) struct Spec {
    pub(crate) kind: Kind,
    pub(crate) name: String,
    op: Op,
}

// ---------------------------------------------------------------------------------------
// Numbers: ngspice's ft_numparse (clause values) and INPevaluate2 (`when a=<number>`)
// ---------------------------------------------------------------------------------------

fn decimal(b: &[u8], mut i: usize) -> Option<(f64, usize)> {
    let mut sign = 1.0;
    match b.get(i) {
        Some(b'+') => i += 1,
        Some(b'-') => {
            i += 1;
            sign = -1.0
        }
        _ => {}
    }
    let c = *b.get(i)?;
    if !(c.is_ascii_digit() || c == b'.' && b.get(i + 1).is_some_and(u8::is_ascii_digit)) {
        return None;
    }
    let mut val = 0.0;
    while let Some(d) = b.get(i).filter(|d| d.is_ascii_digit()) {
        val = val * 10.0 + f64::from(d - b'0');
        i += 1;
    }
    if b.get(i) == Some(&b'.') {
        i += 1;
        let start = i;
        let mut numerator = 0.0;
        while let Some(d) = b.get(i).filter(|d| d.is_ascii_digit()) {
            numerator = numerator * 10.0 + f64::from(d - b'0');
            i += 1;
        }
        val += numerator * 10f64.powf(-((i - start) as f64));
    }
    Some((sign * val, i))
}

/// Number with an optional SPICE scale factor; anything after it is ignored.
fn ft_numparse(s: &str) -> Option<f64> {
    let b = s.as_bytes();
    let (mut mant, i) = decimal(b, 0)?;
    let mut expo = 0.0;
    match b.get(i).map(u8::to_ascii_lowercase) {
        Some(b'e') => {
            if let Some((e, _)) = decimal(b, i + 1) {
                expo = e;
            }
        }
        Some(b't') => expo = 12.0,
        Some(b'g') => expo = 9.0,
        Some(b'k') => expo = 3.0,
        Some(b'u') => expo = -6.0,
        Some(b'n') => expo = -9.0,
        Some(b'p') => expo = -12.0,
        Some(b'f') => expo = -15.0,
        Some(b'a') => expo = -18.0,
        Some(b'm') => {
            let at = |k: usize| b.get(i + k).map(u8::to_ascii_lowercase);
            if at(1) == Some(b'e') && at(2) == Some(b'g') {
                expo = 6.0;
            } else if at(1) == Some(b'i') && at(2) == Some(b'l') {
                expo = -6.0;
                mant *= 25.4;
            } else {
                expo = -3.0;
            }
        }
        _ => {}
    }
    let v = mant * if expo == 0.0 { 1.0 } else { 10f64.powf(expo) };
    v.is_finite().then_some(v)
}

/// `INPevaluate2` without gobbling: the value and the unread rest of the token.
fn inp_evaluate2(s: &str) -> Option<(f64, &str)> {
    let b = s.as_bytes();
    let mut i = 0;
    let mut sign = 1.0;
    match b.first() {
        Some(b'+') => i += 1,
        Some(b'-') => {
            i += 1;
            sign = -1.0
        }
        _ => {}
    }
    if !b.get(i).is_some_and(|c| c.is_ascii_digit() || *c == b'.') {
        return None;
    }
    let mut mantis = 0.0;
    let (mut expo1, mut expo2, mut expsgn) = (0i32, 0i32, 1i32);
    while let Some(d) = b.get(i).filter(|d| d.is_ascii_digit()) {
        mantis = 10.0 * mantis + f64::from(d - b'0');
        i += 1;
    }
    if i >= b.len() || b[i] == b':' {
        return Some((mantis * sign, &s[i..]));
    }
    if b[i] == b'.' {
        i += 1;
        if i >= b.len() {
            return Some((mantis * sign, &s[i..]));
        }
        while let Some(d) = b.get(i).filter(|d| d.is_ascii_digit()) {
            mantis = 10.0 * mantis + f64::from(d - b'0');
            expo1 -= 1;
            i += 1;
        }
    }
    if matches!(b.get(i), Some(b'e' | b'E' | b'd' | b'D')) {
        i += 1;
        match b.get(i) {
            Some(b'+') => i += 1,
            Some(b'-') => {
                i += 1;
                expsgn = -1
            }
            _ => {}
        }
        while let Some(d) = b.get(i).filter(|d| d.is_ascii_digit()) {
            expo2 = expo2.saturating_mul(10).saturating_add(i32::from(d - b'0'));
            i += 1;
        }
    }
    match b.get(i).map(u8::to_ascii_lowercase) {
        Some(b't') => {
            expo1 += 12;
            i += 1
        }
        Some(b'g') => {
            expo1 += 9;
            i += 1
        }
        Some(b'k') => {
            expo1 += 3;
            i += 1
        }
        Some(b'u') => {
            expo1 -= 6;
            i += 1
        }
        Some(b'n') => {
            expo1 -= 9;
            i += 1
        }
        Some(b'p') => {
            expo1 -= 12;
            i += 1
        }
        Some(b'f') => {
            expo1 -= 15;
            i += 1
        }
        Some(b'a') => {
            expo1 -= 18;
            i += 1
        }
        Some(b'm') => {
            let at = |k: usize| b.get(i + k).map(u8::to_ascii_lowercase);
            if at(1) == Some(b'e') && at(2) == Some(b'g') {
                expo1 += 6;
                i += 3;
            } else if at(1) == Some(b'i') && at(2) == Some(b'l') {
                expo1 -= 6;
                mantis *= 25.4;
                i += 3;
            } else {
                expo1 -= 3;
                i += 1;
            }
        }
        _ => {}
    }
    let v = sign * mantis * 10f64.powf(f64::from(expo1 + expsgn * expo2));
    v.is_finite().then_some((v, &s[i..]))
}

fn almost_equal_ulps(a: f64, b: f64, max_ulps: i64) -> bool {
    if a == b {
        return true;
    }
    let ordered = |x: f64| {
        let i = x.to_bits() as i64;
        if i < 0 {
            i64::MIN.wrapping_sub(i)
        } else {
            i
        }
    };
    ordered(a).wrapping_sub(ordered(b)).unsigned_abs() <= max_ulps as u64
}

// ---------------------------------------------------------------------------------------
// Statement parsing
// ---------------------------------------------------------------------------------------

fn eq_ic(a: &str, b: &str) -> bool {
    a.eq_ignore_ascii_case(b)
}

fn unquote(s: &str) -> &str {
    let b = s.as_bytes();
    if b.len() >= 2 && matches!(b[0], b'\'' | b'"') && b[b.len() - 1] == b[0] {
        &s[1..s.len() - 1]
    } else {
        s
    }
}

/// Whitespace-separated words; `(..)`, `{..}` and `'..'` stay whole and `name=` joins its value.
fn words(text: &str) -> Result<Vec<String>, String> {
    let mut raw: Vec<String> = Vec::new();
    let mut cur = String::new();
    let (mut depth, mut quoted) = (0i32, false);
    for c in text.chars() {
        if quoted {
            cur.push(c);
            quoted = c != '\'';
            continue;
        }
        match c {
            '\'' => {
                quoted = true;
                cur.push(c)
            }
            '(' | '{' => {
                depth += 1;
                cur.push(c)
            }
            ')' | '}' => {
                depth -= 1;
                if depth < 0 {
                    return Err(format!("unbalanced `{c}`"));
                }
                cur.push(c)
            }
            c if c.is_ascii_whitespace() && depth == 0 => {
                if !cur.is_empty() {
                    raw.push(std::mem::take(&mut cur))
                }
            }
            c => cur.push(c),
        }
    }
    if quoted || depth != 0 {
        return Err("unbalanced quote or parenthesis".into());
    }
    if !cur.is_empty() {
        raw.push(cur);
    }
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        let mut w = raw[i].clone();
        if w == "=" || (w.starts_with('=') && !w.starts_with("==")) {
            let prev = out.pop().ok_or("`=` must follow a name")?;
            w = format!("{prev}{w}");
        }
        while w.ends_with('=') {
            i += 1;
            w.push_str(raw.get(i).ok_or("`=` must be followed by a value")?);
        }
        out.push(w);
        i += 1;
    }
    Ok(out)
}

/// The two halves of `name=value` split like `strtok(word, "=")`.
fn split_assign(w: &str) -> (&str, Option<&str>) {
    let mut it = w.split('=').filter(|s| !s.is_empty());
    (it.next().unwrap_or(""), it.next())
}

fn is_vector_ref(s: &str) -> bool {
    let Some(open) = s.find('(') else {
        return false;
    };
    s.ends_with(')')
        && open > 0
        && s[..open]
            .bytes()
            .all(|c| c.is_ascii_alphabetic() || c == b'_')
        && {
            let mut depth = 0i32;
            let mut quoted = false;
            let mut closes_early = false;
            for (i, c) in s.char_indices() {
                match c {
                    '\'' => quoted = !quoted,
                    '(' if !quoted => depth += 1,
                    ')' if !quoted => {
                        depth -= 1;
                        if depth == 0 && i + 1 < s.len() {
                            closes_early = true;
                        }
                    }
                    _ => {}
                }
            }
            depth == 0 && !closes_early
        }
}

fn has_arith(s: &str) -> bool {
    let s = s.strip_prefix(['+', '-']).unwrap_or(s);
    s.chars().any(|c| "*/<>?:|&^!%\\".contains(c))
}

/// AC selectors: `vm(out)` is vector `v(out)` with selector `m`.
fn correct(m: &mut M) {
    let Some(v) = &m.vec else { return };
    let b = v.as_bytes();
    if b.first() != Some(&b'v') || !v.contains('(') {
        return;
    }
    if b.get(1) != Some(&b'(') {
        m.ty = b[1];
        let open = v.find('(').unwrap_or(0);
        m.vec = Some(format!("v{}", &v[open..]));
    }
}

fn set_vec(m: &mut M, w: &str, kind: Kind) {
    m.vec = Some(unquote(w).to_string());
    if kind.complex() {
        correct(m);
    }
}

/// Standard clause parameters (`measure_parse_stdParams`).
fn std_params(ws: &[String], m: &mut M, kind: Kind) -> Result<(), String> {
    let mut count = 0;
    let mut last = "";
    for w in ws {
        let (name, value) = split_assign(w);
        last = name;
        let Some(value) = value else {
            if eq_ic(name, "last") {
                m.cross = LAST;
                m.rise = -1;
                m.fall = -1;
                count += 1;
                continue;
            }
            return Err("bad syntax. equal sign missing ?".into());
        };
        let x = if eq_ic(value, "last") {
            f64::from(LAST)
        } else {
            ft_numparse(value).ok_or_else(|| {
                format!("bad syntax, cannot evaluate right hand side of {name}={value}")
            })?
        };
        let count_of = (x + 0.5).floor() as i32;
        match name.to_ascii_lowercase().as_str() {
            "rise" => {
                m.rise = count_of;
                m.fall = -1;
                m.cross = -1;
            }
            "fall" => {
                m.fall = count_of;
                m.rise = -1;
                m.cross = -1;
            }
            "cross" => {
                m.cross = count_of;
                m.rise = -1;
                m.fall = -1;
            }
            "val" => m.val = x,
            "td" => m.td = x,
            "from" => m.from = x,
            "to" => m.to = x,
            "at" => m.at = x,
            _ => return Err(format!("no such parameter as '{name}'")),
        }
        count += 1;
    }
    if count == 0 {
        return Err(format!("bad syntax of {last}"));
    }
    if kind == Kind::Dc && m.to < m.from {
        std::mem::swap(&mut m.from, &mut m.to);
    }
    Ok(())
}

/// `trig` / `targ` clause and the argument of single-vector statistics.
fn trig_targ(ws: &[String], kind: Kind, what: &str) -> Result<M, String> {
    let mut m = M::new(kind, 0.0);
    let mut pcnt = 0;
    let at = |w: &str| w.len() >= 2 && eq_ic(&w[..2], "at");
    let mut i = 0;
    while i < ws.len() {
        let w = &ws[i];
        if pcnt == 0 && !at(w) {
            set_vec(&mut m, w, kind);
        } else if at(w) {
            std_params(&ws[i..], &mut m, kind)?;
            // ngspice keeps walking the (already consumed) words; they no longer carry a
            // value and fail, so extra clauses after an `at=` are rejected the same way.
            if i + 1 < ws.len() {
                return Err("bad syntax. equal sign missing ?".into());
            }
        } else {
            std_params(&ws[i..], &mut m, kind)?;
            break;
        }
        i += 1;
        pcnt += 1;
    }
    if pcnt == 0 {
        return Err(format!("bad syntax of '{what}'"));
    }
    Ok(m)
}

/// `<vec>=<value|vec> [standard parameters]`.
fn parse_when(ws: &[String], kind: Kind) -> Result<M, String> {
    let mut m = M::new(kind, UNSET);
    let Some(first) = ws.first() else {
        return Err("bad syntax".into());
    };
    let (lhs, rhs) = split_assign(first);
    let rhs = rhs.ok_or("bad syntax")?;
    set_vec(&mut m, lhs, kind);
    if is_vector_ref(rhs) {
        m.vec2 = Some(rhs.to_string());
    } else {
        if has_arith(rhs) {
            return Err(format!("Expressions like {rhs} are not supported."));
        }
        match inp_evaluate2(rhs) {
            Some((v, rest)) if rest.is_empty() || (rest.len() == 1 && "avfc".contains(rest)) => {
                m.val = v
            }
            _ => return Err(format!("Cannot evaluate {rhs} ")),
        }
    }
    if ws.len() > 1 {
        std_params(&ws[1..], &mut m, kind)?;
    }
    Ok(m)
}

fn last_word(ws: &[String], key: &str) -> Option<usize> {
    ws.iter().rposition(|w| eq_ic(w, key))
}

impl Spec {
    /// Parses one expanded `.meas` card (lower case, `name=value` already joined).
    pub(crate) fn parse(text: &str) -> Result<Spec, String> {
        let ws = words(text)?;
        let ws = ws.get(1..).unwrap_or(&[]);
        if ws.len() < 3 {
            return Err("expected `.meas <tran|ac|dc|sp> <name> <function> ...`".into());
        }
        let analysis = unquote(&ws[0]).to_ascii_lowercase();
        let kind = Kind::parse(&analysis).ok_or_else(|| {
            format!("unrecognized analysis type '{analysis}' (use tran, ac, dc or sp)")
        })?;
        let name = unquote(&ws[1]).to_ascii_lowercase();
        if name.is_empty()
            || name.contains(['=', '(', ')', ',', '\'', '{', '}'])
            || name.starts_with(|c: char| c.is_ascii_digit())
        {
            return Err(format!("`{name}` is not a valid result name"));
        }
        let function = unquote(&ws[2]);
        let rest = &ws[3..];
        let lower = function.to_ascii_lowercase();
        let err = |part: &str, e: String| format!("{name} {lower}({part}): {e}");
        let op = if lower.starts_with("param") || lower.starts_with("expr") {
            if !rest.is_empty() {
                return Err("unexpected text after the parameter expression".into());
            }
            let (_, value) = function
                .split_once('=')
                .ok_or("expected `param='expression'`")?;
            let closer = match value.as_bytes().first() {
                Some(b'\'') => Some('\''),
                Some(b'{') => Some('}'),
                _ => None,
            };
            let body = match closer {
                Some(c) if value.len() >= 2 && value.ends_with(c) => &value[1..value.len() - 1],
                Some(_) => return Err("unbalanced quote in the parameter expression".into()),
                None => value,
            };
            if body.trim().is_empty() {
                return Err("empty parameter expression".into());
            }
            if closer.is_none() && crate::parse_number(value).is_some() {
                // ngspice reports `failed` for a bare literal; there is nothing to evaluate.
                return Err("Bad value: write param='expression'".into());
            }
            Op::Param(body.trim().to_string())
        } else {
            match lower.as_str() {
                "delay" | "trig" | "targ" => {
                    let t = last_word(rest, "targ")
                        .ok_or_else(|| err("TARG", "bad syntax of 'targ'".into()))?;
                    let trig = trig_targ(&rest[..t], kind, "trig").map_err(|e| err("TRIG", e))?;
                    if trig.no_event() {
                        return Err(err("TRIG", "at, rise, fall or cross must be given".into()));
                    }
                    let mut targ =
                        trig_targ(&rest[t + 1..], kind, "targ").map_err(|e| err("TARG", e))?;
                    if targ.no_event() {
                        return Err(err("TARG", "at, rise, fall or cross must be given".into()));
                    }
                    let mut trig = trig;
                    if trig.from != 0.0 && targ.from == 0.0 {
                        targ.from = trig.from;
                    } else if targ.from != 0.0 && trig.from == 0.0 {
                        trig.from = targ.from;
                    }
                    Op::Delay(Box::new((trig, targ)))
                }
                "find" => {
                    let when = last_word(rest, "when");
                    let head = &rest[..when.unwrap_or(rest.len())];
                    let mut m = M::new(kind, UNSET);
                    for (i, w) in head.iter().enumerate() {
                        match i {
                            0 => set_vec(&mut m, w, kind),
                            1 => {
                                let (n, v) = split_assign(w);
                                let v = v.filter(|_| eq_ic(n, "at"));
                                m.at = v
                                    .and_then(ft_numparse)
                                    .ok_or_else(|| err("WHEN", "bad syntax of WHEN".into()))?;
                            }
                            _ => {
                                std_params(&head[i..], &mut m, kind).map_err(|e| err("FIND", e))?;
                                if i + 1 < head.len() {
                                    // ngspice re-reads the words it already consumed and fails.
                                    return Err(err(
                                        "FIND",
                                        "bad syntax. equal sign missing ?".into(),
                                    ));
                                }
                                break;
                            }
                        }
                    }
                    if m.vec.is_none() {
                        return Err(err("FIND", "bad syntax of FIND".into()));
                    }
                    if m.at == UNSET {
                        let when = when.ok_or_else(|| err("WHEN", "bad syntax of WHEN".into()))?;
                        let w = parse_when(&rest[when + 1..], kind).map_err(|e| err("WHEN", e))?;
                        Op::Find(m, Some(w))
                    } else {
                        Op::Find(m, None)
                    }
                }
                "when" => Op::When(parse_when(rest, kind).map_err(|e| err("WHEN", e))?),
                "avg" | "min" | "max" | "min_at" | "max_at" | "pp" | "rms" | "integ" => {
                    let m = trig_targ(rest, kind, "trig").map_err(|e| err("TRIG", e))?;
                    match lower.as_str() {
                        "avg" => Op::Avg(m),
                        "min" => Op::Min(m),
                        "max" => Op::Max(m),
                        "min_at" => Op::MinAt(m),
                        "max_at" => Op::MaxAt(m),
                        "pp" => Op::Pp(m),
                        "rms" => Op::Rms(m),
                        _ => Op::Integ(m),
                    }
                }
                "deriv" | "err" | "err1" | "err2" | "err3" => {
                    return Err(format!("function '{lower}' currently not supported"))
                }
                _ => return Err(format!("no such function as '{function}'")),
            }
        };
        Ok(Spec { kind, name, op })
    }

    fn param(&self) -> Option<&str> {
        match &self.op {
            Op::Param(e) => Some(e),
            _ => None,
        }
    }

    /// Saved-vector names (`v(..)`, `i(..)`) a statement reads.
    pub(crate) fn vectors(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut add = |m: &M| {
            for v in [&m.vec, &m.vec2].into_iter().flatten() {
                collect_refs(v, &mut out);
            }
        };
        match &self.op {
            Op::Delay(b) => {
                add(&b.0);
                add(&b.1)
            }
            Op::Find(a, b) => {
                add(a);
                if let Some(b) = b {
                    add(b)
                }
            }
            Op::When(m)
            | Op::Integ(m)
            | Op::Rms(m)
            | Op::Avg(m)
            | Op::Min(m)
            | Op::Max(m)
            | Op::MinAt(m)
            | Op::MaxAt(m)
            | Op::Pp(m) => add(m),
            Op::Param(_) => {}
        }
        out
    }
}

/// `v(a)`, `i(v1)` and the references inside `par('..')`.
fn collect_refs(v: &str, out: &mut Vec<String>) {
    let names = match par_body(v) {
        // Finding references never rejects text; evaluation applies the caller's policy.
        Some(e) => {
            expr::free_names(e, Numbers::Source, crate::Limits::Unbounded).unwrap_or_default()
        }
        None => vec![v.to_string()],
    };
    for n in names {
        if (n.starts_with("v(") || n.starts_with("i(")) && !out.contains(&n) {
            out.push(n);
        }
    }
}

fn par_body(v: &str) -> Option<&str> {
    let inner = v.strip_prefix("par(")?.strip_suffix(')')?;
    Some(unquote(inner.trim()).trim_matches(['{', '}']))
}

// ---------------------------------------------------------------------------------------
// Data
// ---------------------------------------------------------------------------------------

struct Series {
    v: Vec<f64>,
    unit: String,
}

struct Data {
    limits: crate::Limits,
    kind: Kind,
    xunit: String,
    x: Vec<f64>,
    vecs: HashMap<String, (Vec<f64>, String)>,
}

impl Data {
    fn new(kind: Kind, batch: &[Plot], limits: crate::Limits) -> Result<Data, String> {
        let first = batch.first().ok_or("no analysis results to measure")?;
        let mut d = Data {
            limits,
            kind,
            xunit: first.axis.clone(),
            x: Vec::new(),
            vecs: HashMap::new(),
        };
        // Nested `.dc` sweeps are one table in ngspice: the inner sweep repeats per outer value.
        for p in batch {
            d.x.extend_from_slice(&p.x);
            for t in &p.traces {
                let e = d
                    .vecs
                    .entry(t.name.clone())
                    .or_insert_with(|| (Vec::new(), t.unit.clone()));
                e.0.extend_from_slice(&t.values);
            }
        }
        Ok(d)
    }

    fn is_scale(&self, name: &str) -> bool {
        match self.kind {
            Kind::Tran => name == "time",
            Kind::Ac | Kind::Sp => name == "frequency",
            Kind::Dc => matches!(name, "v-sweep" | "i-sweep" | "temp-sweep" | "res-sweep"),
        }
    }

    fn canonical(&self, name: &str) -> Option<String> {
        if self.vecs.contains_key(name) {
            return Some(name.to_string());
        }
        let node = format!("v({name})");
        if self.vecs.contains_key(&node) {
            return Some(node);
        }
        // `.sp` S, Y and Z parameters are stored as `s_2_1`; `vdb(s_2_1)` reads `v(s_2_1)`.
        if self.kind == Kind::Sp {
            let bare = name.strip_prefix("v(").and_then(|n| n.strip_suffix(')'));
            if let Some(bare) = bare.filter(|n| self.vecs.contains_key(*n)) {
                return Some(bare.to_string());
            }
        }
        if let Some(dev) = name.strip_suffix("#branch") {
            let cur = format!("i({dev})");
            if self.vecs.contains_key(&cur) {
                return Some(cur);
            }
        }
        None
    }

    fn exists(&self, name: &str) -> bool {
        self.is_scale(name) || par_body(name).is_some() || self.canonical(name).is_some()
    }

    /// Vector values as ngspice reads them: real data, or for `.ac` the part chosen by `ty`.
    fn series(&self, name: &str, ty: u8) -> Result<Series, String> {
        if self.is_scale(name) {
            return Ok(Series {
                v: self.x.clone(),
                unit: self.xunit.clone(),
            });
        }
        if let Some(body) = par_body(name) {
            return self.par(body);
        }
        let key = self
            .canonical(name)
            .ok_or_else(|| format!("no such vector as '{name}'"))?;
        let (mag, unit) = &self.vecs[&key];
        if !self.kind.complex() {
            return Ok(Series {
                v: mag.clone(),
                unit: unit.clone(),
            });
        }
        let (phase, _) = self
            .vecs
            .get(&format!("phase({key})"))
            .ok_or_else(|| format!("no phase data for '{key}'"))?;
        let (v, unit): (Vec<f64>, &str) = match ty.to_ascii_lowercase() {
            b'm' => (mag.clone(), unit),
            b'p' => (phase.iter().map(|p| p.to_radians()).collect(), "rad"),
            b'd' => (mag.iter().map(|m| 20.0 * m.log10()).collect(), "dB"),
            b'i' => (
                mag.iter()
                    .zip(phase)
                    .map(|(m, p)| m * p.to_radians().sin())
                    .collect(),
                unit,
            ),
            _ => (
                mag.iter()
                    .zip(phase)
                    .map(|(m, p)| m * p.to_radians().cos())
                    .collect(),
                unit,
            ),
        };
        Ok(Series {
            v,
            unit: unit.to_string(),
        })
    }

    /// `par('expression')`: the expression evaluated at every stored point.
    fn par(&self, body: &str) -> Result<Series, String> {
        if self.kind.complex() {
            return Err("par() is not supported in AC and SP measurements".into());
        }
        let names = expr::free_names(body, Numbers::Source, self.limits)?;
        let mut cols: HashMap<String, Vec<f64>> = HashMap::new();
        for n in &names {
            if n.starts_with("v(") || n.starts_with("i(") {
                cols.insert(n.clone(), self.series(n, 0)?.v);
            } else if self.is_scale(n) || n == "time" {
                cols.insert(n.clone(), self.x.clone());
            } else if !matches!(n.as_str(), "pi" | "e") {
                return Err(format!("par(): unknown name '{n}'"));
            }
        }
        let mut v = Vec::with_capacity(self.x.len());
        for k in 0..self.x.len() {
            v.push(expr::eval_with(body, self.limits, |n| {
                cols.get(n).map(|c| c[k])
            })?);
        }
        let unit = infer_unit(body, Numbers::Source, |r| {
            self.series(r, 0).ok().map(|s| s.unit)
        });
        Ok(Series { v, unit })
    }
}

/// Unit of an expression whose operands are named quantities: the common unit when the
/// operands are combined only by `+ -` (or scaled by constants), empty when it is unknown.
fn infer_unit(body: &str, kind: Numbers, unit_of: impl Fn(&str) -> Option<String>) -> String {
    let b = body.as_bytes();
    let mut units: Vec<String> = Vec::new();
    let mut operands = 0;
    let mut multiplicative = false;
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_digit() || (c == b'.' && b.get(i + 1).is_some_and(u8::is_ascii_digit)) {
            (_, i) = expr::literal_end(b, i, kind);
        } else if c.is_ascii_alphabetic() || c == b'_' {
            let mut end = i;
            while end < b.len() && (b[end].is_ascii_alphanumeric() || matches!(b[end], b'_' | b'.'))
            {
                end += 1;
            }
            let word = &body[i..end];
            let mut close = end;
            if matches!(word, "v" | "i") && b.get(end) == Some(&b'(') {
                match body[end..].find(')') {
                    Some(k) => close = end + k + 1,
                    None => return String::new(),
                }
            } else if b.get(end) == Some(&b'(') {
                return String::new();
            }
            let text = &body[i..close];
            if !matches!(text, "pi" | "e") {
                match unit_of(text) {
                    Some(u) => units.push(u),
                    None => return String::new(),
                }
                operands += 1;
            }
            i = close;
        } else {
            match c {
                b'*' | b'/' => multiplicative = true,
                b'^' | b'%' | b'\\' | b'?' | b':' | b'<' | b'>' | b'=' | b'!' | b'&' | b'|' => {
                    return String::new()
                }
                _ => {}
            }
            i += 1;
        }
    }
    if operands == 0 || (multiplicative && operands > 1) {
        return String::new();
    }
    if units.iter().all(|u| *u == units[0]) {
        units[0].clone()
    } else {
        String::new()
    }
}

// ---------------------------------------------------------------------------------------
// Algorithms (ports of com_measure2.c)
// ---------------------------------------------------------------------------------------

#[derive(PartialEq, Clone, Copy)]
enum Side {
    Above,
    Below,
}

// Scan one sample at a time so autostop and post-processing use the
// same interpolation, edge counting and TD/window boundary rules.
#[derive(Default)]
struct Crossing {
    previous: Option<(f64, f64, f64)>,
    side: Option<Side>,
    rises: i32,
    falls: i32,
    crosses: i32,
    time: Option<f64>,
}

impl Crossing {
    fn sample(&mut self, m: &M, kind: Kind, x: f64, y: f64, threshold: Option<f64>) -> bool {
        if (kind == Kind::Tran && x < m.td)
            || (kind.complex() && x < 0.)
            || x < m.from
            || ((kind == Kind::Dc || m.to != 0.) && x > m.to)
        {
            return false;
        }
        let target = threshold.unwrap_or(m.val);
        let Some((px, py, pt)) = self.previous.replace((x, y, target)) else {
            return false;
        };
        if self.side.is_none() || (kind == Kind::Dc && m.td == x) {
            self.crosses = 0;
            self.side = Some(if y < target {
                if py >= pt {
                    self.falls = 1;
                    self.crosses = 1;
                }
                Side::Below
            } else {
                if py < pt {
                    self.rises = 1;
                    self.crosses = 1;
                }
                Side::Above
            });
            return false;
        }
        let pending = match self.side {
            Some(Side::Below) if y >= target => {
                self.side = Some(Side::Above);
                self.crosses += 1;
                self.rises += 1;
                m.fall != LAST
            }
            Some(Side::Above) if y <= target => {
                self.side = Some(Side::Below);
                self.crosses += 1;
                self.falls += 1;
                m.rise != LAST
            }
            _ => false,
        };
        let done = self.crosses == m.cross
            || self.rises == m.rise
            || self.falls == m.fall
            || (pending && m.cross == -1 && m.rise == -1 && m.fall == -1);
        if done || (pending && [m.cross, m.rise, m.fall].contains(&LAST)) {
            let change = if threshold.is_some() {
                y - py - target + pt
            } else {
                y - py
            };
            self.time = Some(px + (pt - py) * (x - px) / change);
        }
        done
    }
}

fn when(m: &mut M, kind: Kind, x: &[f64], v: &[f64], v2: Option<&[f64]>) -> f64 {
    let mut state = Crossing::default();
    if kind == Kind::Dc && !x.is_empty() {
        m.td = x[0];
    }
    for (i, (&sv, &value)) in x.iter().zip(v).enumerate() {
        if state.sample(m, kind, sv, value, v2.map(|v| v[i])) {
            break;
        }
    }
    state.time.unwrap_or(f64::NAN)
}

/// Track the first instant at which every event can be measured. LAST
/// counts as fulfilled on its first occurrence. Post-processing still
/// selects the last occurrence before the other events complete.
#[derive(Default)]
pub(crate) struct Autostop {
    events: Vec<(M, Crossing)>,
    earliest: Option<f64>,
    enabled: bool,
}
impl Autostop {
    pub fn new(c: &Circuit) -> Self {
        let mut state = Self::default();
        if !c.options.contains_key("autostop") {
            return state;
        }
        for spec in c.measures.iter().filter(|s| s.kind == Kind::Tran) {
            state.enabled = true;
            match &spec.op {
                Op::Param(_) => continue,
                Op::Delay(pair) => {
                    for m in [&pair.0, &pair.1] {
                        if m.at == UNSET {
                            state.events.push((m.clone(), Crossing::default()));
                        }
                    }
                }
                Op::When(m) | Op::Find(_, Some(m)) => {
                    state.events.push((m.clone(), Crossing::default()))
                }
                Op::Find(m, None) => state.earliest = Some(state.earliest.unwrap_or(0.).max(m.at)),
                // Window statistics need the complete plot.
                _ => return Self::default(),
            }
        }
        state
    }
    pub fn ready(&mut self, plot: &Plot, b: &mut Budget<'_>) -> Result<bool, String> {
        if !self.enabled || plot.x.is_empty() {
            return Ok(false);
        }
        let x = *plot.x.last().unwrap();
        if !self.events.is_empty() {
            b.tick(self.events.len() + plot.traces.len())?;
            let mut data = Data {
                limits: b.limits,
                kind: Kind::Tran,
                xunit: plot.axis.clone(),
                x: vec![x],
                vecs: HashMap::new(),
            };
            for t in &plot.traces {
                if let Some(&y) = t.values.last() {
                    data.vecs.insert(t.name.clone(), (vec![y], t.unit.clone()));
                }
            }
            for (m, state) in &mut self.events {
                let read = |n: &str| data.series(n, m.ty).map(|s| s.v[0]);
                let value = read(m.vec.as_deref().unwrap_or(""))?;
                let target = m.vec2.as_deref().map(read).transpose()?;
                state.sample(m, Kind::Tran, x, value, target);
            }
            self.events
                .retain(|(_, s)| !s.time.is_some_and(f64::is_finite));
        }
        Ok(self.events.is_empty() && self.earliest.is_none_or(|at| plot.x.len() > 1 && x >= at))
    }
}

/// `measure_at`: the vector value at abscissa `at`, NaN outside the sweep.
fn value_at(kind: Kind, x: &[f64], v: &[f64], at: f64) -> f64 {
    let (mut psv, mut pvalue) = (0.0, 0.0);
    for i in 0..v.len() {
        let (value, sv) = (v[i], x[i]);
        let hit = i > 0 && ((psv <= at && sv >= at) || (kind == Kind::Dc && psv >= at && sv <= at));
        if hit {
            return pvalue + (at - psv) * (value - pvalue) / (sv - psv);
        }
        psv = sv;
        pvalue = value;
    }
    f64::NAN
}

#[derive(Clone, Copy, PartialEq)]
enum Stat {
    Min,
    Max,
    Avg,
}

/// `measure_minMaxAvg`: (value, abscissa); `None` when no stored point is in the window.
fn min_max_avg(m: &M, kind: Kind, x: &[f64], v: &[f64], stat: Stat) -> Option<(f64, f64)> {
    let mut first = false;
    let (mut mv, mut mat) = (0.0, 0.0);
    let (mut pvalue, mut sprev, mut tsum) = (0.0, 0.0, 0.0);
    for i in 0..v.len() {
        let (value, sv) = (v[i], x[i]);
        if kind == Kind::Dc {
            if sv < m.from || sv > m.to {
                continue;
            }
        } else {
            if sv < m.from {
                continue;
            }
            if m.to != 0.0 && sv > m.to {
                break;
            }
        }
        if !first {
            first = true;
            match stat {
                Stat::Min | Stat::Max => {
                    mv = value;
                    mat = sv;
                }
                Stat::Avg => {
                    mv = 0.0;
                    mat = sv;
                    tsum = 0.0;
                    pvalue = value;
                    sprev = sv;
                }
            }
        } else {
            match stat {
                Stat::Min => {
                    if value <= mv {
                        mv = value;
                        mat = sv;
                    }
                }
                Stat::Max => {
                    if value >= mv {
                        mv = value;
                        mat = sv;
                    }
                }
                Stat::Avg => {
                    mv += 0.5 * (value + pvalue) * (sv - sprev);
                    tsum += sv - sprev;
                    pvalue = value;
                    sprev = sv;
                }
            }
        }
    }
    if !first {
        return None;
    }
    Some(match stat {
        Stat::Avg => (mv / tsum, mat),
        _ => (mv, mat),
    })
}

fn interpolate(x: &[f64], v: &[f64], i: usize, j: usize, at: f64) -> f64 {
    let slope = (v[j] - v[i]) / (x[j] - x[i]);
    let yint = v[i] - slope * x[i];
    slope * at + yint
}

/// `measure_rms_integral`: the integral (or RMS) of the points inside `[from, to]` with
/// interpolated end points; `None` when the window holds nothing to integrate.
fn rms_integral(m: &M, x: &[f64], v: &[f64], rms: bool) -> Result<Option<f64>, String> {
    let mut xs: Vec<f64> = Vec::new();
    let mut ys: Vec<f64> = Vec::new();
    let mut measured_at = f64::NAN;
    let mut to_val = -1.0;
    let mut first = false;
    let sq = |y: f64| if rms { y * y } else { y };
    for i in 0..v.len() {
        let (mut value, mut xv) = (v[i], x[i]);
        if xv < m.from {
            continue;
        }
        if m.to != 0.0 && xv > m.to {
            if !almost_equal_ulps(xv, m.to, 100) {
                if i == 0 {
                    return Ok(None);
                }
                value = interpolate(x, v, i - 1, i, m.to);
                xv = m.to;
            }
            xs.push(xv);
            ys.push(sq(value));
            to_val = xv;
            break;
        }
        if !first {
            if m.from != 0.0 && i > 0 && !almost_equal_ulps(xv, m.from, 100) {
                value = interpolate(x, v, i - 1, i, m.from);
                xv = m.from;
            }
            measured_at = xv;
            first = true;
        }
        xs.push(xv);
        ys.push(sq(value));
    }
    let n = xs.len();
    let mut width: Vec<f64> = (0..n.saturating_sub(1))
        .map(|i| xs[i + 1] - xs[i])
        .collect();
    width.extend([0.0, 0.0]);
    let w = |i: usize| width.get(i).copied().unwrap_or(0.0);
    let y = |i: usize| ys.get(i).copied().unwrap_or(0.0);
    let (mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0);
    let mut i = 0;
    while i + 1 < n {
        if almost_equal_ulps(w(i), w(i + 1), 100) && almost_equal_ulps(w(i), w(i + 2), 100) {
            s1 += 3.0 * w(i) * (y(i) + 3.0 * (y(i + 1) + y(i + 2)) + y(i + 3)) / 8.0;
            i += 3;
        } else if almost_equal_ulps(w(i), w(i + 1), 100) {
            s2 += w(i) * (y(i) + 4.0 * y(i + 1) + y(i + 2)) / 3.0;
            i += 2;
        } else {
            s3 += w(i) * (y(i) + y(i + 1)) / 2.0;
            i += 1;
        }
    }
    if to_val < 0.0 {
        to_val = *x.last().ok_or("no samples")?;
    }
    if !first {
        return Ok(None);
    }
    let total = s1 + s2 + s3;
    Ok(Some(if rms {
        (total / (to_val - measured_at)).sqrt()
    } else {
        total
    }))
}

// ---------------------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------------------

fn finite(v: f64, what: &str) -> Result<f64, Failure> {
    if v.is_nan() {
        Err(Failure::out_of_interval())
    } else if v.is_infinite() {
        Err(Failure::Hard(format!("{what} is not finite")))
    } else {
        Ok(v)
    }
}

fn check_vector(d: &Data, name: &Option<String>) -> Result<(), String> {
    match name {
        Some(n) if n.parse::<i64>().is_ok() || !d.exists(n) => {
            Err(format!("no such vector as '{n}'"))
        }
        _ => Ok(()),
    }
}

fn event_time(d: &Data, m: &mut M) -> Result<f64, Failure> {
    if m.at != UNSET {
        return Ok(m.at);
    }
    when_time(d, m)
}

fn when_time(d: &Data, m: &mut M) -> Result<f64, Failure> {
    check_vector(d, &m.vec)?;
    check_vector(d, &m.vec2)?;
    let v = d.series(m.vec.as_deref().unwrap_or(""), m.ty)?;
    let v2 = match &m.vec2 {
        Some(n) => Some(d.series(n, m.ty)?),
        None => None,
    };
    let t = when(m, d.kind, &d.x, &v.v, v2.as_ref().map(|s| s.v.as_slice()));
    finite(t, "result")
}

fn eval(spec: &Spec, d: &Data) -> Result<(f64, String), Failure> {
    let xunit = d.xunit.clone();
    let stat_vec = |m: &M| -> Result<Series, Failure> {
        check_vector(d, &m.vec)?;
        let name = m.vec.as_deref().ok_or("Syntax error in meas line")?;
        Ok(d.series(name, m.ty)?)
    };
    match &spec.op {
        Op::Delay(b) => {
            let (mut trig, mut targ) = (b.0.clone(), b.1.clone());
            let t0 = event_time(d, &mut trig).map_err(|e| e.context("TRIG"))?;
            let t1 = event_time(d, &mut targ).map_err(|e| e.context("TARG"))?;
            Ok((finite(t1 - t0, "result")?, xunit))
        }
        Op::When(m) => {
            let mut m = m.clone();
            Ok((when_time(d, &mut m).map_err(|e| e.context("WHEN"))?, xunit))
        }
        Op::Find(m, when_clause) => {
            let s = stat_vec(m)?;
            let at = match when_clause {
                Some(w) => {
                    let mut w = w.clone();
                    when_time(d, &mut w).map_err(|e| e.context("WHEN"))?
                }
                None => m.at,
            };
            let v = value_at(d.kind, &d.x, &s.v, at);
            Ok((finite(v, "result").map_err(|e| e.context("AT"))?, s.unit))
        }
        Op::Avg(m) | Op::Min(m) | Op::Max(m) | Op::MinAt(m) | Op::MaxAt(m) => {
            let s = stat_vec(m)?;
            let stat = match &spec.op {
                Op::Avg(_) => Stat::Avg,
                Op::Min(_) | Op::MinAt(_) => Stat::Min,
                _ => Stat::Max,
            };
            let (v, at) =
                min_max_avg(m, d.kind, &d.x, &s.v, stat).ok_or_else(Failure::out_of_interval)?;
            if matches!(&spec.op, Op::MinAt(_) | Op::MaxAt(_)) {
                Ok((finite(at, "result")?, xunit))
            } else {
                Ok((finite(v, "result")?, s.unit))
            }
        }
        Op::Pp(m) => {
            let s = stat_vec(m)?;
            let (lo, _) = min_max_avg(m, d.kind, &d.x, &s.v, Stat::Min)
                .ok_or_else(Failure::out_of_interval)?;
            let (hi, _) = min_max_avg(m, d.kind, &d.x, &s.v, Stat::Max)
                .ok_or_else(Failure::out_of_interval)?;
            Ok((finite(hi - lo, "result")?, s.unit))
        }
        Op::Rms(m) | Op::Integ(m) => {
            let s = stat_vec(m)?;
            let rms = matches!(&spec.op, Op::Rms(_));
            let v = rms_integral(m, &d.x, &s.v, rms)?.ok_or_else(Failure::out_of_interval)?;
            let unit = if rms {
                s.unit
            } else if s.unit.is_empty() {
                xunit
            } else if xunit.is_empty() {
                s.unit
            } else {
                format!("{}*{xunit}", s.unit)
            };
            Ok((finite(v, "result")?, unit))
        }
        Op::Param(_) => Err("internal: param evaluated as a vector measurement".into()),
    }
}

/// A parameter expression reads earlier results by name. When every name it cannot resolve
/// belongs to a measurement that failed, it has nothing to compute from and fails the same
/// way; any other unknown name is a fault.
fn eval_param(
    text: &str,
    done: &HashMap<String, (f64, String)>,
    failed: &HashSet<String>,
    limits: crate::Limits,
) -> Result<(f64, String), Failure> {
    let unresolved: Vec<String> = expr::free_names(text, Numbers::Param, limits)
        .map_err(|e| format!("Bad value: {e}"))?
        .into_iter()
        .filter(|n| !done.contains_key(n) && !matches!(n.as_str(), "pi" | "e" | "true" | "false"))
        .collect();
    if !unresolved.is_empty() && unresolved.iter().all(|n| failed.contains(n)) {
        return Err(Failure::Range(format!(
            "depends on the failed measurement {}",
            unresolved.join(", ")
        )));
    }
    let v = expr::eval_param_with(
        text,
        Numbers::Param,
        |n| done.get(n).map(|r| r.0),
        None,
        limits,
    )
    .map_err(|e| format!("Bad value: {e}"))?;
    let unit = infer_unit(text, Numbers::Param, |n| done.get(n).map(|r| r.1.clone()));
    Ok((v, unit))
}

// ---------------------------------------------------------------------------------------
// Integration
// ---------------------------------------------------------------------------------------

/// Checks the statements against the analyses and adds the vectors they read to `.save`.
pub(crate) fn prepare(c: &mut Circuit) -> Result<(), String> {
    c.measures.retain(|s| {
        let dot = format!(".{}", s.kind.name());
        let active = c
            .analyses
            .iter()
            .any(|a| a.first().is_some_and(|w| *w == dot));
        if !active {
            c.warnings.push(format!(
                "`.meas {} {}` needs a `.{}` analysis in the deck",
                s.kind.name(),
                s.name,
                s.kind.name()
            ));
        }
        active
    });
    if c.options.contains_key("autostop") && !Autostop::new(c).enabled {
        c.warnings.push("Autostop disabled because there are no transient measurements or a window statistic requires the full run".into());
    }
    if c.save.is_empty() || c.save.iter().any(|s| s == "all") {
        return Ok(());
    }
    let wanted: Vec<String> = c.measures.iter().flat_map(Spec::vectors).collect();
    for name in wanted {
        if c.save.contains(&name) || crate::analysis::output(c, &name).is_err() {
            continue;
        }
        c.save.push(name);
    }
    Ok(())
}

/// Execute a measurement on the active vector set at this point in a
/// control block. A later let/print can use its scalar result immediately.
pub(crate) fn control(
    dot: &str,
    args: &str,
    batch: &[Plot],
    b: &mut Budget<'_>,
) -> Result<(String, f64, String), String> {
    let spec = Spec::parse(&format!(".meas {args}"))?;
    if Kind::parse(dot.trim_start_matches('.')) != Some(spec.kind) {
        return Err(format!(
            "Expected a measurement for the active {dot} analysis"
        ));
    }
    if spec.param().is_some() {
        return Err("Use let for scalar expressions inside .control".into());
    }
    let data = Data::new(spec.kind, batch, b.limits)?;
    b.tick(1 + data.x.len() / 256)?;
    let (value, unit) = eval(&spec, &data).map_err(Failure::message)?;
    b.output(1)?;
    Ok((spec.name, value, unit))
}

/// Evaluates every statement of the analysis `dot` (`.tran`, `.ac`, `.dc`, `.sp`) on its
/// plots. A statement that fails adds a named warning to `report` and no trace, as in
/// ngspice. `None` when nothing was measured.
pub(crate) fn apply(
    c: &Circuit,
    dot: &str,
    batch: &[Plot],
    b: &mut Budget<'_>,
    report: &mut String,
) -> Result<Option<Plot>, String> {
    let Some(kind) = Kind::parse(dot.trim_start_matches('.')) else {
        return Ok(None);
    };
    let specs: Vec<&Spec> = c.measures.iter().filter(|s| s.kind == kind).collect();
    if specs.is_empty() {
        return Ok(None);
    }
    let d = Data::new(kind, batch, b.limits)?;
    let mut done: HashMap<String, (f64, String)> = HashMap::new();
    // Keep every occurrence in deck order. A parameter expression sees
    // the most recent value assigned to its name by the previous pass.
    let mut results = vec![None; specs.len()];
    let mut failed: HashSet<String> = HashSet::new();
    for params in [false, true] {
        for (index, s) in specs
            .iter()
            .enumerate()
            .filter(|(_, s)| s.param().is_some() == params)
        {
            b.tick(1 + if params { 0 } else { d.x.len() / 256 })?;
            let outcome = match s.param() {
                Some(text) => eval_param(text, &done, &failed, b.limits),
                None => eval(s, &d),
            };
            match outcome {
                Ok(result) => {
                    failed.remove(&s.name);
                    done.insert(s.name.clone(), result.clone());
                    results[index] = Some(result);
                }
                Err(Failure::Range(why) | Failure::Hard(why)) => {
                    report.push_str(&format!(
                        "Warning: .meas {} {} failed: {why}; no value reported\n",
                        kind.name(),
                        s.name
                    ));
                    done.remove(&s.name);
                    failed.insert(s.name.clone());
                }
            }
        }
    }
    let mut counts = HashMap::new();
    let mut traces = Vec::with_capacity(specs.len());
    for (s, r) in specs.iter().zip(results) {
        let count = counts.entry(&s.name).or_insert(0);
        *count += 1;
        let Some((value, unit)) = r else { continue };
        let name = if *count == 1 {
            s.name.clone()
        } else {
            while done.contains_key(&format!("{}#{}", s.name, count)) {
                *count += 1;
            }
            format!("{}#{}", s.name, count)
        };
        traces.push(Trace {
            name,
            unit,
            values: vec![value],
        });
    }
    if traces.is_empty() {
        return Ok(None);
    }
    b.output(traces.len() + 1)?;
    Ok(Some(Plot {
        name: format!("Measurements · {}", kind.name()),
        axis: "Measurement".into(),
        x: vec![0.0],
        traces,
    }))
}

#[cfg(test)]
mod tests;
