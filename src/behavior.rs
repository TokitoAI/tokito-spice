//! Behavioural controlled sources: `E`/`G` `VALUE`, `TABLE` and `POLY`, `F`/`H` `POLY`.
//!
//! The deck expander calls [`lower`] for every `e`, `g`, `f` and `h` card whose fourth field is
//! not a plain gain. Each source becomes ordinary `b` (and, as in ngspice, `e`/`g`/`v`) cards
//! that the existing parser and solver already handle, so scoping, naming and the Newton loop
//! are unchanged:
//!
//! | card                                   | ngspice 42                    | here                              |
//! |----------------------------------------|-------------------------------|-----------------------------------|
//! | `E n+ n- VALUE={x}`                    | `E n+ n- E_int1 0 1`, `BE E_int1 0 v={x}` | same cards            |
//! | `G n+ n- VALUE={x} [m=k]`              | `G n+ n- G_int1 0 k`, `BG G_int1 0 v={x}` | same cards            |
//! | `E/G n+ n- TABLE {x} = (x0,y0) ...`    | `B` + XSPICE `pwl` model      | `B` using [`table`]               |
//! | `E/G/F/H n+ n- POLY(n) ctrl coef ...`  | XSPICE `spice2poly` model     | one `B` source with the polynomial|
//!
//! Differences from ngspice: the XSPICE `pwl`/`spice2poly` code models carry per-iteration
//! input limiting state that only influences the Newton path, never a converged point, so it
//! is not reproduced; the intermediate node of a `TABLE` source is not created; poly sources
//! have no device named like the original card (ngspice has none either, only the hidden
//! `a$poly$` instance); `m=` on poly sources is refused (ngspice 42 fails on it);
//! the LTspice four-node `table=(...)` form, `LAPLACE` and `FREQ` are not supported.
//!
//! Behavioural expressions get derivatives by central differences. [`resolve`] looks the
//! `v(..)`/`i(..)` references of every `b` source up once, so that evaluation and the
//! Jacobian only touch the unknowns an expression actually reads.
use crate::{number, Circuit};

/// Name resolution supplied by the deck expander (scoped node and device names, parameter and
/// expression substitution).
pub(crate) trait Scope {
    /// Scoped node name.
    fn node(&self, name: &str) -> Result<String, String>;
    /// Scoped name of a voltage source used as a current sensor.
    fn source(&self, name: &str) -> Result<String, String>;
    /// Scoped device name.
    fn device(&self, name: &str) -> String;
    /// A numeric slot: parameters and braces replaced by a number.
    fn number(&mut self, token: &str) -> Result<String, String>;
    /// A behavioural expression with scoped `v()`/`i()` accessors and parameters substituted.
    fn expression(&mut self, text: &str) -> Result<String, String>;
    /// The caller's policy for generated expression text.
    fn limits(&self) -> crate::Limits;
}

/// Largest polynomial or table expression generated for one source.
const MAX_TEXT: usize = 30_000;

pub(crate) fn is_word(tok: &str, word: &str) -> bool {
    tok == word
        || tok
            .strip_prefix(word)
            .is_some_and(|t| t.starts_with(['(', '=', '{']))
}

/// An E or G card of four nodes and a gain. A node may then be called
/// `poly`, `laplace` or `freq`.
pub(crate) fn linear(toks: &[String]) -> bool {
    five_fields(toks) && !toks.iter().any(|t| keyword(t))
}

/// `value` and `table` select another form wherever they stand on the card,
/// also inside an expression.
fn keyword(tok: &str) -> bool {
    tok.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .any(|word| matches!(word, "value" | "table"))
}

fn five_fields(toks: &[String]) -> bool {
    let end = toks.iter().rposition(|t| !t.starts_with("m="));
    let toks = &toks[..end.map_or(0, |k| k + 1)];
    toks.len() == 6
        && (toks[5].starts_with(['{', '\'']) || !toks[5].contains('='))
        && !toks[3..5].iter().any(|t| t.contains(['(', '{', '=', '\'']))
}

fn fmt(v: f64) -> String {
    format!("{v:e}")
}

/// Splits `text` at whitespace, commas and parentheses; `{...}` and `'...'` stay whole.
fn atoms(text: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0usize;
    let mut quoted = false;
    for c in text.chars() {
        if quoted {
            cur.push(c);
            quoted = c != '\'';
            continue;
        }
        match c {
            '\'' => {
                quoted = true;
                cur.push(c);
            }
            '{' => {
                depth += 1;
                cur.push(c);
            }
            '}' => {
                depth = depth.checked_sub(1).ok_or("Unbalanced `}`")?;
                cur.push(c);
            }
            c if depth > 0 => cur.push(c),
            c if c.is_ascii_whitespace() || matches!(c, ',' | '(' | ')') => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if quoted || depth > 0 {
        return Err("Unbalanced `{` or `'`".into());
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    Ok(out)
}

/// Text of a braced or quoted group at the start of `s` and what follows it.
fn group(s: &str) -> Result<(&str, &str), String> {
    let s = s.trim_start();
    let (open, close) = match s.as_bytes().first() {
        Some(b'{') => (b'{', b'}'),
        Some(b'\'') => (b'\'', b'\''),
        _ => return Err("expected `{expression}`".into()),
    };
    let mut depth = 0usize;
    for (i, &b) in s.as_bytes().iter().enumerate() {
        if b == open && (open == b'{' || i == 0) {
            depth += 1;
        } else if b == close {
            depth -= 1;
            if depth == 0 {
                return Ok((&s[..=i], &s[i + 1..]));
            }
        }
    }
    Err("unbalanced `{` or `'`".into())
}

/// Lowers a behavioural controlled source into ordinary cards `(device name, card text)`.
/// `toks` are the glued fields of the raw card and `rest` is the text after its first three
/// fields. `None` leaves the card to the ordinary gain handling.
pub(crate) fn lower(
    toks: &[String],
    rest: &str,
    s: &mut dyn Scope,
) -> Result<Option<Vec<(String, String)>>, String> {
    let letter = toks[0].as_bytes()[0];
    if !matches!(letter, b'e' | b'g' | b'f' | b'h') || toks.len() < 4 {
        return Ok(None);
    }
    let voltage_in = matches!(letter, b'e' | b'g');
    let kw = toks[3].as_str();
    let rest = rest.trim_start();
    let who = &toks[0];
    let at = |e: String| format!("`{who}`: {e}");
    if voltage_in && five_fields(toks) {
        return match toks.iter().find(|t| keyword(t)) {
            None => Ok(None),
            Some(t) => Err(at(format!("`{t}` cannot be a name, a node or a gain"))),
        };
    }
    if is_word(kw, "poly") {
        let after = rest
            .strip_prefix("poly")
            .ok_or_else(|| at("expected `poly(n)`".into()))?;
        let mut a = atoms(after).map_err(at)?;
        if a.is_empty() {
            return Err(at("`poly` needs a dimension".into()));
        }
        let dim_text = a.remove(0);
        let dim: usize = dim_text
            .parse()
            .ok()
            .filter(|d| (1..=16).contains(d))
            .ok_or_else(|| at(format!("`poly({dim_text})`: dimension must be 1 to 16")))?;
        return poly(toks, dim, &a, s).map(Some);
    }
    if voltage_in && letter != b'f' && is_word(kw, "table") {
        let after = rest
            .strip_prefix("table")
            .ok_or_else(|| at("expected `table`".into()))?;
        return table_card(toks, after, s).map(Some);
    }
    if voltage_in {
        // Some E/G cards retain the control pair before VALUE. The
        // expression supplies its own controls and supersedes that pair.
        if let Some(key) = toks
            .get(5)
            .filter(|t| *t == "value" || t.starts_with("value="))
        {
            let (expr, tail) = if let Some(text) = key.strip_prefix("value=") {
                (text, &toks[6..])
            } else {
                (
                    toks.get(6)
                        .ok_or_else(|| at("value needs an expression".into()))?
                        .as_str(),
                    &toks[7..],
                )
            };
            return value(toks, expr, tail, s).map(Some);
        }
        // Without `=`, `vol` and `cur` are control nodes.
        let bare = kw == "value";
        let keyed = ["value=", "vol=", "cur="].iter().any(|k| kw.starts_with(k));
        if bare || keyed {
            let key = kw.split('=').next().unwrap_or(kw);
            if (key == "vol" && letter != b'e') || (key == "cur" && letter != b'g') {
                return Err(at(format!("`{key}=` is not valid on this source")));
            }
            let (expr, tail) = if keyed {
                (
                    kw.split_once('=').map_or("", |p| p.1).to_string(),
                    &toks[4..],
                )
            } else {
                (
                    toks.get(4)
                        .ok_or_else(|| at(format!("`{kw}` needs an expression")))?
                        .clone(),
                    &toks[5..],
                )
            };
            return value(toks, &expr, tail, s).map(Some);
        }
    }
    // SPICE 2G6: `poly(1)` may be omitted when more than one coefficient follows.
    let plain = if voltage_in { 6 } else { 5 };
    if toks.len() > plain
        && !toks[3..]
            .iter()
            .any(|t| t.contains('=') && !t.starts_with("m="))
        && !toks[plain].starts_with("m=")
        && !["laplace", "freq", "vcvs", "vccs", "cccs", "ccvs"]
            .iter()
            .any(|w| is_word(kw, w))
    {
        return poly(toks, 1, &toks[3..], s).map(Some);
    }
    Ok(None)
}

/// Outputs and the intermediate-node driver cards of a `VALUE`/`TABLE` source.
fn driver(
    toks: &[String],
    mult: &str,
    s: &mut dyn Scope,
) -> Result<(String, String, String), String> {
    let name = s.device(&toks[0]);
    let int = format!("{name}_int1");
    let head = format!(
        "{name} {} {} {int} 0 {mult}",
        s.node(&toks[1])?,
        s.node(&toks[2])?
    );
    Ok((name, int, head))
}

fn multiplier(letter: u8, tail: &[String], s: &mut dyn Scope) -> Result<String, String> {
    let mut mult = "1".to_string();
    for t in tail {
        match t.strip_prefix("m=") {
            Some(v) if matches!(letter, b'e' | b'g') => {
                let n = s.number(v)?;
                number(&n)?;
                mult = n;
            }
            _ => {
                return Err(format!(
                    "unexpected `{t}`, enclose expressions containing spaces in braces"
                ))
            }
        }
    }
    Ok(mult)
}

fn value(
    toks: &[String],
    expr: &str,
    tail: &[String],
    s: &mut dyn Scope,
) -> Result<Vec<(String, String)>, String> {
    let at = |e: String| format!("`{}`: {e}", toks[0]);
    let mult = multiplier(toks[0].as_bytes()[0], tail, s).map_err(at)?;
    let expr = s.expression(expr)?;
    if expr.is_empty() {
        return Err(at("the expression is empty".into()));
    }
    let (name, int, head) = driver(toks, &mult, s)?;
    Ok(vec![
        (name.clone(), head),
        (format!("b{name}"), format!("b{name} {int} 0 v={expr}")),
    ])
}

fn table_card(
    toks: &[String],
    after: &str,
    s: &mut dyn Scope,
) -> Result<Vec<(String, String)>, String> {
    let at = |e: String| format!("`{}`: {e}", toks[0]);
    let letter = toks[0].as_bytes()[0];
    let mut text = after.trim_start();
    if let Some(t) = text.strip_prefix('=') {
        text = t;
    }
    let (expr, tail) = group(text).map_err(|e| at(format!("TABLE {e}")))?;
    let tail = tail.trim_start();
    let tail = tail.strip_prefix('=').unwrap_or(tail);
    let mut points = Vec::new();
    let mut mult_tokens = Vec::new();
    for t in atoms(tail).map_err(at)? {
        if t.starts_with("m=") {
            mult_tokens.push(t);
        } else {
            let n = s.number(&t)?;
            points.push(number(&n).map_err(|_| at(format!("`{t}` is not a number")))?);
        }
    }
    if points.is_empty() || points.len() % 2 != 0 {
        return Err(at("TABLE needs (x, y) pairs".into()));
    }
    let mut mult = multiplier(letter, &mult_tokens, s).map_err(at)?;
    if letter == b'e' {
        // ngspice drops the multiplier here, but not from a `value` source.
        mult = "1".into();
    }
    let (name, int, head) = driver(toks, &mult, s)?;
    if points.len() == 2 {
        // As in ngspice, a single pair is a constant.
        let v = format!("v{name}");
        return Ok(vec![
            (name, head),
            (v.clone(), format!("{v} {int} 0 {}", fmt(points[1]))),
        ]);
    }
    if points
        .chunks(2)
        .collect::<Vec<_>>()
        .windows(2)
        .any(|w| w[1][0] <= w[0][0])
    {
        return Err(at("TABLE x values must increase".into()));
    }
    let expr = s.expression(expr)?;
    let list: Vec<String> = points.iter().map(|&v| format!("({})", fmt(v))).collect();
    let call = format!("__table({expr},1e-1,{})", list.join(","));
    if s.limits().exceeds(call.len(), MAX_TEXT) {
        return Err(at("TABLE is too large".into()));
    }
    Ok(vec![
        (name.clone(), head),
        (format!("b{name}"), format!("b{name} {int} 0 v={call}")),
    ])
}

fn poly(
    toks: &[String],
    dim: usize,
    a: &[String],
    s: &mut dyn Scope,
) -> Result<Vec<(String, String)>, String> {
    let at = |e: String| format!("`{}`: {e}", toks[0]);
    let letter = toks[0].as_bytes()[0];
    // ngspice drops a multiplier from a voltage output.
    let mut m = None;
    let end = a
        .iter()
        .rposition(|t| !t.starts_with("m="))
        .map_or(0, |k| k + 1);
    if let Some(v) = a[end..].last().and_then(|t| t.strip_prefix("m=")) {
        let v = s.number(v)?;
        number(&v)?;
        m = Some(v).filter(|_| matches!(letter, b'f' | b'g'));
    }
    let a = &a[..end];
    let inputs = if matches!(letter, b'e' | b'g') {
        2 * dim
    } else {
        dim
    };
    if a.len() <= inputs {
        return Err(at(format!(
            "poly({dim}) needs {inputs} control {} and at least one coefficient",
            if inputs == 1 { "entry" } else { "entries" }
        )));
    }
    if let Some(t) = a.iter().find(|t| t.contains('=')) {
        return Err(at(format!(
            "`{t}`: parameters are not supported on poly sources"
        )));
    }
    let mut atom = Vec::new();
    if inputs == 2 * dim {
        for p in a[..inputs].chunks(2) {
            atom.push(format!("v({},{})", s.node(&p[0])?, s.node(&p[1])?));
        }
    } else {
        for n in &a[..inputs] {
            atom.push(format!("i({})", s.source(n)?));
        }
    }
    let mut coef = Vec::new();
    for t in &a[inputs..] {
        let n = s.number(t)?;
        coef.push(number(&n).map_err(|_| at(format!("`{t}` is not a number")))?);
    }
    let mut exps = vec![0usize; dim];
    let mut expr = fmt(coef[0]);
    for &c in &coef[1..] {
        next_powers(&mut exps);
        expr.push_str(&format!("+({})", fmt(c)));
        for (j, &e) in exps.iter().enumerate() {
            for _ in 0..e {
                expr.push('*');
                expr.push_str(&atom[j]);
            }
        }
        if s.limits().exceeds(expr.len(), MAX_TEXT) {
            return Err(at(
                "the polynomial has too many or too high-order terms".into()
            ));
        }
    }
    if let Some(m) = m {
        expr = format!("({expr})*({m})");
    }
    let name = s.device(&toks[0]);
    let key = if matches!(letter, b'e' | b'h') {
        'v'
    } else {
        'i'
    };
    let card = format!(
        "b{name} {} {} {key}={expr}",
        s.node(&toks[1])?,
        s.node(&toks[2])?
    );
    Ok(vec![(format!("b{name}"), card)])
}

/// SPICE 2G6 `NXTPWR`: the exponent vector of the next polynomial term, in the order
/// `a, b, a^2, ab, b^2, ...` for two inputs. A literal port of the XSPICE `spice2poly` model so
/// that coefficients keep their meaning.
pub(crate) fn next_powers(p: &mut [usize]) {
    let n = p.len();
    if n == 1 {
        p[0] += 1;
        return;
    }
    let mut k = n;
    while k > 0 && p[k - 1] == 0 {
        k -= 1;
    }
    if k == 0 {
        p[0] += 1;
    } else if k != n {
        p[k - 1] -= 1;
        p[k] += 1;
    } else if p[..n - 1].iter().all(|&e| e == 0) {
        p[0] = p[n - 1] + 1;
        p[n - 1] = 0;
    } else {
        let mut sum = 1;
        let mut k = n;
        while p[k - 2] < 1 {
            sum += p[k - 1];
            p[k - 1] = 0;
            k -= 1;
        }
        p[k - 1] += sum;
        p[k - 2] -= 1;
    }
}

/// XSPICE `pwl` code model as ngspice instantiates it for `TABLE`: constant extension beyond
/// the ends (`limit=TRUE`) and parabolic corner smoothing of `fraction` times the shorter
/// neighbouring segment on both sides of every breakpoint. Returns the value and the slope.
pub(crate) fn table(input: f64, fraction: f64, pts: &[f64]) -> Result<(f64, f64), String> {
    let n = pts.len() / 2;
    if n < 2 || (1..n).any(|i| pts[2 * i] <= pts[2 * i - 2]) {
        return Err("table x values must increase".into());
    }
    let size = n + 2;
    let mut x = vec![0.; size];
    let mut y = vec![0.; size];
    for i in 0..n {
        x[i + 1] = pts[2 * i];
        y[i + 1] = pts[2 * i + 1];
    }
    x[0] = 2. * x[1] - x[2];
    x[size - 1] = 2. * x[size - 2] - x[size - 3];
    y[0] = y[1];
    y[size - 1] = y[size - 2];
    if input <= (x[0] + x[1]) / 2. {
        let slope = (y[1] - y[0]) / (x[1] - x[0]);
        return Ok((y[0] + (input - x[0]) * slope, slope));
    }
    if input >= (x[size - 2] + x[size - 1]) / 2. {
        let slope = (y[size - 1] - y[size - 2]) / (x[size - 1] - x[size - 2]);
        return Ok((y[size - 1] + (input - x[size - 1]) * slope, slope));
    }
    let i = (1..size - 1)
        .find(|&i| input < (x[i] + x[i + 1]) / 2.)
        .unwrap_or(size - 2);
    let (lower, upper) = (x[i] - x[i - 1], x[i + 1] - x[i]);
    let domain = fraction * lower.min(upper);
    let (low_slope, up_slope) = ((y[i] - y[i - 1]) / lower, (y[i + 1] - y[i]) / upper);
    Ok(if input < x[i] - domain {
        (y[i] + (input - x[i]) * low_slope, low_slope)
    } else if input < x[i] + domain {
        // cm_smooth_corner
        let xu = x[i] + domain;
        let yu = y[i] + up_slope * domain;
        let a = (up_slope - low_slope) / 4. * (1. / domain);
        let b = up_slope - 2. * a * xu;
        let c = yu - a * xu * xu - b * xu;
        (a * input * input + b * input + c, 2. * a * input + b)
    } else {
        (y[i] + (input - x[i]) * up_slope, up_slope)
    })
}

/// Bind accessor names and allocate private state rows after branch numbering.
pub(crate) fn resolve(c: &mut Circuit) -> Result<(), String> {
    let mut states = Vec::new();
    let base = c.size();
    for k in 0..c.devices.len() {
        let d = &c.devices[k];
        if !d.name.starts_with('b') {
            continue;
        }
        let text = crate::dynamic::extract(c, &d.expr, base, &mut states)
            .map_err(|e| format!("{}: {e}", d.name))?;
        let refs = crate::asrc::bind(c, &text, base..base + states.len())
            .map_err(|e| format!("{}: {e}", d.name))?;
        c.devices[k].expr = text;
        c.devices[k].behave = Some(refs);
    }
    c.dynamic = states;
    Ok(())
}
