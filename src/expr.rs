//! Numeric expression evaluator shared by `.param`, `.if`, `.func` and behavioural sources.
//!
//! Grammar (lowest to highest precedence), following ngspice's own parsers:
//! `?:` (right), `||`, `&&`, `== !=`, `< <= > >=`, `+ -`, `* / % \`, unary `- + !`, `^ **` (left).
//! A sign or `!` in an exponent takes the rest of the power with it, so `2^-3^2` is `2^-(3^2)`.
//! Parameters follow numparam where it differs: all comparisons share one level, `!` binds
//! tightest, a minus between an operator and a number belongs to the number, and any other
//! minus negates a whole product.
//! Voltage and current accessors are returned verbatim to the caller's lookup as `v(a)`,
//! `v(a,b)` and `i(vname)`. Every result must be finite; domain errors, division by zero and
//! overflow are errors, never NaN or infinity. Random functions are refused because their
//! values could not be reproduced.
use crate::{number, Limits};

const MAX_LEN: usize = 32768;
const MAX_DEPTH: usize = 200;
const MAX_ARGS: usize = 1025;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Op {
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Backslash,
    Caret,
    LParen,
    RParen,
    Comma,
    Question,
    Colon,
    Not,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Name(String),
    Var(String),
    Op(Op),
}

fn ident_start(c: u8) -> bool {
    c.is_ascii_alphabetic() || c == b'_'
}

fn ident_char(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

/// Which ngspice evaluator reads a number. Both take an exponent marker
/// without digits as zero, and both let a sign follow it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Numbers {
    /// numparam, for `.param` and braces on cards: `d` is an unknown suffix.
    Param,
    /// `INPevaluate`, for behavioural sources: `d` marks an exponent like `e`.
    Source,
}

/// End of the mantissa and of the whole literal starting at `i`.
pub(crate) fn literal_end(b: &[u8], mut i: usize, kind: Numbers) -> (usize, usize) {
    let digits = |mut i: usize| {
        while b.get(i).is_some_and(u8::is_ascii_digit) {
            i += 1;
        }
        i
    };
    i = digits(i);
    if b.get(i) == Some(&b'.') {
        i = digits(i + 1);
    }
    let mantissa = i;
    if matches!(b.get(i), Some(b'e' | b'E'))
        || kind == Numbers::Source && matches!(b.get(i), Some(b'd' | b'D'))
    {
        i += 1;
        if matches!(b.get(i), Some(b'+' | b'-')) {
            i += 1;
        }
        i = digits(i);
    }
    // A unit suffix. numparam counts `_`, `[` and `]` among the letters.
    let letter = |c: &u8| {
        c.is_ascii_alphabetic() || kind == Numbers::Param && matches!(c, b'_' | b'[' | b']')
    };
    while b.get(i).is_some_and(letter) {
        i += 1;
    }
    (mantissa, i)
}

/// The literal with every exponent spelled out, so that text placed after it
/// cannot become part of the number.
pub(crate) fn spell(word: &str, mantissa: usize, kind: Numbers) -> String {
    // Only letters before a `_` or a bracket can scale the number.
    let end = match kind {
        Numbers::Param => word.find(['_', '[', ']']).unwrap_or(word.len()),
        Numbers::Source => word.len(),
    };
    let (head, tail) = word[..end].split_at(mantissa);
    let fortran = tail.starts_with(['d', 'D']);
    if fortran && kind == Numbers::Param {
        return head.into();
    }
    if !fortran && !tail.starts_with(['e', 'E']) {
        return word[..end].into();
    }
    let tail = &tail[1..];
    let sign = usize::from(tail.starts_with(['+', '-']));
    let zero = if tail[sign..].starts_with(|c: char| c.is_ascii_digit()) {
        ""
    } else {
        "0"
    };
    format!("{head}e{}{zero}{}", &tail[..sign], &tail[sign..])
}

/// Splits an expression into tokens.
fn lex(text: &str, kind: Numbers, limits: Limits) -> Result<Vec<Tok>, String> {
    if limits.exceeds(text.len(), MAX_LEN) {
        return Err(format!("Expression is longer than {MAX_LEN} bytes"));
    }
    if !text.is_ascii() {
        return Err("Expressions must be ASCII".into());
    }
    let b = text.as_bytes();
    let mut toks = Vec::new();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
        } else if c.is_ascii_digit() || (c == b'.' && b.get(i + 1).is_some_and(u8::is_ascii_digit))
        {
            let start = i;
            let (mantissa, end) = literal_end(b, i, kind);
            i = end;
            if i < b.len() && (ident_char(b[i]) || b[i] == b'.') {
                return Err(format!(
                    "Invalid number near `{}`",
                    &text[start..(i + 1).min(b.len())]
                ));
            }
            let word = spell(&text[start..i].to_ascii_lowercase(), mantissa - start, kind);
            toks.push(Tok::Num(
                number(&word).map_err(|_| format!("Invalid number `{word}`"))?,
            ));
        } else if ident_start(c) {
            let start = i;
            while i < b.len() && ident_char(b[i]) {
                i += 1;
            }
            let word = text[start..i].to_ascii_lowercase();
            let mut j = i;
            while j < b.len() && b[j].is_ascii_whitespace() {
                j += 1;
            }
            if (word == "v" || word == "i") && b.get(j) == Some(&b'(') {
                let close = text[j..]
                    .find(')')
                    .map(|k| j + k)
                    .ok_or_else(|| format!("Missing `)` after `{word}(`"))?;
                let inner: String = text[j + 1..close]
                    .chars()
                    .filter(|ch| !ch.is_ascii_whitespace())
                    .collect::<String>()
                    .to_ascii_lowercase();
                let parts: Vec<&str> = inner.split(',').collect();
                let valid = !inner.contains('(')
                    && parts.iter().all(|p| !p.is_empty())
                    && parts.len() <= if word == "v" { 2 } else { 1 };
                if !valid {
                    return Err(format!(
                        "Invalid {word}() reference `{}`",
                        text[start..=close].trim()
                    ));
                }
                toks.push(Tok::Var(format!("{word}({inner})")));
                i = close + 1;
            } else {
                toks.push(Tok::Name(word));
            }
        } else {
            let two = b.get(i + 1).copied();
            let (op, len) = match (c, two) {
                (b'*', Some(b'*')) => (Op::Caret, 2),
                (b'=', Some(b'=')) => (Op::Eq, 2),
                (b'!', Some(b'=')) => (Op::Ne, 2),
                (b'<', Some(b'>')) => (Op::Ne, 2),
                (b'<', Some(b'=')) => (Op::Le, 2),
                (b'>', Some(b'=')) => (Op::Ge, 2),
                (b'&', Some(b'&')) => (Op::And, 2),
                (b'|', Some(b'|')) => (Op::Or, 2),
                (b'+', _) => (Op::Plus, 1),
                (b'-', _) => (Op::Minus, 1),
                (b'*', _) => (Op::Star, 1),
                (b'/', _) => (Op::Slash, 1),
                (b'%', _) => (Op::Percent, 1),
                (b'\\', _) => (Op::Backslash, 1),
                (b'^', _) => (Op::Caret, 1),
                (b'(', _) => (Op::LParen, 1),
                (b')', _) => (Op::RParen, 1),
                (b',', _) => (Op::Comma, 1),
                (b'?', _) => (Op::Question, 1),
                (b':', _) => (Op::Colon, 1),
                (b'!', _) => (Op::Not, 1),
                (b'<', _) => (Op::Lt, 1),
                (b'>', _) => (Op::Gt, 1),
                (b'=', _) => {
                    return Err("A single `=` is not an operator in expressions; use `==`".into())
                }
                (b'&' | b'|', _) => {
                    return Err(format!("`{}` must be doubled (`&&`, `||`)", c as char))
                }
                _ => {
                    return Err(format!(
                        "Unexpected character `{}` in expression",
                        c as char
                    ))
                }
            };
            toks.push(Tok::Op(op));
            i += len;
        }
    }
    Ok(toks)
}

/// Names an expression asks its caller to resolve: bare identifiers that are not function
/// calls, plus `v(..)` and `i(..)` references. Constants such as `pi` are included.
pub(crate) fn free_names(text: &str, kind: Numbers, limits: Limits) -> Result<Vec<String>, String> {
    let toks = lex(text, kind, limits)?;
    let mut names: Vec<String> = Vec::new();
    let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for (k, t) in toks.iter().enumerate() {
        let name = match t {
            Tok::Name(n) if toks.get(k + 1) != Some(&Tok::Op(Op::LParen)) => n,
            Tok::Var(v) => v,
            _ => continue,
        };
        if seen.insert(name.as_str()) {
            names.push(name.clone());
        }
    }
    Ok(names)
}

/// True for any name the evaluator treats as a function (including refused ones), so
/// user definitions cannot shadow it.
pub(crate) fn is_builtin(name: &str) -> bool {
    function(name).is_some() || refusal(name).is_some() || name == "v" || name == "i"
}

#[derive(Clone, Copy)]
enum Arity {
    Exact(usize),
    Pwl,
    /// `__table(x, fraction, x0, y0, x1, y1, ...)`, the smoothed table of E/G `TABLE` sources.
    Table,
}

/// The interned name and argument count of a function.
fn function(name: &str) -> Option<(&'static str, Arity)> {
    const UNARY: [&str; 36] = [
        "abs", "acos", "acosh", "asin", "asinh", "atan", "arctan", "atanh", "cos", "cosh", "exp",
        "ln", "log", "log10", "sgn", "sin", "sinh", "sqrt", "sqr", "tan", "tanh", "u", "u2",
        "uramp", "ceil", "floor", "nint", "int", "eq0", "ne0", "gt0", "lt0", "ge0", "le0", "pwl",
        "__table",
    ];
    const OTHER: [(&str, usize); 11] = [
        ("unif", 2),
        ("aunif", 2),
        ("limit", 2),
        ("pow", 2),
        ("pwr", 2),
        ("min", 2),
        ("max", 2),
        ("gauss", 3),
        ("agauss", 3),
        ("ternary_fcn", 3),
        ("if", 3),
    ];
    if let Some(&n) = UNARY.iter().find(|n| **n == name) {
        let shape = match n {
            "pwl" => Arity::Pwl,
            "__table" => Arity::Table,
            _ => Arity::Exact(1),
        };
        return Some((n, shape));
    }
    let (n, count) = OTHER.iter().find(|(n, _)| *n == name)?;
    Some((n, Arity::Exact(*count)))
}

fn refusal(name: &str) -> Option<&'static str> {
    Some(match name {
        "rnd" | "rand" | "random" => {
            "random functions are not supported because results would not be repeatable"
        }
        "ddt" | "idt" => "dynamic operators are not supported outside behavioural sources",
        "vec" | "var" => "simulator vectors cannot be read here",
        _ => return None,
    })
}

/// One operation of a compiled expression. Operands are earlier operations,
/// so running the list forwards evaluates it and running it backwards gives
/// every derivative.
#[derive(Clone, Debug)]
pub(crate) enum Step {
    Num(f64),
    /// Index into `Program::names`.
    Name(usize),
    Neg(usize),
    Not(usize),
    Binary(Op, usize, usize),
    /// Goes to the second operation when the first gave zero, or not zero.
    SkipIfZero(usize, usize),
    SkipUnlessZero(usize, usize),
    Skip(usize),
    /// Condition, then and else.
    Pick(usize, usize, usize),
    /// Function and its range in `Program::args`.
    Call(&'static str, std::ops::Range<usize>),
}

/// A parsed expression.
#[derive(Clone, Debug, Default)]
pub(crate) struct Program {
    pub(crate) steps: Vec<Step>,
    pub(crate) names: Vec<String>,
    pub(crate) args: Vec<usize>,
}

struct Parser {
    limits: Limits,
    kind: Numbers,
    toks: Vec<Tok>,
    pos: usize,
    depth: usize,
    out: Program,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }
    fn at(&self, op: Op) -> bool {
        self.peek() == Some(&Tok::Op(op))
    }
    fn eat(&mut self, op: Op) -> bool {
        let hit = self.at(op);
        if hit {
            self.pos += 1;
        }
        hit
    }
    fn expect(&mut self, op: Op, what: &str) -> Result<(), String> {
        if self.eat(op) {
            Ok(())
        } else {
            Err(format!("Expected {what}"))
        }
    }
    fn enter(&mut self) -> Result<(), String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err("Expression is nested too deeply".into());
        }
        Ok(())
    }
    fn leave(&mut self) {
        self.depth -= 1;
    }
    fn emit(&mut self, step: Step) -> usize {
        self.out.steps.push(step);
        self.out.steps.len() - 1
    }
    /// Lets the skip at `at` go to the next operation.
    fn land(&mut self, at: usize) {
        let next = self.out.steps.len();
        if let Step::SkipIfZero(_, to) | Step::SkipUnlessZero(_, to) | Step::Skip(to) =
            &mut self.out.steps[at]
        {
            *to = next;
        }
    }
    fn ternary(&mut self) -> Result<usize, String> {
        self.enter()?;
        let mut value = self.or()?;
        if self.eat(Op::Question) {
            let cond = value;
            let to_else = self.emit(Step::SkipIfZero(cond, 0));
            let a = self.ternary()?;
            self.expect(Op::Colon, "`:` in `?:` expression")?;
            let to_end = self.emit(Step::Skip(0));
            self.land(to_else);
            let b = self.ternary()?;
            self.land(to_end);
            value = self.emit(Step::Pick(cond, a, b));
        }
        self.leave();
        Ok(value)
    }
    fn or(&mut self) -> Result<usize, String> {
        let mut l = self.and()?;
        while self.eat(Op::Or) {
            let skip = self.emit(Step::SkipUnlessZero(l, 0));
            let r = self.and()?;
            self.land(skip);
            l = self.emit(Step::Binary(Op::Or, l, r));
        }
        Ok(l)
    }
    fn and(&mut self) -> Result<usize, String> {
        let mut l = self.binary(0)?;
        while self.eat(Op::And) {
            let skip = self.emit(Step::SkipIfZero(l, 0));
            let r = self.binary(0)?;
            self.land(skip);
            l = self.emit(Step::Binary(Op::And, l, r));
        }
        Ok(l)
    }
    /// The left associative levels from equality to products.
    fn binary(&mut self, level: usize) -> Result<usize, String> {
        const LEVELS: [&[Op]; 4] = [
            &[Op::Eq, Op::Ne],
            &[Op::Lt, Op::Le, Op::Gt, Op::Ge],
            &[Op::Plus, Op::Minus],
            &[Op::Star, Op::Slash, Op::Percent, Op::Backslash],
        ];
        let Some(ops) = LEVELS.get(level) else {
            return self.unary();
        };
        let parameter = self.kind == Numbers::Param;
        if parameter && level == 1 {
            // Parsed with the equality level above.
            return self.binary(level + 1);
        }
        let mut l =
            if parameter && level == 2 && self.signed_number().is_none() && self.eat(Op::Minus) {
                let v = self.binary(level + 1)?;
                self.emit(Step::Neg(v))
            } else {
                self.binary(level + 1)?
            };
        while let Some(Tok::Op(op)) = self.peek() {
            let op = *op;
            if !(ops.contains(&op) || parameter && level == 0 && LEVELS[1].contains(&op)) {
                break;
            }
            self.pos += 1;
            let r = self.binary(level + 1)?;
            l = self.emit(Step::Binary(op, l, r));
        }
        Ok(l)
    }
    fn unary(&mut self) -> Result<usize, String> {
        self.enter()?;
        let v = if let Some(v) = self.negative_number() {
            self.powers(v)?
        } else if self.eat(Op::Minus) {
            let v = self.unary()?;
            self.emit(Step::Neg(v))
        } else if self.eat(Op::Plus) {
            self.unary()?
        } else if self.kind == Numbers::Source && self.eat(Op::Not) {
            let v = self.unary()?;
            self.emit(Step::Not(v))
        } else {
            let base = self.primary()?;
            self.powers(base)?
        };
        self.leave();
        Ok(v)
    }
    /// In a parameter, a number after an operator takes the minus before it.
    fn negative_number(&mut self) -> Option<usize> {
        let (v, tokens) = self.signed_number()?;
        self.pos += tokens;
        Some(self.emit(Step::Num(v)))
    }
    /// Its value and its number of tokens.
    fn signed_number(&self) -> Option<(f64, usize)> {
        let after = self.toks[..self.pos].last();
        let fresh = matches!(after, None | Some(Tok::Op(Op::LParen | Op::Comma)));
        if self.kind == Numbers::Source || fresh || !self.at(Op::Minus) {
            return None;
        }
        let rest = &self.toks[self.pos..];
        let signs = rest
            .iter()
            .take_while(|t| **t == Tok::Op(Op::Minus))
            .count();
        let Some(Tok::Num(v)) = rest.get(signs) else {
            return None;
        };
        Some((-*v, signs + 1))
    }
    /// The powers after a base. Their operator is left associative.
    fn powers(&mut self, mut base: usize) -> Result<usize, String> {
        while self.eat(Op::Caret) {
            let signed = matches!(self.peek(), Some(Tok::Op(Op::Minus | Op::Plus)))
                || self.kind == Numbers::Source && self.at(Op::Not);
            let exp = if let Some(v) = self.negative_number() {
                v
            } else if signed {
                self.unary()?
            } else {
                self.primary()?
            };
            base = self.emit(Step::Binary(Op::Caret, base, exp));
        }
        Ok(base)
    }
    fn primary(&mut self) -> Result<usize, String> {
        let tok = self
            .toks
            .get(self.pos)
            .cloned()
            .ok_or("Expression ends unexpectedly")?;
        self.pos += 1;
        match tok {
            Tok::Num(v) => Ok(self.emit(Step::Num(v))),
            Tok::Name(name) if self.at(Op::LParen) => {
                self.pos += 1;
                self.call(&name)
            }
            Tok::Var(name) | Tok::Name(name) => {
                let names = &mut self.out.names;
                let k = names.iter().position(|n| *n == name).unwrap_or_else(|| {
                    names.push(name);
                    names.len() - 1
                });
                Ok(self.emit(Step::Name(k)))
            }
            Tok::Op(Op::LParen) => {
                let v = self.ternary()?;
                self.expect(Op::RParen, "`)`")?;
                Ok(v)
            }
            Tok::Op(Op::Not) if self.kind == Numbers::Param => {
                self.enter()?;
                let v = self.primary()?;
                self.leave();
                Ok(self.emit(Step::Not(v)))
            }
            Tok::Op(op) => Err(format!("Unexpected {}", describe(op))),
        }
    }
    fn call(&mut self, name: &str) -> Result<usize, String> {
        if let Some(why) = refusal(name) {
            return Err(format!("`{name}`: {why}"));
        }
        let Some((name, shape)) = function(name) else {
            return Err(format!("Unknown function `{name}`"));
        };
        let mut args = Vec::new();
        if !self.at(Op::RParen) {
            loop {
                args.push(self.ternary()?);
                if self.limits.exceeds(args.len(), MAX_ARGS) {
                    return Err(format!("`{name}` has too many arguments"));
                }
                if !self.eat(Op::Comma) {
                    break;
                }
            }
        }
        self.expect(Op::RParen, &format!("`)` closing `{name}(`"))?;
        let ok = match shape {
            Arity::Exact(n) => args.len() == n || (name == "limit" && args.len() == 3),
            Arity::Pwl => args.len() >= 5 && args.len() % 2 == 1,
            Arity::Table => args.len() >= 6 && args.len() % 2 == 0,
        };
        if !ok {
            return Err(match shape {
                Arity::Exact(n) => format!("`{name}` takes {n} argument(s), got {}", args.len()),
                Arity::Pwl => "`pwl` takes x followed by at least two (x, y) pairs".into(),
                Arity::Table => {
                    "`__table` takes x, a smoothing fraction and at least two (x, y) pairs".into()
                }
            });
        }
        let from = self.out.args.len();
        self.out.args.extend(args);
        Ok(self.emit(Step::Call(name, from..self.out.args.len())))
    }
}

impl Program {
    /// Reads a behavioural source expression.
    pub(crate) fn parse(text: &str, limits: Limits) -> Result<Self, String> {
        Self::parse_as(text, Numbers::Source, limits)
    }

    fn parse_as(text: &str, kind: Numbers, limits: Limits) -> Result<Self, String> {
        let toks = lex(text, kind, limits)?;
        if toks.is_empty() {
            return Err("Empty expression".into());
        }
        let mut p = Parser {
            limits,
            kind,
            toks,
            pos: 0,
            depth: 0,
            out: Program::default(),
        };
        let last = p.ternary()?;
        if let Some(t) = p.peek() {
            return Err(match t {
                Tok::Op(op) => format!(
                    "Unexpected {} after the end of the expression",
                    describe(*op)
                ),
                Tok::Num(_) | Tok::Name(_) | Tok::Var(_) => {
                    "Two values in a row; an operator is missing".into()
                }
            });
        }
        debug_assert_eq!(last + 1, p.out.steps.len());
        Ok(p.out)
    }

    /// Runs the operations that apply and returns the last value. `value`
    /// gets each operation that is not a skip, and the earlier values.
    pub(crate) fn run(
        &self,
        values: &mut Vec<f64>,
        mut value: impl FnMut(&Step, &[f64]) -> Result<f64, String>,
    ) -> Result<f64, String> {
        values.clear();
        values.resize(self.steps.len(), 0.);
        let mut k = 0;
        while let Some(step) = self.steps.get(k) {
            k = match *step {
                Step::SkipIfZero(cond, to) if values[cond] == 0. => to,
                Step::SkipUnlessZero(cond, to) if values[cond] != 0. => to,
                Step::Skip(to) => to,
                Step::SkipIfZero(..) | Step::SkipUnlessZero(..) => k + 1,
                _ => {
                    values[k] = value(step, values)?;
                    k + 1
                }
            };
        }
        values.last().copied().ok_or("Empty expression".into())
    }

    /// Strict evaluation for parameters: every result must be finite.
    fn strict(
        &self,
        kind: Numbers,
        lookup: impl Fn(&str) -> Option<f64>,
        mut stream: Option<&mut crate::variation::Stream>,
    ) -> Result<f64, String> {
        let mut buffer = Vec::new();
        self.run(&mut Vec::new(), |step, v| match step {
            Step::Num(x) => Ok(*x),
            Step::Name(k) => variable(&self.names[*k], &lookup),
            Step::Neg(a) => Ok(-v[*a]),
            Step::Not(a) => Ok(f64::from(u8::from(v[*a] == 0.))),
            Step::Binary(op, a, b) => arithmetic(kind, *op, v[*a], v[*b]),
            Step::Pick(c, a, b) => Ok(if v[*c] != 0. { v[*a] } else { v[*b] }),
            Step::Call(name, args) => {
                buffer.clear();
                buffer.extend(self.args[args.clone()].iter().map(|&k| v[k]));
                let value = match *name {
                    "limit" if buffer.len() == 3 => apply(name, &buffer)?,
                    "gauss" | "agauss" | "unif" | "aunif" | "limit" => stream
                        .as_deref_mut()
                        .ok_or("Use random functions in a parameter, outside the iterative solver")?
                        .draw(name, &buffer)?,
                    "pwr" if kind == Numbers::Param => {
                        arithmetic(kind, Op::Caret, buffer[0], buffer[1])?
                    }
                    _ => apply(name, &buffer)?,
                };
                finite(value, &format!("`{name}` result"))
            }
            Step::SkipIfZero(..) | Step::SkipUnlessZero(..) | Step::Skip(_) => Ok(0.),
        })
    }
}

fn finite(v: f64, what: &str) -> Result<f64, String> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(format!("{what} is not a finite number"))
    }
}

fn variable(name: &str, lookup: impl Fn(&str) -> Option<f64>) -> Result<f64, String> {
    match lookup(name).or(constant(name)) {
        Some(v) if v.is_finite() => Ok(v),
        Some(_) => Err(format!("`{name}` is not a finite number")),
        None => Err(unknown(name)),
    }
}

pub(crate) fn constant(name: &str) -> Option<f64> {
    match name {
        "pi" => Some(std::f64::consts::PI),
        "e" => Some(std::f64::consts::E),
        "true" => Some(1.0),
        "false" => Some(0.0),
        _ => None,
    }
}

pub(crate) fn unknown(name: &str) -> String {
    if name.contains('(') {
        format!("`{name}` cannot be used here")
    } else {
        format!("Unknown name `{name}`")
    }
}

/// Comparisons and logic, which give 0 or 1 in every kind of expression.
pub(crate) fn logic(op: Op, l: f64, r: f64) -> Option<f64> {
    Some(f64::from(u8::from(match op {
        Op::Eq => l == r,
        Op::Ne => l != r,
        Op::Lt => l < r,
        Op::Le => l <= r,
        Op::Gt => l > r,
        Op::Ge => l >= r,
        Op::And => l != 0. && r != 0.,
        Op::Or => l != 0. || r != 0.,
        _ => return None,
    })))
}

fn arithmetic(kind: Numbers, op: Op, l: f64, r: f64) -> Result<f64, String> {
    if let Some(v) = logic(op, l, r) {
        return Ok(v);
    }
    if matches!(op, Op::Slash | Op::Percent | Op::Backslash) && r == 0.0 {
        return Err("Division by zero".into());
    }
    match op {
        Op::Plus => finite(l + r, "Sum"),
        Op::Minus => finite(l - r, "Sum"),
        Op::Star => finite(l * r, "Product"),
        Op::Slash => finite(l / r, "Product"),
        Op::Percent => finite(l % r, "Product"),
        Op::Backslash if kind == Numbers::Param => finite((l / r).abs().trunc(), "Product"),
        Op::Backslash => finite((l / r).trunc(), "Product"),
        _ => {
            // numparam raises the size of the base.
            let l = if kind == Numbers::Param { l.abs() } else { l };
            if l < 0.0 && r.fract() != 0.0 {
                return Err(format!(
                    "{l} raised to the non-integer power {r} is not real"
                ));
            }
            if l == 0.0 && r < 0.0 {
                return Err("Zero raised to a negative power".into());
            }
            finite(l.powf(r), "Power")
        }
    }
}

fn describe(op: Op) -> String {
    let s = match op {
        Op::Plus => "+",
        Op::Minus => "-",
        Op::Star => "*",
        Op::Slash => "/",
        Op::Percent => "%",
        Op::Backslash => "\\",
        Op::Caret => "^",
        Op::LParen => "(",
        Op::RParen => ")",
        Op::Comma => ",",
        Op::Question => "?",
        Op::Colon => ":",
        Op::Not => "!",
        Op::Eq => "==",
        Op::Ne => "!=",
        Op::Lt => "<",
        Op::Le => "<=",
        Op::Gt => ">",
        Op::Ge => ">=",
        Op::And => "&&",
        Op::Or => "||",
    };
    format!("`{s}`")
}

pub(crate) fn apply(name: &str, a: &[f64]) -> Result<f64, String> {
    let x = a[0];
    let domain = |ok: bool| {
        if ok {
            Ok(())
        } else {
            Err(format!("`{name}` is undefined for {x}"))
        }
    };
    Ok(match name {
        "abs" => x.abs(),
        "acos" => {
            domain(x.abs() <= 1.0)?;
            x.acos()
        }
        "acosh" => {
            domain(x >= 1.0)?;
            x.acosh()
        }
        "asin" => {
            domain(x.abs() <= 1.0)?;
            x.asin()
        }
        "asinh" => x.asinh(),
        "atan" | "arctan" => x.atan(),
        "atanh" => {
            domain(x.abs() < 1.0)?;
            x.atanh()
        }
        "cos" => x.cos(),
        "cosh" => x.cosh(),
        "exp" => x.exp(),
        "ln" | "log" => {
            domain(x > 0.0)?;
            x.ln()
        }
        "log10" => {
            domain(x > 0.0)?;
            x.log10()
        }
        "sgn" => {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        "sin" => x.sin(),
        "sinh" => x.sinh(),
        "sqrt" => {
            domain(x >= 0.0)?;
            x.sqrt()
        }
        "sqr" => x * x,
        "tan" => x.tan(),
        "tanh" => x.tanh(),
        "u" => {
            if x < 0.0 {
                0.0
            } else if x > 0.0 {
                1.0
            } else {
                0.5
            }
        }
        "u2" => x.clamp(0.0, 1.0),
        "uramp" => x.max(0.0),
        "ceil" => x.ceil(),
        "floor" => x.floor(),
        "nint" => x.round_ties_even(),
        "int" => x.trunc(),
        "eq0" => f64::from(u8::from(x == 0.0)),
        "ne0" => f64::from(u8::from(x != 0.0)),
        "gt0" => f64::from(u8::from(x > 0.0)),
        "lt0" => f64::from(u8::from(x < 0.0)),
        "ge0" => f64::from(u8::from(x >= 0.0)),
        "le0" => f64::from(u8::from(x <= 0.0)),
        "min" => x.min(a[1]),
        "max" => x.max(a[1]),
        "pow" => {
            let y = a[1];
            if x < 0.0 && y.fract() != 0.0 {
                return Err(format!(
                    "pow({x}, {y}): negative base needs an integer exponent"
                ));
            }
            if x == 0.0 && y < 0.0 {
                return Err("pow(0, negative) is infinite".into());
            }
            x.powf(y)
        }
        // Sign-preserving power as in the SPICE behavioural-source evaluator.
        "pwr" => {
            let y = a[1];
            if x == 0.0 && y < 0.0 {
                return Err("pwr(0, negative) is infinite".into());
            }
            if x < 0.0 {
                -(-x).powf(y)
            } else {
                x.powf(y)
            }
        }
        "ternary_fcn" | "if" => {
            if x != 0.0 {
                a[1]
            } else {
                a[2]
            }
        }
        // PSpice `LIMIT(x, min, max)`: clip x into [min, max] (max wins if they cross).
        "limit" => x.max(a[1]).min(a[2]),
        "pwl" => pwl(x, &a[1..])?,
        "__table" => crate::behavior::table(x, a[1], &a[2..])?.0,
        _ => return Err(format!("Unknown function `{name}`")),
    })
}

/// Piecewise-linear interpolation; ends extrapolate along the first and last segment,
/// as in ngspice. The abscissae must be strictly monotonic.
pub(crate) fn pwl(x: f64, pts: &[f64]) -> Result<f64, String> {
    let n = pts.len() / 2;
    let xs = |k: usize| pts[2 * k];
    let ys = |k: usize| pts[2 * k + 1];
    let rising = xs(1) > xs(0);
    for k in 1..n {
        if (xs(k) > xs(k - 1)) != rising || xs(k) == xs(k - 1) {
            return Err("`pwl` abscissae must be strictly monotonic".into());
        }
    }
    let past = |k: usize| if rising { xs(k) > x } else { xs(k) < x };
    let mut k = 0;
    while k + 2 < n && !past(k + 1) {
        k += 1;
    }
    Ok(ys(k) + (ys(k + 1) - ys(k)) * (x - xs(k)) / (xs(k + 1) - xs(k)))
}

#[cfg(test)]
pub(crate) fn eval(text: &str, lookup: impl Fn(&str) -> Option<f64>) -> Result<f64, String> {
    eval_with(text, Limits::Bounded, lookup)
}
pub(crate) fn eval_with(
    text: &str,
    limits: Limits,
    lookup: impl Fn(&str) -> Option<f64>,
) -> Result<f64, String> {
    eval_param_with(text, Numbers::Source, lookup, None, limits)
}
#[cfg(test)]
pub(super) fn eval_param(
    text: &str,
    kind: Numbers,
    lookup: impl Fn(&str) -> Option<f64>,
    stream: Option<&mut crate::variation::Stream>,
) -> Result<f64, String> {
    eval_param_with(text, kind, lookup, stream, Limits::Bounded)
}
pub(super) fn eval_param_with(
    text: &str,
    kind: Numbers,
    lookup: impl Fn(&str) -> Option<f64>,
    stream: Option<&mut crate::variation::Stream>,
    limits: Limits,
) -> Result<f64, String> {
    Program::parse_as(text, kind, limits)?.strict(kind, lookup, stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(s: &str) -> Result<f64, String> {
        eval(s, |_| None)
    }
    fn ok(s: &str) -> f64 {
        ev(s).unwrap_or_else(|e| panic!("{s}: {e}"))
    }
    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-12 * b.abs().max(1.0)
    }

    #[test]
    fn exponent_marker_rules_differ_between_parameters_and_sources() {
        // ngspice 47: numparam ignores `d`, a B source reads it as an exponent.
        let param = |s: &str| eval_param(s, Numbers::Param, |_| Some(5.), None);
        for (text, in_param, in_source) in [
            ("1dk", 1., 1e3),
            ("2dmeg", 2., 2e6),
            ("1ek", 1e3, 1e3),
            ("1e+k", 1e3, 1e3),
            ("2e*3", 6., 6.),
        ] {
            assert_eq!(param(text).unwrap(), in_param, "{text}");
            assert_eq!(ok(text), in_source, "{text}");
        }
        assert!(param("1d3").is_err());
        assert_eq!(ok("1d3"), 1e3);
        assert_eq!(ok("1d+3"), 1e3);
    }

    #[test]
    fn arithmetic_and_precedence() {
        assert_eq!(ok("1+2*3"), 7.0);
        assert_eq!(ok("(1+2)*3"), 9.0);
        assert_eq!(ok("10-4-3"), 3.0);
        assert_eq!(ok("100/10/5"), 2.0);
        assert_eq!(ok("-2^2"), -4.0);
        assert_eq!(ok("2^-1"), 0.5);
        assert_eq!(ok("2*-3"), -6.0);
        assert_eq!(ok("--3"), 3.0);
        assert_eq!(ok("+4"), 4.0);
        assert_eq!(ok("2**3"), 8.0);
        assert_eq!(ok("7%3"), 1.0);
        assert_eq!(ok("-7%3"), -1.0);
        assert_eq!(ok("7\\2"), 3.0);
        assert_eq!(ok("2^-3^2"), 1. / 512.);
        assert_eq!(ok("2^!0^2"), 2.);
        assert_eq!(ok("!0+1"), 2.);
        assert_eq!(ok("!2^0"), 0.);
        assert_eq!(ok("2*-3^2"), -18.);
        assert_eq!(ok("1 + 2 *\t3"), 7.0);
    }

    #[test]
    fn parameters_follow_the_operators_of_numparam() {
        // ngspice 47 for `.param x={...}`.
        for (text, want) in [
            ("2^-3^2", 1. / 64.),
            ("2^3^2", 64.),
            ("-2^2", -4.),
            ("-2**3", -8.),
            ("2*-3^2", 18.),
            ("1+-3^2", 10.),
            ("2^-3*4", 0.5),
            ("!2^0", 1.),
            ("2^!0^2", 4.),
            ("!0+1", 2.),
            ("!1==0", 1.),
            ("0==1<2", 1.),
            ("1<2==1", 1.),
            ("1||0&&0", 1.),
            ("(-2)^3", 8.),
            ("m^3", 8.),
            ("m^0.5", std::f64::consts::SQRT_2),
            ("-7\\2", -3.),
            ("7\\-2", 3.),
            ("-7%3", -1.),
            ("7\\-2+0*-3^2", 3.),
            ("pow(m,3)", -8.),
            ("pwr(m,3)", 8.),
            ("2*(-m)", 4.),
            ("1?-2^2:0", 4.),
            ("0?0:-2^2", 4.),
            ("4==-2^2", 1.),
            ("(1>-2^2)", 0.),
            ("1&&-2^2", 1.),
        ] {
            let got = eval_param(text, Numbers::Param, |n| (n == "m").then_some(-2.), None);
            assert_eq!(got, Ok(want), "{text}");
        }
    }

    #[test]
    fn power_is_left_associative_like_ngspice() {
        assert_eq!(ok("2^3^2"), 64.0);
        assert_eq!(ok("2^(3^2)"), 512.0);
        assert_eq!(ok("(-2)^3"), -8.0);
        assert_eq!(ok("(-2)^2"), 4.0);
    }

    #[test]
    fn spice_suffixes() {
        assert!(close(ok("1k+2meg"), 2_001_000.0));
        assert!(close(ok("10u*1e6"), 10.0));
        assert!(close(ok("2.5n/1p"), 2500.0));
        assert!(close(ok("1e-3"), 1e-3));
        assert!(close(ok("1.5E+3"), 1500.0));
        assert!(close(ok(".5"), 0.5));
        assert!(close(ok("3mil"), 3.0 * 25.4e-6));
        assert!(close(ok("100f+1a"), 100e-15 + 1e-18));
        assert!(close(ok("5V*2"), 10.0));
    }

    #[test]
    fn comparisons_logic_and_ternary() {
        assert_eq!(ok("1==1"), 1.0);
        assert_eq!(ok("1!=1"), 0.0);
        assert_eq!(ok("1<>2"), 1.0);
        assert_eq!(ok("2>=2"), 1.0);
        assert_eq!(ok("2<=1"), 0.0);
        assert_eq!(ok("1<2==1"), 1.0);
        assert_eq!(ok("1&&0"), 0.0);
        assert_eq!(ok("1||0"), 1.0);
        assert_eq!(ok("!0"), 1.0);
        assert_eq!(ok("!5"), 0.0);
        assert_eq!(ok("1?2:3"), 2.0);
        assert_eq!(ok("0?2:3"), 3.0);
        assert_eq!(ok("0?1:0?2:3"), 3.0);
        assert_eq!(ok("1?0?1:2:3"), 2.0);
        assert_eq!(ok("ternary_fcn(1,4,5)"), 4.0);
        assert_eq!(ok("1+1==2&&3>2"), 1.0);
    }

    #[test]
    fn untaken_branches_are_not_evaluated() {
        assert_eq!(ok("1?5:1/0"), 5.0);
        assert_eq!(ok("0?sqrt(-1):7"), 7.0);
        assert_eq!(ok("0?nosuch:7"), 7.0);
        assert_eq!(ok("0&&1/0"), 0.0);
        assert_eq!(ok("1||1/0"), 1.0);
        assert!(ev("1?1/0:5").is_err());
        assert!(ev("0?1:1/0").is_err());
    }

    #[test]
    fn functions_match_std() {
        assert!(close(ok("sin(1)"), 1f64.sin()));
        assert!(close(ok("cos(1)"), 1f64.cos()));
        assert!(close(ok("tan(.5)"), 0.5f64.tan()));
        assert!(close(ok("asin(.5)"), 0.5f64.asin()));
        assert!(close(ok("acos(.5)"), 0.5f64.acos()));
        assert!(close(ok("atan(2)"), 2f64.atan()));
        assert!(close(ok("arctan(2)"), 2f64.atan()));
        assert!(close(ok("sinh(1)"), 1f64.sinh()));
        assert!(close(ok("cosh(1)"), 1f64.cosh()));
        assert!(close(ok("tanh(1)"), 1f64.tanh()));
        assert!(close(ok("asinh(1)"), 1f64.asinh()));
        assert!(close(ok("acosh(2)"), 2f64.acosh()));
        assert!(close(ok("atanh(.5)"), 0.5f64.atanh()));
        assert!(close(ok("exp(2)"), 2f64.exp()));
        assert!(close(ok("ln(10)"), 10f64.ln()));
        assert!(close(ok("log(10)"), 10f64.ln()));
        assert!(close(ok("log10(1000)"), 3.0));
        assert!(close(ok("sqrt(2)"), 2f64.sqrt()));
        assert_eq!(ok("sqr(3)"), 9.0);
        assert_eq!(ok("abs(-3)"), 3.0);
        assert_eq!(ok("sgn(-3)"), -1.0);
        assert_eq!(ok("sgn(0)"), 0.0);
        assert_eq!(ok("ceil(1.2)"), 2.0);
        assert_eq!(ok("floor(-1.2)"), -2.0);
        assert_eq!(ok("int(-2.7)"), -2.0);
        assert_eq!(ok("nint(2.5)"), 2.0);
        assert_eq!(ok("nint(3.5)"), 4.0);
        assert_eq!(ok("nint(-2.5)"), -2.0);
        assert_eq!(ok("min(3,4)"), 3.0);
        assert_eq!(ok("max(3,4)"), 4.0);
        assert_eq!(ok("pow(2,10)"), 1024.0);
        assert_eq!(ok("pow(-2,3)"), -8.0);
        assert_eq!(ok("pwr(-2,2)"), -4.0);
        assert_eq!(ok("pwr(3,2)"), 9.0);
        assert_eq!(ok("u(-1)+u(1)+u(0)"), 1.5);
        assert_eq!(ok("u2(2)+u2(-1)+u2(.25)"), 1.25);
        assert_eq!(ok("uramp(-2)+uramp(2)"), 2.0);
        assert_eq!(ok("eq0(0)+ne0(1)+gt0(1)+lt0(-1)+ge0(0)+le0(0)"), 6.0);
        assert!(close(ok("pi"), std::f64::consts::PI));
        assert!(close(ok("e"), std::f64::consts::E));
        assert_eq!(ok("true+false"), 1.0);
    }

    #[test]
    fn pwl_interpolates_and_extrapolates_like_ngspice() {
        assert_eq!(ok("pwl(0.5, 0,0, 1,10, 2,10)"), 5.0);
        assert_eq!(ok("pwl(1.5, 0,0, 1,10, 2,20)"), 15.0);
        assert_eq!(ok("pwl(-1, 0,0, 1,10)"), -10.0);
        assert_eq!(ok("pwl(3, 0,0, 1,10, 2,20)"), 30.0);
        assert_eq!(ok("pwl(1.5, 2,20, 1,10, 0,0)"), 15.0);
        assert!(ev("pwl(1, 0,0, 0,1)").is_err());
        assert!(ev("pwl(1, 0,0)").is_err());
        assert!(ev("pwl(1, 0,0, 1,1, 1,2)").is_err());
        assert!(ev("pwl(1, 0,0, 1,1, 0.5,2)").is_err());
    }

    #[test]
    fn lookup_names_and_accessors() {
        let table = |n: &str| match n {
            "a" => Some(3.0),
            "v(out)" => Some(2.5),
            "v(a,b)" => Some(0.5),
            "i(vs)" => Some(-1e-3),
            "time" => Some(2e-3),
            "pi" => Some(3.0),
            _ => None,
        };
        assert_eq!(eval("a*2", table).unwrap(), 6.0);
        assert_eq!(eval("V(OUT)*2", table).unwrap(), 5.0);
        assert_eq!(eval("v( a , b )+1", table).unwrap(), 1.5);
        assert_eq!(eval("i(vs)*1k", table).unwrap(), -1.0);
        assert_eq!(eval("time/1m", table).unwrap(), 2.0);
        assert_eq!(
            eval("pi", table).unwrap(),
            3.0,
            "caller names shadow constants"
        );
        assert!(eval("v(nope)", table).unwrap_err().contains("v(nope)"));
        assert!(eval("b", table).unwrap_err().contains("Unknown name"));
        assert!(eval("v(a,b,c)", table).is_err());
        assert!(eval("v()", table).is_err());
        assert!(eval("v(a", table).is_err());
        assert!(eval("i(a,b)", table).is_err());
        assert!(eval("i((a))", table).is_err());
        assert!(eval("x", |_| Some(f64::NAN)).is_err());
        assert!(eval("x", |_| Some(f64::INFINITY)).is_err());
        let names = free_names(
            "a*max(b,c)+v(x,y)-i(Vs)+sin(a)",
            Numbers::Source,
            Limits::Bounded,
        )
        .unwrap();
        assert_eq!(names, ["a", "b", "c", "v(x,y)", "i(vs)"]);
    }

    #[test]
    fn names_called_without_parentheses_are_variables() {
        assert!(ev("max").unwrap_err().contains("Unknown name"));
        assert!(ev("nosuch(1)").unwrap_err().contains("Unknown function"));
        assert!(ev("sin").is_err());
    }

    #[test]
    fn errors_instead_of_nan_or_infinity() {
        for bad in [
            "1/0",
            "1%0",
            "1\\0",
            "sqrt(-1)",
            "ln(0)",
            "ln(-1)",
            "log10(0)",
            "asin(2)",
            "acos(-2)",
            "acosh(0.5)",
            "atanh(1)",
            "(-8)^(1/3)",
            "0^-1",
            "pow(0,-1)",
            "pow(-2,0.5)",
            "pwr(0,-1)",
            "exp(1000)",
            "1e308*10",
            "1e999",
            "10^400",
            "cosh(1000)",
        ] {
            assert!(ev(bad).is_err(), "{bad} must fail");
        }
    }

    #[test]
    fn rejects_malformed_text() {
        for bad in [
            "",
            "   ",
            "1+",
            "*2",
            "(1",
            "1)",
            "()",
            "1 2",
            "a b",
            "1,2",
            "max(1)",
            "max(1,2,3)",
            "sin()",
            "sin(1,2)",
            "ternary_fcn(1,2)",
            "1?2",
            "1?2:",
            "1:2",
            "1=1",
            "1&1",
            "1|1",
            "1 @ 2",
            "2(3)",
            "3x4",
            "1.2.3",
            "{1}",
            "'1'",
            "sin(1",
            "max(1,)",
            "1..2",
            "pwl(1)",
        ] {
            assert!(ev(bad).is_err(), "`{bad}` must fail");
        }
    }

    #[test]
    fn random_and_stateful_functions_are_refused() {
        for f in [
            "agauss(1,2,3)",
            "gauss(1,2,3)",
            "unif(1,2)",
            "aunif(1,2)",
            "limit(1,2)",
        ] {
            assert!(ev(f).unwrap_err().contains("random"), "{f}");
        }
        assert!(ev("ddt(1)").unwrap_err().contains("not supported"));
        assert!(ev("vec(x)").is_err());
        assert!(is_builtin("sin") && is_builtin("gauss") && is_builtin("v") && is_builtin("pwl"));
        assert!(!is_builtin("myfunc"));
    }

    #[test]
    fn bounded_against_hostile_input() {
        assert!(ev(&format!("{}1{}", "(".repeat(5000), ")".repeat(5000))).is_err());
        assert!(ev(&format!("{}1", "-".repeat(5000))).is_err());
        assert!(ev(&format!("{}1", "1?1:".repeat(5000))).is_err());
        assert!(ev(&format!("1{}", "^1".repeat(10000))).is_ok());
        assert!(
            ev(&format!("1{}", "+1".repeat(20000))).is_err(),
            "over the length cap"
        );
        assert_eq!(ok(&format!("0{}", "+1".repeat(10000))), 10000.0);
        assert!(ev(&"1".repeat(40000)).is_err());
        assert!(ev("1\u{e9}").is_err());
        assert!(ev(&format!("max({})", "1,".repeat(2000))).is_err());
    }

    #[derive(Clone)]
    enum Tree {
        Num(u32),
        Neg(Box<Tree>),
        Bin(char, Box<Tree>, Box<Tree>),
    }

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self, n: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) % n
        }
    }

    fn grow(rng: &mut Lcg, depth: u32) -> Tree {
        if depth == 0 || rng.next(5) == 0 {
            return Tree::Num(1 + rng.next(9) as u32);
        }
        if rng.next(6) == 0 {
            return Tree::Neg(Box::new(grow(rng, depth - 1)));
        }
        let op = ['+', '-', '*', '/', '^'][rng.next(5) as usize];
        let right = if op == '^' {
            // keep exponents small so results stay finite and mostly real
            let e = Tree::Num(rng.next(4) as u32);
            if rng.next(3) == 0 {
                Tree::Neg(Box::new(e))
            } else {
                e
            }
        } else {
            grow(rng, depth - 1)
        };
        Tree::Bin(op, Box::new(grow(rng, depth - 1)), Box::new(right))
    }

    fn reference(t: &Tree) -> Option<f64> {
        let v = match t {
            Tree::Num(n) => f64::from(*n),
            Tree::Neg(a) => -reference(a)?,
            Tree::Bin(op, a, b) => {
                let (x, y) = (reference(a)?, reference(b)?);
                match op {
                    '+' => x + y,
                    '-' => x - y,
                    '*' => x * y,
                    '/' if y == 0.0 => return None,
                    '/' => x / y,
                    _ if (x < 0.0 && y.fract() != 0.0) || (x == 0.0 && y < 0.0) => return None,
                    _ => x.powf(y),
                }
            }
        };
        v.is_finite().then_some(v)
    }

    fn prec(t: &Tree) -> u8 {
        match t {
            Tree::Num(_) => 5,
            Tree::Neg(_) => 3,
            Tree::Bin('+' | '-', ..) => 1,
            Tree::Bin('*' | '/', ..) => 2,
            Tree::Bin(..) => 4,
        }
    }

    fn atom_like(t: &Tree) -> bool {
        matches!(t, Tree::Num(_)) || matches!(t, Tree::Neg(a) if matches!(**a, Tree::Num(_)))
    }

    fn minimal(t: &Tree) -> String {
        match t {
            Tree::Num(n) => n.to_string(),
            Tree::Neg(a) => {
                let inner = minimal(a);
                if prec(a) < 3 {
                    format!("-({inner})")
                } else {
                    format!("-{inner}")
                }
            }
            Tree::Bin(op, a, b) => {
                let p = prec(t);
                // A sign in an exponent would take a further power with it.
                let signed = matches!(&**a, Tree::Bin('^', _, e) if matches!(**e, Tree::Neg(_)));
                let left = if prec(a) < p || *op == '^' && signed {
                    format!("({})", minimal(a))
                } else {
                    minimal(a)
                };
                let wrap_right = if *op == '^' {
                    !atom_like(b)
                } else {
                    prec(b) <= p && prec(b) != 3 && prec(b) != 5
                };
                let right = if wrap_right {
                    format!("({})", minimal(b))
                } else {
                    minimal(b)
                };
                format!("{left}{op}{right}")
            }
        }
    }

    fn full(t: &Tree) -> String {
        match t {
            Tree::Num(n) => n.to_string(),
            Tree::Neg(a) => format!("(-{})", full(a)),
            Tree::Bin(op, a, b) => format!("({}{op}{})", full(a), full(b)),
        }
    }

    #[test]
    fn random_expression_trees_match_a_reference_evaluator() {
        let mut rng = Lcg(0x5EED);
        let (mut valid, mut refused) = (0, 0);
        for _ in 0..20_000 {
            let t = grow(&mut rng, 5);
            let want = reference(&t);
            for text in [minimal(&t), full(&t)] {
                match (ev(&text), want) {
                    (Ok(got), Some(want)) => {
                        assert_eq!(got, want, "{text}");
                        valid += 1;
                    }
                    (Err(_), None) => refused += 1,
                    (got, want) => panic!("{text}: got {got:?}, reference {want:?}"),
                }
            }
        }
        assert!(valid > 20_000 && refused > 100, "{valid} {refused}");
    }

    #[test]
    fn random_token_soup_never_panics() {
        const PIECES: [&str; 34] = [
            "1", "2.5", "1k", "a", "pi", "max", "sin", "(", ")", ",", "+", "-", "*", "/", "^",
            "**", "%", "\\", "?", ":", "!", "==", "!=", "<", ">=", "&&", "||", "v(a)", "i(v1)",
            "v(", " ", "1e", ".", "pwl",
        ];
        let mut rng = Lcg(42);
        for _ in 0..50_000 {
            let n = 1 + rng.next(12) as usize;
            let text: String = (0..n)
                .map(|_| PIECES[rng.next(PIECES.len() as u64) as usize])
                .collect();
            if let Ok(v) = eval(&text, |n| (n == "a").then_some(2.0)) {
                assert!(v.is_finite(), "{text}");
            }
        }
    }
}
