//! Behavioural source expressions while a circuit is solved.
//!
//! This is ngspice's parse tree (`inpptree.c`, `ptfuncs.c` and `ifeval.c`).
//! Its rules keep an iteration going at points where the plain function has no
//! value, such as the zero start of an operating point, so they decide which
//! solution a circuit reaches. The slopes are expressions of their own, built
//! by the same rules and simplifications, because their form decides the value
//! at such a point. None of this applies to parameters, where the same
//! expression is an error.
use crate::expr::{self, Op, Program, Step};
use std::collections::HashMap;
use std::f64::consts::{LOG10_E, PI};
use std::sync::Arc;

/// Most operations in an expression and its slopes together.
const MAX_NODES: usize = 1 << 20;

/// Operands are earlier nodes.
#[derive(Debug, Clone, Copy)]
enum Node {
    Const(f64),
    Unknown(usize),
    Time,
    Temperature,
    Frequency,
    Call(&'static str, usize),
    /// `pow`, `pwr`, `min` and `max`.
    Pair(&'static str, usize, usize),
    /// `+ - * / ^` and `%`.
    Binary(Op, usize, usize),
    /// Condition, then and else.
    Pick(usize, usize, usize),
    /// A curve through the points at an index of `Behave::curves`, or its slope.
    Curve(usize, usize),
    CurveSlope(usize, usize),
}

impl Node {
    fn operands(self) -> [Option<usize>; 3] {
        match self {
            Self::Const(_)
            | Self::Unknown(_)
            | Self::Time
            | Self::Temperature
            | Self::Frequency => [None; 3],
            Self::Call(_, a) | Self::Curve(a, _) | Self::CurveSlope(a, _) => [Some(a), None, None],
            Self::Pair(_, a, b) | Self::Binary(_, a, b) => [Some(a), Some(b), None],
            Self::Pick(a, b, c) => [Some(a), Some(b), Some(c)],
        }
    }

    /// The same node with each operand at its new place.
    fn moved(self, place: &[usize]) -> Self {
        match self {
            Self::Call(name, a) => Self::Call(name, place[a]),
            Self::Curve(a, curve) => Self::Curve(place[a], curve),
            Self::CurveSlope(a, curve) => Self::CurveSlope(place[a], curve),
            Self::Pair(name, a, b) => Self::Pair(name, place[a], place[b]),
            Self::Binary(op, a, b) => Self::Binary(op, place[a], place[b]),
            Self::Pick(a, b, c) => Self::Pick(place[a], place[b], place[c]),
            leaf => leaf,
        }
    }
}

#[derive(Debug)]
enum Curve {
    Line(Vec<f64>),
    /// The smoothed table of an E or G source.
    Smooth(f64, Vec<f64>),
}

#[derive(Debug, Default)]
pub(crate) struct Behave {
    nodes: Vec<Node>,
    curves: Vec<Curve>,
    /// The node of the value. Those after it belong to the slopes.
    root: usize,
    /// Each unknown of the expression and the node of its slope.
    slopes: Vec<(usize, usize)>,
    /// Nodes of the numbers in the slopes, by their bits.
    numbers: HashMap<u64, usize>,
}

/// The circuit state an expression can read besides the unknowns.
#[derive(Clone, Copy)]
pub(crate) struct At {
    pub(crate) time: f64,
    pub(crate) frequency: f64,
    pub(crate) temperature: f64,
    pub(crate) gmin: f64,
}

pub(crate) fn bind(
    c: &crate::Circuit,
    text: &str,
    rows: std::ops::Range<usize>,
) -> Result<Arc<Behave>, String> {
    let program = Program::parse(text, c.limits)?;
    let mut tree = Behave::default();
    let mut names = Vec::with_capacity(program.names.len());
    for n in &program.names {
        names.push(if let Some(row) = n.strip_prefix(crate::dynamic::PREFIX) {
            let row = row.parse().ok().filter(|i| rows.contains(i));
            Name::Across(row.ok_or("Invalid internal state reference")?, None)
        } else if n.starts_with("v(") || n.starts_with("i(") {
            let (i, j) = crate::analysis::output(c, n)?;
            Name::Across(i, n.contains(',').then_some(j))
        } else {
            Name::Plain(match n.as_str() {
                "time" => Node::Time,
                "temper" => Node::Temperature,
                "hertz" => Node::Frequency,
                _ => Node::Const(expr::constant(n).ok_or_else(|| expr::unknown(n))?),
            })
        });
    }
    let mut place = Vec::with_capacity(program.steps.len());
    for step in &program.steps {
        let node = tree.step(&program, step, &names, &place)?;
        place.push(node);
    }
    tree.root = tree.nodes.len() - 1;
    debug_assert_eq!(place.last(), Some(&tree.root));
    tree.differentiate(c.limits)?;
    tree.prune();
    Ok(Arc::new(tree))
}

/// What a name in the expression reads.
enum Name {
    /// An unknown, or the difference of two.
    Across(usize, Option<usize>),
    Plain(Node),
}

// Building. `binary`, `call` and `pick` simplify exactly as `mkb` and `mkf` do.
impl Behave {
    fn push(&mut self, node: Node) -> usize {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    fn number(&mut self, value: f64) -> usize {
        if let Some(&node) = self.numbers.get(&value.to_bits()) {
            return node;
        }
        let node = self.push(Node::Const(value));
        self.numbers.insert(value.to_bits(), node);
        node
    }

    fn constant(&self, node: usize) -> Option<f64> {
        match self.nodes[node] {
            Node::Const(value) => Some(value),
            _ => None,
        }
    }

    /// The node of one parsed operation, without any simplification.
    fn step(
        &mut self,
        program: &Program,
        step: &Step,
        names: &[Name],
        place: &[usize],
    ) -> Result<usize, String> {
        let node = match step {
            Step::Num(n) => Node::Const(*n),
            Step::Name(k) => match names[*k] {
                Name::Plain(node) => node,
                Name::Across(i, None) => Node::Unknown(i),
                Name::Across(i, Some(j)) => {
                    let i = self.push(Node::Unknown(i));
                    let j = self.push(Node::Unknown(j));
                    Node::Binary(Op::Minus, i, j)
                }
            },
            Step::Neg(a) => Node::Call("-", place[*a]),
            Step::Not(a) => Node::Call("eq0", place[*a]),
            Step::Binary(op, a, b) => {
                let (a, b) = (place[*a], place[*b]);
                // A comparison tests a difference, and logic tests a sum.
                let compared = match op {
                    Op::Eq => Some("eq0"),
                    Op::Ne => Some("ne0"),
                    Op::Lt => Some("lt0"),
                    Op::Le => Some("le0"),
                    Op::Gt => Some("gt0"),
                    Op::Ge => Some("ge0"),
                    _ => None,
                };
                match op {
                    Op::And | Op::Or => {
                        let test = if *op == Op::And { "eq0" } else { "ne0" };
                        let a = self.push(Node::Call(test, a));
                        let b = self.push(Node::Call(test, b));
                        Node::Call(test, self.push(Node::Binary(Op::Plus, a, b)))
                    }
                    Op::Backslash => Node::Call("int", self.push(Node::Binary(Op::Slash, a, b))),
                    _ => match compared {
                        Some(test) => Node::Call(test, self.push(Node::Binary(Op::Minus, a, b))),
                        None => Node::Binary(*op, a, b),
                    },
                }
            }
            Step::Pick(c, a, b) => Node::Pick(place[*c], place[*a], place[*b]),
            Step::Call(name, args) => {
                let ids: Vec<_> = program.args[args.clone()]
                    .iter()
                    .map(|&k| place[k])
                    .collect();
                match (*name, &ids[..]) {
                    ("pow" | "pwr" | "min" | "max", &[a, b]) => Node::Pair(name, a, b),
                    ("ternary_fcn" | "if", &[c, a, b]) => Node::Pick(c, a, b),
                    // LIMIT(x, low, high), where the upper bound wins.
                    ("limit", &[x, low, high]) => {
                        Node::Pair("min", self.push(Node::Pair("max", x, low)), high)
                    }
                    ("sqr", &[a]) => Node::Binary(Op::Star, a, a),
                    ("arctan", &[a]) => Node::Call("atan", a),
                    ("pwl", [x, points @ ..]) => {
                        let curve = Curve::Line(self.points(points)?);
                        self.curve(*x, curve)?
                    }
                    ("__table", [x, smooth, points @ ..]) => {
                        let smooth = self.points(&[*smooth])?[0];
                        let curve = Curve::Smooth(smooth, self.points(points)?);
                        self.curve(*x, curve)?
                    }
                    (_, &[a]) => Node::Call(name, a),
                    _ => return Err(random()),
                }
            }
            // Every node is evaluated, so there is nothing to skip.
            Step::SkipIfZero(..) | Step::SkipUnlessZero(..) | Step::Skip(_) => Node::Const(0.),
        };
        Ok(self.push(node))
    }

    /// The values of constant operands.
    fn points(&self, ids: &[usize]) -> Result<Vec<f64>, String> {
        let at = At {
            time: f64::NAN,
            frequency: f64::NAN,
            temperature: f64::NAN,
            gmin: 0.,
        };
        // An unknown would read the empty solution as not a number.
        let values = self.run(self.nodes.len(), at, &[]);
        let value = |&k: &usize| values.get(k).ok().filter(|v| v.is_finite());
        let values: Option<_> = ids.iter().map(value).collect();
        values.ok_or("The points of a curve must be constant".into())
    }

    fn curve(&mut self, x: usize, curve: Curve) -> Result<Node, String> {
        curve.at(0.)?;
        self.curves.push(curve);
        Ok(Node::Curve(x, self.curves.len() - 1))
    }

    fn binary(&mut self, op: Op, l: usize, r: usize) -> usize {
        let (a, b) = (self.constant(l), self.constant(r));
        if let (Some(a), Some(b)) = (a, b) {
            return self.number(match op {
                Op::Star => a * b,
                Op::Slash => a / b,
                Op::Plus => a + b,
                Op::Minus => a - b,
                _ => a.powf(b),
            });
        }
        match (op, a, b) {
            (Op::Star | Op::Slash, Some(0.), _) => l,
            (Op::Star, _, Some(0.)) => r,
            (Op::Star, Some(1.), _) => r,
            (Op::Star | Op::Slash, _, Some(1.)) => l,
            (Op::Plus, Some(0.), _) => r,
            (Op::Plus | Op::Minus, _, Some(0.)) => l,
            (Op::Minus, Some(0.), _) => self.call("-", r),
            (Op::Caret, _, Some(0.)) => self.number(1.),
            (Op::Caret, _, Some(1.)) => l,
            _ => self.push(Node::Binary(op, l, r)),
        }
    }

    fn call(&mut self, name: &'static str, a: usize) -> usize {
        match self.constant(a) {
            Some(x) => self.number(unary(name, x)),
            None => self.push(Node::Call(name, a)),
        }
    }

    fn pick(&mut self, test: usize, a: usize, b: usize) -> usize {
        match (self.constant(test), self.constant(a), self.constant(b)) {
            (Some(test), ..) => {
                if test != 0. {
                    a
                } else {
                    b
                }
            }
            (_, Some(x), Some(y)) if x == y => a,
            _ => self.push(Node::Pick(test, a, b)),
        }
    }

    /// Builds the slope by each unknown.
    fn differentiate(&mut self, limits: crate::Limits) -> Result<(), String> {
        let mut parent = vec![usize::MAX; self.root + 1];
        let mut leaves = std::collections::BTreeMap::<usize, Vec<usize>>::new();
        for (k, node) in self.nodes.iter().enumerate() {
            if let Node::Unknown(row) = *node {
                leaves.entry(row).or_default().push(k);
            }
            for a in node.operands().into_iter().flatten() {
                parent[a] = k;
            }
        }
        let zero = self.number(0.);
        // Slopes of the operations that do not read the unknown. They are zero,
        // or not a number for `sqrt(0)` and the like.
        let mut slope = vec![zero; self.root + 1];
        for k in 0..=self.root {
            slope[k] = self.slope(k, &slope);
        }
        let still = slope.clone();
        let mut met = vec![false; self.root + 1];
        for (row, leaves) in leaves {
            let mut reached = Vec::new();
            for leaf in leaves {
                let one = self.number(1.);
                slope[leaf] = one;
                let mut k = leaf;
                while k != usize::MAX && !met[k] {
                    met[k] = true;
                    reached.push(k);
                    k = parent[k];
                }
            }
            reached.sort_unstable();
            for &k in &reached {
                if !matches!(self.nodes[k], Node::Unknown(_)) {
                    slope[k] = self.slope(k, &slope);
                }
            }
            self.slopes.push((row, slope[self.root]));
            for k in reached {
                slope[k] = still[k];
                met[k] = false;
            }
            if limits.exceeds(self.nodes.len(), MAX_NODES) {
                return Err("The slopes of an expression need too many operations".into());
            }
        }
        Ok(())
    }

    /// Drops the nodes that neither the value nor a slope reads.
    fn prune(&mut self) {
        self.numbers = HashMap::new();
        let mut used = vec![false; self.nodes.len()];
        used[self.root] = true;
        for &(_, slope) in &self.slopes {
            used[slope] = true;
        }
        for k in (0..self.nodes.len()).rev() {
            if used[k] {
                for a in self.nodes[k].operands().into_iter().flatten() {
                    used[a] = true;
                }
            }
        }
        let mut place = vec![usize::MAX; self.nodes.len()];
        let mut kept = 0;
        for k in 0..self.nodes.len() {
            if used[k] {
                place[k] = kept;
                self.nodes[kept] = self.nodes[k].moved(&place);
                kept += 1;
            }
        }
        self.nodes.truncate(kept);
        self.nodes.shrink_to_fit();
        self.root = place[self.root];
        for (_, slope) in &mut self.slopes {
            *slope = place[*slope];
        }
    }

    /// `PTdifferentiate` of node `k`, given the slopes `d` of its operands.
    fn slope(&mut self, k: usize, d: &[usize]) -> usize {
        let (first, second) = match self.nodes[k] {
            Node::Binary(op, a, b) => {
                return match op {
                    Op::Plus | Op::Minus => self.binary(op, d[a], d[b]),
                    Op::Star => {
                        let l = self.binary(Op::Star, d[a], b);
                        let r = self.binary(Op::Star, a, d[b]);
                        self.binary(Op::Plus, l, r)
                    }
                    Op::Slash => {
                        let l = self.binary(Op::Star, d[a], b);
                        let r = self.binary(Op::Star, a, d[b]);
                        let top = self.binary(Op::Minus, l, r);
                        let two = self.number(2.);
                        let square = self.binary(Op::Caret, b, two);
                        self.binary(Op::Slash, top, square)
                    }
                    Op::Caret => self.power_slope("^", a, b, d),
                    _ => {
                        // x % y is x - y * trunc(x / y).
                        let ratio = self.binary(Op::Slash, a, b);
                        let whole = self.call("int", ratio);
                        let r = self.binary(Op::Star, whole, d[b]);
                        self.binary(Op::Minus, d[a], r)
                    }
                };
            }
            Node::Pair(name @ ("pow" | "pwr"), a, b) => return self.power_slope(name, a, b, d),
            Node::Pair(name, a, b) => {
                let difference = self.binary(Op::Minus, a, b);
                let test = if name == "min" { "lt0" } else { "gt0" };
                let test = self.call(test, difference);
                return self.pick(test, d[a], d[b]);
            }
            Node::Pick(test, a, b) => return self.pick(test, d[a], d[b]),
            Node::Curve(a, curve) => (self.push(Node::CurveSlope(a, curve)), a),
            Node::Call(name, a) => (self.call_slope(name, a), a),
            _ => return self.number(0.),
        };
        self.binary(Op::Star, first, d[second])
    }

    /// Slope of `a ^ b`, `pow(a, b)` or `pwr(a, b)`. An exponent that is a
    /// plain number is lowered by one in the function of the other sign rule.
    fn power_slope(&mut self, name: &'static str, a: usize, b: usize, d: &[usize]) -> usize {
        let (own, other) = if name == "pwr" {
            ("pwr", "pow")
        } else {
            ("pow", "pwr")
        };
        if let Some(y) = self.constant(b) {
            let y = [y, y - 1.].map(|y| self.number(y));
            let lowered = self.push(Node::Pair(other, a, y[1]));
            let factor = self.binary(Op::Star, y[0], lowered);
            return self.binary(Op::Star, factor, d[a]);
        }
        let value = self.push(Node::Pair(own, a, b));
        let size = self.call("abs", a);
        let log = self.call("ln", size);
        let by_exponent = self.binary(Op::Star, d[b], log);
        if own == "pow" && self.constant(a).is_some() {
            return self.binary(Op::Star, value, by_exponent);
        }
        let ratio = self.binary(Op::Slash, d[a], a);
        let by_base = self.binary(Op::Star, b, ratio);
        let sum = self.binary(Op::Plus, by_base, by_exponent);
        self.binary(Op::Star, value, sum)
    }

    /// Slope of a function by its argument.
    fn call_slope(&mut self, name: &'static str, a: usize) -> usize {
        let one = self.number(1.);
        let two = self.number(2.);
        let square = |tree: &mut Self, a| tree.binary(Op::Caret, a, two);
        match name {
            "abs" => self.call("sgn", a),
            "acos" | "asin" | "atanh" => {
                let square = square(self, a);
                let rest = self.binary(Op::Minus, one, square);
                if name == "atanh" {
                    return self.binary(Op::Slash, one, rest);
                }
                let root = self.call("sqrt", rest);
                let top = self.number(if name == "acos" { -1. } else { 1. });
                self.binary(Op::Slash, top, root)
            }
            "acosh" | "asinh" => {
                let op = if name == "acosh" { Op::Minus } else { Op::Plus };
                let square = square(self, a);
                let sum = self.binary(op, square, one);
                let root = self.call("sqrt", sum);
                self.binary(Op::Slash, one, root)
            }
            "atan" => {
                let square = square(self, a);
                let sum = self.binary(Op::Plus, square, one);
                self.binary(Op::Slash, one, sum)
            }
            "cos" => {
                let sin = self.call("sin", a);
                self.call("-", sin)
            }
            "sin" => self.call("cos", a),
            "cosh" => self.call("sinh", a),
            "sinh" => self.call("cosh", a),
            "exp" => self.call("exp", a),
            "ln" | "log" => self.binary(Op::Slash, one, a),
            "log10" => {
                let top = self.number(LOG10_E);
                self.binary(Op::Slash, top, a)
            }
            "sqrt" => {
                let root = self.call("sqrt", a);
                let twice = self.binary(Op::Star, two, root);
                self.binary(Op::Slash, one, twice)
            }
            "tan" | "tanh" => {
                let op = if name == "tan" { Op::Plus } else { Op::Minus };
                let value = self.call(name, a);
                let square = square(self, value);
                self.binary(op, one, square)
            }
            "uramp" => self.call("u", a),
            "u2" => {
                let low = self.call("u", a);
                let shifted = self.binary(Op::Minus, a, one);
                let high = self.call("u", shifted);
                self.binary(Op::Minus, low, high)
            }
            "-" => self.number(-1.),
            _ => self.number(0.),
        }
    }
}

/// Values of nodes, and the node that failed in each one that has none.
struct Values(Vec<f64>, Vec<Option<usize>>);

impl Values {
    fn get(&self, k: usize) -> Result<f64, usize> {
        self.1[k].map_or(Ok(self.0[k]), Err)
    }
}

impl Behave {
    /// Values of the first `count` nodes. A failure spreads only to the nodes
    /// that need its value, as if each were evaluated on demand.
    fn run(&self, count: usize, at: At, x: &[f64]) -> Values {
        let fudge = at.gmin * 1e-20;
        let mut out = Values(Vec::with_capacity(count), Vec::with_capacity(count));
        for (k, node) in self.nodes[..count].iter().enumerate() {
            let value = || -> Result<f64, usize> {
                // ngspice takes HUGE for an argument out of range.
                let checked = |v: f64| if v == f64::INFINITY { Err(k) } else { Ok(v) };
                match *node {
                    Node::Const(value) => Ok(value),
                    Node::Unknown(row) => Ok(x.get(row).copied().unwrap_or(f64::NAN)),
                    Node::Time => Ok(at.time),
                    Node::Temperature => Ok(at.temperature),
                    Node::Frequency => Ok(at.frequency),
                    Node::Call(name, a) => checked(unary(name, out.get(a)?)),
                    Node::Pair(name, a, b) => {
                        let (a, b) = (out.get(a)?, out.get(b)?);
                        checked(match name {
                            "pow" => pow(a, b),
                            "pwr" => pwr(a, b),
                            "min" => {
                                if a > b {
                                    b
                                } else {
                                    a
                                }
                            }
                            _ => {
                                if a > b {
                                    a
                                } else {
                                    b
                                }
                            }
                        })
                    }
                    Node::Binary(op, a, b) => {
                        let (a, b) = (out.get(a)?, out.get(b)?);
                        checked(match op {
                            Op::Plus => a + b,
                            Op::Minus => a - b,
                            Op::Star => a * b,
                            Op::Slash => divide(a, b, fudge),
                            Op::Percent => a % b,
                            _ => caret(a, b),
                        })
                    }
                    Node::Pick(test, a, b) => out.get(if out.get(test)? != 0. { a } else { b }),
                    Node::Curve(a, curve) => {
                        checked(self.curves[curve].at(out.get(a)?).map_or(f64::NAN, |c| c.0))
                    }
                    Node::CurveSlope(a, curve) => {
                        checked(self.curves[curve].at(out.get(a)?).map_or(f64::NAN, |c| c.1))
                    }
                }
            }();
            out.0.push(value.unwrap_or(f64::NAN));
            out.1.push(value.err());
        }
        out
    }

    fn checked(&self, values: &Values, k: usize) -> Result<f64, String> {
        match values.get(k) {
            Ok(v) if v.is_finite() => Ok(v),
            Err(k) => Err(match self.nodes[k] {
                Node::Call(name, a) => {
                    format!("{} is out of range for `{name}`", values.0[a])
                }
                _ => "Expression is not a finite number".into(),
            }),
            Ok(_) => Err("Expression is not a finite number".into()),
        }
    }

    /// Whether the value follows the frequency of a small-signal analysis.
    pub(crate) fn reads_frequency(&self) -> bool {
        self.nodes.iter().any(|n| matches!(n, Node::Frequency))
    }

    pub(crate) fn value(&self, at: At, x: &[f64]) -> Result<f64, String> {
        self.checked(&self.run(self.root + 1, at, x), self.root)
    }

    /// The value, and its derivative by each unknown it reads.
    pub(crate) fn slopes(
        &self,
        at: At,
        x: &[f64],
        mut stamp: impl FnMut(usize, f64),
    ) -> Result<f64, String> {
        let values = self.run(self.nodes.len(), at, x);
        let value = self.checked(&values, self.root)?;
        for &(row, slope) in &self.slopes {
            let slope = self.checked(&values, slope);
            let slope = slope.map_err(|e| format!("Slope of an expression: {e}"))?;
            // Ground is not an unknown, but its slope must have a value too.
            if row != 0 {
                stamp(row, slope);
            }
        }
        Ok(value)
    }
}

impl Curve {
    /// Value and slope.
    fn at(&self, x: f64) -> Result<(f64, f64), String> {
        match self {
            Self::Line(points) => Ok((expr::pwl(x, points)?, pwl_slope(x, points))),
            Self::Smooth(smooth, points) => crate::behavior::table(x, *smooth, points),
        }
    }
}

fn random() -> String {
    "Use random functions in a parameter, outside the iterative solver".into()
}

fn unary(name: &str, x: f64) -> f64 {
    match name {
        "-" => -x,
        "acos" => x.acos(),
        "acosh" => x.acosh(),
        "asin" => x.asin(),
        "atanh" => x.atanh(),
        "cos" => modulus(x, 2. * PI).cos(),
        "sin" => modulus(x, 2. * PI).sin(),
        "tan" => modulus(x, PI).tan(),
        "exp" if x > 227.9559242 => 1e99,
        "exp" => x.exp(),
        "ln" | "log" | "log10" | "sqrt" if x < 0. => f64::INFINITY,
        "ln" | "log" | "log10" if x == 0. => -1e99,
        "ln" | "log" => x.ln(),
        // These two are also defined for a value that is not a number.
        "uramp" if x.is_nan() => x,
        "u2" if x.is_nan() => 1.,
        _ => expr::apply(name, &[x]).unwrap_or(f64::NAN),
    }
}

/// ngspice reduces the argument of a trigonometric function first, with a
/// 32-bit count of the periods that takes its lowest value on overflow.
fn modulus(x: f64, limit: f64) -> f64 {
    let whole = (x / limit).trunc();
    let fits = (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&whole);
    x - limit * if fits { whole } else { f64::from(i32::MIN) }
}

/// Division moves the divisor away from zero by a tiny amount.
fn divide(x: f64, y: f64, fudge: f64) -> f64 {
    let y = if y >= 0. { y + fudge } else { y - fudge };
    if y == 0. {
        f64::INFINITY
    } else {
        x / y
    }
}

/// A negative base needs an exponent within a few units of an integer.
fn negative_power(x: f64, y: f64) -> f64 {
    let whole = y.round_ties_even();
    let near = whole.to_bits().abs_diff(y.to_bits()) <= 10 || whole == y;
    if near {
        x.powf(y.round())
    } else {
        0.
    }
}

/// The `^` operator.
fn caret(x: f64, y: f64) -> f64 {
    if x >= 0. {
        x.powf(y)
    } else {
        negative_power(x, y)
    }
}

/// `pow(x, y)`, which is 0 at a zero base for every exponent.
fn pow(x: f64, y: f64) -> f64 {
    if x == 0. {
        0.
    } else {
        caret(x, y)
    }
}

/// `pwr(x, y)`, which keeps the sign of the base.
fn pwr(x: f64, y: f64) -> f64 {
    if x < 0. {
        -(-x).powf(y)
    } else {
        x.powf(y)
    }
}

/// ngspice looks for the segment as if the abscissae were increasing.
fn pwl_slope(x: f64, points: &[f64]) -> f64 {
    let (mut low, mut high) = (0, points.len() / 2 - 1);
    while high - low > 1 {
        let k = (low + high) / 2;
        if points[2 * k] > x {
            high = k;
        } else {
            low = k;
        }
    }
    (points[2 * high + 1] - points[2 * low + 1]) / (points[2 * high] - points[2 * low])
}
