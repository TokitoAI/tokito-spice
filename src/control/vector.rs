//! Precedence parser for vector arithmetic. Scalars broadcast, waveform
//! lengths must agree, and every intermediate consumes the same work quota.
use super::*;
use crate::matrix::Z;

pub(super) fn evaluate<'a>(
    plot: &IPlot,
    text: &'a str,
    work: &mut usize,
    budget: &mut Budget<'_>,
) -> Result<(Vector, &'a str), String> {
    let mut reader = Reader {
        plot,
        text,
        work,
        budget,
    };
    let value = reader.expr(0, 0)?;
    if reader.text.len() == text.len() {
        return Err("Missing expression".into());
    }
    Ok((value, reader.text))
}

struct Reader<'a, 'b, 'c> {
    plot: &'b IPlot,
    text: &'a str,
    work: &'b mut usize,
    budget: &'b mut Budget<'c>,
}

fn sample(x: &Vector, i: usize) -> Z {
    let (re, im) = x.at(if x.len() == 1 { 0 } else { i });
    Z::new(re, im)
}

fn build(n: usize, complex: bool, mut f: impl FnMut(usize) -> Z) -> Result<Vector, String> {
    let mut v = Vector {
        re: Vec::with_capacity(n),
        im: complex.then(|| Vec::with_capacity(n)),
    };
    for i in 0..n {
        let z = f(i);
        if !z.is_finite() {
            return Err("Non-finite vector result".into());
        }
        v.re.push(z.re);
        if let Some(im) = &mut v.im {
            im.push(z.im);
        }
    }
    Ok(v)
}

impl Reader<'_, '_, '_> {
    fn charge(&mut self, n: usize) -> Result<(), String> {
        if !self.budget.limits.bounded() {
            return Ok(());
        }
        *self.work = self
            .work
            .checked_sub(n)
            .ok_or_else(|| self.budget.resource(n, "Vector work limit exceeded"))?;
        Ok(())
    }
    fn take(&mut self, c: char) -> bool {
        if let Some(rest) = self.text.trim_start().strip_prefix(c) {
            self.text = rest.trim_start();
            true
        } else {
            false
        }
    }
    fn expr(&mut self, min: u8, depth: usize) -> Result<Vector, String> {
        if depth > 32 {
            return Err("Vector expression nesting limit exceeded".into());
        }
        let mut left = if self.take('-') {
            let mut v = self.expr(3, depth + 1)?;
            for x in v.re.iter_mut().chain(v.im.iter_mut().flatten()) {
                *x = -*x;
            }
            v
        } else if self.take('+') {
            self.expr(3, depth + 1)?
        } else if self.take('(') {
            let v = self.expr(0, depth + 1)?;
            if !self.take(')') {
                return Err("Missing closing parenthesis".into());
            }
            v
        } else {
            self.atom(depth)?
        };
        loop {
            if self.take('[') {
                let (index, rest) = self.text.split_once(']').ok_or("Missing closing bracket")?;
                let i = index
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| "Expected a non-negative vector index")?;
                if i >= left.len() {
                    return Err("Vector index out of bounds".into());
                }
                left = build(1, left.is_complex(), |_| sample(&left, i))?;
                self.text = rest;
                continue;
            }
            let text = self.text.trim_start();
            let Some(op) = text.chars().next() else {
                self.text = text;
                break;
            };
            let precedence = match op {
                '+' | '-' => 1,
                '*' | '/' => 2,
                '^' => 3,
                _ => {
                    self.text = text;
                    break;
                }
            };
            if precedence < min {
                break;
            }
            self.text = text[1..].trim_start();
            let right = self.expr(precedence + u8::from(op != '^'), depth + 1)?;
            let n = left.len().max(right.len());
            if left.len() != 1 && right.len() != 1 && left.len() != right.len() {
                return Err("Mismatched vector lengths".into());
            }
            self.charge(n)?;
            let complex = left.is_complex() || right.is_complex();
            left = build(n, complex, |i| {
                let (a, b) = (sample(&left, i), sample(&right, i));
                match op {
                    '+' => a + b,
                    '-' => a - b,
                    '*' => a * b,
                    '/' => a / b,
                    _ if !complex => Z::from(a.re.powf(b.re)),
                    _ if a == Z::ZERO && b.re > 0. => Z::ZERO,
                    _ => {
                        let z = Z::new(a.abs().ln(), a.arg()) * b;
                        Z::new(z.im.cos(), z.im.sin()) * z.re.exp()
                    }
                }
            })?;
        }
        Ok(left)
    }
    fn lookup(&mut self, key: &str) -> Result<Vector, String> {
        if key == "0" {
            return Ok(Vector::scalar(0.));
        }
        let i = self
            .plot
            .find(key)
            .ok_or_else(|| format!("Unknown vector `{key}`"))?;
        let slot = &self.plot.slots[i];
        self.charge(slot.data.len())?;
        Ok(slot.data.clone())
    }
    fn atom(&mut self, depth: usize) -> Result<Vector, String> {
        let text = self.text.trim_start();
        let numeric = text.starts_with(|c: char| c.is_ascii_digit() || c == '.');
        let mut end = 0;
        for (i, c) in text.char_indices() {
            if c.is_ascii_alphanumeric()
                || "_.#:@".contains(c)
                || (numeric && i > 0 && text.as_bytes()[i - 1] == b'e' && matches!(c, '+' | '-'))
            {
                end = i + 1;
            } else {
                break;
            }
        }
        if end == 0 {
            return Err(format!("Expected vector or number near `{text}`"));
        }
        let name = &text[..end];
        self.text = &text[end..];
        if numeric {
            return number(name).map(Vector::scalar);
        }
        if !self.take('(') {
            return match name {
                "pi" => Ok(Vector::scalar(std::f64::consts::PI)),
                _ => self.lookup(name),
            };
        }
        if matches!(
            name,
            "v" | "i" | "vm" | "vr" | "vi" | "vp" | "vdb" | "im" | "ir" | "ii" | "ip" | "idb"
        ) {
            let (nodes, rest) = self
                .text
                .split_once(')')
                .ok_or("Missing closing parenthesis")?;
            self.text = rest;
            let mut parts = nodes.split(',').map(str::trim);
            let first = parts.next().unwrap_or("");
            let mut value = if name.starts_with('i') {
                self.lookup(&format!("{first}#branch"))?
            } else {
                self.lookup(first)?
            };
            if let Some(second) = parts.next() {
                if name.starts_with('i') || parts.next().is_some() {
                    return Err("Invalid terminal count".into());
                }
                let other = self.lookup(second)?;
                let n = value.len().max(other.len());
                if value.len() != 1 && other.len() != 1 && value.len() != other.len() {
                    return Err("Mismatched terminal vectors".into());
                }
                value = build(n, value.is_complex() || other.is_complex(), |i| {
                    sample(&value, i) - sample(&other, i)
                })?;
            }
            return match &name[1..] {
                "" => Ok(value),
                suffix => self.function(
                    match suffix {
                        "r" => "real",
                        "i" => "imag",
                        "p" => "ph",
                        "m" => "mag",
                        _ => "db",
                    },
                    value,
                ),
            };
        }
        let v = self.expr(0, depth + 1)?;
        if !self.take(')') {
            return Err(format!("Expected one argument to {name}"));
        }
        self.function(name, v)
    }
    fn function(&mut self, name: &str, v: Vector) -> Result<Vector, String> {
        let n = v.len();
        let complex = v.is_complex();
        self.charge(n)?;
        let at = |i| sample(&v, i);
        match name {
            "length" => Ok(Vector::scalar(n as f64)),
            "mean" => build(1, complex, |_| {
                (0..n).fold(Z::ZERO, |sum, i| sum + at(i)) * (1. / n as f64)
            }),
            "vecmin" | "vecmax" if !complex => Ok(Vector::scalar(
                v.re.into_iter()
                    .reduce(if name == "vecmin" { f64::min } else { f64::max })
                    .ok_or("Empty vector")?,
            )),
            "avg" => {
                let mut sum = Z::ZERO;
                build(n, complex, |i| {
                    sum += at(i);
                    sum * (1. / (i + 1) as f64)
                })
            }
            "integ" | "deriv" if n == self.plot.xs.len() && n > 1 => {
                let x = &self.plot.xs;
                let mut sum = Z::ZERO;
                build(n, complex, |i| {
                    if name == "integ" {
                        if i > 0 {
                            sum += (at(i - 1) + at(i)) * (0.5 * (x[i] - x[i - 1]));
                        }
                        sum
                    } else {
                        let l = i.saturating_sub(1);
                        let r = (i + 1).min(n - 1);
                        let slope = |a, b| (at(b) - at(a)) * (1. / (x[b] - x[a]));
                        if i == l || i == r {
                            slope(l, r)
                        } else {
                            let t = (x[i] - x[l]) / (x[r] - x[l]);
                            slope(l, i) * (1. - t) + slope(i, r) * t
                        }
                    }
                })
            }
            "conj" => build(n, complex, |i| at(i).conj()),
            "real" | "imag" | "mag" | "abs" | "ph" | "phase" | "db" => build(n, false, |i| {
                let z = at(i);
                Z::from(match name {
                    "real" => z.re,
                    "imag" => z.im,
                    "ph" | "phase" => z.arg(),
                    "db" => 20. * z.abs().log10(),
                    _ => z.abs(),
                })
            }),
            "sqrt" | "sin" | "cos" | "tan" | "exp" | "ln" | "log" | "floor" | "ceil"
                if !complex =>
            {
                build(n, false, |i| {
                    let x = at(i).re;
                    Z::from(match name {
                        "sqrt" => x.sqrt(),
                        "sin" => x.sin(),
                        "cos" => x.cos(),
                        "tan" => x.tan(),
                        "exp" => x.exp(),
                        "ln" => x.ln(),
                        "log" => x.log10(),
                        "floor" => x.floor(),
                        _ => x.ceil(),
                    })
                })
            }
            _ => Err(format!(
                "Unsupported vector function or operand for `{name}`"
            )),
        }
    }
}
