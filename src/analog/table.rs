//! Inline complex transfer data and differential analog gates.
use super::*;
use crate::matrix::Z;

#[derive(Debug, Clone)]
pub(crate) struct Transfer(Arc<[(f64, Z)]>);
impl Transfer {
    pub(super) fn parse(p: &mut Fields) -> Result<Self, String> {
        if p.0.contains_key("file") {
            return Err("xfer needs inline table data. External files are unsupported".into());
        }
        let table = p.vector("table")?;
        let span = p.scalar("span", 3.)?;
        let offset = p.scalar("offset", 1.)?;
        if span.fract() != 0.
            || offset.fract() != 0.
            || span < 3.
            || offset < 1.
            || offset + 2. > span
            || span > table.len() as f64
            || !table.len().is_multiple_of(span as usize)
        {
            return Err(
                "xfer requires complete rows with a frequency and a pair of values at offset"
                    .into(),
            );
        }
        let ri = p.flag("r_i", false)?;
        let db = p.flag("db", true)?;
        let rad = p.flag("rad", false)?;
        let mut values = Vec::new();
        let mut last = 0.;
        for row in table.chunks_exact(span as usize) {
            let j = offset as usize;
            let (f, a, b) = (row[0], row[j], row[j + 1]);
            if f < last {
                return Err("xfer frequencies must be nonnegative and nondecreasing".into());
            }
            let z = if ri {
                Z::new(a, b)
            } else {
                Z::from_polar(
                    if db { 10_f64.powf(a / 20.) } else { a },
                    if rad { b } else { b.to_radians() },
                )
            };
            if !z.re.is_finite() || !z.im.is_finite() {
                return Err("xfer coefficient overflow".into());
            }
            values.push((f, z));
            last = f;
        }
        Ok(Self(values.into()))
    }
    pub(super) fn dc(&self) -> f64 {
        self.0[0].1.re
    }
    fn gain(&self, f: f64) -> Z {
        let v = &self.0;
        if f <= v[0].0 {
            return v[0].1;
        }
        let i = v.partition_point(|r| r.0 <= f);
        let (a, x) = v[i - 1];
        if let Some(&(b, y)) = v.get(i) {
            let u = (f - a) / (b - a);
            x * (1. - u) + y * u
        } else {
            x
        }
    }
}

// A private AC unknown carries H(f) times the differential input. This
// makes voltage and current outputs, including current probes, use exactly
// the same interpolated value. The matrix header retains only shared data.
#[derive(Clone, Debug)]
pub(crate) enum Stamp {
    Line(rf::Branch, [usize; 4]),
    Table {
        row: usize,
        p: usize,
        n: usize,
        transfer: Transfer,
    },
}
impl Stamp {
    pub(super) fn attach(y: &mut Load, row: usize, input: &PortSpec, h: &Transfer) {
        y.stamp(row, row, 1., 0.);
        Self::Table {
            row,
            p: input.node,
            n: input.neg,
            transfer: h.clone(),
        }
        .push(y)
    }
    pub(super) fn push(self, y: &mut Load) {
        let stamp = self;
        if let Some(m) = &mut y.jac {
            m.xfer.push(stamp)
        } else if let Some(m) = &mut y.sparse {
            m.xfer.push(stamp)
        }
    }
}
pub(crate) fn ac_fixup(
    mut stamp: impl FnMut(usize, usize, Z),
    transfers: &[Stamp],
    frequency: f64,
) {
    for s in transfers {
        match s {
            Stamp::Line(branch, currents) => branch.ac(&mut stamp, currents, frequency),
            Stamp::Table {
                row,
                p,
                n,
                transfer,
            } => {
                let h = transfer.gain(frequency);
                if *p != 0 {
                    stamp(*row, *p, -h)
                }
                if *n != 0 {
                    stamp(*row, *n, h)
                }
            }
        }
    }
}

#[derive(Debug)]
pub(crate) struct Gate {
    x: Vec<f64>,
    y: Vec<f64>,
    largest: bool,
    reverse: bool,
}
impl Gate {
    pub(super) fn parse(p: &mut Fields) -> Result<Self, String> {
        let x = p.vector("x")?;
        let y = p.vector("y")?;
        if x.len() != y.len() || x.len() < 2 || x.windows(2).any(|a| a[1] <= a[0]) {
            return Err("multi_input_pwl requires paired x and y values with increasing x".into());
        }
        let (largest, reverse) = match p.0.remove("model").as_deref().unwrap_or("and") {
            "and" => (false, false),
            "nand" => (false, true),
            "or" => (true, false),
            "nor" => (true, true),
            _ => return Err("multi_input_pwl expects one of and, nand, or, nor".into()),
        };
        Ok(Self {
            x,
            y,
            largest,
            reverse,
        })
    }
    pub(super) fn ports(
        tokens: &[String],
        host: &mut dyn mixed::Host,
    ) -> Result<Vec<mixed::ConnData>, String> {
        let mut t = tokens.to_vec();
        if !t[1].starts_with('%') {
            t.insert(1, "%vd".into());
        }
        let output = t
            .iter()
            .position(|s| s == "]")
            .ok_or("multi_input_pwl needs a vector of input pairs")?
            + 1;
        if !t.get(output).is_some_and(|s| s.starts_with('%')) {
            t.insert(output, "%vd".into())
        }
        let conns = mixed::analog_ports(&t, host, true, 1, false)?;
        if conns
            .iter()
            .flat_map(|c| &c.ports)
            .any(|p| !matches!(p.ty, Pt::Vd | Pt::Id))
        {
            return Err("multi_input_pwl takes only differential ports".into());
        }
        Ok(conns)
    }
    pub(super) fn eval(&self, n: usize, read: impl Fn(usize) -> f64) -> Response {
        let mut index = 0;
        for j in 1..n {
            let controls = if self.largest {
                read(j) > read(index)
            } else {
                read(j) < read(index)
            };
            if controls {
                index = j;
            }
        }
        let v = read(index);
        let next = self.x.partition_point(|&x| x < v);
        let last = self.x.len() - 1;
        let mut grad = vec![0.; n];
        let value = if self.reverse {
            // ngspice 47 uses the reversed ordinate at the upper knot
            // throughout each interval for nand and nor.
            self.y[last - next.min(last)]
        } else if next == 0 {
            self.y[0]
        } else if v >= self.x[last] {
            self.y[last]
        } else {
            let k = next - 1;
            grad[index] = (self.y[next] - self.y[k]) / (self.x[next] - self.x[k]);
            self.y[k] + grad[index] * (v - self.x[k])
        };
        Response {
            value,
            grad,
            states: vec![],
        }
    }
}
