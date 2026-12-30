//! Exact small-signal equations of a uniform multiconductor line.
use super::*;
use matrix::Z;

type Complex = Vec<Vec<Z>>;

/// Small-signal description of one line, kept in [`Linear`].
#[derive(Debug, Clone)]
pub(crate) struct AcBundle {
    line: Bundle,
    nodes: Vec<usize>,
}

impl Bundle {
    pub(crate) fn ac(&self, nodes: &[usize]) -> AcBundle {
        AcBundle {
            line: Self {
                stamp: None,
                ..self.clone()
            },
            nodes: nodes.to_vec(),
        }
    }
}

fn combine(a: &Complex, b: &Complex, f: impl Fn(Z, Z) -> Z) -> Complex {
    a.iter()
        .zip(b)
        .map(|(a, b)| a.iter().zip(b).map(|(&a, &b)| f(a, b)).collect())
        .collect()
}
fn product(a: &Complex, b: &Complex) -> Complex {
    let n = a.len();
    let cell = |i: usize, j: usize| (0..n).fold(Z::ZERO, |sum, k| sum + a[i][k] * b[k][j]);
    (0..n)
        .map(|i| (0..n).map(|j| cell(i, j)).collect())
        .collect()
}
fn identity(n: usize) -> Complex {
    let cell = |i, j| if i == j { Z::ONE } else { Z::ZERO };
    (0..n)
        .map(|i| (0..n).map(|j| cell(i, j)).collect())
        .collect()
}
/// `a^-1 b`
fn divide(a: &Complex, b: &Complex) -> Result<Complex, String> {
    let n = a.len();
    let mut out = vec![vec![Z::ZERO; n]; n];
    for j in 0..n {
        let column = b.iter().map(|row| row[j]).collect();
        let x = matrix::complex(a.clone(), column)?;
        for (row, v) in out.iter_mut().zip(x) {
            row[j] = v;
        }
    }
    Ok(out)
}

/// Reflection and transmission of the whole line for port waves normalized
/// by `scale`, which turns volts into square root watts. Scattering stays
/// bounded for any loss and at every resonance.
fn scattering(line: &Bundle, scale: &[f64], w: f64) -> Result<[Complex; 2], String> {
    let n = line.n;
    let per_length = |re: &Matrix, im: &Matrix, power: i32| -> Complex {
        (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        Z::new(re[i][j], w * im[i][j])
                            * ((scale[i] * scale[j]).powi(power) * line.length)
                    })
                    .collect()
            })
            .collect()
    };
    let z = per_length(&line.r, &line.l, 1);
    let y = per_length(&line.g, &line.c, -1);
    let size = |m: &Complex| m.iter().flatten().fold(0f64, |s, v| s.max(v.abs()));
    let doublings = (n as f64 * size(&z).max(size(&y)) * 32.)
        .log2()
        .ceil()
        .max(0.);
    if !doublings.is_finite() || doublings > 60. {
        return Err("Coupled line is too long at this frequency".into());
    }
    let h = Z::from((-doublings).exp2());
    let step = |m: &Complex| -> Complex {
        m.iter()
            .map(|row| row.iter().map(|&v| -v * h).collect())
            .collect()
    };
    // Series of the chain matrix [[a, b], [c, d]] over one short section.
    let (z, y) = (step(&z), step(&y));
    let zero = vec![vec![Z::ZERO; n]; n];
    let (mut a, mut b, mut c, mut d) = (identity(n), zero.clone(), zero, identity(n));
    let (mut even, mut odd) = ([a.clone(), d.clone()], [b.clone(), c.clone()]);
    for k in 1..=10 {
        let over = |m: Complex| -> Complex {
            m.into_iter()
                .map(|row| row.into_iter().map(|v| v * (1. / k as f64)).collect())
                .collect()
        };
        let next = |[va, vd]: &[Complex; 2], [vb, vc]: &[Complex; 2]| {
            (
                [over(product(&z, vc)), over(product(&y, vb))],
                [over(product(&z, vd)), over(product(&y, va))],
            )
        };
        (even, odd) = next(&even, &odd);
        let add = |x: &Complex, y: &Complex| combine(x, y, |x, y| x + y);
        a = add(&a, &even[0]);
        d = add(&d, &even[1]);
        b = add(&b, &odd[0]);
        c = add(&c, &odd[1]);
    }
    let sum = |x: &Complex, y: &Complex| combine(x, y, |x, y| x + y);
    let less = |x: &Complex, y: &Complex| combine(x, y, |x, y| x - y);
    let mut reflect = divide(
        &less(&sum(&a, &d), &sum(&b, &c)),
        &less(&sum(&c, &d), &sum(&a, &b)),
    )?;
    let one = identity(n);
    let mut through = sum(
        &product(&a, &sum(&one, &reflect)),
        &product(&b, &less(&one, &reflect)),
    );
    for _ in 0..doublings as usize {
        let inner = divide(&less(&one, &product(&reflect, &reflect)), &through)?;
        reflect = sum(&reflect, &product(&through, &product(&reflect, &inner)));
        through = product(&through, &inner);
    }
    Ok([reflect, through])
}

/// Replaces the bias equations of every line by its frequency domain ones.
pub(crate) fn ac_fixup(mut stamp: impl FnMut(usize, usize, Z), lines: &[AcBundle], w: f64) {
    for AcBundle { line, nodes: t } in lines {
        let mut add = |row: usize, col: usize, v: Z| {
            if col != 0 {
                stamp(row, col, v);
            }
        };
        let n = line.n;
        // Any positive reference gives the same line. This one keeps the
        // reflection small.
        let scale: Vec<_> = (0..n)
            .map(|i| (line.c[i][i] / line.l[i][i]).powf(0.25))
            .collect();
        // A singular solve leaves the line's own rows without a solution,
        // which the matrix solver then reports.
        let bad = || {
            [
                vec![vec![Z::from(f64::NAN); n]; n],
                vec![vec![Z::ZERO; n]; n],
            ]
        };
        let [reflect, through] = scattering(line, &scale, w).unwrap_or_else(|_| bad());
        for i in 0..n {
            for (row, col, v) in line.dc_terms(t, i) {
                add(row, col, Z::from(-v));
            }
            for end in 0..2 {
                let row = line.current(t, end, i);
                for j in 0..n {
                    let own = Z::from(f64::from(i == j));
                    for (side, voltage, current) in [
                        (end, own - reflect[i][j], -own - reflect[i][j]),
                        (1 - end, -through[i][j], -through[i][j]),
                    ] {
                        let voltage = voltage * scale[j];
                        add(row, line.wire(t, side, j), voltage);
                        add(row, line.reference(t, side), -voltage);
                        add(row, line.current(t, side, j), current * (1. / scale[j]));
                    }
                }
            }
        }
    }
}
