//! A run owns its parameter RNG. Matches the ngspice 42 Linux setseed
//! sequence without libc, process-global state or platform-specific rand().
use super::*;

#[derive(Clone)]
pub(super) struct Stream([u32; 4]);
impl Stream {
    pub(super) fn new(seed: u32) -> Result<Self, String> {
        if !(1..=i32::MAX as u32).contains(&seed) {
            return Err("Choose a seed from 1 to 2147483647.".into());
        }
        // Linux additive generator with lags 31 and 3, Park-Miller
        // initialization, 310 discarded words and four Tausworthe seeds.
        let mut words = [0u32; 348];
        words[0] = seed;
        for i in 1..31 {
            words[i] = (u64::from(words[i - 1]) * 16807 % 2147483647) as u32;
        }
        words.copy_within(..3, 31);
        for i in 34..348 {
            words[i] = words[i - 3].wrapping_add(words[i - 31]);
        }
        Ok(Self(std::array::from_fn(|i| {
            129 + (u64::from(words[344 + i] >> 1) * 32638 / 2147483647) as u32
        })))
    }
    pub(crate) fn uniform(&mut self) -> f64 {
        let [a, b, c, d] = self.0;
        self.0 = [
            ((a & !1) << 12) ^ (((a << 13) ^ a) >> 19),
            ((b & !7) << 4) ^ (((b << 2) ^ b) >> 25),
            ((c & !15) << 17) ^ (((c << 3) ^ c) >> 11),
            d.wrapping_mul(1664525).wrapping_add(1013904223),
        ];
        f64::from(self.0.into_iter().fold(0, |x, y| x ^ y)) / 2147483648. - 1.
    }
    pub(crate) fn pair(&mut self) -> Result<[f64; 2], String> {
        for _ in 0..128 {
            let (u, v) = (self.uniform(), self.uniform());
            let r = u * u + v * v;
            if r > 0. && r < 1. {
                let s = (-2. * r.ln() / r).sqrt();
                return Ok([u * s, v * s]);
            }
        }
        Err("Gaussian generator failed to find a sample.".into())
    }
    pub(super) fn draw(&mut self, name: &str, args: &[f64]) -> Result<f64, String> {
        let (nominal, tolerance) = (args[0], args[1]);
        let span = if matches!(name, "gauss" | "unif") {
            nominal * tolerance
        } else {
            tolerance
        };
        Ok(nominal
            + match name {
                "agauss" | "gauss" if tolerance <= 0. || args[2] <= 0. => 0.,
                "agauss" | "gauss" => span / args[2] * self.pair()?[1],
                "unif" | "aunif" => span * self.uniform(),
                "limit" => {
                    if self.uniform() > 0. {
                        span
                    } else {
                        -span
                    }
                }
                _ => return Err(format!("Unknown distribution {name}")),
            })
    }
}

/// Repeat the complete deck, advancing one local stream across trials.
/// All trials share one wall, work, plot and output budget.
pub fn monte_carlo(
    deck: &str,
    trials: usize,
    seed: u32,
    cancel: &AtomicBool,
) -> Result<(Vec<Plot>, String), String> {
    monte_carlo_with(deck, trials, seed, cancel, Limits::Bounded)
}

/// [`monte_carlo`] under a policy the caller chooses.
pub fn monte_carlo_with(
    deck: &str,
    trials: usize,
    seed: u32,
    cancel: &AtomicBool,
    limits: Limits,
) -> Result<(Vec<Plot>, String), String> {
    if trials == 0 || limits.exceeds(trials, 511) {
        return Err("Choose 1–511 Monte Carlo trials.".into());
    }
    let mut stream = Stream::new(seed)?;
    let mut budget = budget_with(cancel, limits);
    let mut plots = Vec::new();
    let mut summary = Vec::new();
    let mut report = format!("Monte Carlo · seed {seed} · {trials} trials\n");
    for trial in 1..=trials {
        let before = stream.0;
        let (mut batch, log) =
            simulate(deck, &mut budget, &mut stream).map_err(|e| format!("Trial {trial}: {e}"))?;
        if before == stream.0 {
            return Err(
                "Monte Carlo needs an active random parameter such as .param load=gauss(1k,0.05,3)"
                    .into(),
            );
        }
        if limits.exceeds(plots.len() + batch.len(), 512)
            || limits.exceeds(report.len() + log.len(), 1_048_576)
        {
            return Err("Monte Carlo results exceed the plot or log limit.".into());
        }
        if trials > 1 {
            if trial == 1 {
                for p in &batch {
                    let one = p.x.len() == 1;
                    let columns = if one { 1 } else { 2 };
                    budget.output(trials * (columns * p.traces.len() + 1))?;
                    let mut traces = Vec::new();
                    for t in &p.traces {
                        for label in if one { &[""][..] } else { &["min", "max"][..] } {
                            let mut values = Vec::new();
                            values
                                .try_reserve_exact(trials)
                                .map_err(|_| format!("Not enough memory for {trials} trials"))?;
                            traces.push(Trace {
                                name: if one {
                                    t.name.clone()
                                } else {
                                    format!("{label}({})", t.name)
                                },
                                unit: t.unit.clone(),
                                values,
                            });
                        }
                    }
                    let mut x = Vec::new();
                    x.try_reserve_exact(trials)
                        .map_err(|_| format!("Not enough memory for {trials} trials"))?;
                    x.extend((1..=trials).map(|i| i as f64));
                    summary.push(Plot {
                        name: format!("Monte Carlo · {}", p.name),
                        axis: "Trial".into(),
                        x,
                        traces,
                    });
                }
            }
            if summary.len() != batch.len() {
                return Err("Analysis list changed between trials".into());
            }
            for (target, p) in summary.iter_mut().zip(&batch) {
                let n = if p.x.len() == 1 { 1 } else { 2 };
                if target.traces.len() != n * p.traces.len()
                    || target.name != format!("Monte Carlo · {}", p.name)
                {
                    return Err("Plot structure changed between trials".into());
                }
                for (cols, t) in target.traces.chunks_mut(n).zip(&p.traces) {
                    budget.tick(t.values.len())?;
                    for (i, col) in cols.iter_mut().enumerate() {
                        let expected = if n == 1 {
                            t.name.clone()
                        } else {
                            format!("{}({})", ["min", "max"][i], t.name)
                        };
                        if col.name != expected || col.unit != t.unit {
                            return Err("Signals changed between trials".into());
                        }
                        let v = if i == 0 {
                            t.values.iter().copied().fold(f64::INFINITY, f64::min)
                        } else {
                            t.values.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                        };
                        col.values.push(v);
                    }
                }
            }
        }
        if limits.exceeds(summary.len() + plots.len() + batch.len(), 512) {
            return Err("Monte Carlo exceeds 512 plots including summaries.".into());
        }
        for p in &mut batch {
            p.name.push_str(&format!(" · trial {trial}"));
        }
        plots.append(&mut batch);
        report.push_str(&format!("Trial {trial}\n{log}"));
    }
    summary.append(&mut plots);
    Ok((summary, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    const DECK:&str="random\n.param aa=unif(1,1) bb=agauss(10,1,1)\nV1 a 0 {aa}\nV2 b 0 {bb}\nV3 c 0 {aunif(0,1)}\nV4 d 0 {aa}\n.op\n.end";
    #[test]
    fn setseed_one_matches_ngspice_42() {
        let flag = AtomicBool::new(false);
        let (a, _) = monte_carlo(DECK, 3, 1, &flag).unwrap();
        assert_eq!(a, monte_carlo(DECK, 3, 1, &flag).unwrap().0);
        assert_ne!(a, monte_carlo(DECK, 3, 2, &flag).unwrap().0);
        assert_ne!(a[1].traces, a[2].traces);
        assert_eq!(a[0].x, [1., 2., 3.]);
        for i in 1..=3 {
            assert_eq!(a[0].traces[0].values[i - 1], a[i].traces[0].values[0]);
        }
        for (t, want) in a[0]
            .traces
            .iter()
            .zip([1.349384, 9.283481, 0.9464485, 1.349384])
        {
            assert!((t.values[0] - want).abs() < 1e-6, "{t:?}");
        }
        for p in a {
            assert_eq!(p.traces[0].values, p.traces[3].values);
        }
    }
    #[test]
    fn relative_tolerance_and_variance() {
        let mut s = Stream::new(13).unwrap();
        let mut sum = 0.;
        let mut variance = 0.;
        for _ in 0..50000 {
            let x = s.draw("gauss", &[100., 0.06, 3.]).unwrap() - 100.;
            sum += x;
            variance += x * x;
            assert_eq!((s.draw("limit", &[5., 2.]).unwrap() - 5.).abs(), 2.);
        }
        assert!(sum.abs() / 50000. < 0.05);
        assert!((variance / 50000. - 4.).abs() < 0.12);
    }
    #[test]
    fn no_duplicate_or_partial_trials() {
        for (deck, n, seed, cancel) in [
            (DECK, 0, 1, false),
            (DECK, 513, 1, false),
            (DECK, 1, 0, false),
            (DECK, 1, 1, true),
            ("flat\nv1 a 0 1\n.op\n.end", 2, 1, false),
        ] {
            assert!(monte_carlo(deck, n, seed, &AtomicBool::new(cancel)).is_err());
        }
    }
}
