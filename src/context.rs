//! Per-run progress and first-failure latch shared by legacy solver paths.
use super::*;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Phase {
    #[default]
    Read,
    Expand,
    Bind,
    Analysis,
    Bias,
    Transient,
    Sweep,
    Postprocess,
    Done,
}

#[derive(Debug)]
pub enum Stop {
    Cancelled,
    Invalid(String),
    Numerical(String),
    Resource {
        phase: Phase,
        requested: u128,
        detail: String,
    },
    Io(std::io::Error),
}

impl std::fmt::Display for Stop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled => f.write_str("Simulation cancelled."),
            Self::Invalid(s) | Self::Numerical(s) | Self::Resource { detail: s, .. } => {
                f.write_str(s)
            }
            Self::Io(e) => write!(f, "{e}"),
        }
    }
}
impl std::error::Error for Stop {}

#[derive(Debug, Copy, Clone, Default)]
pub struct Progress {
    pub phase: Phase,
    pub analysis: usize,
    pub done: u128,
    pub total: Option<u128>,
    pub time: Option<f64>,
    pub stop_time: Option<f64>,
    pub frequency: Option<f64>,
    pub accepted: u128,
    pub rejected: u128,
    pub iterations: u128,
}

#[derive(Default)]
pub(super) struct Context<'a> {
    pub progress: Progress,
    observer: Option<&'a mut dyn FnMut(Progress) -> Result<(), Stop>>,
    last: Option<Instant>,
    pub(super) fatal: Option<Stop>,
    numerical: bool,
    pub running: bool,
}

impl Budget<'_> {
    pub(super) fn fail(&mut self, stop: Stop) -> String {
        // Standalone budget operations can be retried with a smaller request.
        // Inside a run a failed charge must escape every recovery path.
        if self.context.running || self.context.observer.is_some() {
            self.context.fatal.get_or_insert(stop).to_string()
        } else {
            stop.to_string()
        }
    }
    pub(super) fn numerical(&mut self, detail: String) -> String {
        // Bias recovery may discard a failed settling transient and return
        // the original matrix error. Keep its wording and allow recovery.
        self.context.numerical = true;
        detail
    }
    pub(super) fn resource(&mut self, n: usize, detail: &str) -> String {
        self.fail(Stop::Resource {
            phase: self.context.progress.phase,
            requested: n as u128,
            detail: detail.into(),
        })
    }
    pub(super) fn poll(&mut self) -> Result<(), String> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err(self.fail(Stop::Cancelled));
        }
        if let Some(e) = &self.context.fatal {
            return Err(e.to_string());
        }
        Ok(())
    }
    pub(super) fn phase(&mut self, phase: Phase) -> Result<(), String> {
        self.poll()?;
        let ctx = &mut self.context;
        let changed = ctx.progress.phase != phase;
        ctx.progress.phase = phase;
        let Some(observer) = &mut ctx.observer else {
            return Ok(());
        };
        if !changed && ctx.last.is_some_and(|t| t.elapsed().as_millis() < 100) {
            return Ok(());
        }
        ctx.last = Some(Instant::now());
        if let Err(stop) = observer(ctx.progress) {
            return Err(self.fail(stop));
        }
        self.poll()
    }
    pub(super) fn iteration(&mut self, work: usize) -> Result<(), String> {
        self.tick(work)?;
        self.context.progress.iterations += 1;
        self.phase(self.context.progress.phase)
    }
}

/// Execute in memory. An observer error stops the run, including during numerical recovery.
pub fn run_with_progress(
    deck: &str,
    cancel: &AtomicBool,
    observer: impl FnMut(Progress) -> Result<(), Stop>,
) -> Result<(Vec<Plot>, String), Stop> {
    run_with_progress_and_limits(deck, cancel, Limits::Bounded, observer)
}

/// [`run_with_progress`] under a policy the caller chooses.
pub fn run_with_progress_and_limits(
    deck: &str,
    cancel: &AtomicBool,
    limits: Limits,
    mut observer: impl FnMut(Progress) -> Result<(), Stop>,
) -> Result<(Vec<Plot>, String), Stop> {
    let mut b = budget_with(cancel, limits);
    b.context.observer = Some(&mut observer);
    observed(deck, b)
}

fn observed(deck: &str, mut b: Budget<'_>) -> Result<(Vec<Plot>, String), Stop> {
    let mut stream = variation::Stream::new(1).map_err(Stop::Invalid)?;
    let result = simulate(deck, &mut b, &mut stream).and_then(|output| {
        b.phase(Phase::Done)?;
        Ok(output)
    });
    if let Some(mut e) = b.context.fatal {
        // The caller may have added deck location or command context.
        if let (Stop::Resource { detail, .. }, Err(message)) = (&mut e, result) {
            *detail = message;
        }
        return Err(e);
    }
    result.map_err(if b.context.numerical {
        Stop::Numerical
    } else {
        Stop::Invalid
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    const DECK: &str = "test\nv1 a 0 1\nr1 a b 1k\nc1 b 0 1n\n.tran 10n 1u\n.end";
    #[test]
    fn nested_dc_progress() {
        let mut points = vec![];
        run_with_progress(
            "nested\nv1 a 0 0\nv2 b 0 0\n.dc v1 0 2 1 v2 0 1 1\n.end",
            &AtomicBool::new(false),
            |p| {
                if let Some(total) = p.total {
                    assert_eq!(total, 6);
                    points.push(p.done);
                }
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(points.last(), Some(&6));
        assert!(points.windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn control_expression_resource() {
        let commands = format!("let z=v(a){}\n", "+1".repeat(100)).repeat(16);
        let deck = format!("Control work limit\nv1 a 0 0\nr1 a 0 1k\n.save v(a)\n.dc v1 0 4999 1\n.control\nrun\n{commands}.endc\n.end");
        let stop = run_with_progress(&deck, &AtomicBool::new(false), |_| Ok(())).unwrap_err();
        assert_eq!(stop.to_string(), "Line 23: let: Vector work limit exceeded");
        assert!(
            matches!(
                stop,
                Stop::Resource {
                    requested: 5000,
                    ..
                }
            ),
            "{stop:?}"
        );
    }

    #[test]
    fn pole_zero_size_resource() {
        for (n, expected) in [(129, 129), (512, 513)] {
            let mut deck = String::from("PZ degree limit\nv1 n0 0 1\n");
            for i in 1..=n {
                deck.push_str(&format!("r{i} n{} n{i} 1k\nc{i} n{i} 0 1n\n", i - 1));
            }
            deck.push_str(&format!(".pz n0 0 n{n} 0 vol pol\n.end"));
            let stop = run_with_progress(&deck, &AtomicBool::new(false), |_| Ok(())).unwrap_err();
            assert!(
                matches!(stop, Stop::Resource { phase: Phase::Analysis, requested, .. } if requested == expected),
                "{stop:?}"
            );
            assert!(stop.to_string().contains("Pole-zero"));
        }
    }

    #[test]
    fn resource_location() {
        let flag = AtomicBool::new(false);
        for (deck, prefix, output) in [
            (
                "test\nv1 a 0 1\nr1 a 0 1k\n.control\nop\nlet z=1\nlet y=2\n.endc\n.end",
                "Line 7: let:",
                true,
            ),
            (
                "test\n.if (1)\nr1 a 0 1k\n.endif\n.op\n.end",
                "line 2:",
                false,
            ),
        ] {
            // Find the charge made inside the wrapped command or subcircuit.
            let budget = |n| {
                let mut b = new_budget(&flag);
                if output {
                    b.left = n;
                } else {
                    b.work = n;
                }
                b
            };
            let (n, msg) = (0..128)
                .find_map(|n| {
                    let msg = simulate(
                        deck,
                        &mut budget(n),
                        &mut variation::Stream::new(1).unwrap(),
                    )
                    .err()?;
                    msg.starts_with(prefix).then_some((n, msg))
                })
                .expect(prefix);
            let e = observed(deck, budget(n)).unwrap_err();
            assert!(matches!(e, Stop::Resource { .. }));
            assert_eq!(e.to_string(), msg);
        }
    }

    #[test]
    fn singular_small_signal() {
        let flag = AtomicBool::new(false);
        // The capacitor permits settling but has no DC path. The LC
        // branch has a DC path and is singular at exactly 1 Hz.
        let cap = "c1 b 0 1";
        let tank = "c1 b 0 1\nl1 b 0 0.025330295910584444";
        for (source, branch, card) in [
            ("ac 1", cap, ".tf v(b) v1"),
            ("ac 1", cap, ".sens v(b)"),
            ("ac 1", tank, ".noise v(a) v1 lin 2 1 2"),
            ("portnum 1 z0 50", tank, ".sp lin 2 1 2"),
            ("distof1 1", tank, ".disto lin 2 1 2"),
        ] {
            let deck = format!("singular\nv1 a 0 0 {source}\n{branch}\n{card}\n.end");
            let e = run_with_progress(&deck, &flag, |_| Ok(())).unwrap_err();
            assert_eq!(e.to_string(), run(&deck, &flag).unwrap_err());
            assert!(matches!(e, Stop::Numerical(_)), "{card}: {e:?}");
        }
    }

    #[test]
    fn hertz_progress_counts_the_whole_grid() {
        let deck = "ac\nv1 in 0 ac 1\nb1 a 0 v=v(in)*(1+hertz/1meg)\n.ac dec 5 1k 1meg\n.end";
        let mut sweeps = vec![];
        let (plots, _) = run_with_progress(deck, &AtomicBool::new(false), |p| {
            if let Some(n) = p.total {
                assert!(p.done <= n);
            }
            if p.phase == Phase::Sweep {
                sweeps.push((p.done, p.total));
            }
            Ok(())
        })
        .unwrap();
        let n = plots[0].x.len() as u128;
        assert!(n > 1);
        assert_eq!(sweeps, (0..n).map(|i| (i, Some(n))).collect::<Vec<_>>());
    }

    #[test]
    fn stop_kind_depends_on_failure_after_bias() {
        let flag = AtomicBool::new(false);
        for (deck, invalid) in [
            (
                "bad save\nv1 a 0 1\nm1 a a 0 0 nm\n.model nm nmos level=1\n.save @m1[vgs]\n.op\n.end",
                true,
            ),
            ("singular\ni1 a 0 1\n.op\n.end", false),
        ] {
            let err = run_with_progress(deck, &flag, |_| Ok(())).unwrap_err();
            assert_eq!(err.to_string(), run(deck, &flag).unwrap_err());
            if !invalid {
                assert_eq!(err.to_string(), "singular matrix: equation 1 has no nonzero coefficient");
            }
            assert!(
                matches!(
                    (invalid, &err),
                    (true, Stop::Invalid(_)) | (false, Stop::Numerical(_))
                ),
                "{err:?}"
            );
        }
    }

    #[test]
    fn progress_finishes_once_and_cancellation_escapes() {
        let flag = AtomicBool::new(false);
        let mut phases = vec![];
        run_with_progress(DECK, &flag, |p| {
            phases.push(p.phase);
            Ok(())
        })
        .unwrap();
        assert_eq!(phases.last(), Some(&Phase::Done));
        assert_eq!(phases.iter().filter(|&&p| p == Phase::Done).count(), 1);
        for at in phases {
            let mut calls = 0;
            let err = run_with_progress(DECK, &flag, |p| {
                if p.phase == at {
                    calls += 1;
                    return Err(Stop::Io(std::io::Error::other("injected")));
                }
                Ok(())
            })
            .unwrap_err();
            assert!(matches!(err, Stop::Io(_)));
            assert_eq!(calls, 1);
        }
        let err = run_with_progress(DECK, &flag, |p| {
            if p.phase == Phase::Transient {
                flag.store(true, Ordering::Relaxed)
            }
            Ok(())
        })
        .unwrap_err();
        assert!(matches!(err, Stop::Cancelled));
    }
    #[test]
    fn fatal_iteration_cannot_be_retried() {
        let flag = AtomicBool::new(false);
        let mut calls = 0;
        let mut observer = |_: Progress| {
            calls += 1;
            Err(Stop::Invalid("injected".into()))
        };
        let mut b = new_budget(&flag);
        b.context.observer = Some(&mut observer);
        assert_eq!(b.iteration(1).unwrap_err(), "injected");
        assert_eq!(b.tick(1).unwrap_err(), "injected");
        assert_eq!(calls, 1);
    }
}
