//! Single-thread probe instrumentation. Nested scopes charge only their own work.
use std::{
    cell::RefCell,
    collections::BTreeMap,
    time::{Duration, Instant},
};

#[derive(Default)]
struct Stats {
    totals: BTreeMap<(&'static str, &'static str), u128>,
    times: BTreeMap<(&'static str, &'static str), u128>,
    nested: Vec<Duration>,
    phase: &'static str,
    residual: Option<f64>,
}
thread_local! { static STATS: RefCell<Stats> = RefCell::default(); }

pub(crate) fn count(name: &'static str) {
    STATS.with_borrow_mut(|s| {
        if name == "attempts" {
            s.residual = None;
        }
        *s.totals.entry((s.phase, name)).or_default() += 1;
    });
}

pub(crate) fn peak(name: &'static str, bytes: usize) {
    STATS.with_borrow_mut(|s| {
        let high = s.totals.entry((s.phase, name)).or_default();
        *high = (*high).max(bytes as u128);
    });
}

pub struct Timer(&'static str, &'static str, Instant);
pub fn timed(name: &'static str) -> Timer {
    STATS.with_borrow_mut(|s| {
        s.nested.push(Duration::ZERO);
        let phase = s.phase;
        if matches!(
            name,
            "setup" | "analysis" | "postprocess" | "sink" | "bias" | "transient" | "ac" | "output"
        ) {
            s.phase = name;
        }
        *s.totals.entry((s.phase, name)).or_default() += 1;
        Timer(name, phase, Instant::now())
    })
}
impl Drop for Timer {
    fn drop(&mut self) {
        let wall = self.2.elapsed();
        STATS.with_borrow_mut(|s| {
            let children = s.nested.pop().unwrap_or_default();
            if let Some(parent) = s.nested.last_mut() {
                *parent += wall;
            }
            let key = (s.phase, self.0);
            if self.0 == "solve" {
                let name = if s.totals[&key] == 1 {
                    "first_solve_inclusive_ns"
                } else {
                    "later_solves_inclusive_ns"
                };
                *s.totals.entry((s.phase, name)).or_default() += wall.as_nanos();
            }
            if self.0 == "output" {
                *s.totals.entry(("output", "inclusive_ns")).or_default() += wall.as_nanos();
            }
            s.phase = self.1;
            *s.times.entry(key).or_default() += (wall - children).as_nanos();
        })
    }
}

pub fn report() {
    STATS.with_borrow_mut(|s| {
        for ((phase, name), value) in &s.totals {
            eprintln!("PERF {phase}.{name} {value}");
        }
        for ((phase, name), value) in &s.times {
            eprintln!("PERF {phase}.{name}_ns {value}");
        }
        *s = Stats::default();
    })
}

thread_local! {
    static TRACE: RefCell<Option<Box<dyn std::io::Write>>> = RefCell::default();
}
pub fn set_trace(sink: impl std::io::Write + 'static) {
    TRACE.with_borrow_mut(|s| *s = Some(Box::new(sink)));
}
/// Last Newton right-hand-side infinity norm. No extra device evaluation.
pub(crate) fn residual(rhs: &[f64]) {
    TRACE.with_borrow(|sink| {
        if sink.is_some() {
            STATS.with_borrow_mut(|s| {
                s.residual = Some(rhs.iter().fold(0.0_f64, |peak, x| peak.max(x.abs())));
            });
        }
    });
}

pub(crate) fn step(t: f64, dt: f64, order: usize, reason: &str) -> Result<(), String> {
    TRACE.with_borrow_mut(|sink| {
        if let Some(w) = sink {
            let (residual, newton) = STATS.with_borrow_mut(|s| {
                let newton = s
                    .totals
                    .get(&("transient", "newton"))
                    .copied()
                    .unwrap_or_default();
                (s.residual.take(), newton)
            });
            writeln!(w, "STEP {t} {dt} {order} {reason} {residual:?} {newton}")
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    })
}
