//! Test-only observations of the live elimination, scoped to the current test.
use super::*;
use crate::{new_budget, AtomicBool};
use std::cell::RefCell;

#[derive(Default, Debug, PartialEq)]
struct Record {
    pivots: Vec<(usize, usize, usize, usize)>,
    residuals: Vec<String>,
    solutions: Vec<String>,
    corrections: usize,
}

#[derive(Default)]
struct Audit {
    disabled: bool,
    fail_alloc: bool,
    cancel_after: Option<usize>,
    recordings: usize,
    hits: usize,
    flat_hits: usize,
    stamp_hits: usize,
    flat_attempts: usize,
    fallbacks: usize,
    record: Record,
}
thread_local! {
    static ACTIVE: RefCell<Option<Audit>> = const { RefCell::new(None) };
}

fn observe(f: impl FnOnce(&mut Audit)) {
    ACTIVE.with_borrow_mut(|a| {
        if let Some(a) = a {
            f(a);
        }
    });
}
pub(super) fn disabled() -> bool {
    ACTIVE.with_borrow(|a| a.as_ref().is_some_and(|a| a.disabled))
}
pub(super) fn allocation_failure() -> bool {
    ACTIVE.with_borrow(|a| a.as_ref().is_some_and(|a| a.fail_alloc))
}
pub(super) fn recording() {
    observe(|a| a.recordings += 1);
}
pub(super) fn flat_attempt() {
    observe(|a| a.flat_attempts += 1);
}
pub(super) fn stamp_hit() {
    observe(|a| a.stamp_hits += 1);
}
pub(super) fn flat_hit() {
    observe(|a| a.flat_hits += 1);
}
pub(super) fn hit() {
    observe(|a| a.hits += 1);
}
pub(super) fn fallback() {
    observe(|a| a.fallbacks += 1);
}
pub(super) fn correction() {
    observe(|a| a.record.corrections += 1);
}
pub(super) fn pivot(k: usize, p: usize, count: usize, b: &Budget<'_>) {
    observe(|a| {
        a.record.pivots.push((k, p, count, b.work));
        if a.cancel_after == Some(a.record.pivots.len()) {
            b.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    });
}
pub(super) fn residual(i: usize, error: impl Scalar) {
    observe(|a| a.record.residuals.push(format!("{i} {error:?}")));
}
pub(super) fn solution(x: &[impl Scalar]) {
    observe(|a| a.record.solutions.push(format!("{x:?}")));
}

fn capture<T>(settings: Audit, f: impl FnOnce() -> T) -> (T, Audit) {
    ACTIVE.set(Some(settings));
    let value = f();
    (value, ACTIVE.take().unwrap())
}

// The second row becomes the shortest eligible pivot at exactly 0.1.
// The first row remains eligible, but would make column 2 precede column 1.
fn threshold(value: f64) -> Vec<Row<f64>> {
    vec![
        Row::from([(0, 1.), (1, 0.7), (2, 0.4)]),
        Row::from([(0, value), (2, 1.)]),
        Row::from([(0, 0.02), (3, 1.), (4, 0.23)]),
        Row::from([(1, 0.4), (3, 0.6), (4, 1.)]),
        Row::from([(1, 1.), (2, 0.4), (3, 0.8), (4, 0.9)]),
    ]
}

fn compare<T: Scalar>(seed: Vec<Row<T>>, rows: Vec<Row<T>>, expected: (usize, usize)) {
    let flag = AtomicBool::new(false);
    let mut order = Order::new().unwrap();
    Fill::new(Limits::Bounded)
        .finish(
            seed.clone(),
            vec![T::from_real(1.); seed.len()],
            &mut new_budget(&flag),
            None,
            Some(&mut order),
        )
        .unwrap();
    assert!(order.saved.is_some());
    let solve = |cache: Option<&mut Order<T>>| {
        let mut b = new_budget(&flag);
        let rhs = (1..=rows.len())
            .map(|i| T::from_real(2. * i as f64))
            .collect();
        let x = Fill::new(Limits::Bounded).finish(rows.clone(), rhs, &mut b, None, cache);
        (format!("{x:?}"), b.work)
    };
    let (exact, reference) = capture(Audit::default(), || solve(None));
    let (actual, replay) = capture(Audit::default(), || solve(Some(&mut order)));
    assert_eq!(exact, actual);
    assert_eq!(reference.record, replay.record);
    assert_eq!((replay.hits, replay.fallbacks), expected);
}

#[test]
fn live_winner_and_exact_row_structure() {
    let seed = threshold(0.01);
    compare(seed.clone(), threshold(0.09), (1, 0));
    compare(seed.clone(), threshold(0.1), (0, 1));
    let mut rewired = seed.clone();
    rewired[1].remove(&2);
    rewired[1].insert(4, 1.);
    compare(seed.clone(), rewired, (0, 0));
    compare(seed.clone(), vec![Row::from([(0, 2.)])], (0, 0));
    let mut bad = seed.clone();
    bad[1].insert(0, f64::INFINITY);
    compare(seed, bad, (0, 0));
}

#[test]
fn exact_zero_rebuilds_queue_including_empty_columns() {
    let rows = |x| {
        vec![
            Row::from([(0, 1.), (1, 1.), (2, 1.)]),
            Row::from([(0, 1.), (1, 2.), (2, x)]),
            Row::from([(0, 1.), (1, 4.), (2, 5.)]),
        ]
    };
    compare(rows(3.), rows(1.), (0, 1));
    let mut singular = rows(1.);
    singular[2].insert(2, 1.);
    compare(rows(3.), singular, (0, 1));
    let mut order = Order::new().unwrap();
    let flag = AtomicBool::new(false);
    Fill::new(Limits::Bounded)
        .finish(
            rows(1.),
            vec![1.; 3],
            &mut new_budget(&flag),
            None,
            Some(&mut order),
        )
        .unwrap();
    assert!(order.saved.is_none());
}

#[test]
fn complex_frequency_changes_and_adjoint() {
    let mut stamps = Stamps::new(3, None, Limits::Bounded);
    stamps.stamp(1, 1, 2., 1e-6);
    stamps.stamp(1, 2, -1., 0.);
    stamps.stamp(2, 1, -0.5, 0.);
    stamps.stamp(2, 2, 1., 1e-8);
    let flag = AtomicBool::new(false);
    let mut order = Order::new().unwrap();
    for f in [10., 1e3, 1e6] {
        let rhs = vec![Z::ZERO, Z::new(1., f), Z::I];
        let mut b = new_budget(&flag);
        let (exact, r) = capture(Audit::default(), || {
            stamps.ac(f, rhs.clone(), &mut b).unwrap()
        });
        let mut b = new_budget(&flag);
        let (got, a) = capture(Audit::default(), || {
            stamps.ac_ordered(f, rhs, &mut b, Some(&mut order)).unwrap()
        });
        assert_eq!(r.record, a.record);
        assert_eq!(a.hits, usize::from(f != 10.));
        for (u, v) in exact.iter().zip(got) {
            assert_eq!(
                (u.re.to_bits(), u.im.to_bits()),
                (v.re.to_bits(), v.im.to_bits())
            );
        }
    }
    let (_, a) = capture(Audit::default(), || {
        stamps
            .transpose()
            .ac_ordered(
                100.,
                vec![Z::ONE; 3],
                &mut new_budget(&flag),
                Some(&mut order),
            )
            .unwrap()
    });
    assert_eq!(a.hits, 0);
    assert!(order.saved.is_none());
}

#[test]
fn corrections_reductions_and_exhaustion_never_publish() {
    let flag = AtomicBool::new(false);
    let mut order = Order::new().unwrap();
    let policy = Some(Pivot {
        absolute: 0.,
        relative: 1e-14,
    });
    let rows = |x| vec![Row::from([(0, x), (1, 1.)]), Row::from([(0, 1.), (1, 1.)])];
    let mut b = new_budget(&flag);
    let mut solve = |x, pivot| {
        Fill::new(Limits::Bounded)
            .finish(rows(x), vec![1., 2.], &mut b, pivot, Some(&mut order))
            .unwrap()
    };
    solve(0.5, None);
    let (_, a) = capture(Audit::default(), || solve(0.5, policy));
    assert_eq!(a.hits, 0);
    let (x, a) = capture(Audit::default(), || solve(1e-12, policy));
    assert_eq!(a.hits, 1);
    assert!(a.record.corrections > 0);
    assert!((x[0] - 1.).abs() < 2e-12);
    assert!(order.saved.is_none());

    let (rows, rhs) = super::tests::fill_case();
    for limit in [10, 9] {
        let run = |enabled: bool| {
            let mut b = new_budget(&flag);
            b.context.running = true;
            let mut order = enabled.then(Order::new).flatten();
            Fill::new(Limits::Bounded)
                .finish(rows.clone(), rhs.clone(), &mut b, None, order.as_mut())
                .unwrap();
            let x = Fill::limited(limit).finish(
                rows.clone(),
                rhs.clone(),
                &mut b,
                None,
                order.as_mut(),
            );
            assert!(order.is_none_or(|o| o.saved.is_none()));
            assert_eq!(x.is_ok(), limit == 10);
            (x, b.work, format!("{:?}", b.context.fatal))
        };
        let (exact, reference) = capture(Audit::default(), || run(false));
        let (actual, replay) = capture(Audit::default(), || run(true));
        assert_eq!(actual, exact);
        assert_eq!(replay.record, reference.record);
    }
}

const RC: &str = "RC\nvin in 0 sin(1 2 1k) ac 1\nr1 in out 1k\nc1 out 0 1u\n.options pivrel=1e-3\n.save v(out) i(vin)\n";

#[test]
fn bias_settling_and_pss_segments_never_replay() {
    let flag = AtomicBool::new(false);
    let deck = format!("{RC}.tran 1u 100u\n.end");
    let mut b = new_budget(&flag);
    let mut c = crate::parse::parse(
        &crate::expand::expand(&deck, &mut b, None).unwrap(),
        crate::Limits::Bounded,
    )
    .unwrap();
    c.allocate_internal_nodes().unwrap();
    let (_, a) = capture(Audit::default(), || {
        crate::operating::settle(&c, vec![0.; c.size()], &mut b).unwrap()
    });
    assert!(a.record.pivots.len() > c.size());
    assert_eq!(a.hits, 0);
    let deck = format!("{RC}.pss 1k 1m out 128 9 12 1u\n.end");
    let ((plots, _), a) = capture(Audit::default(), || crate::run(&deck, &flag).unwrap());
    assert_eq!(plots.len(), 2);
    assert!(a.record.pivots.len() > 128 * c.size());
    assert_eq!(a.hits, 0);
}

#[test]
fn ordinary_sweeps_and_deterministic_stops() {
    for card in [".tran 1u 100u", ".ac dec 10 1 1000"] {
        let deck = format!("{RC}{card}\n.end");
        let run = |work, settings| {
            capture(settings, || {
                let flag = AtomicBool::new(false);
                let mut b = new_budget(&flag);
                b.work = work;
                let result = crate::simulate(
                    &deck,
                    &mut b,
                    &mut crate::variation::Stream::new(1).unwrap(),
                );
                let result = result.map(|(plots, log)| {
                    // The two wall-clock readings depend on scheduling.
                    let diagnostics: Vec<_> = log
                        .lines()
                        .map(|line| {
                            if line.contains(" plots in ") || line.contains(" samples · ") {
                                let (prefix, seconds) =
                                    line.strip_suffix(" s").unwrap().rsplit_once(' ').unwrap();
                                assert!(seconds.parse::<f64>().unwrap().is_finite());
                                prefix
                            } else {
                                line
                            }
                        })
                        .collect();
                    (plots, diagnostics.join("\n"))
                });
                (
                    format!("{result:?}"),
                    b.work,
                    b.left,
                    format!("{:?} {:?}", b.context.progress, b.context.fatal),
                )
            })
        };
        let (complete, reference) = run(
            1_000_000,
            Audit {
                disabled: true,
                ..Default::default()
            },
        );
        assert!(complete.0.starts_with("Ok("), "{complete:?}");
        for fail_alloc in [false, true] {
            let (out, a) = run(
                1_000_000,
                Audit {
                    fail_alloc,
                    ..Default::default()
                },
            );
            assert_eq!(out, complete);
            assert_eq!(a.record, reference.record);
            assert_eq!(a.hits == 0, fail_alloc);
        }
        let cost = 1_000_000 - complete.1;
        for (work, cancel_after) in [
            (cost - 1, None),
            (cost / 2, None),
            (cost, Some(reference.record.pivots.len() / 2)),
        ] {
            let (exact, r) = run(
                work,
                Audit {
                    disabled: true,
                    cancel_after,
                    ..Default::default()
                },
            );
            let (actual, a) = run(
                work,
                Audit {
                    cancel_after,
                    ..Default::default()
                },
            );
            assert_eq!(actual, exact);
            assert!(actual.0.starts_with("Err("));
            assert!(actual.3.contains(if cancel_after.is_some() {
                "Cancelled"
            } else {
                "Resource"
            }));
            assert_eq!(a.record, r.record);
            assert!(a.hits > 0);
        }
    }
}

#[test]
fn each_run_starts_cold_and_uses_only_its_own_topology() {
    let flag = AtomicBool::new(false);
    for drive in ["in", "out"].into_iter().cycle().take(12) {
        let deck = format!(
            "{}.ac lin 2 1 2\n.end",
            RC.replace("vin in", &format!("vin {drive}"))
        );
        let (result, a) = capture(Audit::default(), || crate::run(&deck, &flag));
        let (plots, _) = result.unwrap();
        assert_eq!(a.hits, 1);
        assert_eq!(plots[0].x.len(), 2);
    }
}

#[test]
fn complex_winner_and_pattern_fallback() {
    let complex = |value| {
        threshold(value)
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|(j, v)| (j, Z::new(0., v)))
                    .collect::<Row<_>>()
            })
            .collect::<Vec<_>>()
    };
    compare(complex(0.01), complex(0.11), (0, 1));
    let mut changed = complex(0.01);
    changed[1].insert(4, Z::I);
    changed[1].remove(&2);
    compare(complex(0.01), changed, (0, 0));
}

#[test]
fn single_point_ac_skips_recording_even_with_rebias() {
    let flag = AtomicBool::new(false);
    for (card, points, expected) in [
        (".ac lin 1 1k 1k", 1, (0, 0)),
        (
            "Bhz h 0 V={v(in)*(1+hertz/1meg)}\n.ac lin 3 1k 3k",
            3,
            (0, 0),
        ),
        (".ac lin 3 1k 3k", 3, (1, 2)),
    ] {
        let deck = format!("{RC}{card}\n.end");
        let ((plots, _), audit) = capture(Audit::default(), || crate::run(&deck, &flag).unwrap());
        assert_eq!(plots[0].x.len(), points);
        assert!(!audit.record.pivots.is_empty());
        assert_eq!((audit.recordings, audit.hits), expected, "{card}");
    }
}

#[test]
fn repeated_winner_changes_stop_recording_for_this_analysis() {
    let flag = AtomicBool::new(false);
    let run = |mut order: Option<Order<f64>>| {
        capture(Audit::default(), || {
            let mut b = new_budget(&flag);
            for value in [0.01, 0.11].into_iter().cycle().take(32).chain([0.11; 3]) {
                Fill::new(Limits::Bounded)
                    .finish(threshold(value), vec![1.; 5], &mut b, None, order.as_mut())
                    .unwrap();
            }
            assert!(order.is_none_or(|o| o.saved.is_none()));
            b.work
        })
    };
    let (cost, reference) = run(None);
    for _ in 0..2 {
        let (work, replay) = run(Order::new());
        assert_eq!(work, cost);
        assert_eq!(replay.record, reference.record);
        assert_eq!(
            (replay.recordings, replay.fallbacks, replay.hits),
            (4, 4, 0)
        );
    }
}

#[test]
fn verified_replay_resets_the_miss_streak() {
    let flag = AtomicBool::new(false);
    let mut order = Order::new().unwrap();
    let mut b = new_budget(&flag);
    let (_, audit) = capture(Audit::default(), || {
        // Three fallbacks, then a successful replay on the last opportunity.
        for value in [0.01, 0.11, 0.01, 0.11, 0.01, 0.11, 0.01, 0.01, 0.01] {
            Fill::new(Limits::Bounded)
                .finish(
                    threshold(value),
                    vec![1.; 5],
                    &mut b,
                    None,
                    Some(&mut order),
                )
                .unwrap();
        }
    });
    assert_eq!((audit.fallbacks, audit.hits), (3, 2));
}

#[test]
fn desktop_flat_replay_checks_pivots_and_keys_before_reuse() {
    let flag = AtomicBool::new(false);
    let solve = |rows: Vec<Row<f64>>, cache: Option<&mut Order<f64>>| {
        let mut budget = new_budget(&flag);
        budget.limits = Limits::Unbounded;
        let rhs = vec![1.; rows.len()];
        Fill::new(Limits::Unbounded).finish(rows, rhs, &mut budget, None, cache)
    };
    let mut rewired = threshold(0.01);
    rewired[1].remove(&2);
    rewired[1].insert(4, 1.);
    for rows in [threshold(0.09), threshold(0.1), rewired] {
        let mut cache = Order::new().unwrap();
        solve(threshold(0.01), Some(&mut cache)).unwrap();
        assert!(cache.saved.as_ref().unwrap().plan.is_some());
        let (result, audit) = capture(Audit::default(), || {
            solve(threshold(0.01), Some(&mut cache))
        });
        result.unwrap();
        assert_eq!(audit.flat_hits, 1);
        assert_eq!(solve(rows.clone(), Some(&mut cache)), solve(rows, None));
    }
}

#[test]
fn desktop_stamp_replay_handles_changed_values_keys_and_cancellation() {
    let flag = AtomicBool::new(false);
    let mut b = new_budget(&flag);
    b.limits = Limits::Unbounded;
    let mut stamps = Stamps::new(3, None, b.limits);
    stamps.stamp(1, 1, 4., 1.);
    stamps.stamp(1, 2, -2., 1.);
    stamps.stamp(2, 2, 3., 0.);
    let rhs = vec![0., 1., 3.];
    let mut cache = Order::new().unwrap();
    Fill::new(b.limits)
        .finish(
            stamps.transient(0.).unwrap(),
            rhs.clone(),
            &mut b,
            None,
            Some(&mut cache),
        )
        .unwrap();
    let actual = stamps
        .replay(|g, c| g + c, &rhs, &mut b, Some(&mut cache))
        .unwrap()
        .unwrap();
    assert_eq!(
        actual,
        solve(stamps.transient(1.).unwrap(), rhs.clone(), &mut b, None).unwrap()
    );
    // The upper entry cancels. A stale slot would change the solution.
    assert!(stamps
        .replay(|g, c| g + 2. * c, &rhs, &mut b, Some(&mut cache))
        .unwrap()
        .is_none());
    stamps.stamp(1, 0, 1., 0.);
    assert!(stamps
        .replay(|g, c| g + 2. * c, &rhs, &mut b, Some(&mut cache))
        .unwrap()
        .is_none());
    flag.store(true, std::sync::atomic::Ordering::Relaxed);
    assert!(stamps
        .replay(|g, c| g + c, &rhs, &mut b, Some(&mut cache))
        .is_err());
}

#[test]
fn desktop_ac_stamp_replay_matches_cold_frequency_solutions() {
    let flag = AtomicBool::new(false);
    let mut b = new_budget(&flag);
    b.limits = Limits::Unbounded;
    let mut stamps = Stamps::new(3, None, b.limits);
    stamps.stamp(1, 1, 1., 0.);
    stamps.stamp(2, 1, -1., 0.);
    stamps.stamp(2, 2, 1., 1e-6);
    let mut order = Order::new();
    let rhs = vec![Z::ZERO, Z::new(1., 0.), Z::ZERO];
    for f in [1., 1e3, 1e6] {
        let cold = stamps.ac(f, rhs.clone(), &mut b).unwrap();
        assert_eq!(
            stamps
                .ac_ordered(f, rhs.clone(), &mut b, order.as_mut())
                .unwrap(),
            cold
        );
    }
}

#[test]
fn changed_pivot_streams_only_once_before_map_fallback() {
    let flag = AtomicBool::new(false);
    let mut budget = new_budget(&flag);
    budget.limits = Limits::Unbounded;
    let mut cache = Order::new().unwrap();
    let rhs = vec![1.; 5];
    Fill::new(budget.limits)
        .finish(
            threshold(0.01),
            rhs.clone(),
            &mut budget,
            None,
            Some(&mut cache),
        )
        .unwrap();
    let mut stamps = Stamps::new(5, None, budget.limits);
    stamps.rows = threshold(0.1)
        .into_iter()
        .map(|r| r.into_iter().map(|(j, v)| (j, (v, 0.))).collect())
        .collect();
    stamps.count = stamps.rows.iter().map(Row::len).sum();
    let (result, audit) = capture(Audit::default(), || {
        assert!(stamps
            .replay(|g, _| g, &rhs, &mut budget, Some(&mut cache))
            .unwrap()
            .is_none());
        Fill::new(budget.limits).finish(
            stamps.transient(0.).unwrap(),
            rhs.clone(),
            &mut budget,
            None,
            Some(&mut cache),
        )
    });
    assert_eq!(audit.flat_attempts, 1);
    assert_eq!(
        result.unwrap(),
        solve(threshold(0.1), rhs, &mut budget, None).unwrap()
    );
}

#[test]
fn cancellation_during_streamed_residual_stops_a_wide_row() {
    let flag = AtomicBool::new(false);
    let mut budget = new_budget(&flag);
    budget.limits = Limits::Unbounded;
    let row = (0..4096).map(|j| {
        if j == 800 {
            flag.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        (j, 1.0)
    });
    let result = verify_entries(std::iter::once(row), &[4096.], &vec![1.; 4096], || {
        budget.poll()
    });
    assert_eq!(result.unwrap_err(), "Simulation cancelled.");
}

#[test]
fn nonlinear_transients_reuse_stamps_and_exact_factors() {
    let rectifier = "Diode clipper\n\
        vin in 0 sin(0 0.8 1meg)\n\
        r1 in out 560\n\
        d1 out 0 dm\n\
        c1 out 0 20p\n\
        .model dm d(is=1e-14 cjo=2p)\n";
    let amplifier = "JFET amplifier\n\
        vin gate 0 sin(-0.5 0.1 1meg)\n\
        vdd supply 0 5\n\
        rd supply drain 2k\n\
        rs source 0 470\n\
        j1 drain gate source jm\n\
        .model jm njf(vto=-2 beta=1m cgs=2p cgd=1p)\n";
    for circuit in [rectifier, amplifier] {
        let deck = format!("{circuit}.options pivrel=1e-3\n.tran 20n 2u\n.end\n");
        for limits in [Limits::Unbounded, Limits::Bounded] {
            let run = |disabled| {
                capture(
                    Audit {
                        disabled,
                        ..Default::default()
                    },
                    || {
                        crate::run_with(&deck, &AtomicBool::new(false), limits)
                            .unwrap()
                            .0
                    },
                )
            };
            let (cold, baseline) = run(true);
            let (cached, audit) = run(false);
            assert_eq!(cached, cold, "{circuit}");
            if limits.bounded() {
                assert_eq!(audit.stamp_hits, 0);
                assert_eq!(audit.record, baseline.record);
            } else {
                assert!(audit.stamp_hits > 0, "{circuit}");
                assert!(audit.flat_hits > 0, "{circuit}");
                assert_eq!(audit.record.solutions, baseline.record.solutions);
            }
        }
    }
}

#[test]
fn restamping_invalidates_reordered_shortened_and_rewired_loads() {
    let flag = AtomicBool::new(false);
    let mut budget = new_budget(&flag);
    budget.limits = Limits::Unbounded;
    let original = [
        (1, 1, 1e16, 1.),
        (1, 1, -1e16, -1.),
        (2, 1, 0., 0.),
        (1, 1, 2., 0.),
        (2, 2, 1., 1.),
    ];
    let mut changed_values = original;
    changed_values[2] = (2, 1, -3., 2.);
    let mut reordered = changed_values;
    reordered.swap(2, 3);
    let mut rewired = changed_values;
    rewired[2] = (1, 2, -3., 2.);
    let mut cached = Stamps::new(3, None, budget.limits);
    for (calls, hit) in [
        (&original[..], false),
        (&changed_values, true),
        (&reordered, false),
        (&original, false),
        (&original[..4], false),
        (&original, false),
        (&rewired, false),
        (&rewired, false),
        (&rewired, true),
    ] {
        cached = cached.restamp(&mut budget).unwrap();
        let mut cold = Stamps::new(3, None, budget.limits);
        for &(i, j, g, c) in calls {
            cached.stamp(i, j, g, c);
            cold.stamp(i, j, g, c);
        }
        let (_, audit) = capture(Audit::default(), || {
            cached.finish_stamps(&mut budget).unwrap()
        });
        assert_eq!(audit.stamp_hits, usize::from(hit));
        for rate in [0., 1., 2.] {
            assert_eq!(cached.transient(rate), cold.transient(rate));
        }
    }
    flag.store(true, std::sync::atomic::Ordering::Relaxed);
    assert_eq!(
        cached.restamp(&mut budget).err().unwrap(),
        "Simulation cancelled."
    );
}
