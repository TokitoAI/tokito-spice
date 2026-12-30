//! Which policy ceilings a run applies. A ceiling bounds time, work, input,
//! output or model size for a caller that cannot trust its input. It is never
//! a numerical rule: convergence, validity, checked arithmetic and cancellation
//! hold under both policies.

/// The policy of one run, chosen by the caller and never by deck text.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Limits {
    /// Fixed ceilings for tests and for callers that run untrusted decks.
    #[default]
    Bounded,
    /// No policy ceiling. The run ends by finishing, failing numerically or
    /// being cancelled.
    Unbounded,
}

impl Limits {
    pub(crate) const fn bounded(self) -> bool {
        matches!(self, Self::Bounded)
    }

    /// Whether `n` is past `ceiling` under this policy.
    pub(crate) const fn exceeds(self, n: usize, ceiling: usize) -> bool {
        self.bounded() && n > ceiling
    }

    /// The same test for counts held as floating point.
    pub(crate) fn exceeds_f64(self, n: f64, ceiling: f64) -> bool {
        self.bounded() && n > ceiling
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{run_with, AtomicBool};

    #[test]
    fn desktop_dc_outer_sweep_and_stalled_step() {
        let deck = "DC sweep\nV1 a 0 0\nV2 b 0 0\nR1 a b 1k\n.dc V1 0 1 1 V2 0 256 1\n";
        let (bounded, local) = run_both(deck);
        assert!(bounded.is_err());
        local.unwrap();
        let missing = deck.replace("V1 0 1 1 V2 0 256 1", "Vmissing 0 1e15 1");
        assert!(run_both(&missing).1.unwrap_err().contains("vmissing"));
        let stuck = deck.replace("0 1 1 V2 0 256 1", "1e18 1e18 1");
        assert!(run_both(&stuck).1.is_err());
    }

    const LADDER: &str = "V1 n0 0 1\nRL n{last} 0 1k\n";

    fn run_both(deck: &str) -> (Result<(), String>, Result<(), String>) {
        let flag = AtomicBool::new(false);
        let go = |limits| run_with(deck, &flag, limits).map(|_| ());
        (go(Limits::Bounded), go(Limits::Unbounded))
    }

    #[test]
    fn a_circuit_past_the_model_ceilings_runs_only_unbounded() {
        let n = 4200;
        let mut deck = String::from("Long ladder\n");
        deck.push_str(&LADDER.replace("{last}", &n.to_string()));
        for i in 0..n {
            deck.push_str(&format!("R{i} n{i} n{} 1\n", i + 1));
        }
        deck.push_str(".op\n.end\n");
        let (bounded, open) = run_both(&deck);
        assert!(bounded.unwrap_err().contains("4096"));
        open.unwrap();
    }

    #[test]
    fn a_deck_past_the_input_ceilings_runs_only_unbounded() {
        let lines = format!(
            "Many lines\n{}V1 a 0 1\nR1 a 0 1k\n.op\n.end\n",
            "* c\n".repeat(25_000)
        );
        let (bounded, open) = run_both(&lines);
        assert!(bounded.unwrap_err().contains("20000 lines"));
        open.unwrap();
        let bytes = format!(
            "Many bytes\n{}V1 a 0 1\nR1 a 0 1k\n.op\n.end\n",
            format!("* {}\n", "x".repeat(2000)).repeat(600)
        );
        let (bounded, open) = run_both(&bytes);
        assert!(bounded.unwrap_err().contains("1 MiB"));
        open.unwrap();
        let wide = format!(
            "Wide\n* {}\nV1 a 0 1\nR1 a 0 1k\n.op\n.end\n",
            "y".repeat(5000)
        );
        let (bounded, open) = run_both(&wide);
        assert!(bounded.unwrap_err().contains("4096 bytes"));
        open.unwrap();
    }

    #[test]
    fn unbounded_never_waives_validity_checks() {
        let flag = AtomicBool::new(false);
        let bad = "Bad\nV1 a 0 1\nR1 a 0 1k\n.tran 0 1\n.end\n";
        assert!(run_with(bad, &flag, Limits::Unbounded).is_err());
        let non_ascii = "Bad\nV1 a 0 1\nR1 a 0 1k \u{00e9}\n.op\n.end\n";
        assert!(run_with(non_ascii, &flag, Limits::Unbounded).is_err());
    }

    #[test]
    fn point_counts_and_trials_are_only_ceilings_when_bounded() {
        let grid = |limits| {
            crate::analysis::frequency_grid(&["lin", "1000001", "1", "2"].map(String::from), limits)
        };
        assert!(grid(Limits::Bounded).is_err());
        assert_eq!(grid(Limits::Unbounded).unwrap().len(), 1_000_001);
        let flag = AtomicBool::new(false);
        let deck = "random\n.param aa=gauss(1,0.1,3)\nV1 a 0 {aa}\nR1 a 0 1k\n.op\n.end";
        assert!(crate::monte_carlo_with(deck, 600, 1, &flag, Limits::Bounded).is_err());
        assert!(crate::monte_carlo_with(deck, 0, 1, &flag, Limits::Unbounded).is_err());
        let (plots, _) = crate::monte_carlo_with(deck, 600, 1, &flag, Limits::Unbounded).unwrap();
        assert_eq!(plots.len(), 601);
    }

    #[test]
    fn a_library_import_past_the_file_count_runs_only_unbounded() {
        let files: Vec<_> = (0..129)
            .map(|i| (format!("f{i}"), format!("R{i} a{i} 0 1k")))
            .collect();
        let includes: String = (0..129).map(|i| format!(".include f{i}\n")).collect();
        let deck = format!("Models\n{includes}.end\n");
        assert!(crate::import_libraries(&deck, &files).is_err());
        let merged = crate::import_libraries_with(&deck, &files, Limits::Unbounded)
            .unwrap()
            .unwrap();
        assert!(merged.contains("R128 a128 0 1k"));
    }

    fn open(deck: &str) -> Result<Vec<crate::Plot>, String> {
        run_with(deck, &AtomicBool::new(false), Limits::Unbounded).map(|r| r.0)
    }
    fn bounded(deck: &str) -> Result<Vec<crate::Plot>, String> {
        run_with(deck, &AtomicBool::new(false), Limits::Bounded).map(|r| r.0)
    }
    fn first(plots: &[crate::Plot], name: &str) -> f64 {
        plots[0]
            .traces
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing {name}"))
            .values[0]
    }
    fn divider(control: &str) -> String {
        format!("amp\nv1 in 0 1\nr1 in out 1k\nr2 out 0 1k\n{control}\n.end\n")
    }

    #[test]
    fn a_pwl_source_past_the_value_and_text_ceilings_runs_only_unbounded() {
        // 70000 values on one line: past 65536 numbers and the 4096-byte line.
        let points: Vec<String> = (0..35_000).map(|i| format!("{i} {}", 3 + i % 7)).collect();
        let deck = format!(
            "pwl\nV1 a 0 pwl({})\nR1 a 0 1k\n.op\n.end\n",
            points.join(" ")
        );
        assert!(bounded(&deck).unwrap_err().contains("4096 bytes"));
        let plots = open(&deck).unwrap();
        assert_eq!(first(&plots, "v(a)"), 3.0);
        let broken = deck.replace("pwl(0 3 1 4", "pwl(0 3 -1 4");
        assert!(open(&broken).is_err(), "decreasing times stay invalid");
    }

    #[test]
    fn behavioral_text_past_the_expression_ceilings_runs_only_unbounded() {
        let sum = format!("1{}", "+1".repeat(20_000));
        let deck = format!("long\nB1 a 0 v={sum}\nR1 a 0 1k\n.op\n.end\n");
        assert!(bounded(&deck).unwrap_err().contains("4096 bytes"));
        assert_eq!(first(&open(&deck).unwrap(), "v(a)"), 20_001.0);
        let broken = deck.replace("+1\n", "+\n").replace("v=1+1", "v=1+");
        assert!(open(&broken).is_err(), "syntax errors stay errors");
        let zeros = "0 ".repeat(400);
        let poly =
            format!("poly\nV1 in 0 1\nE1 out 0 poly(1) in 0 0 2 {zeros}\nR1 out 0 1k\n.op\n.end\n");
        let error = bounded(&poly).unwrap_err();
        assert!(
            error.contains("too many or too high-order terms"),
            "{error}"
        );
        assert!((first(&open(&poly).unwrap(), "v(out)") - 2.0).abs() < 1e-9);
    }

    #[test]
    fn expression_argument_lists_are_capped_only_when_bounded() {
        let pairs: Vec<String> = (0..=700).map(|i| format!("{i},{i}")).collect();
        let many = format!("pwl(0.5,{})", pairs.join(","));
        let eval = |limits| crate::expr::eval_with(&many, limits, |_| None);
        assert!(eval(Limits::Bounded).unwrap_err().contains("too many"));
        assert_eq!(eval(Limits::Unbounded).unwrap(), 0.5);
        let nested = format!("{}1{}", "(".repeat(5000), ")".repeat(5000));
        assert!(
            crate::expr::eval_with(&nested, Limits::Unbounded, |_| None).is_err(),
            "the recursion guard stays"
        );
    }

    #[test]
    fn control_blocks_past_the_command_and_line_ceilings_run_only_unbounded() {
        let many: String = (0..200).map(|i| format!("let k{i} = v(out)\n")).collect();
        let deck = divider(&format!(".control\nop\n{many}.endc"));
        assert!(bounded(&deck).unwrap_err().contains("exceeds limits"));
        let plots = open(&deck).unwrap();
        assert_eq!(first(&plots, "k199"), 0.5);
        let wide = format!("let w = v(out){}", "+v(out)".repeat(400));
        assert!(wide.len() > 2048);
        let deck = divider(&format!(".control\nop\n{wide}\n.endc"));
        assert!(bounded(&deck).unwrap_err().contains("exceeds limits"));
        assert_eq!(first(&open(&deck).unwrap(), "w"), 0.5 * 401.0);
    }

    #[test]
    fn control_loops_past_the_repeat_foreach_and_expansion_ceilings_run_only_unbounded() {
        for (body, ceiling) in [
            ("repeat 129\nlet x = 1\nend", "count of 1–128"),
            (
                "foreach v 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17\nlet x = $v\nend",
                "1–16 numbers",
            ),
            (
                "repeat 100\nforeach v 1 2 3\nlet x = $v\nend\nend",
                "command budget",
            ),
        ] {
            let deck = divider(&format!(".control\nop\n{body}\n.endc"));
            let error = bounded(&deck).unwrap_err();
            assert!(error.contains(ceiling), "{body}: {error}");
            let plots = open(&deck).unwrap_or_else(|e| panic!("{body}: {e}"));
            assert!(plots[0].traces.iter().any(|t| t.name == "x"), "{body}");
        }
        let zero = divider(".control\nop\nrepeat 0\nlet x = 1\nend\n.endc");
        assert!(open(&zero).is_err(), "a repeat count of zero stays invalid");
        let empty = divider(".control\nop\nforeach v\nlet x = 1\nend\n.endc");
        assert!(open(&empty).is_err(), "foreach needs a value");
        let nested = ".control\nop\nrepeat 1\nrepeat 1\nrepeat 1\nrepeat 1\nrepeat 1\nlet x = 1\nend\nend\nend\nend\nend\n.endc";
        assert!(open(&divider(nested)).is_err(), "nesting stays bounded");
    }

    #[test]
    fn control_analyses_plots_and_vectors_past_the_ceilings_run_only_unbounded() {
        let deck = divider(".control\nrepeat 600\nop\nend\n.endc");
        let error = bounded(&deck).unwrap_err();
        assert!(error.contains("count of 1–128"), "{error}");
        assert_eq!(open(&deck).unwrap().len(), 600);
        let many: String = (0..4200).map(|i| format!("let k{i} = 1\n")).collect();
        let deck = divider(&format!(".control\nop\n{many}.endc"));
        assert!(bounded(&deck).unwrap_err().contains("exceeds limits"));
        let plots = open(&deck).unwrap();
        assert!(plots[0].traces.iter().any(|t| t.name == "k4199"));
    }

    #[test]
    fn a_control_report_past_one_megabyte_is_kept_only_unbounded() {
        let deck = divider(".control\ndc v1 0 100000 1\nprint v(out)\n.endc");
        let log = run_with(&deck, &AtomicBool::new(false), Limits::Unbounded)
            .unwrap()
            .1;
        assert!(log.len() > 1_000_000, "{} bytes", log.len());
        let error = bounded(&deck).unwrap_err();
        assert!(error.contains("Control log limit exceeded"), "{error}");
    }

    #[test]
    fn probe_requests_past_the_ceiling_run_only_unbounded() {
        let probes: String = (0..130)
            .map(|line| {
                let names: String = (0..40)
                    .map(|k| format!(" v(zz{})", line * 40 + k))
                    .collect();
                format!(".probe{names}\n")
            })
            .collect();
        let deck = divider(&format!("{probes}.op"));
        let error = bounded(&deck).unwrap_err();
        assert!(error.contains("Too many .probe requests"), "{error}");
        open(&deck).unwrap_or_else(|e| panic!("{e}"));
    }

    #[test]
    fn coupled_lines_past_eight_wires_run_only_unbounded() {
        let n = 9;
        let upper = |diagonal: &str| -> String {
            let mut out = String::new();
            for row in 0..n {
                for col in row..n {
                    out.push_str(if row == col { diagonal } else { "0" });
                    out.push(' ');
                }
            }
            out
        };
        let near: String = (0..n).map(|i| format!("a{i} ")).collect();
        let far: String = (0..n).map(|i| format!("b{i} ")).collect();
        let loads: String = (0..n)
            .map(|i| format!("rl{i} b{i} 0 50\nrs{i} a{i} 0 50\n"))
            .collect();
        let deck = format!(
            "wide\nv0 a0 0 1\n{loads}p1 {near}0 {far}0 lm\n.model lm cpl r={} l={} g={} c={} length=1\n.op\n.end\n",
            upper("0.05"),
            upper("250n"),
            upper("0"),
            upper("100p"),
        );
        let error = bounded(&deck).unwrap_err();
        assert!(error.contains("Invalid cpl parameter vector"), "{error}");
        let plots = open(&deck).unwrap();
        let v = first(&plots, "v(b0)");
        assert!(v.is_finite() && v > 0.0, "{v}");
        let two = upper("1").replace('1', "x");
        assert!(
            open(&deck.replace(&upper("100p"), &two)).is_err(),
            "bad numbers stay errors"
        );
    }

    #[test]
    fn dense_analyses_past_max_dim_run_only_unbounded() {
        let extra = crate::matrix::MAX_DIM + 2;
        let mut pad = String::new();
        for i in 1..=extra {
            pad.push_str(&format!("Rx{i} x{i} 0 1k\n"));
        }

        // .disto past MAX_DIM
        let disto = format!(
            "Big disto\nV1 in 0 dc 0.7 distof1 1\nR0 in out 1k\nD1 out 0 dmod\n\
             .model dmod d\n{pad}.save v(out)\n.disto lin 1 1k 1k\n.end\n"
        );
        let (bounded, open) = run_both(&disto);
        assert!(bounded.unwrap_err().contains("at most 512 unknowns"));
        open.unwrap();

        // AC .sens past MAX_DIM (use ideal zero-volt sources so parameter count stays tiny)
        let mut sens_pad = String::new();
        for i in 1..=260 {
            sens_pad.push_str(&format!("Vx{i} x{i} 0 0\n"));
        }
        let sens = format!(
            "Big AC sens\nV1 in 0 ac 1\nR0 in out 1k\nC0 out 0 1n\n\
             {sens_pad}.sens v(out) ac lin 1 1k 1k\n.end\n"
        );
        let (bounded, open) = run_both(&sens);
        assert!(bounded.unwrap_err().contains("at most 512 unknowns"));
        open.unwrap();

        // .pss past MAX_DIM
        let pss = format!(
            "Big PSS\nV1 in 0 sin(1 2 1k)\nR0 in out 1k\nC0 out 0 1u\n\
             {pad}.save v(out)\n.pss 1k 0 out 64 5 12 1u\n.end\n"
        );
        let (bounded, open) = run_both(&pss);
        assert!(bounded.unwrap_err().contains("at most 512 unknowns"));
        open.unwrap();

        // .pz past MAX_DIM after algebraic elimination (non-pivoted VCCS rows keep m > 512)
        let mut pz_deck = String::from("Big PZ dim\nV1 in 0 1\nR0 in out 1k\nC0 out 0 1n\n");
        for i in 1..=extra {
            pz_deck.push_str(&format!("G{i} x{i} 0 out 0 1e6\nRx{i} x{i} 0 1k\n"));
        }
        pz_deck.push_str(".pz in 0 out 0 vol pol\n.end\n");
        let flag = AtomicBool::new(false);
        let bounded = crate::run_with_progress(&pz_deck, &flag, |_| Ok(())).unwrap_err();
        assert!(
            matches!(bounded, crate::Stop::Resource { requested, .. } if requested > crate::matrix::MAX_DIM as u128),
            "{bounded:?}"
        );
        let (plots, _) = run_with(&pz_deck, &flag, Limits::Unbounded).unwrap();
        let trace = |name: &str| {
            plots[0]
                .traces
                .iter()
                .find(|t| t.name == name)
                .unwrap()
                .values[0]
        };
        assert_eq!(trace("count(poles)"), 1.0);
        assert!((trace("real(pole(1))") + 1e6).abs() < 1e-2);
    }

    #[test]
    fn pole_zero_past_max_degree_runs_only_unbounded() {
        // 132 independent RC branches give 132 distinct real poles, exceeding
        // the bounded MAX_DEGREE = 128 ceiling.
        let n = 132;
        let mut deck = String::from("High degree PZ\nV1 in 0 1\n");
        let mut expected = Vec::with_capacity(n);
        for i in 1..=n {
            let s = 1.095_f64.powi(i as i32 - (n as i32 / 2));
            let r = 1000.0 * s;
            let c = 1e-9 * s;
            expected.push(-1.0 / (r * c));
            let from = if i == 1 { "in" } else { "0" };
            deck.push_str(&format!(
                "R{i} {from} n{i} {r:.12e}\nC{i} n{i} 0 {c:.12e}\n"
            ));
        }
        deck.push_str(".pz in 0 n1 0 vol pol\n.end\n");

        let flag = AtomicBool::new(false);
        let bounded = crate::run_with_progress(&deck, &flag, |_| Ok(())).unwrap_err();
        assert!(
            matches!(bounded, crate::Stop::Resource { requested: 132, .. }),
            "{bounded:?}"
        );
        assert!(bounded.to_string().contains("128"));

        let (plots, _) = run_with(&deck, &flag, Limits::Unbounded).unwrap();
        let trace = |name: &str| {
            plots[0]
                .traces
                .iter()
                .find(|t| t.name == name)
                .unwrap()
                .values[0]
        };
        assert_eq!(trace("count(poles)"), n as f64);
        let mut got: Vec<f64> = (1..=n)
            .map(|i| {
                assert!(trace(&format!("imag(pole({i}))")).abs() < 1e-3);
                trace(&format!("real(pole({i}))"))
            })
            .collect();
        got.sort_by(f64::total_cmp);
        expected.sort_by(f64::total_cmp);
        for (g, e) in got.iter().zip(&expected) {
            assert!((g / e - 1.0).abs() < 1e-5, "got {g} expected {e}");
        }
    }

    #[test]
    fn unbounded_dense_and_pz_analyses_honor_cancellation_and_validity() {
        let mut deck = String::from("Cancel PZ\nV1 in 0 1\n");
        for i in 1..=132 {
            deck.push_str(&format!("R{i} in n{i} {}\nC{i} n{i} 0 1n\n", 1000 + i * 20));
        }
        deck.push_str(".pz in 0 n1 0 vol pol\n.end\n");
        let cancel = AtomicBool::new(false);
        let stop = crate::run_with_progress_and_limits(&deck, &cancel, Limits::Unbounded, |p| {
            if p.phase == crate::Phase::Analysis {
                cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            Ok(())
        })
        .unwrap_err();
        assert!(matches!(stop, crate::Stop::Cancelled), "{stop:?}");

        // Cancellation also stops large dense .disto runs promptly.
        let mut disto = String::from(
            "Cancel disto\nV1 in 0 dc 0.7 distof1 1\nR0 in out 1k\nD1 out 0 dmod\n.model dmod d\n",
        );
        for i in 1..=crate::matrix::MAX_DIM + 2 {
            disto.push_str(&format!("Rx{i} x{i} 0 1k\n"));
        }
        disto.push_str(".save v(out)\n.disto lin 1 1k 1k\n.end\n");
        let cancel_disto = AtomicBool::new(false);
        let stop =
            crate::run_with_progress_and_limits(&disto, &cancel_disto, Limits::Unbounded, |p| {
                if p.phase == crate::Phase::Analysis {
                    cancel_disto.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                Ok(())
            })
            .unwrap_err();
        assert!(matches!(stop, crate::Stop::Cancelled), "{stop:?}");

        // Unbounded never waives singular / numerical validity diagnostics.
        let singular_pz = "Singular PZ\nV1 in 0 1\nR1 in out 1k\nC1 out 0 1n\nR2 flt1 flt2 1k\n\
                           .pz in 0 out 0 vol pol\n.end\n";
        let flag = AtomicBool::new(false);
        let err = run_with(singular_pz, &flag, Limits::Unbounded).unwrap_err();
        assert!(err.contains("singular"), "{err}");
    }
}
