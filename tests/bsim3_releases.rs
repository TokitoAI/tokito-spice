//! BSIM3 releases that one model level holds, against ngspice 47.

use std::sync::atomic::AtomicBool;
use tokito_spice::run;

const CARD: &str = "vth0=.5 tox=5n cj=1e-3 cjsw=3e-10 cjswg=3e-10 cgso=2e-10 cgdo=2e-10 u0=400 \
                    vsat=1e5 k1=.5 k2=.01 rdsw=200 kf=1e-24 js=1e-4";

fn last(deck: &str, trace: &str) -> f64 {
    let (plots, _) = run(deck, &AtomicBool::new(false)).unwrap_or_else(|e| panic!("{e}\n{deck}"));
    let mut traces = plots.iter().flat_map(|p| &p.traces);
    let trace = traces.find(|t| t.name == trace).expect("the trace");
    *trace.values.last().unwrap()
}

/// Output noise at 1 MHz in the linear region.
#[test]
fn noise_of_each_release() {
    for (version, noimod, want) in [
        ("3.3", 1, 1.356761637338794e-7),
        ("3.3", 2, 2.056921831305284e-9),
        ("3.3", 3, 1.8731297695234883e-9),
        ("3.3", 5, 1.3568000721829964e-7),
        ("3.3", 6, 2.1334404957402897e-9),
        ("3.2.4", 2, 2.0568389365796387e-9),
        ("3.2.2", 2, 2.097246766855519e-9),
        ("3.2.2", 3, 1.8715620130285636e-9),
    ] {
        let deck = format!(
            "noise\nvd d 0 .3\nrd d o 1k\nvg g 0 1.5 ac 1\n\
             m1 o g 0 0 m1 w=10u l=.35u nrd=.1 nrs=.1\n\
             .model m1 nmos(level=8 version={version} noimod={noimod} {CARD})\n\
             .noise v(o) vg lin 3 10 1meg\n.end\n"
        );
        let got = last(&deck, "onoise_spectrum");
        let close = (got / want - 1.0).abs() < 1e-6;
        assert!(close, "{version} noimod={noimod}: {got:e}, not {want:e}");
    }
}

/// Gate voltage behind 100 kOhm near threshold, which follows the gate charge.
#[test]
fn gate_charge_of_each_release() {
    for (version, want) in [("3.3", 0.7931195074050997), ("3.2.4", 0.7936870328660611)] {
        let deck = format!(
            "charge\nvd d 0 1\nvg i 0 .55 ac 1\nrg i g 100k\n\
             m1 d g 0 0 m1 w=10u l=.35u nrd=.1 nrs=.1\n\
             .model m1 nmos(level=8 version={version} capmod=3 {CARD})\n\
             .ac lin 1 100meg 100meg\n.end\n"
        );
        let got = last(&deck, "v(g)");
        let close = (got / want - 1.0).abs() < 1e-6;
        assert!(close, "{version}: {got}, not {want}");
    }
}
