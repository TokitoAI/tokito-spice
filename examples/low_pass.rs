//! Print a Bode plot as CSV and check the RC corner against the transfer function.
use std::sync::atomic::AtomicBool;

fn main() -> Result<(), String> {
    let deck = "RC low-pass
V1 in 0 DC 0 AC 1
R1 in out 1k
C1 out 0 100n
.ac dec 40 10 1meg
.save v(out)
.end";
    let (plots, log) = tokito_spice::run(deck, &AtomicBool::new(false))?;
    eprintln!("{log}");
    let plot = plots.first().ok_or("missing AC sweep")?;
    let trace = |name: &str| {
        plot.traces
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| format!("missing {name}"))
    };
    let gain = trace("v(out)")?;
    let phase = trace("phase(v(out))")?;
    println!("frequency_hz,gain_db,phase_deg");
    for ((&f, &m), &p) in plot.x.iter().zip(&gain.values).zip(&phase.values) {
        let wrc = std::f64::consts::TAU * f * 1e3 * 100e-9;
        assert!((m - 1.0 / wrc.hypot(1.0)).abs() < 1e-6);
        assert!((p + wrc.atan().to_degrees()).abs() < 1e-4);
        println!("{f},{},{p}", 20.0 * m.log10());
    }
    Ok(())
}
