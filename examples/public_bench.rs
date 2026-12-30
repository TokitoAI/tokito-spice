//! Tokito side of the sim benchmark: `benchsim <deck.cir> <result.raw>`.
//!
//! Reads one deck, runs every analysis it requests with `Limits::Unbounded`
//! (no policy ceilings, so large decks are measured rather than rejected) and
//! writes each result plot as an ASCII ngspice raw file. The layout matches
//! `ngspice -b -D filetype=ascii -r`, so tasks.py reads both outputs with one
//! parser:
//!
//!   * one `Title:`..`Values:` block per plot, `Flags: real`;
//!   * variable 0 is the sweep axis (named `x`, type = the plot's axis unit),
//!     except for `Operating Point`, which has no axis, as in ngspice;
//!   * AC plots carry magnitude `v(n)` and `phase(v(n))` in degrees as
//!     separate real variables (ngspice writes one complex variable instead);
//!   * numbers use Rust `{:e}`, the shortest decimal that round-trips.
//!
//! stdout: one summary line. stderr: Tokito's run log; every failure starts
//! with `benchsim: error:` and exits 1. No timing or other measurement here.
use std::{
    env,
    fs::{self, File},
    io::{self, BufWriter, Write},
    process::ExitCode,
    sync::atomic::AtomicBool,
};
use tokito_spice::{Limits, Plot};

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("benchsim: error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let (deck_path, out_path) = match (args.next(), args.next(), args.next()) {
        (Some(d), Some(o), None) => (d, o),
        _ => return Err("usage: benchsim <deck.cir> <result.raw>".into()),
    };
    let deck = fs::read_to_string(&deck_path).map_err(|e| format!("{deck_path}: {e}"))?;
    let title = deck.lines().next().unwrap_or("").trim().to_string();
    let cancel = AtomicBool::new(false);
    let (plots, log) = tokito_spice::run_with(&deck, &cancel, Limits::Unbounded)?;
    let file = File::create(&out_path).map_err(|e| format!("{out_path}: {e}"))?;
    let mut out = BufWriter::with_capacity(1 << 20, file);
    let mut points = 0;
    for plot in &plots {
        points += write_plot(&mut out, &title, plot).map_err(|e| format!("{out_path}: {e}"))?;
    }
    out.flush().map_err(|e| format!("{out_path}: {e}"))?;
    eprintln!("{log}");
    println!("plots={} points={points}", plots.len());
    Ok(())
}

fn write_plot(w: &mut impl Write, title: &str, p: &Plot) -> io::Result<usize> {
    let has_axis = !p.name.starts_with("Operating Point");
    let npts = if has_axis {
        p.x.len()
    } else {
        p.traces.first().map_or(0, |t| t.values.len())
    };
    if let Some(t) = p.traces.iter().find(|t| t.values.len() != npts) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "trace {} has {} points, expected {npts}",
                t.name,
                t.values.len()
            ),
        ));
    }
    writeln!(w, "Title: {title}")?;
    writeln!(w, "Plotname: {}", p.name)?;
    writeln!(w, "Flags: real")?;
    writeln!(
        w,
        "No. Variables: {}",
        p.traces.len() + usize::from(has_axis)
    )?;
    writeln!(w, "No. Points: {npts}")?;
    writeln!(w, "Variables:")?;
    let mut index = 0;
    if has_axis {
        writeln!(w, "\t{index}\tx\t{}", p.axis)?;
        index += 1;
    }
    for t in &p.traces {
        writeln!(w, "\t{index}\t{}\t{}", t.name, t.unit)?;
        index += 1;
    }
    writeln!(w, "Values:")?;
    for i in 0..npts {
        // The first variable of every point also carries the point index.
        let mut lead = true;
        if has_axis {
            writeln!(w, "{i}\t{:e}", p.x[i])?;
            lead = false;
        }
        for t in &p.traces {
            if lead {
                writeln!(w, "{i}\t{:e}", t.values[i])?;
                lead = false;
            } else {
                writeln!(w, "\t{:e}", t.values[i])?;
            }
        }
    }
    Ok(npts)
}
