use std::{env, fs, sync::atomic::AtomicBool};
fn main() -> Result<(), String> {
    #[cfg(feature = "profile")]
    if env::var_os("TOKITO_STEP_TRACE").is_some() {
        tokito_spice::profile::set_trace(std::io::stderr());
    }
    let result = probe();
    #[cfg(feature = "profile")]
    tokito_spice::profile::report();
    result
}
fn probe() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let path = args.next().ok_or("Expected a deck path")?;
    let mut deck = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let mut files = vec![];
    for name in args {
        let text = fs::read_to_string(&name).map_err(|e| e.to_string())?;
        files.push((name, text));
    }
    if !files.is_empty() {
        deck = tokito_spice::import_libraries(&deck, &files)?.ok_or("Missing model references")?;
    }
    let cancel = AtomicBool::new(false);
    let (plots, log) = if env::var_os("TOKITO_ACCEPTED").is_some() {
        tokito_spice::run_with_progress(&deck, &cancel, |p| {
            if p.phase == tokito_spice::Phase::Done {
                eprintln!("ACCEPTED {}", p.accepted);
            }
            Ok(())
        })
        .map_err(|e| e.to_string())?
    } else {
        tokito_spice::run(&deck, &cancel)?
    };
    eprintln!("{log}");
    #[cfg(feature = "profile")]
    let _sink = tokito_spice::profile::timed("sink");
    for p in plots {
        for (name, v) in std::iter::once(("x", &p.x))
            .chain(p.traces.iter().map(|t| (t.name.as_str(), &t.values)))
        {
            print!("{}\t{}", p.name, name);
            for val in v {
                print!("\t{val}");
            }
            println!();
        }
    }
    Ok(())
}
