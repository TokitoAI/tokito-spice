//! Separate graphics directives from numerical plot expressions. The host owns
//! rendering and exports the unmodified vectors even when a viewport is given.
use super::*;

pub(super) fn expressions<'a>(
    plot: &IPlot,
    args: &'a str,
    report: &mut String,
    limits: Limits,
) -> Result<Cow<'a, str>, String> {
    let mut fields = args.split_whitespace();
    let mut kept = Vec::new();
    let mut hints = Vec::new();
    while let Some(word) = fields.next() {
        if plot.find(word).is_some() {
            kept.push(word);
            continue;
        }
        match word {
            "xlog" | "ylog" | "loglog" | "linplot" | "nogrid" | "nointerp" | "pointplot"
            | "combplot" | "retraceplot" | "lineplot" | "digitop" => hints.push(word),
            "xlimit" | "xlim" | "ylimit" | "ylim" | "xdelta" | "ydelta" => {
                hints.push(word);
                for _ in 0..if word.ends_with("delta") { 1 } else { 2 } {
                    let arg = fields
                        .next()
                        .ok_or_else(|| format!("Missing argument for {word}"))?;
                    number(arg)?;
                    hints.push(arg);
                }
            }
            "title" | "xlabel" | "ylabel" => {
                hints.push(word);
                let label = fields
                    .next()
                    .ok_or_else(|| format!("Missing label for {word}"))?;
                hints.push(label);
                if label.starts_with(['\'', '"']) {
                    let quote = label.as_bytes()[0] as char;
                    if label.len() == 1 || !label.ends_with(quote) {
                        loop {
                            let next = fields.next().ok_or("Unterminated plot label")?;
                            hints.push(next);
                            if next.ends_with(quote) {
                                break;
                            }
                        }
                    }
                }
            }
            _ => kept.push(word),
        }
    }
    if hints.is_empty() {
        return Ok(Cow::Borrowed(args));
    }
    if limits.exceeds(report.len() + args.len() + 128, super::REPORT_BYTES) {
        return Err("Control log limit exceeded".into());
    }
    report.push_str(&format!(
        "Retained full data for plot options {}.\n",
        hints.join(" ")
    ));
    Ok(Cow::Owned(kept.join(" ")))
}
