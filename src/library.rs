//! Resolve deck library references exclusively against files the caller
//! explicitly supplied. Deck text is never interpreted as a host path.
use super::{Limits, MAX_DECK_BYTES};
use std::collections::{BTreeMap, BTreeSet};

fn fields(mut rest: &str) -> Result<Vec<&str>, String> {
    let mut fields = Vec::new();
    while !rest.trim_start().is_empty() {
        rest = rest.trim_start();
        if rest.starts_with([';', '$']) || rest.starts_with("//") {
            break;
        }
        if fields.len() >= 3 {
            return Err("Too many fields in a library directive".into());
        }
        if let Some(quote @ ('\'' | '"')) = rest.chars().next() {
            let (field, next) = rest[1..]
                .split_once(quote)
                .ok_or("Unclosed quote in a library directive")?;
            fields.push(field);
            rest = next;
        } else {
            let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
            fields.push(&rest[..end]);
            rest = &rest[end..];
        }
    }
    Ok(fields)
}

fn section<'a>(text: &'a str, corner: &str) -> Result<&'a str, String> {
    let mut at = 0;
    let mut open = None;
    let mut found = None;
    for line in text.split_inclusive('\n') {
        let name = line.split_whitespace().next().unwrap_or("");
        if name.eq_ignore_ascii_case(".lib") {
            let f = fields(line)?;
            if f.len() == 2
                && f[1].eq_ignore_ascii_case(corner)
                && (found.is_some() || open.replace(at + line.len()).is_some())
            {
                return Err(format!("Ambiguous library section {corner}"));
            }
        } else if name.eq_ignore_ascii_case(".endl") {
            if let Some(start) = open.take() {
                let f = fields(line)?;
                if f.len() > 2 || f.get(1).is_some_and(|v| !v.eq_ignore_ascii_case(corner)) {
                    return Err(format!("Mismatched .endl for {corner}"));
                }
                found = Some(&text[start..at]);
            }
        }
        at += line.len();
    }
    found.ok_or_else(|| format!("Missing or unterminated library section {corner}"))
}

#[derive(Default)]
struct Import<'a> {
    files: BTreeMap<String, &'a str>,
    active: BTreeSet<(String, String)>,
    used: BTreeSet<String>,
    output: String,
    scanned: usize,
    limits: Limits,
}

impl Import<'_> {
    fn digital(&mut self, line: &str, key: &str) -> Result<Option<String>, String> {
        let folded = line.to_ascii_lowercase();
        let Some(index) = folded.find(key) else {
            return Ok(None);
        };
        if index > 0
            && !matches!(
                folded.as_bytes()[index - 1],
                b' ' | b'\t' | b'(' | b'+' | b','
            )
        {
            return Ok(None);
        }
        let Some(rhs) = line[index + key.len()..].trim_start().strip_prefix('=') else {
            return Ok(None);
        };
        let rhs = rhs.trim_start();
        let (path, after) = if let Some(q @ ('\'' | '"')) = rhs.chars().next() {
            rhs[1..].split_once(q).ok_or("Unclosed digital file name")?
        } else {
            rhs.split_at(
                rhs.find(|c: char| c.is_whitespace() || matches!(c, ',' | ')'))
                    .unwrap_or(rhs.len()),
            )
        };
        let name = path
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or("")
            .to_ascii_lowercase();
        let data = *self
            .files
            .get(&name)
            .ok_or_else(|| format!("Select {path} with Import models."))?;
        self.scanned += data.len() + 1;
        if self.limits.exceeds(self.scanned, 16 * MAX_DECK_BYTES) {
            return Err("Digital table import work limit exceeded".into());
        }
        self.used.insert(name);
        let mut text = format!("{}rows=[", &line[..index]);
        for (n, raw) in data.lines().enumerate() {
            let row = raw.trim();
            if row.is_empty() || row.starts_with('*') {
                continue;
            }
            text.push_str(" row");
            for field in row
                .split(|c: char| c.is_ascii_whitespace() || c == ',')
                .filter(|s| !s.is_empty())
            {
                let v = if field == "->" { "next" } else { field };
                if !v
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
                    || v.eq_ignore_ascii_case("row")
                {
                    return Err(format!(
                        "{path} line {}: invalid digital table entry",
                        n + 1
                    ));
                }
                text.push(' ');
                text.push_str(v);
                if text.len() > 32_000 {
                    return Err("Digital table exceeds the model card size limit".into());
                }
            }
        }
        text.push(']');
        text.push_str(after);
        Ok(Some(text))
    }

    fn append(&mut self, text: &str, root: bool) -> Result<(), String> {
        let mut table = None;
        for (i, line) in text.lines().enumerate() {
            let directive = line
                .split_whitespace()
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            if !directive.starts_with('+') {
                table = if directive == ".model" && !(root && i == 0) {
                    match line
                        .split(|c: char| c.is_ascii_whitespace() || c == '(')
                        .filter(|s| !s.is_empty())
                        .nth(2)
                        .unwrap_or("")
                        .to_ascii_lowercase()
                        .as_str()
                    {
                        "d_source" => Some("input_file"),
                        "d_state" => Some("state_file"),
                        _ => None,
                    }
                } else {
                    None
                };
            }
            let rewritten = if let Some(key) = table {
                self.digital(line, key)?
            } else {
                None
            };
            let line = rewritten.as_deref().unwrap_or(line);
            if (root && i == 0) || !matches!(directive.as_str(), ".inc" | ".include" | ".lib") {
                if !root && directive == ".end" {
                    return Err("Imported models cannot terminate the deck with .end".into());
                }
                if self
                    .limits
                    .exceeds(self.output.len() + line.len() + 1, MAX_DECK_BYTES)
                {
                    return Err("Expanded deck exceeds 1 MiB.".into());
                }
                self.output.push_str(line);
                self.output.push('\n');
                continue;
            }
            let tokens = fields(line)?;
            let (path, corner) = match (directive.as_str(), tokens.as_slice()) {
                (".lib", [_, path, corner]) => (*path, *corner),
                (".include" | ".inc", [_, path]) => (*path, ""),
                _ => {
                    return Err(format!(
                        "Expected .include file or .lib file section at line {}",
                        i + 1
                    ))
                }
            };
            let name = path
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            let raw = *self
                .files
                .get(&name)
                .ok_or_else(|| format!("Select {path} with the other referenced models."))?;
            self.scanned += raw.len() + 1;
            if self.limits.exceeds(self.scanned, 16 * MAX_DECK_BYTES) {
                return Err("Library expansion work limit exceeded".into());
            }
            let key = (name.clone(), corner.to_ascii_lowercase());
            if self.active.len() >= 32 || !self.active.insert(key.clone()) {
                return Err(format!("Recursive or deeply nested library {path}"));
            }
            self.used.insert(name);
            let body = if corner.is_empty() {
                raw
            } else {
                section(raw, corner)?
            };
            self.append(body, false)?;
            self.active.remove(&key);
        }
        Ok(())
    }
}

/// Inline explicitly selected files, matching portable, unique basenames.
/// Returns None when the deck has no include requests, allowing the caller
/// to insert standalone model definitions instead.
pub fn import_libraries(deck: &str, files: &[(String, String)]) -> Result<Option<String>, String> {
    import_libraries_with(deck, files, Limits::Bounded)
}

/// [`import_libraries`] under a policy the caller chooses.
pub fn import_libraries_with(
    deck: &str,
    files: &[(String, String)],
    limits: Limits,
) -> Result<Option<String>, String> {
    if limits.exceeds(files.len(), 128) || limits.exceeds(deck.len(), MAX_DECK_BYTES) {
        return Err("Import at most 128 files into a deck of at most 1 MiB.".into());
    }
    let mut import = Import {
        limits,
        ..Import::default()
    };
    for (name, text) in files {
        if name.is_empty()
            || name.contains(['/', '\\'])
            || import
                .files
                .insert(name.to_ascii_lowercase(), text)
                .is_some()
        {
            return Err(format!("Use unique model file names ({name})"));
        }
    }
    import.append(deck, true)?;
    if import.used.is_empty() {
        return Ok(None);
    }
    if let Some(name) = import.files.keys().find(|n| !import.used.contains(*n)) {
        return Err(format!(
            "{name} was selected but no include directive uses it."
        ));
    }
    Ok(Some(import.output))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nested_named_corner_matches_an_explicit_deck() {
        let files=vec![("parts.lib".into(),".lib slow\nR1 in out 9k\n.endl slow\n.lib fast\n.include 'divider r.inc'\n.endl FAST\n".into()),("divider r.inc".into(),"R1 in out 1k".into())];
        let d = import_libraries(
            "Corner\n.lib models/parts.lib fast\nv1 in 0 4\nr2 out 0 1k\n.op\n.end",
            &files,
        )
        .unwrap()
        .unwrap();
        let (plots, _) = crate::run(&d, &std::sync::atomic::AtomicBool::new(false)).unwrap();
        let t = plots[0].traces.iter().find(|t| t.name == "v(out)").unwrap();
        assert_eq!(t.values, [2.]);
    }
    #[test]
    fn selection_is_closed_and_unambiguous() {
        for (line, body) in [
            (".include a", ".inc a"),
            (".inc a", ".include missing"),
            (".lib a tt", ".lib tt\n.endl ff"),
            (".include a", ".end"),
            (".lib a tt", ".lib tt\n.endl\n.lib tt\n.endl"),
        ] {
            assert!(
                import_libraries(&format!("Title\n{line}"), &[("a".into(), body.into())]).is_err()
            );
        }
        assert!(import_libraries(
            "Title\n.inc a",
            &[("a".into(), "".into()), ("A".into(), "".into())]
        )
        .is_err());
        assert!(import_libraries("Title\n.inc /etc/passwd", &[]).is_err());
    }
}
