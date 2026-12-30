//! Terminal instruments for .probe. Insert ideal series ammeters before
//! flattening so a subcircuit port measures the total boundary current.
use super::{first_word, Budget, Card};
use crate::behavior::is_word;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
pub(crate) struct Instruments {
    names: BTreeMap<String, String>,
}
impl Instruments {
    pub(crate) fn labels(&self, plots: &mut [crate::Plot]) {
        if self.names.is_empty() {
            return;
        }
        for plot in plots {
            plot.traces.retain_mut(|t| {
                let phase = t
                    .name
                    .strip_prefix("phase(")
                    .and_then(|s| s.strip_suffix(')'));
                let raw = phase.unwrap_or(&t.name);
                if let Some(name) = self.names.get(raw) {
                    if phase.is_none() && name.ends_with(":power") {
                        t.unit = "W".into();
                    }
                    t.name = if phase.is_some() {
                        format!("phase({name})")
                    } else {
                        name.clone()
                    };
                    true
                } else {
                    !raw.contains("zztkitprobe")
                }
            });
        }
    }
}

struct Part {
    card: usize,
    terminals: Vec<String>,
    labels: Vec<String>,
    measured: BTreeMap<usize, String>,
    power: bool,
    through: bool,
}
impl Part {
    // Voltage-controlled switches and current sources sense the second
    // pair without drawing current. Keep those pins addressable, but
    // instrument only the output pair for whole-device I and P requests.
    fn current_pins(&self, name: &str) -> usize {
        if name.starts_with(['s', 'g']) {
            2
        } else {
            self.terminals.len()
        }
    }

    fn pin(&self, s: &str) -> Result<usize, String> {
        s.parse::<usize>()
            .ok()
            .and_then(|n| n.checked_sub(1))
            .filter(|i| *i < self.labels.len())
            .or_else(|| self.labels.iter().position(|l| l == s))
            .ok_or_else(|| format!("Unknown .probe terminal {s}"))
    }
}
fn pins(
    w: &[&str],
    models: &BTreeSet<String>,
    ports: &BTreeMap<String, Vec<String>>,
) -> Result<Vec<String>, String> {
    let kind = w[0].as_bytes()[0];
    let names: &[&str] = match kind {
        b'x' => {
            for (i, s) in w.iter().enumerate().skip(2) {
                if let Some(p) = ports.get(*s).filter(|p| p.len() + 1 == i) {
                    return Ok(p.clone());
                }
            }
            return Err(format!(".probe cannot identify ports of {}", w[0]));
        }
        b'q' if w.get(4).is_some_and(|s| models.contains(*s)) => &["c", "b", "e"],
        b'q' => &["c", "b", "e", "s"],
        b'm' => &["d", "g", "s", "b"],
        b'j' | b'z' => &["d", "g", "s"],
        // A behavioral source has no control pins.
        b'e' | b'g' if behavioral(kind, w) => &["n1", "n2"],
        b'e' | b'g' | b's' | b't' | b'o' => &["n1", "n2", "n3", "n4"],
        b'r' | b'c' | b'l' | b'd' | b'v' | b'i' | b'b' | b'f' | b'h' | b'w' => &["n1", "n2"],
        _ => return Err(format!("Unsupported .probe device {}", w[0])),
    };
    Ok(names.iter().map(|s| s.to_string()).collect())
}
/// Whether an E or G source takes an expression or a table. `vol` and `cur`
/// need their `=`, because ngspice reads them as control nodes without it.
fn behavioral(kind: u8, w: &[&str]) -> bool {
    let Some(&s) = w.get(3) else { return false };
    let own = if kind == b'e' { "vol" } else { "cur" };
    let assigned = match s.strip_prefix(own) {
        Some("") => w.get(4).is_some_and(|t| t.starts_with('=')),
        Some(rest) => rest.starts_with('='),
        None => false,
    };
    assigned || ["value", "table"].iter().any(|k| is_word(s, k))
}
pub(crate) fn install(
    cards: &mut Vec<Card>,
    b: &mut Budget<'_>,
    warnings: &mut Vec<String>,
) -> Result<Instruments, String> {
    let mut result = Instruments::default();
    if !cards.iter().any(|c| first_word(&c.text) == ".probe") {
        return Ok(result);
    }
    let mut models = BTreeSet::new();
    let mut ports = BTreeMap::new();
    let mut requests = BTreeSet::new();
    let mut idx = BTreeMap::new();
    let mut depth = 0usize;
    let mut all = false;
    let mut saved = false;
    for (i, c) in cards.iter().enumerate() {
        if c.text.contains("zztkitprobe") {
            return Err("Reserved .probe instrument name".into());
        }
        let w: Vec<_> = c.text.split_whitespace().collect();
        match w[0] {
            ".subckt" => {
                if depth == 0 && w.len() > 2 {
                    ports.insert(
                        w[1].to_owned(),
                        w[2..]
                            .iter()
                            .take_while(|x| !x.contains('=') && !x.starts_with("params:"))
                            .map(|s| s.to_string())
                            .collect(),
                    );
                }
                depth += 1;
            }
            ".ends" => depth = depth.saturating_sub(1),
            ".probe" if depth != 0 => {
                warnings.push("A .probe card in a subcircuit is ignored".into());
            }
            _ if depth != 0 => (),
            ".model" if w.len() > 1 => {
                models.insert(w[1].to_owned());
            }
            ".save" => saved = true,
            ".probe" => {
                all |= w.len() == 1;
                let mut joined = String::new();
                let mut group = false;
                for c in c.text[".probe".len()..].chars() {
                    match c {
                        '(' if !group => group = true,
                        ')' if group => group = false,
                        ' ' if group => continue,
                        _ => (),
                    }
                    joined.push(c);
                }
                for word in joined.split_whitespace() {
                    if word == "alli" {
                        all = true;
                    } else {
                        requests.insert(word.to_string());
                    }
                }
            }
            name if !name.starts_with('.') => {
                idx.insert(name.to_owned(), i);
            }
            _ => (),
        }
    }
    if all {
        requests.extend(
            idx.keys()
                .filter(|n| !n.starts_with(['k', 'v']))
                .map(|n| format!("i({n})")),
        );
    }
    if b.limits.exceeds(requests.len(), 4096) {
        return Err("Too many .probe requests".into());
    }
    let mut parts: BTreeMap<String, Part> = BTreeMap::new();
    let mut additions = Vec::new();
    let mut saves = Vec::new();
    // ngspice reports a request it cannot use and runs without it.
    let limits = b.limits;
    let mut install = |request: &str| -> Result<(), String> {
        let (op, arg) = request
            .strip_suffix(')')
            .and_then(|s| s.split_once('('))
            .ok_or("Use .probe i(device), p(device) or vd(device). For node voltages use .save")?;
        if op == "v" && !arg.contains(':') {
            saves.push(request.into());
            return Ok(());
        }
        if op == "vd" && !arg.contains(':') {
            if let Some((pos, neg)) = arg.split_once(',') {
                if [pos, neg].iter().any(|s| s.is_empty() || s.contains(',')) {
                    return Err("Use vd(positive,negative)".into());
                }
                let key = format!("zztkitprobev{}", additions.len());
                additions.push(format!("e{key} {key} 0 {pos} {neg} 1"));
                saves.push(format!("v({key})"));
                result
                    .names
                    .insert(format!("v({key})"), format!("v(vd_{pos}:{neg})"));
                return Ok(());
            }
        }
        let arg = arg.replace(',', ":");
        let fields: Vec<_> = arg.split(':').collect();
        let name = fields[0];
        let mut ensure_part = |name: &str| -> Result<(), String> {
            if !parts.contains_key(name) {
                let card = *idx
                    .get(name)
                    .ok_or_else(|| format!("Unknown .probe device {name}"))?;
                let w: Vec<_> = cards[card].text.split_whitespace().collect();
                let labels = pins(&w, &models, &ports)?;
                if w.len() < labels.len() + 2
                    || labels.is_empty()
                    || limits.exceeds(labels.len(), 64)
                {
                    return Err(format!("Invalid terminal count for {name}"));
                }
                let terminals = w[1..=labels.len()].iter().map(|x| x.to_string()).collect();
                parts.insert(
                    name.into(),
                    Part {
                        card,
                        terminals,
                        labels,
                        measured: BTreeMap::new(),
                        power: false,
                        through: false,
                    },
                );
            }
            Ok(())
        };
        ensure_part(name)?;
        if let ("vd", [_, a, other, z]) = (op, fields.as_slice()) {
            ensure_part(other)?;
            let p = &parts[name];
            let q = &parts[*other];
            let (i, j) = (p.pin(a)?, q.pin(z)?);
            let key = format!("zztkitprobev{}", additions.len());
            let label = format!("v(vd_{name}:{}_{other}:{})", p.labels[i], q.labels[j]);
            additions.push(format!(
                "e{key} {key} 0 {} {} 1",
                p.terminals[i], q.terminals[j]
            ));
            saves.push(format!("v({key})"));
            result.names.insert(format!("v({key})"), label);
            return Ok(());
        }
        let p = parts.get_mut(name).unwrap();
        let n = p.terminals.len();
        match (op, fields.as_slice()) {
            ("v", [_, pin]) => saves.push(format!("v({})", p.terminals[p.pin(pin)?])),
            ("p", [_]) => p.power = true,
            ("i", [_]) if p.current_pins(name) == 2 => {
                p.through = true;
            }
            ("i", [_]) => {
                for (i, label) in p.labels.iter().enumerate() {
                    p.measured.insert(i, format!("i({name}:{label})"));
                }
            }
            ("i", [_, s]) => {
                let i = p.pin(s)?;
                p.measured.insert(i, format!("i({name}:{})", p.labels[i]));
            }
            ("vd", _) => {
                let (a, z, label) = match fields.as_slice() {
                    [_] if n == 2 => (0, 1, format!("v(vd_{name})")),
                    [_, a, z] => {
                        let (i, j) = (p.pin(a)?, p.pin(z)?);
                        (
                            i,
                            j,
                            format!("v(vd_{name}:{}:{})", p.labels[i], p.labels[j]),
                        )
                    }
                    _ => return Err("Use vd(part) or vd(part:pin:pin)".into()),
                };
                let key = format!("zztkitprobev{}", additions.len());
                additions.push(format!(
                    "e{key} {key} 0 {} {} 1",
                    p.terminals[a], p.terminals[z]
                ));
                saves.push(format!("v({key})"));
                result.names.insert(format!("v({key})"), label);
            }
            _ => return Err(format!("Invalid .probe {request}")),
        }
        Ok(())
    };
    for request in requests {
        b.tick(1)?;
        if let Err(e) = install(&request) {
            warnings.push(format!(".probe {request} is ignored: {e}"));
        }
    }
    for (name, p) in parts {
        if !p.through && !p.power && p.measured.is_empty() {
            continue;
        }
        let mut words: Vec<_> = cards[p.card]
            .text
            .split_whitespace()
            .map(String::from)
            .collect();
        // A through-current probe sits on the return lead, positive out
        // of terminal two. Explicit terminal probes measure into the part.
        // The distinction also matters when .options rshunt is active.
        if p.through {
            if name.starts_with('v') {
                saves.push(format!("i({name})"));
            } else {
                let key = format!("zztkitprobei{}", additions.len());
                additions.push(format!("v{key} {key} {} 0", words[2]));
                words[2] = key.clone();
                saves.push(format!("i(v{key})"));
                result
                    .names
                    .insert(format!("i(v{key})"), format!("i({name})"));
            }
        }
        let mut power = Vec::new();
        let common = format!("zztkitprober{}", additions.len());
        for (i, node) in words[1..=p.terminals.len()].iter_mut().enumerate() {
            if let Some(label) = p.measured.get(&i) {
                let key = format!("zztkitprobei{}", additions.len());
                additions.push(format!("v{key} {node} {key} 0"));
                *node = key.clone();
                saves.push(format!("i(v{key})"));
                result.names.insert(format!("i(v{key})"), label.clone());
            }
            if p.power && i < p.current_pins(&name) {
                let key = format!("zztkitprobei{}", additions.len());
                additions.push(format!("v{key} {node} {key} 0"));
                *node = key.clone();
                power.push(format!("(v({key})-v({common}))*i(v{key})"));
            }
        }
        cards[p.card].text = words.join(" ");
        if p.power {
            // Reference all terminal voltages to the instantaneous mean.
            let terms = words[1..=power.len()]
                .iter()
                .map(|n| format!("v({n})"))
                .collect::<Vec<_>>()
                .join("+");
            additions.push(format!("b{common} {common} 0 v=({terms})/{}", power.len()));
            let key = format!("zztkitprobep{}", additions.len());
            let expr = power.join("+");
            additions.push(format!("b{key} {key} 0 v={expr}"));
            saves.push(format!("v({key})"));
            result
                .names
                .insert(format!("v({key})"), format!("{name}:power"));
        }
        if b.limits.exceeds(additions.len(), 4096) {
            return Err("Too many .probe instruments".into());
        }
    }
    cards.retain(|c| first_word(&c.text) != ".probe");
    if !saved {
        additions.push(".save all".into());
    }
    additions.extend(saves.into_iter().map(|s| format!(".save {s}")));
    cards.extend(additions.into_iter().map(|text| Card { line: 0, text }));
    Ok(result)
}

#[cfg(test)]
mod tests {
    use crate::{run, Plot};
    use std::sync::atomic::AtomicBool;
    fn simulation(body: &str) -> Result<Plot, String> {
        let deck = format!("instrumentation\nv1 a 0 5 ac 1\nr1 a b 1k\nr2 b 0 1k\n{body}\n.end");
        Ok(run(&deck, &AtomicBool::new(false))?.0.remove(0))
    }
    fn value(plot: &Plot, name: &str) -> f64 {
        assert!(plot.traces.iter().all(|t| !t.name.contains("zztkitprobe")));
        plot.traces
            .iter()
            .find(|t| t.name == name)
            .unwrap_or_else(|| panic!("missing {name}"))
            .values[0]
    }
    #[test]
    fn controlled_output_current_and_power_match_ngspice() {
        let plot = simulation("s1 a 0 b 0 sw\n.model sw sw vt=1 ron=100 roff=1meg\ng1 a 0 b 0 1m\n.probe i(s1) i(g1) p(s1) p(g1)\n.op").unwrap();
        for (key, expected) in [
            ("i(s1)", 0.05),
            ("i(g1)", 0.0025),
            ("s1:power", 0.25),
            ("g1:power", 0.0125),
        ] {
            assert!((value(&plot, key) - expected).abs() < 1e-12, "{key}");
        }
        assert!(!plot
            .traces
            .iter()
            .any(|t| t.name.starts_with("i(s1:") || t.name.starts_with("i(g1:")));
        let explicit = simulation("g1 a 0 b 0 1m\n.probe i(g1) i(g1:3) p(g1)\n.op").unwrap();
        assert_eq!(value(&explicit, "i(g1:n3)"), 0.);
        assert!((value(&explicit, "i(g1)") - 0.0025).abs() < 1e-12);
    }

    #[test]
    fn behavioral_sources_have_two_pins() {
        // ngspice 47: v(p)=-2, g1#branch=2m, power -4 mW.
        let plot =
            simulation("g1 p 0 value={v(b)*0.8m}\nr9 p 0 1k\n.probe i(g1) p(g1)\n.op").unwrap();
        assert!((value(&plot, "i(g1)") - 0.002).abs() < 1e-12);
        assert!((value(&plot, "g1:power") + 0.004).abs() < 1e-12);
    }

    #[test]
    fn control_nodes_named_like_keywords_keep_four_pins() {
        for node in [
            "volt", "vol", "curr", "cur", "value1", "table1", "laplace1", "freq1", "poly1", "vcvs1",
        ] {
            let plot = simulation(&format!(
                "r8 b {node} 1k\nr9 {node} 0 1k\ne1 p 0 {node} 0 2\nr7 p 0 1k\n.probe i(e1:3)\n.op"
            ))
            .unwrap();
            assert_eq!(value(&plot, "i(e1:n3)"), 0., "{node}");
            let control = value(&plot, &format!("v({node})"));
            assert!(
                (value(&plot, "v(p)") - 2. * control).abs() < 1e-12,
                "{node}"
            );
            // The probe renames the third node, so also run without it.
            let plain = simulation(&format!(
                "r8 b {node} 1k\nr9 {node} 0 1k\ne1 p 0 {node} 0 2\nr7 p 0 1k\n.op"
            ))
            .unwrap();
            assert_eq!(value(&plain, "v(p)"), value(&plot, "v(p)"), "{node}");
        }
    }

    #[test]
    fn bare_vol_and_cur_are_control_nodes_without_probes() {
        for (letter, node, expected) in [('e', "vol", 2.), ('g', "cur", -2e3)] {
            let (plots, _) = crate::run(
                &format!("t\n.param k=5\nv1 {node} 0 1e+k\n{letter}1 p 0 {node} 0 2m\nr1 p 0 1k\n.op\n.end"),
                &std::sync::atomic::AtomicBool::new(false),
            )
            .unwrap();
            assert!((value(&plots[0], "v(p)") - expected).abs() < 1e-9, "{node}");
        }
    }

    #[test]
    fn bipolar_and_subcircuit_boundary() {
        let test="q1 a b 0 qq\n.model qq npn\n.subckt load p n\nr9 p n 1k\n.ends\nx1 b 0 load\n.probe i(r1) i(q1) i(x1) vd(r1) p(x1) p(q1)";
        let dc = simulation(&format!("{test}\n.op")).unwrap();
        for (signal, expected) in [
            ("v(vd_r1)", 4.085602759),
            ("q1:power", 1.13046776),
            ("x1:power", 0.0008361222),
            ("i(q1:c)", 0.22568083),
            ("i(q1:e)", -0.22793764),
            ("i(q1:b)", 0.002256808),
        ] {
            assert!(
                (value(&dc, signal) / expected - 1.).abs() < 1e-5,
                "{signal}"
            );
        }
        let ac = simulation(&format!("{test}\n.ac lin 1 10 10")).unwrap();
        assert!((value(&ac, "q1:power") - 0.709971169).abs() < 1e-5);
    }
    #[test]
    fn global_shunts_see_physical_probe_branches() {
        let p = simulation(".probe i(r1) i(r2)\n.options rshunt=1k\n.op").unwrap();
        assert!((value(&p, "i(r1)") - 0.0025).abs() < 1e-12);
        assert!((value(&p, "i(r2)") - 0.00125).abs() < 1e-12);
        let p = simulation(".probe p(r1) p(r2)\n.options rshunt=1k\n.op").unwrap();
        assert!((value(&p, "r1:power") - 0.024).abs() < 1e-12);
        assert!((value(&p, "r2:power") - 0.0015).abs() < 1e-12);
    }
    #[test]
    fn current_orientation_and_terminal_voltage() {
        let p = simulation(".probe i(r1, 2) vd(r1:1, r2:2) p(r2) vd(a, b)\n.op").unwrap();
        for (name, expected) in [
            ("i(r1:n2)", -0.0025),
            ("v(vd_r1:n1_r2:n2)", 5.),
            ("r2:power", 0.00625),
            ("v(vd_a:b)", 2.5),
        ] {
            assert!((value(&p, name) - expected).abs() < 1e-10);
        }
        let p = simulation(".probe alli\n.op").unwrap();
        assert!((value(&p, "i(r1)") - 0.0025).abs() < 1e-12);
        // ngspice reports these and still measures the others.
        for bad in [
            "i(r1:0)",
            "i(unknown)",
            "p(r2,1)",
            "vd(r1:1,r2:3)",
            "hh)",
            "i(())",
        ] {
            let deck =
                format!("probe\nv1 a 0 5\nr1 a b 1k\nr2 b 0 1k\n.probe {bad} i(r1)\n.op\n.end");
            let (plots, warnings) = run(&deck, &AtomicBool::new(false)).unwrap();
            assert!((value(&plots[0], "i(r1)") - 0.0025).abs() < 1e-12, "{bad}");
            assert!(warnings.contains("is ignored"), "{bad}");
        }
    }

    fn output(cards: &str) -> Option<f64> {
        let deck = format!(
            "t\n.param k=5\n.func f(z)={{1e+z}}\n.func g(z)={{1d+z}}\n.func h(z)={{1e + z}}\nv2 vp 0 3\nr1 p 0 1k\n{cards}\n.op\n.end"
        );
        let (plots, _) = crate::run(&deck, &std::sync::atomic::AtomicBool::new(false)).ok()?;
        Some(value(&plots[0], "v(p)"))
    }

    #[test]
    fn exponents_without_digits_match_ngspice_in_every_context() {
        // ngspice 47 results for a card value, a B source and an E source.
        for (text, card, bare, braced) in [
            ("1d+k", Some(6.), Some(1e3), Some(1e3)),
            ("1e + k", Some(1e3), Some(6.), Some(1e3)),
            ("1e+ k", Some(1e3), None, Some(1e3)),
            ("1+{1d3}", None, Some(1001.), Some(1001.)),
            ("1+{1d+k}", Some(7.), Some(1001.), Some(1001.)),
            ("f(5)", Some(1e5), Some(1e5), Some(1e5)),
            ("f(2+3)", None, None, None),
            ("f(k)", Some(1e3), Some(1e3), Some(1e3)),
            ("f(1k)", Some(1e4), Some(1e4), Some(1e4)),
            ("g(5)", Some(6.), Some(1e5), Some(1e5)),
            ("h(5)", Some(1e5), Some(1e5), Some(1e5)),
        ] {
            for (deck, want) in [
                (format!("v1 p 0 {{{text}}}"), card),
                (format!("b1 p 0 v={text}"), bare),
                (format!("e1 p 0 value={{{text}}}"), braced),
            ] {
                let got = output(&deck);
                let same = match (got, want) {
                    (Some(a), Some(b)) => (a - b).abs() < 1e-9 * b,
                    (a, b) => a == b,
                };
                assert!(same, "{deck}: {got:?}, ngspice {want:?}");
            }
        }
        assert_eq!(output("b1 p 0 v=1e + v(vp)"), Some(4.));
    }

    #[test]
    fn linear_sources_take_nodes_named_like_forms() {
        for (card, want) in [
            ("e1 p 0 0 poly 2", -6.),
            ("e1 p 0 poly 0 {k-3}", 6.),
            ("g1 p 0 0 laplace 2m", 6.),
            ("e1 p 0 poly(1) poly 0 0 2", 6.),
            ("e1 p 0 poly (1) poly 0 1 2", 7.),
        ] {
            let got = output(&format!("v3 poly 0 3\nv4 laplace 0 3\n{card}")).unwrap();
            assert!((got - want).abs() < 1e-9, "{card}: {got}");
        }
        assert_eq!(output("e1 p 0 laplace {v(vp)} {1/(1+s)}"), None);
    }
}
