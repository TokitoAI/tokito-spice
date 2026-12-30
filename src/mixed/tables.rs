//! Digital stimulus and finite-state tables. Rows are imported as data,
//! never executed or reopened during a simulation.
use super::*;
use std::sync::Arc;

#[derive(Clone, Debug, Default)]
pub(super) struct Tables {
    pub rows: Option<Arc<str>>,
    stimulus: Arc<[(f64, Vec<Dig>)]>,
    states: Arc<BTreeMap<usize, State>>,
}
#[derive(Debug)]
struct State {
    outputs: Vec<Dig>,
    edges: Vec<(Vec<Option<u8>>, usize)>,
}
fn dig(s: &str) -> Result<Dig, String> {
    let mut chars = s.chars();
    let state = match chars.next() {
        Some('0') => ZERO,
        Some('1') => ONE,
        Some('u') => UNKNOWN,
        _ => return Err(format!("Expected digital value, got {s}")),
    };
    let strength = match chars.next() {
        Some('s') => STRONG,
        Some('r') => RESISTIVE,
        Some('z') => HIZ,
        Some('u') => UNDET,
        _ => return Err(format!("Expected strength s, r, z or u in {s}")),
    };
    if chars.next().is_some() {
        return Err(format!("Invalid digital value {s}"));
    }
    Ok(Dig {
        s: state,
        k: strength,
    })
}
fn id(s: &str) -> Result<usize, String> {
    s.parse::<u32>()
        .map(|n| n as usize)
        .map_err(|_| format!("Invalid state number {s}"))
}
impl Inst {
    pub(super) fn bind_tables(&mut self) -> Result<(), String> {
        if !matches!(self.kind, Kind::Stimulus | Kind::State) {
            return Ok(());
        }
        let table = &self.data.tables;
        let text = table
            .rows
            .as_deref()
            .ok_or("Select the associated digital data file with Import models")?;
        let raw = text
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .ok_or("Expected bracketed digital rows")?;
        let mut rows = raw.split_whitespace().peekable();
        let mut events = vec![];
        let mut states = BTreeMap::<usize, State>::new();
        let mut current = None;
        let width = self.conns[0].ports.len();
        while let Some(start) = rows.next() {
            if start != "row" {
                return Err("Expected row at start of digital record".into());
            }
            let mut fields = Vec::new();
            while rows.peek().is_some_and(|w| *w != "row") {
                fields.push(rows.next().unwrap());
            }
            if self.kind == Kind::Stimulus {
                if fields.len() != 1 + width {
                    return Err("d_source row width must match the output bus".into());
                }
                let t = number(fields[0])?;
                if t < 0. || events.last().is_some_and(|(old, _)| t <= *old) {
                    return Err("d_source requires increasing nonnegative times".into());
                }
                events.push((
                    t,
                    fields[1..]
                        .iter()
                        .map(|s| dig(s))
                        .collect::<Result<Vec<_>, _>>()?,
                ));
                continue;
            }
            let outputs = self.conns[3].ports.len();
            if fields.len() == 1 + outputs + width + 2 {
                let state = id(fields[0])?;
                current = Some(state);
                let out = fields[1..1 + outputs]
                    .iter()
                    .map(|s| dig(s))
                    .collect::<Result<Vec<_>, _>>()?;
                if states
                    .entry(state)
                    .or_insert_with(|| State {
                        outputs: out.clone(),
                        edges: vec![],
                    })
                    .outputs
                    != out
                {
                    return Err("Conflicting d_state output definitions".into());
                }
                fields.drain(..1 + outputs);
            }
            let key = current.ok_or("Missing first d_state definition")?;
            if fields.len() != width + 2 || fields[width] != "next" {
                return Err("Expected input pattern -> next state".into());
            }
            let pattern = fields[..width]
                .iter()
                .map(|s| match *s {
                    "0" => Ok(Some(ZERO)),
                    "1" => Ok(Some(ONE)),
                    "x" => Ok(None),
                    _ => Err("Invalid d_state pattern"),
                })
                .collect::<Result<Vec<_>, _>>()?;
            states
                .get_mut(&key)
                .unwrap()
                .edges
                .push((pattern, id(fields[width + 1])?));
        }
        match self.kind {
            Kind::Stimulus if events.is_empty() => return Err("Empty d_source table".into()),
            Kind::State
                if !states.contains_key(&(self.p("reset_state") as usize))
                    || states
                        .values()
                        .any(|s| s.edges.iter().any(|(_, n)| !states.contains_key(n))) =>
            {
                return Err("Undefined d_state reset or destination state".into())
            }
            _ => {}
        }
        self.data.tables.stimulus = events.into();
        self.data.tables.states = Arc::new(states);
        Ok(())
    }

    pub(super) fn stimulus(&self, m: &mut Memory) -> Result<(), String> {
        if m.count != 0 {
            return Ok(());
        }
        m.count = 1;
        for d in &mut m.outputs {
            d.now = Dig {
                s: UNKNOWN,
                k: UNDET,
            }
        }
        for (t, values) in self.data.tables.stimulus.iter() {
            for (d, &v) in m.outputs.iter_mut().zip(values) {
                if *t == 0. {
                    d.now = v
                } else if d.target() != v {
                    if d.limits.exceeds(d.queue.len() + 1, 8192) {
                        return Err("Too many pending stimulus transitions".into());
                    }
                    d.queue.push_back((*t, v))
                }
            }
        }
        Ok(())
    }

    pub(super) fn state_event(&self, values: &[Dig], m: &mut Memory, t: f64) -> Result<(), String> {
        let input = |i: usize| self.conns[i].ports.first().map_or(ZERO, |p| p.read(values));
        let (clk, reset) = (input(1), input(2));
        let edge = clk != m.clock && clk == ONE;
        let changed = reset != m.q;
        m.clock = clk;
        m.q = reset;
        let table = &self.data.tables.states;
        let delay = if t == 0. || changed && reset == ONE {
            m.count = self.p("reset_state") as usize;
            self.p("reset_delay")
        } else if !changed && reset != ONE && edge {
            let Some((_, dest)) = table[&m.count].edges.iter().find(|(pat, _)| {
                pat.iter()
                    .zip(&self.conns[0].ports)
                    .all(|(v, p)| v.is_none_or(|s| s == p.read(values)))
            }) else {
                return Ok(());
            };
            m.count = *dest;
            self.p("clk_delay")
        } else {
            return Ok(());
        };
        for (driver, &d) in m.outputs.iter_mut().zip(&table[&m.count].outputs) {
            driver.post(t, d, delay, false)?
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const DECK: &str = "digital counter
a1 [clock reset dir] source
a2 [dir] clock reset [bit] machine
.model source d_source(input_file=\"clock.stim\")
.model machine d_state(clk_delay=100p reset_delay=200p
+ state_file='states.txt' reset_state=0)
.save bit clock
.tran 10p 6n
.end";
    const CLOCK: &str = "* t clk reset dir
0 0s 0s 1s
1n 1s 0s 1s
2n 0s 0s 1s
3n 1s 0s 1s
4n 0s 0s 1s
5n 1s 0s 1s
5.5n 1s 1s 1s";
    const STATES: &str = "0 0s 0 -> 0\n 1 -> 1\n1 1s 0 -> 1\n 1 -> 0";
    fn import(clock: &str, states: &str) -> Result<String, String> {
        crate::import_libraries(
            DECK,
            &[
                ("clock.stim".into(), clock.into()),
                ("states.txt".into(), states.into()),
            ],
        )?
        .ok_or("Expected imported deck".into())
    }
    #[test]
    fn imported_timing_table_advances_on_clock_and_resets_asynchronously() {
        let deck = import(CLOCK, STATES).unwrap();
        let (plots, _) = crate::run(&deck, &AtomicBool::new(false)).unwrap();
        let p = &plots[0];
        let trace = p.traces.iter().find(|t| t.name == "v(bit)").unwrap();
        for (ns, want) in [
            (0.5, 0.),
            (1.05, 0.),
            (1.2, 1.),
            (3.05, 1.),
            (3.2, 0.),
            (5.2, 1.),
            (5.6, 1.),
            (5.8, 0.),
        ] {
            let i = p.x.partition_point(|&t| t <= ns * 1e-9) - 1;
            assert_eq!(trace.values[i], want, "at {ns} ns");
        }
    }
    #[test]
    fn missing_assets_invalid_rows_and_directives_are_refused() {
        assert!(crate::import_libraries(DECK, &[]).is_err());
        assert!(import("0 0s ]\n.end", STATES).is_err());
        for (clock, states) in [
            ("0 1s", STATES),
            ("1n 0s 0s 0s\n0 1s 0s 1s", STATES),
            (CLOCK, "0 0s 1 -> 2"),
            (CLOCK, "1 -> 0"),
            (CLOCK, "0 0s x -> 0\n0 1s 0 -> 1"),
        ] {
            assert!(import(clock, states)
                .and_then(|deck| crate::run(&deck, &AtomicBool::new(false)))
                .is_err());
        }
    }
}
