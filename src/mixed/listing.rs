//! Event listings are sampled on accepted event boundaries, never on trial steps.
use super::*;
use std::fmt::Write;
pub(crate) struct Listing<'a> {
    nodes: Vec<usize>,
    previous: Vec<Dig>,
    report: &'a mut String,
    limits: Limits,
}
impl<'a> Listing<'a> {
    pub(crate) fn new(
        net: &Netlist,
        names: &str,
        report: &'a mut String,
        limits: Limits,
    ) -> Result<Self, String> {
        let nodes = names
            .split_whitespace()
            .map(|name| {
                net.dnodes
                    .iter()
                    .position(|s| s == name)
                    .filter(|i| !net.real.contains_key(i))
                    .ok_or_else(|| format!("eprint expected a digital node, got {name}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if nodes.is_empty() {
            return Err("eprint requires digital node names".into());
        }
        writeln!(report, "Time (s)  {names}").unwrap();
        Ok(Self {
            nodes,
            previous: vec![],
            report,
            limits,
        })
    }
    pub(crate) fn record(&mut self, t: f64, net: &Netlist) -> Result<(), String> {
        if self
            .nodes
            .iter()
            .map(|&i| net.values[i])
            .eq(self.previous.iter().copied())
        {
            return Ok(());
        }
        self.previous.clear();
        write!(self.report, "{t:.9e}").unwrap();
        for &i in &self.nodes {
            let d = net.values[i];
            self.previous.push(d);
            let s = match d.s {
                ZERO => '0',
                ONE => '1',
                _ => 'U',
            };
            let k = match d.k {
                STRONG => 's',
                RESISTIVE => 'r',
                HIZ => 'z',
                _ => 'u',
            };
            write!(self.report, "  {s}{k}").unwrap();
        }
        self.report.push('\n');
        if self
            .limits
            .exceeds(self.report.len(), crate::control::REPORT_BYTES)
        {
            return Err("Digital event listing exceeds the log limit".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn eprint_resolves_clock_reset_and_strength_at_the_ngspice47_event_times() {
        let deck = "counter
vdummy dummy 0 dc 0
a1 [clock reset dir] source
a2 [dir] clock reset [bit] machine
.model source d_source(input_file=\"clock.stim\")
.model machine d_state(clk_delay=100p reset_delay=200p
+ state_file=\"states.txt\" reset_state=0)
.control
set noacct
tran 1n 6n
eprint clock reset bit
.endc
.end";
        let files=[("clock.stim".into(),"0 0s 0s 1s\n1n 1s 0s 1s\n2n 0s 0s 1s\n3n 1s 0s 1s\n4n 0s 0s 1s\n5n 1s 0s 1s\n5.5n 1s 1s 1s".into()),
        ("states.txt".into(),"0 0s 0 -> 0\n 1 -> 1\n1 1s 0 -> 1\n 1 -> 0".into())];
        let deck = crate::import_libraries(deck, &files).unwrap().unwrap();
        let (_, report) = crate::run(&deck, &AtomicBool::new(false)).unwrap();
        let events: Vec<_> = report
            .split_once("Time (s)  clock reset bit\n")
            .unwrap()
            .1
            .lines()
            .take_while(|l| l.starts_with(|c: char| c.is_ascii_digit()))
            .collect();
        // Values recorded using .control eprint on the original files.
        let times = [0., 1., 1.1, 2., 3., 3.1, 4., 5., 5.1, 5.5, 5.7];
        let expected = [
            "000", "100", "101", "001", "101", "100", "000", "100", "101", "111", "110",
        ];
        assert_eq!(events.len(), times.len(), "{report}");
        for ((line, ns), state) in events.iter().zip(times).zip(expected) {
            let mut entries = line.split_whitespace();
            let time = entries.next().unwrap().parse::<f64>().unwrap();
            assert!((time - 1e-9 * ns).abs() < 1e-17);
            assert_eq!(
                entries.collect::<String>(),
                state.chars().map(|v| format!("{v}s")).collect::<String>()
            );
        }
    }
}
