//! The previous *accepted* point owns the latch. Newton trial solutions and
//! rejected integration steps can query it but cannot change it. The points of
//! a transient that follow the iteration of ngspice carry their own trial
//! state from one iteration to the next.
use super::semi::limit::Phase;
use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum State {
    /// Before the first solution, as the instance asks for.
    Start {
        on: bool,
    },
    Below,
    Above,
    Off,
    On,
}

impl Default for State {
    fn default() -> Self {
        Self::Start { on: false }
    }
}

impl State {
    pub(super) fn conducting(self) -> bool {
        matches!(self, Self::Above | Self::On | Self::Start { on: true })
    }

    fn next(self, control: f64, threshold: f64, band: f64) -> Self {
        if control > threshold + band.abs() {
            Self::Above
        } else if control < threshold - band.abs() {
            Self::Below
        } else {
            // With negative width, toggle just once on entering the band. An
            // operating point enters it from below.
            match self {
                Self::Start { .. } if band <= 0. => Self::On,
                Self::Start { on: true } => Self::On,
                Self::Start { on: false } => Self::Off,
                Self::Above if band <= 0. => Self::Off,
                Self::Below if band <= 0. => Self::On,
                other => other,
            }
        }
    }

    /// The state that the given voltages of a `uic` start leave.
    fn begin(self, control: f64, threshold: f64, band: f64) -> Self {
        match self {
            Self::Start { on: true } if control > threshold + band.abs() => Self::Above,
            Self::Start { on: true } => Self::On,
            Self::Start { on: false } if control < threshold - band.abs() => Self::Below,
            Self::Start { on: false } => Self::Off,
            other => other,
        }
    }
}

fn control(c: &Circuit, d: &Device, x: &[f64]) -> Result<(f64, f64, f64), String> {
    let (signal, th, hyst) = if d.name.starts_with('s') {
        (x[d.nodes[2]] - x[d.nodes[3]], "vt", "vh")
    } else {
        (
            x[c.device(&d.control)?
                .branch
                .ok_or("Missing control branch")?],
            "it",
            "ih",
        )
    };
    let p = &d.model.params;
    Ok((
        signal,
        *p.get(th).unwrap_or(&0.),
        *p.get(hyst).unwrap_or(&0.),
    ))
}

pub(super) fn state(c: &Circuit, d: &Device, x: &[f64]) -> Result<State, String> {
    let (v, th, h) = control(c, d, x)?;
    Ok(d.switch.next(v, th, h))
}

pub(super) fn accept(c: &mut Circuit, x: &[f64]) -> Result<(), String> {
    for i in 0..c.devices.len() {
        let d = &c.devices[i];
        if is_switch(d) {
            c.devices[i].switch = state(c, d, x)?;
        }
    }
    Ok(())
}

/// Sets the switches to the state that the voltages `x` of a `uic` start give.
pub(super) fn begin(c: &mut Circuit, x: &[f64]) -> Result<(), String> {
    for i in 0..c.devices.len() {
        let d = &c.devices[i];
        if is_switch(d) {
            let (v, th, h) = control(c, d, x)?;
            c.devices[i].switch = d.switch.begin(v, th, h);
        }
    }
    Ok(())
}

/// The state of a switch in an iteration of ngspice at `x`, after `last` in the
/// iteration before, and whether the iteration may end with it.
pub(super) fn trial(
    c: &Circuit,
    d: &Device,
    x: &[f64],
    phase: Phase,
    last: State,
) -> Result<(State, bool), String> {
    let (v, th, h) = control(c, d, x)?;
    let accepted = d.switch.next(v, th, h);
    let inside = (th - h.abs()..=th + h.abs()).contains(&v);
    let voltage = d.name.starts_with('s');
    if phase != Phase::Float {
        // `SWload` names the state differently here, which costs an iteration.
        let state = match (d.switch, accepted) {
            (State::Above, State::Off) if voltage => State::Below,
            (State::Below, State::On) if voltage => State::Above,
            _ => accepted,
        };
        return Ok((state, true));
    }
    let state = if voltage && inside && h > 0. {
        last
    } else {
        accepted
    };
    Ok((state, state == last))
}

/// `SWtrunc`: the longest next step for the control voltages, which changed
/// from `x` to `next` over `delta` and left the switches in `states`. A
/// current-controlled switch does not limit the step in ngspice.
pub(super) fn limit(
    c: &Circuit,
    states: impl Iterator<Item = State>,
    x: &[f64],
    next: &[f64],
    delta: f64,
) -> Result<f64, String> {
    let mut longest = f64::INFINITY;
    for (d, state) in c.devices.iter().zip(states) {
        if d.model.kind != "sw" {
            continue;
        }
        let (old, th, h) = control(c, d, x)?;
        let (new, ..) = control(c, d, next)?;
        let (change, below) = (new - old, state == State::Below);
        let left = if below { th + h - new } else { th - h - new };
        if below && left > 0. && change > 0. {
            longest = longest.min((left * 0.75 + 0.05) / change * delta);
        } else if !below && left < 0. && change < 0. {
            longest = longest.min((left * 0.75 - 0.05) / change * delta);
        }
    }
    Ok(longest)
}

pub(super) fn is_switch(d: &Device) -> bool {
    d.model.kind == "sw" || d.model.kind == "csw"
}

// Localize an actual change of conductance before accepting a large time
// step. A discontinuous control cannot be subdivided indefinitely.
pub(super) fn crossing(c: &Circuit, x: &[f64], xn: &[f64]) -> Result<Option<f64>, String> {
    let mut first = 1.0_f64;
    for d in &c.devices {
        if !is_switch(d) {
            continue;
        }
        let (prev, th, h) = control(c, d, x)?;
        let (next, _, _) = control(c, d, xn)?;
        if d.switch.next(next, th, h).conducting() == d.switch.conducting() {
            continue;
        }
        let boundary = if d.switch.conducting() {
            th - h
        } else {
            th + h
        };
        let f = (boundary - prev) / (next - prev);
        if f > 0. && f < first {
            first = f;
        }
    }
    Ok((first < 1.).then_some(first))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn simulate(device: &str, model: &str, wave: &str, analysis: &str) -> Plot {
        let text=format!("Switch test\nV1 in 0 1\nVc ctl 0 {wave}\nRc ctl 0 1k\n{device}\nR1 o 0 1k\n.model m {model}\n.save v(o)\n{analysis}\n.end\n");
        run(&text, &AtomicBool::new(false)).unwrap().0.remove(0)
    }
    const SW: &str = "S1 in o ctl 0 m";
    #[test]
    fn voltage_and_current_sweep_both_ways() {
        // ngspice 42, including exact equality on both thresholds.
        for (band, rising, falling) in [
            (0.5, "000000011", "111111100"),
            (-0.5, "001111111", "110000000"),
        ] {
            for (spec, want) in [("-1 1 0.25", rising), ("1 -1 -0.25", falling)] {
                for (dev, model) in [
                    (SW, format!("sw vt=0 vh={band}")),
                    ("W1 in o Vc m", format!("csw it=0 ih={}m", band)),
                ] {
                    let sweep = if dev == SW {
                        spec.to_string()
                    } else {
                        spec.split_whitespace()
                            .map(|v| (-v.parse::<f64>().unwrap()).to_string())
                            .collect::<Vec<_>>()
                            .join(" ")
                    };
                    let p = simulate(dev, &model, "0", &format!(".dc Vc {sweep}"));
                    let got: String = p.traces[0]
                        .values
                        .iter()
                        .map(|&v| if v > 0.5 { '1' } else { '0' })
                        .collect();
                    assert_eq!(got, want, "{dev} {model} {sweep}");
                }
            }
        }
    }
    #[test]
    fn explicit_initial_state_is_local_to_the_analysis() {
        for flag in ["on", "off", "on"] {
            let p = simulate(&format!("{SW} {flag}"), "sw vt=0 vh=1", "0", ".op");
            assert_eq!(p.traces[0].values[0] > 0.5, flag == "on");
        }
    }
    #[test]
    fn triangular_drive_tracks_thresholds_and_holds_between_them() {
        let p = simulate(
            SW,
            "sw vt=0 vh=0.5",
            "pwl(0 -1 2m 1 4m -1)",
            ".tran 100u 4m",
        );
        assert_eq!(p.x.len(), 62);
        let edges: Vec<_> = (1..p.x.len())
            .filter(|&i| (p.traces[0].values[i] - p.traces[0].values[i - 1]).abs() > 0.5)
            .flat_map(|i| [p.x[i - 1], p.x[i]])
            .collect();
        // ngspice 47 shortens its steps near a threshold, but does not look for
        // the crossing.
        let want = [0.0014624, 0.0015406, 0.003465, 0.00354125];
        assert_eq!(edges.len(), want.len());
        for (actual, want) in edges.iter().zip(want) {
            assert!((actual - want).abs() < 1e-12, "{edges:?}");
        }
    }
}
