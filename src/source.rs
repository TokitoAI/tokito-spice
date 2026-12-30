//! Independent voltage and current source descriptions.
//!
//! [`Source::parse`] reads everything that follows the two nodes of a `V` or `I`
//! card:
//!
//! ```text
//! [dc] <value> | dc <value>      DC level (a bare number is only allowed first)
//! ac [<mag> [<phase deg>]]       small signal, `ac` alone means `ac 1 0`
//! acmag <m> / acphase <deg>      the instance-parameter spelling of `ac`
//! distof1|distof2 [<mag> [<deg>]]  distortion excitations (`distof1` alone = `1 0`)
//! pulse(v1 v2 [td tr tf pw per np])      sin|sine(vo va [freq td theta phase])
//! exp(v1 v2 [td1 tau1 td2 tau2])         sffm(vo va [fc mdi fm td phasem phasec])
//! trrandom(type ts [td param1 param2])
//! trnoise(rms ts [alpha amp rts capture emission])
//! pwl(t1 v1 t2 v2 ...) [r=<t>] [td=<s>]  (`r` and `td` may also sit inside the parentheses)
//! ```
//!
//! Semantics follow ngspice `vsrcload.c`/`vsrcpar.c`/`vsrctemp.c`/`vsrcacct.c`:
//!
//! * TRRANDOM and TRNOISE add any explicit DC level to their transient output.
//! * With other waveforms, transient values come from the waveform even when a DC
//!   value is present. The DC value is used for the operating point. When no DC
//!   value is given, [`Source::dc`] is the waveform value at time zero, which
//!   is what ngspice uses for the operating point.
//! * Missing waveform parameters fall back to the transient step (`step`) and
//!   stop time (`stop`) exactly as ngspice does (pulse `tr`/`tf` = step,
//!   `pw`/`per` = stop, sin `freq` = 1/stop, exp delays/time constants = step,
//!   sffm `fc` = 5/stop and `fm` = 500/stop). A rise/fall time `<= 0` or a
//!   period `<= 0` also selects the default, as in ngspice.
//! * The pulse eighth value is the legacy "number of pulses" (ngspice default
//!   compatibility mode), 0 or absent meaning unlimited.
//! * `sffm` is 0 through the delay, matching ngspice 47.
//! * An RF port that names `pwr` or `freq` replaces any waveform with the
//!   tone `sqrt(4 pwr z0) cos(2 pi freq t)` ([`Source::drive_port`]). The DC
//!   level and the AC part of the card are kept; without an explicit DC value
//!   the operating point is the tone at time zero.
//!
//! Refused instead of approximated: `snd`, `file`,
//! `external`, nested or unbalanced parentheses, duplicate or conflicting
//! keywords (a bare number together with `dc`, two waveforms, ...), too many or
//! too few waveform values, negative delays, non-positive exp time constants,
//! non-finite numbers, PWL with decreasing times, a PWL repeat time that is not
//! one of the time points or not before the last one, `r`/`td` on anything but
//! PWL, and an explicit sffm modulation index outside `0..=fc/fm`. Under
//! [`Limits::Bounded`](crate::Limits) input is limited to 1 MiB, 128 bytes per
//! word and 65536 numbers; [`Limits::Unbounded`](crate::Limits) lifts those three.

use crate::{number, Limits};
use std::f64::consts::PI;

const MAX_TEXT_BYTES: usize = 1 << 20;
const MAX_WORD_BYTES: usize = 128;
const MAX_NUMBERS: usize = 1 << 16;
/// Corners closer than this fraction of a pulse period are one breakpoint.
const CORNER_EPS: f64 = 1e-12;

/// Parsed description of an independent source.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Source {
    /// DC level; the waveform value at time zero when no DC value was given.
    pub(crate) dc: f64,
    /// AC magnitude and phase in degrees, `(0, 0)` when the source has no AC part.
    pub(crate) ac: (f64, f64),
    /// `distof1` / `distof2` magnitude and phase in degrees, `(0, 0)` when absent.
    pub(crate) distortion: [(f64, f64); 2],
    /// Whether an `ac`, `acmag` or `acphase` keyword was present.
    pub(crate) ac_given: bool,
    /// Whether `distof1` / `distof2` were present.
    pub(crate) distortion_given: [bool; 2],
    /// Whether the card carried an explicit DC level.
    dc_given: bool,
    wave: Wave,
    /// `m` of a current source. The other levels already include it.
    multiplier: Option<f64>,
}

#[derive(Debug, Clone, Default, PartialEq)]
enum Wave {
    #[default]
    None,
    Pulse(Pulse),
    Sin(Sin),
    Exp(Exp),
    Sffm(Sffm),
    Am(Amplitude),
    Pwl(Pwl),
    Random(Box<random::Signal>),
    Port(Tone),
}

/// ngspice `PORT` drive: `amplitude * cos(2 pi freq t)`, no phase and no offset.
#[derive(Debug, Clone, PartialEq)]
struct Tone {
    amplitude: f64,
    freq: f64,
}

/// `None` fields take their default from the transient step or stop time.
#[derive(Debug, Clone, PartialEq)]
struct Pulse {
    v1: f64,
    v2: f64,
    td: f64,
    tr: Option<f64>,
    tf: Option<f64>,
    pw: Option<f64>,
    per: Option<f64>,
    /// Number of pulses, `<= 0` meaning unlimited.
    np: f64,
}

#[derive(Debug, Clone, PartialEq)]
struct Sin {
    vo: f64,
    va: f64,
    freq: Option<f64>,
    td: f64,
    theta: f64,
    phase: f64,
}

#[derive(Debug, Clone, PartialEq)]
struct Exp {
    v1: f64,
    v2: f64,
    td1: Option<f64>,
    tau1: Option<f64>,
    td2: Option<f64>,
    tau2: Option<f64>,
}

/// ngspice 47 AM ordering, shared by independent current and voltage sources.
#[derive(Debug, Clone, PartialEq)]
struct Amplitude {
    offset: f64,
    bias: f64,
    depth: f64,
    modulation: Option<f64>,
    carrier: Option<f64>,
    delay: f64,
    phase_m: f64,
    phase_c: f64,
}
impl Amplitude {
    fn build(c: &[f64]) -> Result<Self, String> {
        arity("am", c, 2, 8)?;
        let at = |i: usize| c.get(i).copied();
        Ok(Self {
            offset: c[0],
            bias: c[1],
            depth: at(2).unwrap_or(1.),
            modulation: at(3),
            carrier: at(4),
            delay: non_negative("am", "the delay", at(5).unwrap_or(0.))?,
            phase_m: at(6).unwrap_or_default().to_radians(),
            phase_c: at(7).unwrap_or_default().to_radians(),
        })
    }
    fn at(&self, t: f64, stop: f64) -> f64 {
        if t <= self.delay {
            return 0.;
        }
        let angle = std::f64::consts::TAU * (t - self.delay);
        let envelope = self.bias
            + self.depth * (angle * self.modulation.unwrap_or(5. / stop) + self.phase_m).sin();
        self.offset + envelope * (angle * self.carrier.unwrap_or(500. / stop) + self.phase_c).sin()
    }
}

#[derive(Debug, Clone, PartialEq)]
struct Sffm {
    vo: f64,
    va: f64,
    fc: Option<f64>,
    mdi: Option<f64>,
    fm: Option<f64>,
    td: f64,
    phasem: f64,
    phasec: f64,
}

#[derive(Debug, Clone, PartialEq)]
struct Pwl {
    t: Vec<f64>,
    v: Vec<f64>,
    /// Index of the point the waveform repeats from.
    repeat: Option<usize>,
    delay: f64,
}

// ---------------------------------------------------------------------------
// Public behaviour
// ---------------------------------------------------------------------------

impl Source {
    pub(crate) fn limited_index(&self) -> Option<f64> {
        let Wave::Sffm(s) = &self.wave else {
            return None;
        };
        let mdi = s.mdi?;
        let limit = s.fc? / s.fm?;
        if mdi > limit {
            Some(limit)
        } else if mdi < 0. {
            Some(0.)
        } else {
            None
        }
    }

    // A PSS segment may start after a finite startup waveform has ended.
    // Any remaining external forcing must repeat at the shooting period.
    pub(crate) fn pss_period(&self, after: f64) -> Result<Option<f64>, String> {
        match &self.wave {
            Wave::None => Ok(None),
            Wave::Sin(s) if s.va == 0. => Ok(None),
            Wave::Sin(s) if s.td <= after && s.theta == 0. => s
                .freq
                .filter(|f| *f > 0.)
                .map(|f| Some(1. / f))
                .ok_or_else(|| "PSS needs an explicit positive sine frequency".into()),
            Wave::Port(t) if t.amplitude == 0. || t.freq == 0. => Ok(None),
            Wave::Port(t) => Ok(Some(1. / t.freq.abs())),
            Wave::Pulse(p) if p.v1 == p.v2 => Ok(None),
            Wave::Pulse(p) if p.td <= after && p.np <= 0. && p.pw.is_some() => p
                .per
                .map(Some)
                .ok_or_else(|| "PSS needs an explicit pulse period".into()),
            Wave::Pwl(p) => {
                let end = p.t[p.t.len() - 1];
                match p.repeat {
                    Some(j) if p.delay + p.t[j] <= after => Ok(Some(end - p.t[j])),
                    None if p.delay + end <= after => Ok(None),
                    _ => Err("PWL startup extends beyond PSS stabilization".into()),
                }
            }
            _ => Err("PSS needs a settled or periodic independent source".into()),
        }
    }

    /// Replaces the transient waveform with an RF port tone. Like ngspice,
    /// the explicit DC level and the AC part stay; otherwise the DC level is
    /// the tone at time zero.
    pub(crate) fn drive_port(&mut self, amplitude: f64, freq: f64) -> Result<(), String> {
        if !(amplitude.is_finite() && freq.is_finite()) {
            return Err("the port power or frequency is out of range".into());
        }
        self.wave = Wave::Port(Tone { amplitude, freq });
        if !self.dc_given {
            self.dc = self.wave.at(0.0, 1.0, 1.0);
        }
        Ok(())
    }

    /// Parses the text after the nodes of a `V`/`I` card (already lower case).
    #[cfg(test)]
    pub(crate) fn parse(text: &str) -> Result<Self, String> {
        Self::parse_with(text, Limits::Bounded)
    }

    /// Reads a source specification under the caller's policy: only
    /// [`Limits::Bounded`] caps the text, word and value counts.
    pub(crate) fn parse_with(text: &str, limits: Limits) -> Result<Self, String> {
        let mut toks = tokenize(text, limits)?;
        // Legacy numerical-device examples group the waveform keyword
        // inside its argument list: (PWL t0 v0 ...) (AC amplitude).
        for i in 1..toks.len() {
            if matches!(toks[i - 1], Tok::Open)
                && matches!(&toks[i], Tok::Word(s) if matches!(s.as_str(), "pulse" | "pwl" | "ac"))
            {
                toks.swap(i - 1, i);
            }
        }
        if toks.is_empty() {
            return Err(
                "empty source specification: expected a DC value, `ac` or a waveform".into(),
            );
        }
        let mut r = Reader {
            toks: &toks,
            i: 0,
            limits,
        };

        let mut dc: Option<f64> = None;
        let mut ac: Option<(f64, f64)> = None;
        let mut ac_seen = false;
        let mut dist: [Option<Vec<f64>>; 2] = [None, None];
        let mut wave: Option<(String, Vec<f64>)> = None;
        let mut pwl_seen = false;
        let mut repeat: Option<f64> = None;
        let mut stale_repeat = false;
        let mut delay: Option<f64> = None;

        let mut leading = None;
        if let Some(Tok::Word(w)) = toks.first() {
            if is_numeric(w) {
                leading = Some(value(w)?);
                r.i = 1;
            }
        }

        while let Some(tok) = r.toks.get(r.i) {
            let key = match tok {
                Tok::Word(w) => w.clone(),
                Tok::Open => {
                    return Err("unexpected `(` (it must follow a keyword such as `pulse`)".into())
                }
                Tok::Close => return Err("unexpected `)`".into()),
            };
            if is_numeric(&key) {
                return Err(format!(
                    "unexpected number `{key}`: a bare number is only allowed first, as the DC value"
                ));
            }
            r.i += 1;
            match key.as_str() {
                "dc" => {
                    // As in ngspice, a repeated level replaces the first.
                    // A bare DC before a transient function requests zero
                    // bias even when the waveform starts at another value.
                    dc = Some(match r.toks.get(r.i) {
                        Some(Tok::Word(w))
                            if matches!(
                                w.as_str(),
                                "pwl"
                                    | "pulse"
                                    | "sin"
                                    | "sine"
                                    | "exp"
                                    | "am"
                                    | "sffm"
                                    | "trrandom"
                                    | "trnoise"
                            ) =>
                        {
                            0.
                        }
                        _ => single(&mut r, "dc")?,
                    });
                }
                // As in ngspice, each value replaces the one before it, and
                // a value that is left out keeps the one before it.
                "acmag" => ac.get_or_insert((1., 0.)).0 = single(&mut r, &key)?,
                "acphase" => ac.get_or_insert((1., 0.)).1 = single(&mut r, &key)?,
                "ac" => {
                    let ops = r.operands("ac", false)?;
                    if ops.nums.len() > 2 {
                        return Err(format!(
                            "`ac` takes at most a magnitude and a phase, got {} values",
                            ops.nums.len()
                        ));
                    }
                    // ngspice reads the first `ac` without a number as
                    // `ac 1 0`, and refuses a later one.
                    if ops.nums.is_empty() {
                        if ac_seen {
                            return Err("a repeated `ac` needs a magnitude".into());
                        }
                        ac = Some((1., 0.));
                    }
                    ac_seen = true;
                    let slot = ac.get_or_insert((1., 0.));
                    slot.0 = ops.nums.first().copied().unwrap_or(slot.0);
                    slot.1 = ops.nums.get(1).copied().unwrap_or(slot.1);
                }
                "distof1" | "distof2" => {
                    let k = usize::from(key == "distof2");
                    let ops = r.operands(&key, false)?;
                    if ops.nums.len() > 2 {
                        return Err(format!(
                            "`{key}` takes at most a magnitude and a phase, got {} values",
                            ops.nums.len()
                        ));
                    }
                    dist[k] = Some(ops.nums);
                }
                "pulse" | "sin" | "sine" | "exp" | "pwl" | "sffm" | "am" | "trrandom"
                | "trnoise" => {
                    let name = if key == "sine" { "sin" } else { key.as_str() };
                    let ops = r.operands(name, name == "pwl")?;
                    if name == "pwl" {
                        // ngspice repeats from the place of the point in the
                        // `pwl` before `r`, which can be another time in this one.
                        stale_repeat = repeat.is_some_and(|r| r > 0.);
                        pwl_seen = true;
                    }
                    for (k, v) in &ops.opts {
                        if k == "r" {
                            repeat = repeat_after(*v, Some((name, &ops.nums)))?;
                            stale_repeat = false;
                        } else {
                            delay = Some(*v);
                        }
                    }
                    // As in ngspice, the last waveform counts.
                    wave = Some((name.to_string(), ops.nums));
                }
                "r" => {
                    let v = single(&mut r, &key)?;
                    repeat = repeat_after(
                        v,
                        wave.as_ref().map(|(name, c)| (name.as_str(), c.as_slice())),
                    )?;
                    stale_repeat = false;
                }
                "td" => delay = Some(single(&mut r, &key)?),
                "snd" | "file" | "external" => {
                    return Err(format!("the `{key}` source function is not supported"));
                }
                other => {
                    return Err(format!(
                        "unknown source keyword `{other}` (expected dc, ac, distof1, distof2, pulse, sin, exp, pwl, am, trrandom, trnoise or sffm)"
                    ));
                }
            }
        }

        if stale_repeat && wave.as_ref().is_some_and(|(name, _)| name == "pwl") {
            return Err("`r` must follow the last `pwl`".into());
        }
        // ngspice applies the bare level after all keywords.
        let dc = leading.or(dc);
        let wave = match wave {
            Some((name, nums)) => match name.as_str() {
                "trrandom" | "trnoise" => Wave::Random(Box::new(random::Signal::build(
                    &name,
                    &nums,
                    dc.unwrap_or_default(),
                )?)),
                "pulse" => Wave::Pulse(Pulse::build(&nums)?),
                "sin" => Wave::Sin(Sin::build(&nums)?),
                "exp" => Wave::Exp(Exp::build(&nums)?),
                "am" => Wave::Am(Amplitude::build(&nums)?),
                "sffm" => Wave::Sffm(Sffm::build(&nums)?),
                _ => Wave::Pwl(Pwl::build(&nums, repeat, delay)?),
            },
            None => Wave::None,
        };
        if !pwl_seen && (repeat.is_some() || delay.is_some()) {
            return Err("`r` and `td` only apply to `pwl` sources".into());
        }

        let mut s = Source::default();
        if let Some(ac) = ac {
            s.ac_given = true;
            s.ac = ac;
        }
        for (k, d) in dist.iter().enumerate() {
            if let Some(v) = d {
                s.distortion_given[k] = true;
                s.distortion[k] = (
                    v.first().copied().unwrap_or(1.0),
                    v.get(1).copied().unwrap_or(0.0),
                );
            }
        }
        s.wave = wave;
        s.dc_given = dc.is_some();
        // Transient value at time zero never depends on step or stop (all
        // delays are non-negative, defaults only matter after the first corner).
        s.dc = match dc {
            Some(v) => v,
            None => s.wave.at(0.0, 1.0, 1.0),
        };
        if !s.dc.is_finite() {
            return Err("the DC value is not finite".into());
        }
        Ok(s)
    }

    /// Source value at `time` (seconds). `step` and `stop` are the `.tran` step
    /// and stop time supplying ngspice's defaults for omitted waveform values.
    /// Without a waveform this is the DC value. Never panics; the result is
    /// non-finite only when a needed default is not a positive finite number
    /// (see [`Source::check`]) or the waveform itself overflows.
    pub(crate) fn at(&self, time: f64, step: f64, stop: f64) -> f64 {
        match &self.wave {
            Wave::None => self.dc,
            w => w.at(time, step, stop) * self.multiplier(),
        }
    }

    /// Keeps a source for all time at the start of its waveform in a transient
    /// of `(step, stop)`, or at the DC value `level` without a waveform.
    pub(crate) fn hold(&mut self, level: f64, (step, stop): (f64, f64)) {
        self.dc = match self.wave {
            Wave::None => level,
            _ => self.at(0., step, stop),
        };
        self.wave = Wave::None;
    }

    /// Puts `m` sources in parallel.
    pub(crate) fn multiply(&mut self, m: f64) {
        self.dc *= m;
        self.ac.0 *= m;
        for tone in &mut self.distortion {
            tone.0 *= m;
        }
        self.multiplier = Some(m);
    }

    pub(crate) fn multiplier(&self) -> f64 {
        self.multiplier.unwrap_or(1.)
    }

    /// Smallest waveform corner strictly greater than `time`, `None` when no
    /// corner remains (or the source has none: DC, sin, exp, sffm, am, finished
    /// non-repeating PWL, finished pulse train).
    pub(crate) fn next_break(&self, time: f64, step: f64, stop: f64) -> Option<f64> {
        if !time.is_finite() {
            return None;
        }
        match &self.wave {
            Wave::Random(r) => r.next_break(time),
            Wave::Pulse(p) => p.next_break(time, step, stop),
            Wave::Pwl(p) => p.next_break(time),
            _ => None,
        }
    }

    /// Whether [`Source::corner`] applies, not [`Source::next_break`].
    pub(crate) fn asks_from_now(&self) -> bool {
        matches!(self.wave, Wave::Pulse(_) | Wave::Pwl(_))
    }

    /// Whether this is a PWL waveform without an end.
    pub(crate) fn repeats(&self) -> bool {
        matches!(&self.wave, Wave::Pwl(p) if p.repeat.is_some())
    }

    /// The next corner of a pulse or a PWL waveform as ngspice requests it at
    /// the accepted time `now`: the time left is added to `now`, which decides
    /// the last bits.
    pub(crate) fn corner(&self, now: f64, apart: f64, step: f64, stop: f64) -> Option<f64> {
        match &self.wave {
            Wave::Pulse(p) => p.corner(now, apart, step, stop),
            Wave::Pwl(p) => p.corner(now, apart),
            _ => None,
        }
    }

    /// Refuses a transient run whose `step` / `stop` cannot supply the defaults
    /// this source relies on.
    #[allow(dead_code)]
    pub(crate) fn check(&self, step: f64, stop: f64) -> Result<(), String> {
        let (needs_step, needs_stop) = self.wave.needs();
        if needs_step && !(step.is_finite() && step > 0.0) {
            return Err("the source relies on the transient time step for omitted waveform values, which is not a positive number".into());
        }
        if needs_stop && !(stop.is_finite() && stop > 0.0) {
            return Err("the source relies on the transient stop time for omitted waveform values, which is not a positive number".into());
        }
        Ok(())
    }

    /// True when the source has a time dependent waveform.
    #[allow(dead_code)]
    pub(crate) fn has_waveform(&self) -> bool {
        !matches!(self.wave, Wave::None)
    }

    /// AC excitation as `(re, im)`, as ngspice computes it.
    #[allow(dead_code)]
    pub(crate) fn ac_parts(&self) -> (f64, f64) {
        let rad = self.ac.1 * PI / 180.0;
        (self.ac.0 * rad.cos(), self.ac.0 * rad.sin())
    }
}

// ---------------------------------------------------------------------------
// Tokens
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Word(String),
    Open,
    Close,
}

/// Splits on whitespace, `,` and `=`; parentheses are tokens of their own and
/// only a PWL time/value pair can be nested.
fn tokenize(text: &str, limits: Limits) -> Result<Vec<Tok>, String> {
    if limits.exceeds(text.len(), MAX_TEXT_BYTES) {
        return Err(format!(
            "the source specification is longer than {MAX_TEXT_BYTES} bytes"
        ));
    }
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut open = false;
    let mut pwl = false;
    let mut pair = None;
    fn flush(cur: &mut String, out: &mut Vec<Tok>, limits: Limits) -> Result<(), String> {
        if !cur.is_empty() {
            if limits.exceeds(cur.len(), MAX_WORD_BYTES) {
                return Err(format!("a word is longer than {MAX_WORD_BYTES} bytes"));
            }
            out.push(Tok::Word(std::mem::take(cur)));
        }
        Ok(())
    }
    for c in text.chars() {
        if !(c.is_ascii_graphic() || c == ' ' || c == '\t') {
            return Err(format!(
                "character {c:?} is not allowed in a source specification"
            ));
        }
        match c {
            ' ' | '\t' | ',' | '=' => flush(&mut cur, &mut out, limits)?,
            '(' => {
                flush(&mut cur, &mut out, limits)?;
                if open {
                    if !pwl || pair.is_some() {
                        return Err("nested parentheses require a PWL time/value pair".into());
                    }
                    pair = Some(out.len());
                    continue;
                }
                pwl = matches!(out.last(),Some(Tok::Word(w)) if w.eq_ignore_ascii_case("pwl"));
                open = true;
                out.push(Tok::Open);
            }
            ')' => {
                flush(&mut cur, &mut out, limits)?;
                if !open {
                    return Err("unbalanced `)`".into());
                }
                if let Some(start) = pair.take() {
                    if out.len() - start != 2
                        || !out[start..]
                            .iter()
                            .all(|t| matches!(t,Tok::Word(w) if is_numeric(w)))
                    {
                        return Err("PWL parentheses must enclose a time/value pair".into());
                    }
                    continue;
                }
                open = false;
                out.push(Tok::Close);
            }
            c => {
                cur.push(c.to_ascii_lowercase());
                if limits.exceeds(cur.len(), MAX_WORD_BYTES) {
                    return Err(format!("a word is longer than {MAX_WORD_BYTES} bytes"));
                }
            }
        }
    }
    flush(&mut cur, &mut out, limits)?;
    if open {
        return Err("a `(` is never closed".into());
    }
    Ok(out)
}

fn is_numeric(w: &str) -> bool {
    w.starts_with(|c: char| c.is_ascii_digit() || matches!(c, '.' | '+' | '-'))
}

fn value(w: &str) -> Result<f64, String> {
    match number(w) {
        Ok(v) if v.is_finite() => Ok(v),
        Ok(_) => Err(format!("`{w}` is not a finite number")),
        Err(e) => Err(format!("`{w}` is not a number ({e})")),
    }
}

struct Operands {
    nums: Vec<f64>,
    opts: Vec<(String, f64)>,
}

struct Reader<'a> {
    toks: &'a [Tok],
    i: usize,
    limits: Limits,
}

impl Reader<'_> {
    /// Reads the numbers after a keyword: either `( ... )` (which may also
    /// hold `r <t>` and `td <s>` options when `opts` is set) or all following
    /// numeric words.
    fn operands(&mut self, key: &str, opts: bool) -> Result<Operands, String> {
        let mut out = Operands {
            nums: Vec::new(),
            opts: Vec::new(),
        };
        if self.toks.get(self.i) == Some(&Tok::Open) {
            self.i += 1;
            loop {
                match self.toks.get(self.i) {
                    Some(Tok::Close) => {
                        self.i += 1;
                        break;
                    }
                    Some(Tok::Word(w)) => {
                        self.i += 1;
                        if is_numeric(w) {
                            if !out.opts.is_empty() {
                                return Err(format!(
                                    "`{key}`: number `{w}` after a `r`/`td` option"
                                ));
                            }
                            push_number(&mut out.nums, w, key, self.limits)?;
                        } else if opts && (w == "r" || w == "td") {
                            match self.toks.get(self.i) {
                                Some(Tok::Word(v)) if is_numeric(v) => {
                                    self.i += 1;
                                    out.opts.push((w.clone(), value(v)?));
                                }
                                _ => return Err(format!("`{w}` needs a numeric value")),
                            }
                        } else {
                            return Err(format!(
                                "unexpected `{w}` inside the parentheses of `{key}`"
                            ));
                        }
                    }
                    Some(Tok::Open) | None => {
                        return Err(format!("`{key}`: the parentheses are malformed"))
                    }
                }
            }
        } else {
            while let Some(Tok::Word(w)) = self.toks.get(self.i) {
                if !is_numeric(w) {
                    break;
                }
                self.i += 1;
                push_number(&mut out.nums, w, key, self.limits)?;
            }
        }
        Ok(out)
    }
}

fn push_number(nums: &mut Vec<f64>, w: &str, key: &str, limits: Limits) -> Result<(), String> {
    if limits.exceeds(nums.len() + 1, MAX_NUMBERS) {
        return Err(format!("`{key}` has more than {MAX_NUMBERS} values"));
    }
    nums.push(value(w).map_err(|e| format!("`{key}`: {e}"))?);
    Ok(())
}

/// Exactly one number after `key`.
fn single(r: &mut Reader<'_>, key: &str) -> Result<f64, String> {
    let ops = r.operands(key, false)?;
    match ops.nums.as_slice() {
        [v] => Ok(*v),
        [] => Err(format!("`{key}` needs a numeric value")),
        n => Err(format!("`{key}` takes one value, got {}", n.len())),
    }
}

/// The repeat that `r=v` leaves after the values of the waveform before it,
/// as in ngspice: below -0.5 it cancels the repeat, before any waveform it is
/// ignored, and otherwise it must be one of that waveform's times before the
/// last, even when a later `r` replaces it.
fn repeat_after(v: f64, wave: Option<(&str, &[f64])>) -> Result<Option<f64>, String> {
    let (name, c) = match wave {
        Some((name, c)) if v >= -0.5 && c.len() >= 2 => (name, c),
        _ => return Ok(None),
    };
    let end = c[c.len() - 2];
    if v >= end {
        return Err(format!(
            "repeat time `r={v}` must be smaller than {end}, the last time of the `{name}` before it"
        ));
    }
    if !c.iter().step_by(2).any(|&t| t == v) {
        return Err(format!(
            "repeat time `r={v}` does not match a time of the `{name}` before it"
        ));
    }
    Ok(Some(v))
}

// ---------------------------------------------------------------------------
// Waveform construction and validation
// ---------------------------------------------------------------------------

fn arity(name: &str, nums: &[f64], min: usize, max: usize) -> Result<(), String> {
    if nums.len() < min || nums.len() > max {
        Err(format!(
            "`{name}` takes {min} to {max} values, got {}",
            nums.len()
        ))
    } else {
        Ok(())
    }
}

fn non_negative(name: &str, what: &str, v: f64) -> Result<f64, String> {
    if v >= 0.0 {
        Ok(v)
    } else {
        Err(format!("`{name}`: {what} must not be negative, got {v}"))
    }
}

impl Pulse {
    fn build(c: &[f64]) -> Result<Self, String> {
        arity("pulse", c, 2, 8)?;
        let get = |i: usize| c.get(i).copied();
        Ok(Pulse {
            v1: c[0],
            v2: c[1],
            td: non_negative("pulse", "the delay", get(2).unwrap_or(0.0))?,
            tr: get(3).filter(|v| *v > 0.0),
            tf: get(4).filter(|v| *v > 0.0),
            // Exactly five values mean "no pulse width", fewer mean "until stop".
            pw: if c.len() == 5 {
                Some(0.0)
            } else {
                get(5).filter(|v| *v >= 0.0)
            },
            per: get(6).filter(|v| *v > 0.0),
            np: get(7).unwrap_or(0.0),
        })
    }

    /// `(tr, tf, pw, per)` with the step / stop defaults applied.
    fn resolve(&self, step: f64, stop: f64) -> (f64, f64, f64, f64) {
        (
            self.tr.unwrap_or(step),
            self.tf.unwrap_or(step),
            self.pw.unwrap_or(stop),
            self.per.unwrap_or(stop),
        )
    }

    fn at(&self, time: f64, step: f64, stop: f64) -> f64 {
        let (tr, tf, pw, per) = self.resolve(step, stop);
        let mut t = time - self.td;
        if self.np > 0.0 && t > self.np * per {
            return self.v1;
        }
        if t > per && per > 0.0 {
            t -= per * (t / per).floor();
        }
        if t <= 0.0 || t >= tr + pw + tf {
            self.v1
        } else if t >= tr && t <= tr + pw {
            self.v2
        } else if t > 0.0 && t < tr {
            self.v1 + (self.v2 - self.v1) * t / tr
        } else {
            self.v2 + (self.v1 - self.v2) * (t - (tr + pw)) / tf
        }
    }

    /// `VSRCaccept`.
    fn corner(&self, now: f64, apart: f64, step: f64, stop: f64) -> Option<f64> {
        let (tr, tf, pw, per) = self.resolve(step, stop);
        let mut time = now - self.td;
        if self.np > 0. && time > self.np * per {
            return None;
        }
        if time >= per {
            time -= per * (time / per).floor();
        }
        let soon = time + apart;
        let edge = if soon < 0. {
            0.
        } else if soon < tr {
            tr
        } else if soon < tr + pw {
            tr + pw
        } else if soon < tr + pw + tf {
            tr + pw + tf
        } else {
            per
        };
        Some(now + (edge - time))
    }

    fn next_break(&self, time: f64, step: f64, stop: f64) -> Option<f64> {
        let (tr, tf, pw, per) = self.resolve(step, stop);
        if !(per.is_finite() && per > 0.0 && tr.is_finite() && tf.is_finite() && pw.is_finite()) {
            return None;
        }
        // Corners inside one period; later ones are cut off by the period.
        // The period end is the next period's corner 0, listed only once so
        // rounding cannot create two breakpoints a few ulps apart.
        let eps = per * CORNER_EPS;
        let mut corners = [0.0f64; 4];
        let mut n = 1;
        for c in [tr, tr + pw, tr + pw + tf] {
            if c < per - eps && c > corners[n - 1] + eps {
                corners[n] = c;
                n += 1;
            }
        }

        let rel = time - self.td;
        let k0 = if rel > 0.0 { (rel / per).floor() } else { 0.0 };
        if k0 > 4.0e15 {
            return None;
        }
        let mut best: Option<(f64, f64)> = None;
        let mut k = (k0 - 1.0).max(0.0);
        while k <= k0 + 1.0 {
            for &c in &corners[..n] {
                let rel_c = k * per + c;
                let cand = self.td + rel_c;
                if cand > time && best.is_none_or(|(b, _)| cand < b) {
                    best = Some((cand, rel_c));
                }
            }
            k += 1.0;
        }
        let (b, rel_c) = best?;
        if self.np > 0.0 && rel_c > self.np * per + eps {
            return None;
        }
        Some(b)
    }
}

impl Sin {
    fn build(c: &[f64]) -> Result<Self, String> {
        arity("sin", c, 2, 6)?;
        let get = |i: usize| c.get(i).copied();
        Ok(Sin {
            vo: c[0],
            va: c[1],
            freq: get(2).filter(|v| *v != 0.0),
            td: non_negative("sin", "the delay", get(3).unwrap_or(0.0))?,
            theta: get(4).unwrap_or(0.0),
            phase: get(5).unwrap_or(0.0),
        })
    }

    fn at(&self, time: f64, _step: f64, stop: f64) -> f64 {
        let phase = self.phase * PI / 180.0;
        let t = time - self.td;
        if t <= 0.0 {
            self.vo + self.va * phase.sin()
        } else {
            let freq = self.freq.unwrap_or(1.0 / stop);
            self.vo + self.va * (freq * t * 2.0 * PI + phase).sin() * (-t * self.theta).exp()
        }
    }
}

impl Exp {
    fn build(c: &[f64]) -> Result<Self, String> {
        arity("exp", c, 2, 6)?;
        let get = |i: usize| c.get(i).copied().filter(|v| *v != 0.0);
        let delay = |v: Option<f64>, what: &str| match v {
            Some(v) => non_negative("exp", what, v).map(Some),
            None => Ok(None),
        };
        let tau = |v: Option<f64>, what: &str| match v {
            Some(v) if v < 0.0 => Err(format!("`exp`: {what} must be positive, got {v}")),
            v => Ok(v),
        };
        Ok(Exp {
            v1: c[0],
            v2: c[1],
            td1: delay(get(2), "the rise delay")?,
            tau1: tau(get(3), "the rise time constant")?,
            td2: delay(get(4), "the fall delay")?,
            tau2: tau(get(5), "the fall time constant")?,
        })
    }

    fn at(&self, time: f64, step: f64, _stop: f64) -> f64 {
        let td1 = self.td1.unwrap_or(step);
        if time <= td1 {
            return self.v1;
        }
        let tau1 = self.tau1.unwrap_or(step);
        let td2 = self.td2.unwrap_or(td1 + step);
        let rise = self.v1 + (self.v2 - self.v1) * (1.0 - (-(time - td1) / tau1).exp());
        if time <= td2 {
            rise
        } else {
            let tau2 = self.tau2.unwrap_or(step);
            rise + (self.v1 - self.v2) * (1.0 - (-(time - td2) / tau2).exp())
        }
    }
}

impl Sffm {
    fn build(c: &[f64]) -> Result<Self, String> {
        arity("sffm", c, 2, 8)?;
        let get = |i: usize| c.get(i).copied();
        let s = Sffm {
            vo: c[0],
            va: c[1],
            fc: get(2),
            mdi: get(3),
            fm: get(4).filter(|v| *v != 0.0),
            td: non_negative("sffm", "the delay", get(5).unwrap_or(0.0))?,
            phasem: get(6).unwrap_or(0.0),
            phasec: get(7).unwrap_or(0.0),
        };
        Ok(s)
    }

    fn at(&self, time: f64, _step: f64, stop: f64) -> f64 {
        let t = time - self.td;
        if t <= 0.0 {
            return 0.0;
        }
        let fc = self.fc.unwrap_or(5.0 / stop);
        let fm = self.fm.unwrap_or(500.0 / stop);
        let mut mdi = self.mdi.unwrap_or(90.0);
        if mdi > fc / fm {
            mdi = fc / fm;
        } else if mdi < 0.0 {
            mdi = 0.0;
        }
        let phasec = self.phasec * PI / 180.0;
        let phasem = self.phasem * PI / 180.0;
        self.vo
            + self.va
                * ((2.0 * PI * fc * t + phasec) + mdi * (2.0 * PI * fm * t + phasem).sin()).sin()
    }
}

impl Pwl {
    fn build(c: &[f64], repeat: Option<f64>, delay: Option<f64>) -> Result<Self, String> {
        if c.len() < 2 || !c.len().is_multiple_of(2) {
            return Err(format!(
                "`pwl` needs an even number of values (time/value pairs), got {}",
                c.len()
            ));
        }
        let t: Vec<f64> = c.iter().step_by(2).copied().collect();
        let v: Vec<f64> = c.iter().skip(1).step_by(2).copied().collect();
        if let Some(i) = t.windows(2).position(|w| w[1] < w[0]) {
            return Err(format!(
                "`pwl` times must not decrease: {} follows {}",
                t[i + 1],
                t[i]
            ));
        }
        let delay = delay.unwrap_or(0.0);
        let repeat = match repeat {
            // ngspice: any r below -0.5 means "do not repeat".
            Some(r) if r < -0.5 => None,
            Some(r) => {
                let end = t[t.len() - 1];
                if r >= end {
                    return Err(format!(
                        "`pwl` repeat time {r} must be smaller than the last time point {end}"
                    ));
                }
                match t.iter().position(|&x| x == r) {
                    Some(i) => Some(i),
                    None => {
                        return Err(format!(
                            "`pwl` repeat time {r} does not match any time point"
                        ))
                    }
                }
            }
            None => None,
        };
        Ok(Pwl {
            t,
            v,
            repeat,
            delay,
        })
    }

    fn at(&self, time: f64) -> f64 {
        let n = self.t.len();
        let mut t = time - self.delay;
        if t <= self.t[0] {
            return self.v[0];
        }
        let end = self.t[n - 1];
        if t > end {
            match self.repeat {
                Some(r) => {
                    let start = self.t[r];
                    let period = end - start;
                    t -= start;
                    t -= period * (t / period).floor();
                    t += start;
                }
                None => return self.v[n - 1],
            }
        }
        for i in 1..n {
            if self.t[i] >= t {
                let dt = self.t[i] - self.t[i - 1];
                if dt <= 0.0 {
                    return self.v[i];
                }
                return self.v[i - 1] + (t - self.t[i - 1]) / dt * (self.v[i] - self.v[i - 1]);
            }
        }
        // Only reachable through rounding at the end of a repeat period.
        self.v[n - 1]
    }

    /// `VSRCaccept`.
    fn corner(&self, now: f64, apart: f64) -> Option<f64> {
        let mut time = now - self.delay;
        let end = *self.t.last()?;
        if time > end {
            let start = self.t[self.repeat?];
            let period = end - start;
            time -= start;
            time -= period * (time / period).floor();
            time += start;
        }
        let edge = self.t.iter().find(|&&t| t > time + apart)?;
        Some(now + edge - time)
    }

    fn next_break(&self, time: f64) -> Option<f64> {
        // First corner `i >= from` whose shifted time lies after `time`.
        let first = |from: usize, shift: f64| -> Option<f64> {
            let idx = from + self.t[from..].partition_point(|&x| x + shift <= time);
            self.t.get(idx).map(|&x| x + shift)
        };
        if let Some(b) = first(0, self.delay) {
            return Some(b);
        }
        let r = self.repeat?;
        let end = self.t[self.t.len() - 1];
        let period = end - self.t[r];
        let rel = (time - self.delay - self.t[r]) / period;
        if !rel.is_finite() || rel > 4.0e15 {
            return None;
        }
        // Pass k >= 1 replays the corners after the repeat point; the repeat
        // point itself is the end of pass k - 1, which is listed there.
        let k0 = rel.floor().max(1.0);
        let mut k = (k0 - 1.0).max(1.0);
        while k <= k0 + 2.0 {
            if let Some(b) = first(r + 1, self.delay + k * period) {
                return Some(b);
            }
            k += 1.0;
        }
        None
    }
}

pub(crate) mod random;

impl Wave {
    fn at(&self, time: f64, step: f64, stop: f64) -> f64 {
        match self {
            Wave::None => 0.0,
            Wave::Pulse(p) => p.at(time, step, stop),
            Wave::Sin(s) => s.at(time, step, stop),
            Wave::Exp(e) => e.at(time, step, stop),
            Wave::Am(s) => s.at(time, stop),
            Wave::Sffm(s) => s.at(time, step, stop),
            Wave::Pwl(p) => p.at(time),
            Wave::Random(r) => r.at(time),
            Wave::Port(t) => t.amplitude * (time * (2.0 * PI * t.freq)).cos(),
        }
    }

    /// Whether the waveform relies on the transient `(step, stop)` defaults.
    fn needs(&self) -> (bool, bool) {
        match self {
            Wave::None | Wave::Pwl(_) | Wave::Random(_) | Wave::Port(_) => (false, false),
            Wave::Pulse(p) => (
                p.tr.is_none() || p.tf.is_none(),
                p.pw.is_none() || p.per.is_none(),
            ),
            Wave::Sin(s) => (false, s.freq.is_none()),
            Wave::Exp(e) => (
                e.td1.is_none() || e.tau1.is_none() || e.td2.is_none() || e.tau2.is_none(),
                false,
            ),
            Wave::Am(s) => (false, s.carrier.is_none() || s.modulation.is_none()),
            Wave::Sffm(s) => (false, s.fc.is_none() || s.fm.is_none()),
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const STEP: f64 = 1e-6;
    const STOP: f64 = 1e-3;

    fn src(text: &str) -> Source {
        Source::parse(text).unwrap_or_else(|e| panic!("`{text}`: {e}"))
    }

    fn bad(text: &str, needle: &str) {
        match Source::parse(text) {
            Ok(s) => panic!("`{text}` was accepted: {s:?}"),
            Err(e) => assert!(
                e.contains(needle),
                "`{text}`: `{e}` does not contain `{needle}`"
            ),
        }
    }

    fn near(a: f64, b: f64) {
        let tol = 1e-12 * (1.0 + a.abs().max(b.abs()));
        assert!((a - b).abs() <= tol, "{a} != {b}");
    }

    fn at(s: &Source, t: f64) -> f64 {
        s.at(t, STEP, STOP)
    }

    // --- DC / AC / distortion ------------------------------------------------

    #[test]
    fn grouped_pwl_with_explicit_zero_bias() {
        let s = src("dc pwl((0 3) (1,4))");
        assert_eq!(s.dc, 0.);
        assert_eq!(at(&s, 0.), 3.);
        assert_eq!(at(&s, 0.5), 3.5);
        bad("pwl((0 3 1) (4))", "time/value pair");
        bad("pwl(((0 3)) (1 4))", "nested");
    }

    #[test]
    fn source_literals_use_one_decimal_scale() {
        // ngspice 47 wrdata with numdgt=16. Check suffix letters after
        // units, compensated exponents and integer accumulation rounding.
        for (word, expected) in [
            ("0015.80nS", 158. * 1e-10),
            ("+.9E+02u", 9. * 1e-5),
            ("1.e-1m", 1e-4),
            ("-3.3a", -33. * 1e-19),
            ("12pA", 12. * 1e-12),
            ("2.75f", 275. * 1e-17),
            ("1.234e-02mil", (1234. * 25.4) * 1e-11),
            ("1.3MeG", 1.3e6),
            ("3.14KHz", 3140.),
            ("2.25G", 2.25e9),
            ("2.50T", 2.5e12),
            ("15.8V", 158. * 0.1),
            ("901023653632985688", 9.010236536329857e17),
            ("1e309m", 1e306),
            ("1e-325T", 1e-313),
            ("100000000000000000000e-330", 0.),
            ("9.13n", 913. * 1e-11),
            ("9.12p", 912. * 1e-14),
        ] {
            assert_eq!(src(word).dc, expected, "{word}");
            assert_eq!(src(&format!("dc {word}")).dc, expected, "{word}");
        }
        for invalid in ["1ne2", "1e2.2", "1e+2e+3", "1e2147483647t", "1e309k"] {
            bad(invalid, "not a number");
        }
        bad(&format!("1e{}", "9".repeat(125)), "not a number");
        assert_eq!(src("1e-2147483648a").dc, 0.);
    }

    #[test]
    fn source_scale_agrees_for_control_values_and_waveform_edges() {
        let t = 158. * 1e-10;
        let s = src("15.8n ac 1.58e-8 15.8n distof1 15.8n 1.58e+1n");
        assert_eq!(s.dc, t);
        assert_eq!(s.ac, (t, t));
        assert_eq!(s.distortion[0], (t, t));
        for spec in [
            "sin(15.8n 1 1meg)",
            "exp(15.8n 1 1u 2u 3u 4u)",
            "pwl(0 15.8n 1 2)",
        ] {
            assert_eq!(at(&src(spec), 0.), t, "{spec}");
        }
        let p = src("pwl(0 0 15.8n 1 30n 0) r=158e-10 td=15.8ns");
        assert_eq!(p.next_break(0., STEP, STOP), Some(t));
        assert_eq!(p.next_break(t, STEP, STOP), Some(2. * t));
        assert_eq!(at(&p, 2. * t), 1.);
    }

    #[test]
    fn dc_forms() {
        for text in [
            "5", "dc 5", "dc=5", "DC 5", "5000m", "dc(5)", " 5 ", "+5", "dc 5.0",
        ] {
            let s = src(text);
            assert_eq!(s.dc, 5.0, "{text}");
            assert_eq!(s.ac, (0.0, 0.0));
            assert!(!s.ac_given && !s.has_waveform());
            assert_eq!(at(&s, 0.0), 5.0);
            assert_eq!(at(&s, 1.0), 5.0);
            assert_eq!(s.next_break(0.0, STEP, STOP), None);
        }
        assert_eq!(src("-1.5k").dc, -1500.0);
        assert_eq!(src("dc 1meg").dc, 1e6);
        // Without a value or waveform the source is a 0 level, as in ngspice.
        assert_eq!(src("ac 1").dc, 0.0);
    }

    #[test]
    fn ac_forms() {
        let s = src("dc 3 ac 2 90");
        assert_eq!((s.dc, s.ac, s.ac_given), (3.0, (2.0, 90.0), true));
        assert_eq!(src("ac").ac, (1.0, 0.0));
        assert_eq!(src("ac 2").ac, (2.0, 0.0));
        assert_eq!(src("ac(2 45)").ac, (2.0, 45.0));
        assert_eq!(src("ac 2, 45").ac, (2.0, 45.0));
        assert_eq!(src("ac=0.5 10").ac, (0.5, 10.0));
        assert_eq!(src("acmag 3").ac, (3.0, 0.0));
        assert_eq!(src("acphase 30").ac, (1.0, 30.0));
        assert_eq!(src("acmag 3 acphase 30").ac, (3.0, 30.0));
        assert_eq!(src("ac 1 45 ac 2").ac, (2.0, 45.0));
        assert_eq!(src("acphase 30 ac 2 acmag 3").ac, (3.0, 30.0));
        assert_eq!(src("acmag 3 acphase 30 ac").ac, (1.0, 0.0));
        bad("ac 2 45 ac", "needs a magnitude");
        let last = src("pwl(0 0 1u 1 2u 0) r=0 pulse(3 2) pwl(0 0 1u 2 3u 0)");
        assert!((last.at(3.5e-6, STEP, STOP) - 1.).abs() < 1e-9);
        bad("pwl(0 0 1 1 2 0) r=1 pwl(0 0 2 1 3 0)", "must follow");
        assert_eq!(src("1 ac 1 0").dc, 1.0);
        let (re, im) = src("ac 2 90").ac_parts();
        near(re, 0.0);
        near(im, 2.0);
        let (re, im) = src("ac 2 60").ac_parts();
        near(re, 1.0);
        near(im, 3f64.sqrt());
        // `ac` before another keyword does not swallow it.
        let s = src("ac pulse(0 1)");
        assert_eq!(s.ac, (1.0, 0.0));
        assert!(s.has_waveform());
        let s = src("ac 1 pulse(0 1)");
        assert_eq!(s.ac, (1.0, 0.0));
        assert!(s.has_waveform());
    }

    #[test]
    fn distortion_forms() {
        let s = src("dc 0 ac 1 distof1 1 0 distof2 0.1 90");
        assert_eq!(s.distortion, [(1.0, 0.0), (0.1, 90.0)]);
        assert_eq!(s.distortion_given, [true, true]);
        assert_eq!(src("distof1").distortion[0], (1.0, 0.0));
        assert_eq!(src("distof2 0.5").distortion[1], (0.5, 0.0));
        let s = src("distof2(3 4)");
        assert_eq!(s.distortion, [(0.0, 0.0), (3.0, 4.0)]);
        assert_eq!(s.distortion_given, [false, true]);
        // An explicit zero is "given", an absent one is not.
        assert_eq!(src("distof1 0").distortion_given, [true, false]);
        assert_eq!(src("5").distortion_given, [false, false]);
    }

    // --- pulse ---------------------------------------------------------------

    #[test]
    fn pulse_combines_decimal_and_unit_exponents() {
        for width in ["15.8Ns", "158e-10", "1.58e-8", "1.58E+1n"] {
            let s = src(&format!(
                "pulse(-1.25m 1.2MEG 15.9n .2n 2e-10 {width} 60ns)"
            ));
            let step = 2e-10;
            let stop = 47.9e-9;
            assert_eq!(s.at(0., step, stop), -125. * 1e-5);
            assert_eq!(s.at(20e-9, step, stop), 12. * 1e5);
            let mut t = 0.;
            for expected in [1.59e-8, 1.61e-8, 3.19e-8, 3.2099999999999996e-8] {
                t = s.next_break(t, step, stop).unwrap();
                assert_eq!(t, expected, "{width}");
            }
            assert_eq!((t * 1e12).floor(), 32099.);
        }
        assert_eq!(value("2.5mil").unwrap(), (25. * 25.4) * 1e-7);
        assert_eq!(value("-1.2e2p").unwrap(), -12. * 1e-11);
        assert_eq!(value("1e+").unwrap(), 1.);
        for invalid in ["1d-", "1.58d-8", "2.0.1n", "2e999"] {
            assert!(value(invalid).is_err());
        }
    }

    #[test]
    fn pulse_analytic() {
        let s = src("pulse(0 5 1m 1m 1m 2m 10m)");
        assert_eq!(s.dc, 0.0);
        for (t, v) in [
            (0.0, 0.0),
            (0.5e-3, 0.0),
            (1e-3, 0.0),
            (1.5e-3, 2.5),
            (2e-3, 5.0),
            (3e-3, 5.0),
            (4e-3, 5.0),
            (4.5e-3, 2.5),
            (5e-3, 0.0),
            (9e-3, 0.0),
            (11.5e-3, 2.5),
            (13e-3, 5.0),
            (24.5e-3, 2.5),
            (-1.0, 0.0),
        ] {
            near(at(&s, t), v);
        }
    }

    #[test]
    fn pulse_dc_override_and_initial_value() {
        let s = src("dc 3 ac 1 pulse(1 2 0 1n 1n 1m 2m)");
        assert_eq!(s.dc, 3.0);
        assert_eq!(
            at(&s, 0.0),
            1.0,
            "transient time zero comes from the waveform"
        );
        let s = src("pulse(-2 7 1m)");
        assert_eq!(s.dc, -2.0);
        near(at(&s, 0.0), -2.0);
    }

    #[test]
    fn pulse_defaults_follow_step_and_stop() {
        // pulse(0 1): tr = tf = step, pw = per = stop.
        let s = src("pulse(0 1)");
        near(s.at(0.5e-6, 1e-6, 1e-3), 0.5);
        near(s.at(1e-6, 1e-6, 1e-3), 1.0);
        near(s.at(0.5e-3, 1e-6, 1e-3), 1.0);
        // three values: td only
        let s = src("pulse(0 1 2u)");
        near(s.at(2.5e-6, 1e-6, 1e-3), 0.5);
        // five values: pw = 0 (a triangle), then the period defaults to stop.
        let s = src("pulse(0 2 0 1m 1m)");
        near(s.at(0.5e-3, 1e-6, 1.0), 1.0);
        near(s.at(1e-3, 1e-6, 1.0), 2.0);
        near(s.at(1.5e-3, 1e-6, 1.0), 1.0);
        near(s.at(2e-3, 1e-6, 1.0), 0.0);
        // zero / negative tr tf and period select the defaults
        let s = src("pulse(0 1 0 0 -1 1m 0)");
        near(s.at(0.5e-6, 1e-6, 1e-3), 0.5);
        near(s.at(1e-6 + 1e-3 + 0.5e-6, 1e-6, 1.0), 0.5);
        // a negative pulse width means "until stop"
        let s = src("pulse(0 1 0 1u 1u -1 4m)");
        near(s.at(0.5e-3, 1e-6, 1e-3), 1.0);
        near(s.at(3e-3, 1e-6, 1e-3), 0.0);
    }

    #[test]
    fn pulse_number_of_pulses() {
        let s = src("pulse(0 1 0 1n 1n 5u 10u 2)");
        near(at(&s, 5e-6), 1.0);
        near(at(&s, 15e-6), 1.0);
        near(at(&s, 25e-6), 0.0);
        near(at(&s, 1.0), 0.0);
        assert_eq!(
            s.next_break(19e-6, STEP, STOP).map(|b| (b * 1e9).round()),
            Some(20_000.0)
        );
        assert_eq!(s.next_break(21e-6, STEP, STOP), None);
    }

    #[test]
    fn pulse_breakpoints() {
        let s = src("pulse(0 5 1m 1m 1m 2m 10m)");
        let mut b = Vec::new();
        let mut t = -1.0;
        for _ in 0..9 {
            t = s.next_break(t, STEP, 1.0).unwrap();
            b.push(t);
        }
        let want = [1e-3, 2e-3, 4e-3, 5e-3, 11e-3, 12e-3, 14e-3, 15e-3, 21e-3];
        for (g, w) in b.iter().zip(want) {
            near(*g, w);
        }
        assert!(b.windows(2).all(|w| w[1] > w[0]));
        // strictly greater, also when asked exactly at a corner
        near(s.next_break(2e-3, STEP, 1.0).unwrap(), 4e-3);
        near(s.next_break(10e-3, STEP, 1.0).unwrap(), 11e-3);
        near(s.next_break(0.0, STEP, 1.0).unwrap(), 1e-3);
        // default rise/fall come from the step
        let d = src("pulse(0 1 0 0 0 1m 2m)");
        near(d.next_break(0.0, 1e-7, 1.0).unwrap(), 1e-7);
        near(d.next_break(1e-7, 1e-7, 1.0).unwrap(), 1e-7 + 1e-3);
        // degenerate widths do not produce duplicate corners
        let z = src("pulse(0 1 0 1m 1m 0 4m)");
        let mut t = -1.0;
        let mut v = Vec::new();
        for _ in 0..5 {
            t = z.next_break(t, STEP, 1.0).unwrap();
            v.push(t);
        }
        for (g, w) in v.iter().zip([0.0, 1e-3, 2e-3, 4e-3, 4e-3 + 1e-3]) {
            near(*g, w);
        }
    }

    #[test]
    fn pulse_period_shorter_than_edges_truncates() {
        // tr + pw + tf > per: corners past the period are not breakpoints.
        let s = src("pulse(0 1 0 1m 1m 5m 2m)");
        near(s.next_break(0.0, STEP, 1.0).unwrap(), 1e-3);
        near(s.next_break(1e-3, STEP, 1.0).unwrap(), 2e-3);
        near(s.next_break(2e-3, STEP, 1.0).unwrap(), 3e-3);
    }

    // --- sin -----------------------------------------------------------------

    #[test]
    fn sin_analytic() {
        let s = src("sin(0 1 1k)");
        assert_eq!(s.dc, 0.0);
        near(at(&s, 0.25e-3), 1.0);
        near(at(&s, 0.5e-3), 0.0);
        near(at(&s, 0.75e-3), -1.0);
        let s = src("sine(1 2 1k 1m 1k 90)");
        near(s.dc, 1.0 + 2.0 * (PI / 2.0).sin());
        near(at(&s, 0.5e-3), 3.0);
        near(at(&s, 1e-3), 3.0);
        let t = 1.5e-3;
        let u = t - 1e-3;
        near(
            at(&s, t),
            1.0 + 2.0 * (2.0 * PI * 1e3 * u + PI / 2.0).sin() * (-u * 1e3).exp(),
        );
        // zero or omitted frequency means 1/stop
        let s = src("sin(0 1)");
        near(s.at(0.25e-3, STEP, 1e-3), 1.0);
        let s = src("sin(0 1 0)");
        near(s.at(0.5e-3, STEP, 2e-3), 1.0);
        // initial value with phase
        let s = src("sin(2 4 1k 0 0 30)");
        near(s.dc, 4.0);
        assert_eq!(s.next_break(0.0, STEP, STOP), None);
    }

    // --- exp -----------------------------------------------------------------

    #[test]
    fn exp_analytic() {
        let s = src("exp(0 1 1m 1m 5m 2m)");
        assert_eq!(s.dc, 0.0);
        near(at(&s, 0.5e-3), 0.0);
        near(at(&s, 1e-3), 0.0);
        near(at(&s, 2e-3), 1.0 - (-1.0f64).exp());
        near(at(&s, 5e-3), 1.0 - (-4.0f64).exp());
        near(
            at(&s, 6e-3),
            (1.0 - (-5.0f64).exp()) - (1.0 - (-0.5f64).exp()),
        );
        assert_eq!(s.next_break(0.0, STEP, STOP), None);
        // defaults: td1 = tau1 = tau2 = step, td2 = td1 + step
        let s = src("exp(1 3)");
        near(s.at(0.0, 1e-3, 1.0), 1.0);
        near(s.at(1e-3, 1e-3, 1.0), 1.0);
        let t = 1.5e-3;
        near(s.at(t, 1e-3, 1.0), 1.0 + 2.0 * (1.0 - (-0.5f64).exp()));
        let t = 3e-3;
        near(
            s.at(t, 1e-3, 1.0),
            1.0 + 2.0 * (1.0 - (-2.0f64).exp()) - 2.0 * (1.0 - (-1.0f64).exp()),
        );
        // zero values select the defaults
        let s = src("exp(0 1 0 0)");
        near(s.at(2e-3, 1e-3, 1.0), 1.0 - (-1.0f64).exp());
    }

    // --- sffm ----------------------------------------------------------------

    #[test]
    fn sffm_analytic() {
        let s = src("sffm(1 2 10k 3 1k)");
        // ngspice 47 uses zero at the delay, unlike the offset in 42.
        assert_eq!(s.dc, 0.0);
        assert_eq!(at(&s, 0.0), 0.0);
        near(at(&s, 1e-20), 1.0);
        let t = 1e-5;
        let want = 1.0 + 2.0 * (2.0 * PI * 1e4 * t + 3.0 * (2.0 * PI * 1e3 * t).sin()).sin();
        near(at(&s, t), want);
        let s = src("sffm(0 1 10k 3 1k 1m 90 30)");
        assert_eq!(at(&s, 0.5e-3), 0.0);
        let t = 1e-3 + 2e-5;
        let u = 2e-5;
        let want =
            (2.0 * PI * 1e4 * u + PI / 6.0 + 3.0 * (2.0 * PI * 1e3 * u + PI / 2.0).sin()).sin();
        near(at(&s, t), want);
        assert_eq!(s.next_break(0.0, STEP, STOP), None);
    }

    #[test]
    fn sffm_defaults_and_index_clamp() {
        // fc = 5/stop, fm = 500/stop, mdi = 90 limited to fc/fm = 0.01
        let s = src("sffm(0 1)");
        let (stop, t) = (1e-3, 1e-5);
        let (fc, fm) = (5.0 / stop, 500.0 / stop);
        let want = (2.0 * PI * fc * t + 0.01 * (2.0 * PI * fm * t).sin()).sin();
        near(s.at(t, STEP, stop), want);
        // an index above fc/fm is limited when the limit depends on stop
        let s = src("sffm(0 1 10k 50)");
        let fm = 500.0 / stop;
        let want = (2.0 * PI * 1e4 * t + (1e4 / fm) * (2.0 * PI * fm * t).sin()).sin();
        near(s.at(t, STEP, stop), want);
    }

    #[test]
    fn sffm_explicit_index_is_limited_like_ngspice() {
        for (input, actual, limit) in [
            ("sffm(0 1 1k 5 1k)", "sffm(0 1 1k 1 1k)", 1.),
            ("sffm(0 1 1k -1 100)", "sffm(0 1 1k 0 100)", 0.),
        ] {
            let a = src(input);
            let b = src(actual);
            assert_eq!(a.limited_index(), Some(limit));
            for i in 0..100 {
                let t = i as f64 * 1.51e-5;
                assert_eq!(a.at(t, 1e-6, 1.), b.at(t, 1e-6, 1.));
            }
        }
        src("sffm(0 1 1k 10 100)");
        src("sffm(0 1 1k 0 100)");
    }

    // --- pwl -----------------------------------------------------------------

    #[test]
    fn pwl_analytic() {
        let s = src("pwl(0 0 1m 1 2m 0)");
        assert_eq!(s.dc, 0.0);
        near(at(&s, -1.0), 0.0);
        near(at(&s, 0.5e-3), 0.5);
        near(at(&s, 1e-3), 1.0);
        near(at(&s, 1.5e-3), 0.5);
        near(at(&s, 2e-3), 0.0);
        near(at(&s, 5e-3), 0.0);
        let s = src("pwl 0 1 1 3 2 -1");
        near(at(&s, 0.25), 1.5);
        near(at(&s, 1.5), 1.0);
        near(at(&s, 9.0), -1.0);
        // first point after zero: operating point holds the first value
        let s = src("pwl(1m 2 2m 4)");
        assert_eq!(s.dc, 2.0);
        near(at(&s, 0.0), 2.0);
        near(at(&s, 1.5e-3), 3.0);
        // a single point is a constant
        let s = src("pwl(0 7)");
        near(at(&s, 123.0), 7.0);
        near(at(&s, -1.0), 7.0);
        // dc value does not change the transient waveform
        let s = src("dc 9 pwl(0 1 1 2)");
        assert_eq!(s.dc, 9.0);
        near(at(&s, 0.5), 1.5);
        // times left of zero interpolate for the operating point
        let s = src("pwl(-1 0 1 2)");
        near(s.dc, 1.0);
    }

    #[test]
    fn pwl_steps() {
        let s = src("pwl(0 0 1m 0 1m 5 2m 5)");
        near(at(&s, 0.5e-3), 0.0);
        near(at(&s, 1e-3), 0.0);
        near(at(&s, 1.0000001e-3), 5.0);
        near(at(&s, 1.5e-3), 5.0);
        near(at(&s, 3e-3), 5.0);
    }

    #[test]
    fn pwl_delay_and_repeat() {
        let s = src("pwl(0 0 1m 1) td=1m");
        near(at(&s, 0.5e-3), 0.0);
        near(at(&s, 1.5e-3), 0.5);
        near(at(&s, 3e-3), 1.0);
        let s = src("pwl(0 0 1m 1 2m 0) r=0");
        near(at(&s, 2.5e-3), 0.5);
        near(at(&s, 3.5e-3), 0.5);
        near(at(&s, 4.5e-3), 0.5);
        near(at(&s, 5.25e-3), 0.75);
        let s = src("pwl(0 0 1m 1 2m 0 r=0)");
        near(at(&s, 2.5e-3), 0.5);
        let s = src("pwl(0 0 1m 1 2m 0) r=1m");
        near(at(&s, 2.5e-3), 0.5);
        near(at(&s, 3.5e-3), 0.5);
        near(at(&s, 3.25e-3), 0.75);
        let s = src("pwl(0 0 1m 1 2m 0) r=1m td=1m");
        near(at(&s, 3.5e-3), 0.5);
        near(at(&s, 4.25e-3), 0.75);
        // r=-1 means no repetition
        let s = src("pwl(0 0 1m 1 2m 0) r=-1");
        near(at(&s, 2.5e-3), 0.0);
        let s = src("pwl(0 0 1m 1 2m 0 r=-1)");
        near(at(&s, 2.5e-3), 0.0);
        assert_eq!(s.next_break(2e-3, STEP, STOP), None);
    }

    #[test]
    fn later_repeat_and_delay_replace_earlier_ones() {
        // Values from ngspice 47.
        let at_us = |card: &str, t: f64| at(&src(card), t * 1e-6);
        near(
            at_us("pwl(0 0 1u 1 2u 0) r=0 pwl(0 0 1u 2 3u 0) r=0", 3.5),
            1.0,
        );
        near(
            at_us("pwl(0 0 1u 1 2u 0) td=1u pwl(0 0 1u 2 3u 0) td=2u", 2.5),
            1.0,
        );
        near(
            at_us("pwl(0 0 1u 1 2u 0) r=1u pwl(0 0 2u 1 3u 0) r=2u", 3.5),
            0.5,
        );
        near(at_us("pwl(0 0 1u 1 2u 0) r=0 r=1u", 3.25), 0.75);
        near(at_us("pwl(0 0 1u 1 2u 0) r=0 r=-1", 2.5), 0.0);
        near(at_us("pwl(0 0 1u 1 2u 0 r=0) r=-1", 2.5), 0.0);
        near(at_us("pwl(0 0 1u 1 2u 0 td=1u td=2u)", 1.5), 0.0);
        near(at_us("pwl(0 0 1u 1 2u 0 td=1u td=2u)", 2.5), 0.5);
        near(at_us("sin(0 1 1meg) r=0 pwl(0 0 1u 2 3u 0)", 3.5), 1.0);
        let own = "pwl(0 0 1u 1 2u 0) pwl(0 0 0.5u 1 2u 0 r=0.5u)";
        near(at_us(own, 2.5), 2. / 3.);
        near(at_us(own, 3.5), 1.0);
        // ngspice checks each `r` against the waveform before it, so a later
        // one cannot replace an invalid one.
        for card in [
            "pwl(0 0 1u 1 2u 0) r=5u r=0",
            "pwl(0 0 1u 1 2u 0 r=5u) r=0",
            "pwl(0 0 1u 1) r=5u pwl(0 0 1u 1 10u 0) r=0",
        ] {
            bad(card, "the last time of the `pwl` before it");
        }
        for card in [
            "pwl(0 0 1u 1 2u 0) r=0.5u r=0",
            "pwl(0 0 1u 1 2u 0) r=-0.5 r=0",
            "pwl(0 0 1u 1 2u 0) r=0.5u r=-1",
            "pwl(0 0 1u 1 2u 0) r=0.5u pwl(0 0 0.5u 1 2u 0) r=0.5u",
        ] {
            bad(card, "a time of the `pwl` before it");
        }
        bad(
            "sin(1 1 1meg) r=0 pwl(0 0 1u 2 3u 0)",
            "a time of the `sin` before it",
        );
    }

    #[test]
    fn repeat_before_any_waveform_is_ignored() {
        // Values from ngspice 47.
        near(at(&src("r=0 pwl(0 0 1u 2 3u 0)"), 3.5e-6), 0.0);
        let s = src("r=0");
        assert!(!s.repeats());
        near(s.dc, 0.0);
        near(src("dc 1 r=-1").dc, 1.0);
    }

    #[test]
    fn pwl_breakpoints() {
        let s = src("pwl(0 0 1m 1 2m 0)");
        near(s.next_break(-1.0, STEP, STOP).unwrap(), 0.0);
        near(s.next_break(0.0, STEP, STOP).unwrap(), 1e-3);
        near(s.next_break(0.5e-3, STEP, STOP).unwrap(), 1e-3);
        near(s.next_break(1e-3, STEP, STOP).unwrap(), 2e-3);
        assert_eq!(s.next_break(2e-3, STEP, STOP), None);
        assert_eq!(s.next_break(9.0, STEP, STOP), None);
        let s = src("pwl(0 0 1m 1 2m 0) td=5m");
        near(s.next_break(0.0, STEP, STOP).unwrap(), 5e-3);
        near(s.next_break(5e-3, STEP, STOP).unwrap(), 6e-3);
        // steps list their time once
        let s = src("pwl(0 0 1m 0 1m 5 2m 5)");
        near(s.next_break(0.5e-3, STEP, STOP).unwrap(), 1e-3);
        near(s.next_break(1e-3, STEP, STOP).unwrap(), 2e-3);
        // repeating
        let s = src("pwl(0 0 1m 1 2m 0) r=0");
        near(s.next_break(2e-3, STEP, STOP).unwrap(), 3e-3);
        near(s.next_break(3e-3, STEP, STOP).unwrap(), 4e-3);
        near(s.next_break(3.5e-3, STEP, STOP).unwrap(), 4e-3);
        near(s.next_break(100.0e-3 + 0.5e-3, STEP, STOP).unwrap(), 101e-3);
        let s = src("pwl(0 0 1m 1 2m 0) r=1m");
        near(s.next_break(2e-3, STEP, STOP).unwrap(), 3e-3);
        near(s.next_break(2.5e-3, STEP, STOP).unwrap(), 3e-3);
        near(s.next_break(3e-3, STEP, STOP).unwrap(), 4e-3);
    }

    /// Between two consecutive breakpoints, pulse and PWL are straight lines.
    #[test]
    fn waveforms_are_linear_between_breakpoints() {
        for text in [
            "pulse(0 5 1m 1m 1m 2m 10m)",
            "pulse(-1 3 0 7u 3u 20u 50u)",
            "pulse(0 1 0 1n 1n 5u 10u 4)",
            "pulse(0 1 2u 0 0 3u 9u)",
            "pwl(0 0 1m 1 2m 0.5 3m 4)",
            "pwl(0 0 1m 1 1m 3 2m 3) r=0",
            "pwl(0 0 1m 1 2m 0.5 3m 4) r=1m td=0.3m",
        ] {
            let s = src(text);
            let step = 1e-7;
            let mut t = -1e-3;
            let mut checked = 0;
            for _ in 0..200 {
                let Some(b) = s.next_break(t, step, 0.1) else {
                    break;
                };
                assert!(b > t, "{text}: {b} !> {t}");
                if t >= 0.0 {
                    let l = b - t;
                    let (a, m, c) = (t + 0.2 * l, t + 0.5 * l, t + 0.8 * l);
                    let (va, vm, vc) = (s.at(a, step, 0.1), s.at(m, step, 0.1), s.at(c, step, 0.1));
                    let tol = 1e-9 * (1.0 + vm.abs());
                    assert!(
                        (vm - 0.5 * (va + vc)).abs() <= tol,
                        "{text}: not linear in ({t}, {b}): {va} {vm} {vc}"
                    );
                    checked += 1;
                }
                t = b;
            }
            assert!(checked >= 3, "{text}: only {checked} segments");
        }
    }

    // --- errors --------------------------------------------------------------

    #[test]
    fn malformed_inputs_are_refused() {
        bad("", "empty");
        bad("   ", "empty");
        bad("bogus words", "unknown source keyword");
        bad("dc", "needs a numeric value");
        bad("dc ac 1", "needs a numeric value");
        bad("dc 1 2", "takes one value");
        bad("1 2", "unexpected number");
        bad("dc 1 2 ac 1", "takes one value");
        bad("ac 1 2 3", "at most");
        bad("acmag", "needs a numeric value");
        bad("distof2 1 2 3", "at most");
        bad("(5)", "unexpected `(`");
        bad(")", "unbalanced");
        bad("dc 5)", "unbalanced");
        bad("pulse(0 1", "never closed");
        bad("pulse((0 1))", "nested");
        bad("pulse(0 x)", "inside the parentheses");
        bad("pulse(0 1 2z3)", "pulse");
        bad("dc 1k2", "not a number");
        bad("dc 1.2.3", "not a number");
        bad("dc --1", "not a number");
        bad("dc {x}", "needs a numeric value");
        bad("dc 5 ; comment", "unknown source keyword");
        bad("dc 5\n", "not allowed");
        bad("dc \u{3bc}5", "not allowed");
        bad("dc \u{0}5", "not allowed");
        bad("dc nan", "needs a numeric value");
        bad("dc inf", "needs a numeric value");
        bad("dc 1d-", "not a number");
        bad("dc 1e999", "not a number");
        bad("1e999", "not a number");
        bad("pulse 0", "takes 2 to 8");
        bad("pulse()", "takes 2 to 8");
        bad("pulse(0)", "takes 2 to 8");
        bad("pulse(0 1 2 3 4 5 6 7 8)", "takes 2 to 8");
        bad("sin(0)", "takes 2 to 6");
        bad("sin(0 1 2 3 4 5 6)", "takes 2 to 6");
        bad("exp(0 1 2 3 4 5 6)", "takes 2 to 6");
        bad("sffm(0 1 2 3 4 5 6 7 8)", "takes 2 to 8");
        bad("pwl()", "even number");
        bad("pwl(0 0 1)", "even number");
        bad("pwl(0 0 2 1 1 3)", "must not decrease");
        bad("pwl(0 0 1m 1) r=0.5m", "does not match");
        bad("pwl(0 0 1m 1) r=1m", "must be smaller than");
        bad("pwl(0 0 1m 1) r=2m", "must be smaller than");
        bad("pwl(0 0 1m 1 r)", "numeric value");
        bad("pwl(0 0 1m 1 r=0 5 6)", "after a");
        bad("pwl(0 0 1m 1 x=2)", "inside the parentheses");
        bad("td=1", "only apply to `pwl`");
        bad("sin(0 1 1k) r=0", "only apply to `pwl`");
        bad("pulse(0 1) td=1m", "only apply to `pwl`");
        bad("sin(0 1 1k r=0)", "inside the parentheses");
        bad("pulse(0 1 -1m)", "must not be negative");
        bad("sin(0 1 1k -1m)", "must not be negative");
        bad("exp(0 1 -1m)", "must not be negative");
        bad("exp(0 1 1m 1m -1m)", "must not be negative");
        bad("exp(0 1 1m -1m)", "must be positive");
        bad("exp(0 1 1m 1m 2m -1m)", "must be positive");
        bad("sffm(0 1 1k 0 100 -1m)", "must not be negative");
    }

    #[test]
    fn amplitude_modulation_includes_both_phases_and_delay() {
        let a = src("am(1 2 3 1k 2k 1u 90 90)");
        near(a.at(1e-6, STEP, STOP), 0.);
        near(a.at(1.001e-3, STEP, STOP), 6.);
        near(a.at(0.501e-3, STEP, STOP), 0.);
        assert_eq!(a.next_break(0., STEP, STOP), None);
        bad("am(1)", "am");
    }

    #[test]
    fn unsupported_functions_are_refused() {
        for k in ["snd(1)", "file x", "external"] {
            bad(k, "not supported");
        }
    }

    #[test]
    fn limits_are_enforced() {
        let many = format!("pwl({})", "1 ".repeat(MAX_NUMBERS + 2));
        bad(&many, "more than");
        let flat = format!("pwl {}", "1 ".repeat(MAX_NUMBERS + 2));
        bad(&flat, "more than");
        let ok_len = format!(
            "pwl({})",
            (0..MAX_NUMBERS / 2)
                .map(|i| format!("{i} 1"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        let s = src(&ok_len);
        near(s.at(10.5, STEP, STOP), 1.0);
        bad(&"x".repeat(MAX_TEXT_BYTES + 1), "longer than");
        bad(&format!("dc {}", "1".repeat(200)), "longer than");
        bad(&"(".repeat(100_000), "nested");
        bad(&format!("{}1{}", "(".repeat(5), ")".repeat(5)), "nested");
        let deep = format!("pwl({}", "0 0 ".repeat(100));
        bad(&deep, "never closed");
        // binary search keeps a huge table fast
        let big = src(&ok_len);
        let mut t = -1.0;
        let mut n = 0;
        while let Some(b) = big.next_break(t, STEP, STOP) {
            t = b;
            n += 1;
        }
        assert_eq!(n, MAX_NUMBERS / 2);
    }

    fn pwl(pairs: usize) -> String {
        let body: Vec<String> = (0..pairs).map(|i| format!("{i} {}", i % 7)).collect();
        format!("pwl({})", body.join(" "))
    }

    #[test]
    fn the_size_ceilings_are_exact_when_bounded() {
        let at_values = pwl(MAX_NUMBERS / 2);
        assert!(at_values.len() < MAX_TEXT_BYTES);
        Source::parse_with(&at_values, Limits::Bounded).unwrap();
        let one_more = format!("{} 1)", at_values.trim_end_matches(')'));
        let error = Source::parse_with(&one_more, Limits::Bounded).unwrap_err();
        assert!(error.contains("more than"), "{error}");
        let word = format!("dc {}", "1".repeat(MAX_WORD_BYTES));
        Source::parse_with(&word, Limits::Bounded).unwrap();
        let word = format!("dc {}", "1".repeat(MAX_WORD_BYTES + 1));
        let error = Source::parse_with(&word, Limits::Bounded).unwrap_err();
        assert!(error.contains("longer than"), "{error}");
    }

    #[test]
    fn unbounded_reads_past_every_size_ceiling() {
        // 300000 pairs: more than 65536 values and more than 1 MiB of text.
        let huge = pwl(300_000);
        assert!(huge.len() > MAX_TEXT_BYTES);
        let error = Source::parse_with(&huge, Limits::Bounded).unwrap_err();
        assert!(error.contains("longer than"), "{error}");
        let open = Source::parse_with(&huge, Limits::Unbounded).unwrap();
        near(open.at(299_999.0, STEP, STOP), (299_999 % 7) as f64);
        near(open.at(10.5, STEP, STOP), 3.0 + 0.5);
        let wide = format!("dc 1{}", "0".repeat(200));
        assert!(Source::parse_with(&wide, Limits::Bounded).is_err());
        let open = Source::parse_with(&wide, Limits::Unbounded).unwrap();
        near(open.dc / 1e200, 1.0);
    }

    #[test]
    fn unbounded_never_relaxes_validity() {
        for text in [
            "pwl(0 0 0 1 -1 2)",
            "pwl(0 0 1)",
            "pwl(0 0 1 1 r 5)",
            "pulse(0 1 -1n)",
            "pwl(0 nan)",
            "(((((1)))))",
        ] {
            assert!(
                Source::parse_with(text, Limits::Unbounded).is_err(),
                "{text}"
            );
        }
        let non_ascii = Source::parse_with("dc 1\u{e9}", Limits::Unbounded);
        assert!(non_ascii.is_err());
    }

    #[test]
    fn check_refuses_missing_defaults() {
        assert!(src("pulse(0 1 0 1n 1n 1u 2u)").check(0.0, 0.0).is_ok());
        assert!(src("pulse(0 1)").check(1e-6, 1e-3).is_ok());
        assert!(src("pulse(0 1)")
            .check(0.0, 1e-3)
            .unwrap_err()
            .contains("step"));
        assert!(src("pulse(0 1)")
            .check(1e-6, 0.0)
            .unwrap_err()
            .contains("stop"));
        assert!(src("pulse(0 1 0 1n 1n)").check(f64::NAN, 1e-3).is_ok());
        assert!(src("pulse(0 1 0 1n 1n)").check(1e-6, f64::NAN).is_err());
        assert!(src("sin(0 1)").check(1e-6, -1.0).is_err());
        assert!(src("sin(0 1 1k)").check(f64::NAN, f64::NAN).is_ok());
        assert!(src("exp(0 1)").check(0.0, 1.0).is_err());
        assert!(src("exp(0 1 1 1 1 1)").check(0.0, 1.0).is_ok());
        assert!(src("sffm(0 1)").check(1.0, 0.0).is_err());
        assert!(src("sffm(0 1 1k 5 100)").check(1.0, 0.0).is_ok());
        assert!(src("pwl(0 0 1 1)").check(0.0, 0.0).is_ok());
        assert!(src("5").check(0.0, 0.0).is_ok());
    }

    #[test]
    fn non_finite_times_do_not_panic() {
        for text in [
            "5",
            "pulse(0 1)",
            "sin(0 1)",
            "exp(0 1)",
            "sffm(0 1)",
            "pwl(0 0 1 1)",
            "pwl(0 0 1 1) r=0",
        ] {
            let s = src(text);
            for t in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e308, -1e308] {
                let _ = s.at(t, STEP, STOP);
                let _ = s.next_break(t, STEP, STOP);
            }
            let _ = s.at(1.0, 0.0, 0.0);
            let _ = s.at(1.0, f64::NAN, f64::NAN);
            let _ = s.next_break(0.0, 0.0, 0.0);
            let _ = s.next_break(0.0, f64::NAN, f64::NAN);
        }
        assert_eq!(src("pulse(0 1)").next_break(1e300, STEP, STOP), None);
        assert_eq!(src("pwl(0 0 1 1) r=0").next_break(1e300, STEP, STOP), None);
    }

    #[test]
    fn initial_value_needs_no_defaults() {
        for (text, v) in [
            ("pulse(3 4)", 3.0),
            ("pulse(3 4 1m)", 3.0),
            ("sin(1 2)", 1.0),
            ("sin(1 2 1k 1m 0 90)", 3.0),
            ("exp(5 6)", 5.0),
            ("sffm(5 6)", 0.0),
            ("pwl(0 8 1 9)", 8.0),
        ] {
            assert_eq!(src(text).dc, v, "{text}");
        }
    }

    #[test]
    fn port_tone_follows_ngspice_vsrcload() {
        // ngspice 47: value = sqrt(4 pwr z0) cos(2 pi freq t), no phase.
        let amplitude = (4.0f64 * 1e-3 * 50.0).sqrt();
        let mut s = src("ac 2 30");
        s.drive_port(amplitude, 1e6).unwrap();
        near(s.dc, amplitude);
        assert_eq!(s.ac, (2.0, 30.0));
        for t in [0.0, 1e-7, 2.5e-7, 5e-7, 1e-6, 3.3e-6] {
            near(at(&s, t), amplitude * (2.0 * PI * 1e6 * t).cos());
        }
        near(at(&s, 5e-7), -amplitude);
        assert!(s.has_waveform());
        assert_eq!(s.next_break(0.0, STEP, STOP), None);
        s.check(0.0, 0.0).unwrap();
    }

    #[test]
    fn port_tone_replaces_waveform_and_keeps_explicit_dc() {
        let mut s = src("dc 2 sin(0 1 1k) ac 1");
        s.drive_port(0.5, 1e3).unwrap();
        assert_eq!(s.dc, 2.0);
        near(at(&s, 0.0), 0.5);
        near(at(&s, 2.5e-4), 0.0);
        let mut s = src("pulse(0 5 0 1n 1n 1u 2u)");
        s.drive_port(0.5, 1e3).unwrap();
        near(s.dc, 0.5);
        assert_eq!(s.next_break(0.0, STEP, STOP), None);
        // A zero frequency is a constant, as cos(0) is in ngspice.
        s.drive_port(0.5, 0.0).unwrap();
        near(at(&s, 1.0), 0.5);
        // The cosine is even, so a negative frequency mirrors the tone.
        s.drive_port(0.5, -1e3).unwrap();
        near(at(&s, 1.25e-4), 0.5 * (2.0 * PI * 1e3 * 1.25e-4).cos());
    }

    #[test]
    fn port_tone_periodicity_and_range() {
        let mut s = Source::default();
        s.drive_port(1.0, 4e6).unwrap();
        near(s.pss_period(0.0).unwrap().unwrap(), 0.25e-6);
        s.drive_port(1.0, -4e6).unwrap();
        near(s.pss_period(0.0).unwrap().unwrap(), 0.25e-6);
        s.drive_port(0.0, 4e6).unwrap();
        assert_eq!(s.pss_period(0.0).unwrap(), None);
        s.drive_port(1.0, 0.0).unwrap();
        assert_eq!(s.pss_period(0.0).unwrap(), None);
        for (amplitude, freq) in [(f64::NAN, 1.0), (f64::INFINITY, 1.0), (1.0, f64::INFINITY)] {
            assert!(Source::default().drive_port(amplitude, freq).is_err());
        }
    }

    #[test]
    fn mutated_specs_never_panic() {
        let seeds = [
            "dc 1 ac 1 90 distof1 1 2 distof2 3 pulse(0 1 1m 1u 1u 1m 3m 2)",
            "sin(0 1 1k 0 0 0) ac 1",
            "exp(0 1 1m 1m 2m 1m) dc 2",
            "sffm(0 1 10k 3 1k 0 0 0)",
            "pwl(0 0 1m 1 2m 0 r=0 td=1u)",
            "pwl 0 0 1m 1 2m 0 r 1m",
        ];
        let alphabet = b" =().,+-.e0123456789abdclmnpstuwxzk\t";
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let (mut accepted, mut rejected) = (0, 0);
        for seed in seeds {
            for _ in 0..3000 {
                let mut b = seed.as_bytes().to_vec();
                for _ in 0..1 + next() % 4 {
                    let at = (next() % b.len() as u64) as usize;
                    let ch = alphabet[(next() % alphabet.len() as u64) as usize];
                    match next() % 3 {
                        0 => b[at] = ch,
                        1 => {
                            b.remove(at);
                            if b.is_empty() {
                                b.push(b'1');
                            }
                        }
                        _ => b.insert(at, ch),
                    }
                }
                let text = String::from_utf8(b).unwrap();
                match Source::parse(&text) {
                    Ok(s) => {
                        accepted += 1;
                        assert!(s.dc.is_finite(), "{text}");
                        let mut t = -1e-3;
                        for _ in 0..20 {
                            let v = s.at(t, STEP, STOP);
                            let _ = v;
                            match s.next_break(t, STEP, STOP) {
                                Some(nb) => {
                                    assert!(nb > t, "{text}: {nb} !> {t}");
                                    t = nb;
                                }
                                None => break,
                            }
                        }
                    }
                    Err(e) => {
                        rejected += 1;
                        assert!(!e.is_empty());
                    }
                }
            }
        }
        assert!(accepted > 100 && rejected > 100, "{accepted} {rejected}");
    }
}
