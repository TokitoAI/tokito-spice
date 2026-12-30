//! Across the magnetic circuit voltage represents magnetomotive force
//! and current represents flux. Each winding couples two branch equations.
use super::*;

pub(super) fn core(p: &mut Fields) -> Result<Model, String> {
    let mode = p.scalar("mode", 1.)?;
    let mut xs = p.vector("h_array")?;
    let mut ys = p.vector("b_array")?;
    let area = p.scalar("area", 0.)?;
    let length = p.scalar("length", 0.)?;
    let fraction = p.flag("fraction", true)?;
    let mut domain = p.scalar("input_domain", 0.01)?;
    let lo = p.scalar("in_low", 0.)?;
    let hi = p.scalar("in_high", 1.)?;
    let shift = p.scalar("hyst", 0.1)?;
    let offset = p.scalar("out_lower_limit", 0.)?;
    let top = p.scalar("out_upper_limit", 1.)?;
    if domain < 0. {
        return Err("Negative core smoothing range".into());
    }
    if mode == 2. {
        if fraction {
            domain *= hi - lo
        }
        if hi <= lo || shift < 0. || 2. * domain > hi - lo {
            return Err("Invalid core hysteresis characteristic".into());
        }
        return Ok(Model::Hyst {
            input: Limits {
                lo,
                hi,
                width: domain,
            },
            shift,
            offset,
            slope: (top - offset) / (hi - lo),
        });
    }
    if mode != 1.
        || area <= 0.
        || length <= 0.
        || xs.len() != ys.len()
        || xs.len() < 2
        || xs.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(
            "core mode 1 needs area, length and paired increasing H and corresponding B values"
                .into(),
        );
    }
    for h in &mut xs {
        *h *= length
    }
    for b in &mut ys {
        *b *= area
    }
    if !fraction {
        domain *= length
    }
    Ok(Model::Pwl {
        xs,
        ys,
        domain,
        fraction,
        hold: false,
    })
}

pub(super) fn terminals(
    words: &mut &[String],
    host: &mut dyn mixed::Host,
    kind: &str,
    single: bool,
) -> Result<(usize, usize), String> {
    let mut next = || {
        let (first, rest) = words.split_first().ok_or("Missing differential terminal")?;
        *words = rest;
        Ok::<_, String>(first.as_str())
    };
    let mut name = next()?;
    let mut pair = true;
    if let Some(t) = name.strip_prefix('%') {
        if single && t == kind {
            pair = false
        } else if t != format!("{kind}d") {
            return Err("Unexpected differential port type".into());
        }
        name = next()?;
    }
    let a = host.analog(name)?;
    let b = if pair { host.analog(next()?)? } else { 0 };
    Ok((a, b))
}
pub(super) fn pair(node: usize, neg: usize) -> PortSpec {
    PortSpec {
        node,
        neg,
        inv: false,
        ty: Pt::Vd,
        dev: None,
        vnam: String::new(),
    }
}
fn block(model: Arc<Model>, p: PortSpec) -> Block {
    Block {
        model,
        inputs: vec![p],
        rows: Vec::new(),
        history: History::default(),
        distortion: false,
    }
}
pub(super) fn magnetic(
    t: &[String],
    kind: &CardModel,
    host: &mut dyn mixed::Host,
) -> Result<Vec<(usize, Block)>, String> {
    let mut words = &t[1..t.len() - 1];
    let records = match kind {
        CardModel::Core(curve) => {
            let (a, b) = terminals(&mut words, host, "g", true)?;
            let k = host.source(b'i', format!("i{}#core", t[0]), a, b);
            vec![(k, block(curve.clone(), pair(a, b)))]
        }
        CardModel::Winding(n) => {
            let (a, b) = terminals(&mut words, host, "h", true)?;
            let (p, q) = terminals(&mut words, host, "h", false)?;
            let e = host.source(b'v', format!("v{}#winding", t[0]), a, b);
            let m = host.source(b'v', format!("v{}#mmf", t[0]), p, q);
            let branch = |k| PortSpec {
                ty: Pt::Id,
                dev: Some(k),
                ..pair(0, 0)
            };
            let emf = Model::Emf(*n);
            let mmf = Model::Gain(0., *n, 0., [0.; 4]);
            vec![
                (e, block(Arc::new(emf), branch(m))),
                (m, block(Arc::new(mmf), branch(e))),
            ]
        }
        CardModel::Signal(_) => return Err("Expected magnetic model".into()),
    };
    if !words.is_empty() {
        return Err("Extra differential terminals".into());
    }
    Ok(records)
}
