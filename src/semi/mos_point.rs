//! Small-signal parameters at the converged intrinsic MOS terminal voltages.
//! Oriented channel derivatives differ from the external terminal Jacobian
//! when the device is reversed or has series or junction elements.

use super::{check_voltages, resolved, solve_internal, vars, Device, Kind, D};
use std::collections::BTreeMap;

pub(crate) struct MosPoint {
    pub(super) gmin: f64,
    fields: BTreeMap<&'static str, (f64, &'static str)>,
    pub(crate) diagnostics: BTreeMap<&'static str, f64>,
    /// Static currents of one BSIM device that decide convergence.
    pub(super) tested: Vec<D>,
}

impl MosPoint {
    pub(super) fn new(gmin: f64) -> Self {
        Self {
            gmin,
            fields: BTreeMap::new(),
            diagnostics: BTreeMap::new(),
            tested: Vec::new(),
        }
    }

    pub(crate) fn debug_fields(d: &Device) -> &'static [&'static str] {
        if d.name.starts_with('m')
            && matches!(d.model.params.get("level"), Some(55. | 56.))
            && d.params.get("debug") == Some(&-1.)
        {
            super::soi::DEBUG
        } else {
            &[]
        }
    }

    pub(crate) fn get(&self, field: &str) -> Option<(f64, &'static str)> {
        self.fields.get(field).copied()
    }
    pub(super) fn put(&mut self, name: &'static str, value: f64, unit: &'static str) {
        self.fields.insert(name, (value, unit));
    }
    pub(super) fn channel(
        &mut self,
        current: D,
        sign: f64,
        gate: usize,
        drain: usize,
        body: Option<usize>,
    ) {
        self.put("gm", current.g[gate] * sign, "S");
        self.put("gds", current.g[drain] * sign, "S");
        if let Some(b) = body {
            self.put("gmbs", current.g[b] * sign, "S");
        }
    }
}

pub(crate) fn mos_point(d: &Device, v: &[f64], temp: f64, tnom: f64) -> Result<MosPoint, String> {
    let mut scratch = super::Scratch::default();
    let core = resolved(d, temp, tnom, &mut scratch)?;
    let solved;
    let local = if d.internal == 0 && core.ni > 0 {
        solved = solve_internal(core, d.meyer_state.as_deref(), v)?;
        &solved[..]
    } else {
        check_voltages(core, v, core.n())?;
        v
    };
    let v = vars(local);
    let mut point = MosPoint::new(core.gmin);
    let saved = Some(&mut point);
    match &core.kind {
        Kind::Soi(m) => {
            m.point(&v, &mut point);
            return Ok(point);
        }
        Kind::Mos(m) => m.eval(&v, 1.0, false, d.meyer_state.as_deref(), None, saved),
        Kind::Mos23(m) => m.eval(&v, 1.0, false, None, saved),
        Kind::Bsim4(m) => m.eval(&v, 1.0, false, false, saved),
        Kind::Vdmos(m) => m.eval(&v, 1.0, false, saved),
        _ => return Err(format!("{}: no MOS operating-point data", d.name)),
    };
    Ok(point)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    #[test]
    fn bsim_charge_conventions_and_capacitance() {
        // ngspice-42. BSIM3 includes junction charge in qd, whereas
        // BSIM4 reports the intrinsic charge in channel orientation.
        for (model, geometry, drain, gate, source, qd, cgs) in [
            ("nmos level=8 version=3.3.0 tox=9n vth0=0.5 k1=0.55 k2=0.03 u0=450 vsat=120000 rdsw=100 cgso=2e-10 cgdo=2e-10 cj=5e-4 cjsw=3e-10 pb=0.9",
             "l=0.5u ad=30p as=30p pd=26u ps=26u", 3.3, 2.31, 0., 4.53459608862473e-14,-1.481304889906031e-14),
            ("pmos level=14 version=4.8.0 toxe=2.5n vth0=-0.4 k1=0.5 k2=0.02 vsat=80000 rdsw=150 diomod=1",
             "l=0.25u ad=20p as=20p pd=24u ps=24u", 0., -1.26, -1.8, -5.606263530362702e-15,-2.684598540464786e-14),
        ] {
            let deck = format!("BSIM probes\n.model mm {model}\nm1 d g s 0 mm w=10u {geometry}\nvd d 0 {drain}\nvg g 0 {gate}\nvs s 0 {source}\n.save all @m1[qd] @m1[cgs]\n.op\n.end");
            let (plots, _) = crate::run(&deck, &AtomicBool::new(false)).unwrap();
            for (name, unit, expected) in [("@m1[qd]", "C", qd), ("@m1[cgs]", "F", cgs)] {
                let trace = plots[0].traces.iter().find(|t| t.name == name).unwrap();
                assert_eq!(trace.unit, unit);
                assert!((trace.values[0] / expected - 1.).abs() < 1e-8, "{name}: {:?}", trace.values);
            }
        }
    }
}
