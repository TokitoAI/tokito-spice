//! Differential transconductance amplifier following the XSPICE OTA port
//! convention. The two shunts are noiseless. Noise is specified at the input.
use super::*;

#[derive(Debug)]
pub(crate) struct Ota {
    pub(super) gm: f64,
    pub(super) gi: f64,
    pub(super) go: f64,
    noise: [(f64, f64); 3],
}

impl Ota {
    pub(super) fn parse(p: &mut Fields) -> Result<Self, String> {
        let gm = p.scalar("gm", 1e-3)?;
        let gi = p.scalar("rin", 1e12)?.recip();
        let go = p.scalar("rout", 1e12)?.recip();
        if !gi.is_finite() || !go.is_finite() || gi <= 0. || go <= 0. {
            return Err("OTA needs positive input and output resistances".into());
        }
        let enabled = p.flag("noise_programmatic", true)?;
        let mut noise = [(0., 0.); 3];
        for (slot, (key, knee, gain)) in noise.iter_mut().zip([
            ("en", "enk", gm),
            ("in_noise", "ink", 1.),
            ("incm", "incmk", 1.),
        ]) {
            let a = p.scalar(key, 0.)?;
            let corner = p.scalar(knee, 0.)?;
            if a < 0. || corner < 0. {
                return Err("Negative OTA noise density or corner".into());
            }
            if enabled {
                *slot = ((a * gain).powi(2), corner);
            }
        }
        Ok(Self { gm, gi, go, noise })
    }
}

impl Block {
    pub(crate) fn ota_noise(&self) -> Option<[(usize, usize, f64, f64); 4]> {
        let Model::Ota(ota) = &*self.model else {
            return None;
        };
        let [input, out] = self.inputs.as_slice() else {
            return None;
        };
        let [(e, ek), (i, ik), (cm, ck)] = ota.noise;
        Some([
            (out.node, 0, e, ek),
            (input.node, input.neg, i, ik),
            (input.node, 0, cm, ck),
            (input.neg, 0, cm, ck),
        ])
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn differential_gain_and_input_referred_noise() {
        let deck="OTA\nv1 a 0 1 ac 1\nr1 a in 1k noisy=0\na1 %gd(in 0) %g(out) amp\n.model amp ota(gm=2m rin=1k rout=1k en=1n enk=10 in_noise=2p ink=20 incm=1p incmk=5)\nr2 out 0 1k noisy=0\n.op\n.ac lin 3 1 10\n.noise v(out) v1 lin 2 1 10\n.end";
        let (plots, _) = crate::run(deck, &std::sync::atomic::AtomicBool::new(false)).unwrap();
        for (name, expected) in [
            ("v(out)", -0.5),
            ("onoise_spectrum", 5.787918451395112e-9),
            ("inoise_spectrum", 1.1575836902790224e-8),
        ] {
            let got = plots
                .iter()
                .filter(|p| p.x.len() != 3)
                .flat_map(|p| &p.traces)
                .find(|s| s.name == name)
                .unwrap()
                .values[0];
            assert!((got / expected - 1.).abs() < 1e-8, "{name} {got}");
        }
        let ac = plots.iter().find(|p| p.x.len() == 3).unwrap();
        let ph = ac
            .traces
            .iter()
            .find(|t| t.name == "phase(v(out))")
            .unwrap();
        assert!((ph.values[0].abs() - 180.).abs() < 1e-8);
    }
}
