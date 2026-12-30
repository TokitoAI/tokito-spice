//! Edge counting and asynchronous digital storage.
use super::*;
use std::sync::Arc;

// Untouched addresses implicitly hold the initial value. A trial analog
// step shares stored words until a digital write actually occurs.
pub(super) type Words = Arc<BTreeMap<usize, Arc<[u8]>>>;

impl Inst {
    pub(super) fn divide(&self, input: u8, m: &mut Memory, t: f64) -> Result<(), String> {
        let modulus = self.p("div_factor") as usize;
        let high = self.p("high_cycles") as usize;
        if t == 0. {
            m.clock = input;
            m.count = self.p("i_count") as usize;
            if m.count >= modulus {
                m.count = 0;
            }
        } else {
            let previous = std::mem::replace(&mut m.clock, input);
            if previous == ONE || input != ONE {
                return Ok(());
            }
            m.count = if m.count >= modulus { 1 } else { m.count + 1 };
        }
        let s = u8::from(m.count > 0 && m.count <= high);
        let delay = self.p(if s == ONE { "rise_delay" } else { "fall_delay" });
        m.outputs[0].post(t, Dig { s, k: STRONG }, delay, false)
    }

    pub(super) fn memory_event(
        &self,
        values: &[Dig],
        m: &mut Memory,
        t: f64,
    ) -> Result<(), String> {
        let bus = |j: usize| self.conns[j].ports.iter().map(|p| p.read(values));
        let pins: Vec<_> = bus(0).chain(bus(2)).chain(bus(3)).chain(bus(4)).collect();
        if pins == m.bits {
            return Ok(());
        }
        m.bits = pins;
        let code = self.p("select_value") as usize;
        let enabled = bus(4)
            .enumerate()
            .all(|(j, s)| s as usize == ((code >> j) & 1));
        let select_change = m.clock != u8::from(enabled);
        m.clock = u8::from(enabled);
        let we = self.conns[3].ports[0].read(values);
        let addr = bus(2).enumerate().try_fold(0usize, |a, (j, b)| {
            (b != UNKNOWN).then_some(a | ((b as usize) << j))
        });
        let write = if select_change { we != ZERO } else { we == ONE };
        let mut drive = enabled && !write;
        if t == 0. {
            drive = enabled && we == ZERO;
        } else if !enabled {
            if !select_change || we != ZERO {
                return Ok(());
            }
        } else if write {
            if let Some(a) = addr {
                let words = Arc::make_mut(m.ram.get_or_insert_with(Arc::default));
                words.insert(a, bus(0).collect());
            } else {
                // Any word could have been overwritten.
                m.ram = None;
                m.q = UNKNOWN;
            }
        }
        let word = addr.and_then(|a| m.ram.as_ref()?.get(&a));
        let delay = self.p("read_delay");
        for (j, d) in m.outputs.iter_mut().enumerate() {
            let s = if t == 0. && drive {
                m.q
            } else if !enabled || addr.is_none() || t == 0. {
                UNKNOWN
            } else {
                word.map_or(m.q, |v| v[j])
            };
            d.post(
                t,
                Dig {
                    s,
                    k: if drive { STRONG } else { HIZ },
                },
                delay,
                false,
            )?;
        }
        Ok(())
    }
}
