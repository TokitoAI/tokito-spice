//! A prepared device and the parsed instance share immutable parameter
//! tables. Sweeps and numerical derivatives detach on the first write.
use std::{
    collections::BTreeMap,
    ops::{Deref, DerefMut},
    sync::Arc,
};
type Table = BTreeMap<String, f64>;
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct Params(Arc<Table>);
impl Params {
    pub(super) fn new() -> Self {
        Self::default()
    }
    pub(super) fn identical(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
            || (self.len() == other.len()
                && self
                    .iter()
                    .zip(other.iter())
                    .all(|((k, v), (l, w))| k == l && v.to_bits() == w.to_bits()))
    }
}
impl Deref for Params {
    type Target = Table;
    fn deref(&self) -> &Table {
        &self.0
    }
}
impl DerefMut for Params {
    fn deref_mut(&mut self) -> &mut Table {
        Arc::make_mut(&mut self.0)
    }
}
impl FromIterator<(String, f64)> for Params {
    fn from_iter<I: IntoIterator<Item = (String, f64)>>(iter: I) -> Self {
        Self(Arc::new(iter.into_iter().collect()))
    }
}
impl<const N: usize> From<[(String, f64); N]> for Params {
    fn from(values: [(String, f64); N]) -> Self {
        values.into_iter().collect()
    }
}
impl IntoIterator for Params {
    type Item = (String, f64);
    type IntoIter = std::collections::btree_map::IntoIter<String, f64>;
    fn into_iter(self) -> Self::IntoIter {
        Arc::unwrap_or_clone(self.0).into_iter()
    }
}
impl<'a> IntoIterator for &'a Params {
    type Item = (&'a String, &'a f64);
    type IntoIter = std::collections::btree_map::Iter<'a, String, f64>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn edits_detach_even_for_signed_zero() {
        let p = Params::from([("vt".into(), 0.)]);
        let mut q = p.clone();
        assert!(Arc::ptr_eq(&p.0, &q.0));
        q.insert("vt".into(), -0.);
        assert!(!p.identical(&q));
        assert!(p["vt"].is_sign_positive());
        q.insert("vt".into(), 0.);
        assert!(p.identical(&q));
    }
}
