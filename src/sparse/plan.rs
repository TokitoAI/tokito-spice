//! Numeric replay of one recorded sparse elimination.
//!
//! The cold pass in `eliminate` fixes the pivot column order, the pivot row of
//! each step, every fill entry and the length of every row at each choice. A
//! replay with the same keys repeats all of that and changes only the numbers.
//! The plan keeps that structure in flat arrays, so a replay does no map
//! lookups or allocation per entry. It performs the same floating point
//! operations in the same order as `eliminate`, so the solution is bit for bit
//! the one the map based elimination gives.
//!
//! Anything that the cold pass did not see ends the replay with `None` and the
//! map based elimination runs from the start: a different pivot choice, a
//! cancelled entry, a non-finite number or a singular row.
#[cfg(test)]
use super::audit;
use super::{pivot_cutoff, Budget, Fill, Pivot, Row};
use crate::matrix::Scalar;
use std::ops::Range;

pub(super) struct Plan {
    /// Row `i` holds the slots `start[i]..start[i + 1]`, columns ascending. A
    /// row has a slot for every column it holds at any step.
    start: Vec<u32>,
    cols: Vec<u32>,
    /// Slot of each input entry, in the order of the rows and their keys.
    input: Vec<u32>,
    input_start: Vec<u32>,
    steps: Vec<Step>,
    /// Every row that holds the pivot column of a step, the pivot row
    /// included, in ascending order, with its length and slot of that column.
    members: Vec<Member>,
    /// The pivot row's other columns at each step, and their slots in it.
    pivot_slots: Vec<u32>,
    /// Destination slot of each update: the members but the pivot row, then
    /// each pivot row entry.
    targets: Vec<u32>,
}

struct Step {
    column: u32,
    row: u32,
    /// Entry count before the step, as `eliminate` keeps it.
    count: usize,
    /// Fill entries the step creates, and the largest count while it does.
    fills: usize,
    peak: usize,
    members: Range<usize>,
    pivot_slots: Range<usize>,
    targets: usize,
}

#[derive(Clone, Copy)]
struct Member {
    row: u32,
    len: u32,
    slot: u32,
}

/// Collects what a cold pass decides, without the numbers.
pub(super) struct Recorder {
    steps: Vec<RecStep>,
    members: Vec<(u32, u32)>,
    pivot_cols: Vec<u32>,
    fills: Vec<(u32, u32)>,
}

struct RecStep {
    column: u32,
    row: u32,
    count: usize,
    fills: usize,
    peak: usize,
    members: usize,
    pivot_cols: usize,
}

impl Recorder {
    pub(super) fn new() -> Self {
        Self {
            steps: Vec::new(),
            members: Vec::new(),
            pivot_cols: Vec::new(),
            fills: Vec::new(),
        }
    }

    /// A pivot chosen among `members` (row, length), with `count` entries.
    pub(super) fn step(
        &mut self,
        column: usize,
        row: usize,
        count: usize,
        members: impl Iterator<Item = (usize, usize)>,
    ) {
        self.steps.push(RecStep {
            column: column as u32,
            row: row as u32,
            count,
            fills: 0,
            peak: 0,
            members: self.members.len(),
            pivot_cols: self.pivot_cols.len(),
        });
        self.members
            .extend(members.map(|(i, len)| (i as u32, len as u32)));
    }

    /// The other columns of the pivot row.
    pub(super) fn pivot_row(&mut self, cols: impl Iterator<Item = usize>) {
        self.pivot_cols.extend(cols.map(|j| j as u32));
    }

    /// An entry the step adds, with the count after it.
    pub(super) fn fill(&mut self, row: usize, column: usize, count: usize) {
        self.fills.push((row as u32, column as u32));
        if let Some(step) = self.steps.last_mut() {
            step.fills += 1;
            step.peak = step.peak.max(count);
        }
    }

    pub(super) fn finish<T>(self, original: &[Row<T>], budget: &mut Budget<'_>) -> Option<Plan> {
        let n = original.len();
        let ends = |s: usize| {
            self.steps
                .get(s + 1)
                .map_or((self.members.len(), self.pivot_cols.len()), |next| {
                    (next.members, next.pivot_cols)
                })
        };
        let mut updates = 0usize;
        for (s, step) in self.steps.iter().enumerate() {
            let (members, cols) = ends(s);
            updates = updates.checked_add(
                (members - step.members)
                    .saturating_sub(1)
                    .checked_mul(cols - step.pivot_cols)?,
            )?;
        }
        if n == 0 || n >= u32::MAX as usize || self.steps.len() != n {
            return None;
        }
        // A dense factor can require cubic update storage. Only cache a
        // schedule when its target table fits within the storage already
        // needed for the sparse membership records. Otherwise keep solving
        // with the ordinary map path.
        if updates.checked_mul(size_of::<u32>())?
            > self.members.len().checked_mul(size_of::<Member>())?
        {
            return None;
        }
        let mut union: Vec<Vec<u32>> = original
            .iter()
            .map(|row| row.keys().map(|&j| j as u32).collect())
            .collect();
        for &(i, j) in &self.fills {
            union[i as usize].push(j);
        }
        let mut start = Vec::with_capacity(n + 1);
        let mut cols = Vec::new();
        for row in &mut union {
            budget.poll().ok()?;
            row.sort_unstable();
            if row.windows(2).any(|w| w[0] == w[1]) {
                return None;
            }
            start.push(u32::try_from(cols.len()).ok()?);
            cols.extend_from_slice(row);
        }
        start.push(u32::try_from(cols.len()).ok()?);
        let slot = |i: u32, j: u32| -> Option<u32> {
            let (a, b) = (start[i as usize] as usize, start[i as usize + 1] as usize);
            cols[a..b]
                .binary_search(&j)
                .ok()
                .map(|offset| (a + offset) as u32)
        };
        let mut input = Vec::new();
        let mut input_start = Vec::with_capacity(n + 1);
        for (i, row) in original.iter().enumerate() {
            input_start.push(input.len() as u32);
            for &j in row.keys() {
                input.push(slot(i as u32, j as u32)?);
            }
        }
        input_start.push(input.len() as u32);
        let mut steps = Vec::with_capacity(n);
        let mut members = Vec::with_capacity(self.members.len());
        let mut pivot_slots = Vec::with_capacity(self.pivot_cols.len());
        let mut targets = Vec::new();
        targets.try_reserve_exact(updates).ok()?;
        for (s, rec) in self.steps.iter().enumerate() {
            budget.poll().ok()?;
            let (members_end, cols_end) = ends(s);
            let pivot_cols = &self.pivot_cols[rec.pivot_cols..cols_end];
            let listed = &self.members[rec.members..members_end];
            let step = Step {
                column: rec.column,
                row: rec.row,
                count: rec.count,
                fills: rec.fills,
                peak: rec.peak,
                members: members.len()..members.len() + listed.len(),
                pivot_slots: pivot_slots.len()..pivot_slots.len() + pivot_cols.len(),
                targets: targets.len(),
            };
            for &(i, len) in listed {
                members.push(Member {
                    row: i,
                    len,
                    slot: slot(i, rec.column)?,
                });
            }
            for &j in pivot_cols {
                pivot_slots.push(slot(rec.row, j)?);
            }
            for &(i, _) in listed.iter().filter(|(i, _)| *i != rec.row) {
                budget.poll().ok()?;
                for &j in pivot_cols {
                    targets.push(slot(i, j)?);
                }
            }
            steps.push(step);
        }
        Some(Plan {
            start,
            cols,
            input,
            input_start,
            steps,
            members,
            pivot_slots,
            targets,
        })
    }
}

impl Plan {
    /// The solution of `original x = rhs`, or `None` when the numbers leave
    /// the recorded path.
    pub(super) fn solve<T: Scalar, I: Iterator<Item = (usize, T)>>(
        &self,
        original: impl ExactSizeIterator<Item = I>,
        rhs: &[T],
        budget: &mut Budget<'_>,
        thresholds: Option<Pivot>,
        fill: &Fill,
    ) -> Result<Option<Vec<T>>, String> {
        #[cfg(test)]
        super::audit::flat_attempt();
        let n = original.len();
        if n + 1 != self.start.len() || rhs.len() != n || self.steps.len() != n {
            return Ok(None);
        }
        let mut vals = vec![T::zero(); self.cols.len()];
        let mut b = rhs.to_vec();
        let mut scales = vec![1.; n];
        for (i, mut row) in original.enumerate() {
            budget.poll()?;
            let slots = &self.input[self.input_start[i] as usize..self.input_start[i + 1] as usize];
            let mut scale = 0.0_f64;
            for &slot in slots {
                let Some((j, v)) = row.next() else {
                    return Ok(None);
                };
                if j != self.cols[slot as usize] as usize {
                    return Ok(None);
                }
                vals[slot as usize] = v;
                scale = scale.max(v.modulus());
            }
            if row.next().is_some() {
                return Ok(None);
            }
            if !scale.is_finite() || scale == 0. {
                return Ok(None);
            }
            if thresholds.is_some() {
                scales[i] = scale;
            }
            let s = T::from_real(scale);
            b[i] = b[i] / s;
            for &slot in slots {
                let v = vals[slot as usize] / s;
                if !v.is_finite() {
                    return Ok(None);
                }
                vals[slot as usize] = v;
            }
        }
        let mut count: usize = self.input.len();
        let mut pivots = Vec::with_capacity(n);
        for step in &self.steps {
            let members = &self.members[step.members.clone()];
            let urow = &self.pivot_slots[step.pivot_slots.clone()];
            budget.tick(1 + members.len())?;
            let magnitude = |m: &Member| vals[m.slot as usize].modulus() * scales[m.row as usize];
            let peak = members.iter().map(magnitude).fold(0., f64::max);
            let cutoff = pivot_cutoff(thresholds, peak);
            let chosen = members
                .iter()
                .filter(|m| magnitude(m) >= cutoff && peak > 0.)
                .min_by_key(|m| m.len);
            let Some(chosen) = chosen else {
                return Ok(None);
            };
            if chosen.row != step.row
                || count != step.count
                || fill.limit.is_some_and(|limit| step.peak > limit)
            {
                return Ok(None);
            }
            #[cfg(test)]
            audit::pivot(step.column as usize, step.row as usize, count, budget);
            let pivot = vals[chosen.slot as usize];
            let bp = b[step.row as usize];
            let mut target = step.targets;
            for m in members.iter().filter(|m| m.row != step.row) {
                budget.tick(urow.len())?;
                let factor = vals[m.slot as usize] / pivot;
                count -= 1;
                let i = m.row as usize;
                b[i] -= factor * bp;
                for (&from, &to) in urow.iter().zip(&self.targets[target..target + urow.len()]) {
                    let u = vals[from as usize];
                    let v = vals[to as usize] - factor * u;
                    if !v.is_finite() || v == T::zero() {
                        return Ok(None);
                    }
                    vals[to as usize] = v;
                }
                target += urow.len();
            }
            count += step.fills;
            pivots.push((pivot, bp));
        }
        let mut x = vec![T::zero(); n];
        // Back substitution, the last pivot first.
        for s in (0..n).rev() {
            budget.poll()?;
            let step = &self.steps[s];
            let urow = &self.pivot_slots[step.pivot_slots.clone()];
            let (pivot, y) = pivots[s];
            let tail = urow.iter().fold(y, |a, &slot| {
                a - vals[slot as usize] * x[self.cols[slot as usize] as usize]
            });
            let value = tail / pivot;
            if !value.is_finite() {
                return Ok(None);
            }
            x[step.column as usize] = value;
        }
        #[cfg(test)]
        audit::solution(&x);
        count!("order_hit");
        #[cfg(test)]
        {
            audit::flat_hit();
            audit::hit();
        }
        Ok(Some(x))
    }
}
