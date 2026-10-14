//! A first-fit range allocator for sub-allocating one big GPU buffer.
//!
//! Chunk meshes live in a single pooled storage buffer so all chunks share one
//! bind group (and, in Phase 6, one multi-draw-indirect call). This tracks
//! which ranges of that pool are free. Pure bookkeeping; units are whatever
//! the caller chooses (quads for the chunk pool).

use std::ops::Range;

#[derive(Debug)]
pub struct RangeAllocator {
    capacity: u32,
    /// Free ranges: sorted by start, non-overlapping, never adjacent (always
    /// coalesced), never empty.
    free: Vec<Range<u32>>,
    used: u32,
}

impl RangeAllocator {
    pub fn new(capacity: u32) -> Self {
        Self {
            capacity,
            free: (capacity > 0).then_some(0..capacity).into_iter().collect(),
            used: 0,
        }
    }

    /// First-fit allocation of `len` units. `None` if no free range is big
    /// enough (the caller grows the pool and retries).
    pub fn alloc(&mut self, len: u32) -> Option<Range<u32>> {
        debug_assert!(len > 0);
        let i = self.free.iter().position(|r| r.len() as u32 >= len)?;
        let r = &mut self.free[i];
        let out = r.start..r.start + len;
        r.start += len;
        if r.start == r.end {
            self.free.remove(i);
        }
        self.used += len;
        Some(out)
    }

    /// Returns a range to the pool, merging it with adjacent free ranges.
    pub fn free(&mut self, r: Range<u32>) {
        if r.is_empty() {
            return;
        }
        debug_assert!(r.end <= self.capacity);
        let i = self.free.partition_point(|f| f.start < r.start);
        debug_assert!(i == 0 || self.free[i - 1].end <= r.start, "double free");
        debug_assert!(
            i == self.free.len() || r.end <= self.free[i].start,
            "double free"
        );
        self.used -= r.len() as u32;

        let merge_left = i > 0 && self.free[i - 1].end == r.start;
        let merge_right = i < self.free.len() && self.free[i].start == r.end;
        match (merge_left, merge_right) {
            (true, true) => {
                self.free[i - 1].end = self.free[i].end;
                self.free.remove(i);
            }
            (true, false) => self.free[i - 1].end = r.end,
            (false, true) => self.free[i].start = r.start,
            (false, false) => self.free.insert(i, r),
        }
    }

    /// Extends the pool; the new space joins (or becomes) the tail free range.
    pub fn grow(&mut self, new_capacity: u32) {
        assert!(new_capacity >= self.capacity);
        if new_capacity == self.capacity {
            return;
        }
        let old = self.capacity;
        self.capacity = new_capacity;
        match self.free.last_mut() {
            Some(last) if last.end == old => last.end = new_capacity,
            _ => self.free.push(old..new_capacity),
        }
    }

    pub fn used(&self) -> u32 {
        self.used
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::noise::hash32;

    #[test]
    fn first_fit() {
        let mut a = RangeAllocator::new(100);
        let x = a.alloc(10).unwrap();
        let y = a.alloc(20).unwrap();
        assert_eq!((x.clone(), y.clone()), (0..10, 10..30));
        a.free(x);
        // Fits in the hole at the start.
        assert_eq!(a.alloc(5).unwrap(), 0..5);
        // Doesn't fit in the remaining 5-unit hole, goes after y.
        assert_eq!(a.alloc(6).unwrap(), 30..36);
        assert_eq!(a.used(), 5 + 20 + 6);
    }

    #[test]
    fn free_coalesces() {
        let mut a = RangeAllocator::new(30);
        let r: Vec<_> = (0..3).map(|_| a.alloc(10).unwrap()).collect();
        assert!(a.alloc(1).is_none(), "full");
        a.free(r[0].clone());
        a.free(r[2].clone());
        assert_eq!(a.free.len(), 2);
        a.free(r[1].clone()); // merges with both neighbours
        assert_eq!(a.free, vec![0..30]);
        assert_eq!(a.used(), 0);

        let mut b = RangeAllocator::new(30);
        let r: Vec<_> = (0..3).map(|_| b.alloc(10).unwrap()).collect();
        b.free(r[0].clone());
        b.free(r[1].clone()); // merges left
        assert_eq!(b.free, vec![0..20]);
        b.free(r[2].clone());
        assert_eq!(b.free, vec![0..30]);

        let mut c = RangeAllocator::new(30);
        let r: Vec<_> = (0..3).map(|_| c.alloc(10).unwrap()).collect();
        c.free(r[2].clone());
        c.free(r[1].clone()); // merges right
        assert_eq!(c.free, vec![10..30]);
    }

    #[test]
    fn grow_makes_room() {
        let mut a = RangeAllocator::new(10);
        a.alloc(8).unwrap();
        assert!(a.alloc(5).is_none());
        a.grow(20);
        assert_eq!(a.alloc(5).unwrap(), 8..13);
        let mut full = RangeAllocator::new(4);
        full.alloc(4).unwrap();
        full.grow(8);
        assert_eq!(full.alloc(4).unwrap(), 4..8);
    }

    #[test]
    fn fuzz_never_overlaps() {
        let mut a = RangeAllocator::new(1000);
        let mut live: Vec<Range<u32>> = Vec::new();
        for i in 0..5000 {
            let h = hash32(i, 0, 99);
            if !h.is_multiple_of(3) || live.is_empty() {
                if let Some(r) = a.alloc(1 + h % 50) {
                    live.push(r);
                }
            } else {
                let r = live.swap_remove((h as usize / 3) % live.len());
                a.free(r);
            }
            assert_eq!(a.used(), live.iter().map(|r| r.len() as u32).sum::<u32>());
        }
        live.sort_by_key(|r| r.start);
        for w in live.windows(2) {
            assert!(w[0].end <= w[1].start, "{w:?}");
        }
        for f in &a.free {
            assert!(live.iter().all(|r| r.end <= f.start || f.end <= r.start));
        }
    }
}
