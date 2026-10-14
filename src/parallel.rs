//! Minimal data parallelism on scoped threads.
//!
//! Used for the one-off bulk work at startup (world generation and the first
//! meshing pass). Phase 3 replaces this with a persistent, prioritised worker
//! pool for streaming; this module deliberately stays tiny until then.

use std::thread;

/// Maps `f` over `items` on all available cores and returns results in input
/// order.
///
/// The slice is split into one contiguous block per thread, which keeps
/// neighbouring chunks on the same thread (better cache behaviour) and needs no
/// synchronisation beyond the final join.
pub fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = thread_count();
    if items.len() < 2 || threads == 1 {
        return items.iter().map(f).collect();
    }
    let block = items.len().div_ceil(threads);
    let f = &f;
    thread::scope(|s| {
        let handles: Vec<_> = items
            .chunks(block)
            .map(|part| s.spawn(move || part.iter().map(f).collect::<Vec<R>>()))
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("par_map worker panicked"))
            .collect()
    })
}

/// Number of worker threads [`par_map`] uses.
pub fn thread_count() -> usize {
    thread::available_parallelism().map_or(1, |n| n.get())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_order() {
        for n in [0usize, 1, 1000] {
            let input: Vec<usize> = (0..n).collect();
            let out = par_map(&input, |&i| i * 3);
            assert_eq!(out, input.iter().map(|i| i * 3).collect::<Vec<_>>());
        }
    }
}
