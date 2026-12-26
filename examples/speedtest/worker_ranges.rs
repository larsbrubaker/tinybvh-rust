#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// Only complete 10,000-ray batches participate. Reserve one initial batch
// per active worker before opening the remaining queue.
#[cfg_attr(verus_keep_ghost, verus_spec(p =>
    ensures p.0 <= p.1, p.1 <= n, n - p.1 < 10000,
        p.0 % 10000 == 0, p.1 % 10000 == 0,
        p.0 / 10000 <= workers,
        p.0 < p.1 ==> p.0 / 10000 == workers,
        workers > 0 && n >= 10000 ==> p.0 >= 10000,
))]
pub fn ranges(n: usize, workers: usize) -> (usize, usize) {
    let batches = n / 10000;
    let initial = if workers < batches { workers } else { batches };
    (initial * 10000, batches * 10000)
}
