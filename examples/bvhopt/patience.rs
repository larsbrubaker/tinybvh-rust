//! A failed gated round counts against patience before another seed is tried.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires stale < u32::MAX,
    ensures r.0 == stale + 1, r.1 <==> stale < patience,
))]
pub fn reject(stale: u32, patience: u32) -> (u32, bool) {
    let next = stale + 1;
    (next, next <= patience)
}

// An odd multiplier and odd increment flip the low bit, including at wrap.
// A retry therefore always starts with a different seed.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r != seed, r & 1 != seed & 1,
))]
pub fn retry_seed(seed: u32) -> u32 {
    let r = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(r & 1 != seed & 1) by(bit_vector)
            requires r==seed.wrapping_mul(1664525).wrapping_add(1013904223);
    }
    r
}
