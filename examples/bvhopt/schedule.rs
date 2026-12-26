#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// TimeInterleaved visits all eight configurations once per pass. k is
// the position in this pass, not the index of the result slot.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r.0 < 8, r.1 < 2, r.0 == (k as int + pass as int) % 8,
        r.1 == pass as int % 2,
))]
pub fn turn(k: usize, pass: usize) -> (usize, usize) {
    ((k % 8 + pass % 8) % 8, pass % 2)
}
