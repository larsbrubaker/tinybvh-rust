#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// In an eight-bin sweep the left prefix ends at plane j. The matching
// right suffix starts after plane 6-j, at bin 7-j.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires j < 7,
    ensures
        r.0 == 2 * j,
        r.1 == 2 * (6 - j) + 1,
        r.0 < 14, r.1 < 14,
        j > 0 ==> 2 <= r.0 && r.1 + 2 < 14,
))]
pub(crate) fn sweep(j: usize) -> (usize, usize) {
    let left = 2 * j;
    (left, 13 - left)
}
