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

// Rust's float-to-u32 conversion has already saturated negative values
// to zero. The last bin includes every value above seven.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r < 8,
        r == if raw < 8 { raw as int } else { 7int },
))]
pub(crate) fn bin_index(raw: u32) -> usize {
    if raw < 8 {
        raw as usize
    } else {
        7
    }
}

// There are seven candidate planes. Above the last plane the classification
// is always right, so partitioning can skip the histogram's upper clamp.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires plane < 7,
    ensures r == ((if raw < 8 { raw as int } else { 7int }) <= plane),
))]
pub(crate) fn on_left(raw: u32, plane: usize) -> bool {
    raw as usize <= plane
}
