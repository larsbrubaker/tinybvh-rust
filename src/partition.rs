#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// Both children must be nonempty and exactly cover the parent's index range.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires first <= mid, mid <= end,
    ensures
        r.is_some() == (first < mid && mid < end),
        r.is_some() ==> (first + r.unwrap().0 == mid &&
            mid + r.unwrap().1 == end && r.unwrap().0 > 0 && r.unwrap().1 > 0),
))]
pub(crate) fn split_counts(first: u32, mid: u32, end: u32) -> Option<(u32, u32)> {
    if first < mid && mid < end {
        Some((mid - first, end - mid))
    } else {
        None
    }
}
