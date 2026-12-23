#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// DEFLATE copies can overlap. The first source byte must already exist.
// After each append, advance both the source and the destination by one.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r.is_some() == (0 < distance <= used && used + length <= limit),
        r.is_some() ==> r.unwrap() + distance == used,
        r.is_some() ==> r.unwrap() + length < used + length <= limit,
))]
pub(super) fn start(used: usize, distance: usize, length: usize, limit: usize) -> Option<usize> {
    if distance == 0 || distance > used || used > limit || length > limit - used {
        return None;
    }
    Some(used - distance)
}

#[cfg(verus_keep_ghost)]
verus! {
    proof fn overlapping_copy(first: usize, used: usize, length: usize, limit: usize, i: usize)
        requires first + length < used + length <= limit, i < length,
        ensures first + i < used + i < limit,
    {}
}
