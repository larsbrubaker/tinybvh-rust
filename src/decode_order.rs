#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// MBVH::DecodeEmit writes child slots [first, first + count). An empty
// span may begin at the end of the buffer but never beyond it.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r.is_some() == (first + count <= capacity),
        r.is_some() ==> r.unwrap() == first + count,
))]
pub(crate) fn child_range(first: usize, count: usize, capacity: usize) -> Option<usize> {
    let end = first.checked_add(count)?;
    if end <= capacity {
        Some(end)
    } else {
        None
    }
}

// MBVH::ASLEAF is separate from USED and CONTIG.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r == ((flags & 4u8) != 0),
))]
pub(crate) fn as_leaf(flags: u8) -> bool {
    flags & 4 != 0
}
