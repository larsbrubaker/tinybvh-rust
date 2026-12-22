#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// The C protocol reports the flattened index of the first bad corner.
// Return the length if every corner can be looked up.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r <= ids@.len(),
        forall|j: int| 0 <= j < r ==> ids@[j] < vertices,
        r < ids@.len() ==> ids@[r as int] >= vertices,
))]
pub(super) fn valid_prefix(ids: &[u64], vertices: u64) -> usize {
    let mut i = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            i <= ids@.len(),
            forall|j: int| 0 <= j < i ==> ids@[j] < vertices,
        decreases ids@.len() - i,
    ))]
    while i < ids.len() {
        if ids[i] >= vertices {
            return i;
        }
        i += 1;
    }
    i
}
