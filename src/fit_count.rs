#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// A zero child count denotes a resolved interior node. Only two leaves
// can collapse. Both positive counts fit the original primitive span.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    requires left + right <= u64::MAX,
    ensures result == if left != 0 && right != 0 && left + right <= limit {
        left + right
    } else { 0 },
))]
pub(crate) fn merged_count(left: u64, right: u64, limit: u64) -> u64 {
    if left != 0 && right != 0 && left + right <= limit {
        left + right
    } else {
        0
    }
}
