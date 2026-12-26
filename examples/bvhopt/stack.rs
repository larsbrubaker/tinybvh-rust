#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r.is_some() == (depth < capacity),
        r.is_some() ==> r.unwrap() as int == depth as int + 1 && r.unwrap() <= capacity,
))]
pub fn push_depth(depth: usize, capacity: usize) -> Option<usize> {
    if depth < capacity {
        Some(depth + 1)
    } else {
        None
    }
}
