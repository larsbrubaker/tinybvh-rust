#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r.is_some() <==> removed <= used && used as int - removed as int + added as int <= limit,
        r.is_some() ==> r.unwrap() as int == used as int - removed as int + added as int,
))]
pub fn replace_count(used: usize, removed: usize, added: usize, limit: usize) -> Option<usize> {
    if removed > used || added > limit {
        return None;
    }
    let remaining = used - removed;
    if remaining > limit - added {
        None
    } else {
        Some(remaining + added)
    }
}
