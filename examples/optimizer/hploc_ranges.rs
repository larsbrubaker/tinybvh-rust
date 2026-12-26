#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r.is_some() == (first as int + len <= total && used as int + len <= total),
        r.is_some() ==> r.unwrap() as int == first as int + len,
))]
pub fn leaf_end(first: u32, len: u32, used: u32, total: u32) -> Option<u32> {
    if len > total || first > total - len || used > total - len {
        None
    } else {
        Some(first + len)
    }
}
