#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// Parent links can point in either direction after verbose reinsertion.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r.is_some() == (base <= parent < base + len),
        r.is_some() ==> (r.unwrap() < len && base + r.unwrap() == parent),
))]
#[inline]
pub(crate) fn verbose_parent(base: usize, parent: usize, len: usize) -> Option<usize> {
    if parent >= base && parent - base < len {
        Some(parent - base)
    } else {
        None
    }
}

// Exactly two reports per interior node in a connected binary tree.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures *final(seen), r == *old(seen),
))]
#[inline]
pub(crate) fn ready(seen: &mut bool) -> bool {
    let previous = *seen;
    *seen = true;
    previous
}
