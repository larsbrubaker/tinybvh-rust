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

// Each worker encounters parent IDs in descending order. Adding the slice
// base preserves that order and leaves previously deferred IDs unchanged.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires
        base + local <= usize::MAX,
        forall|i:int| 0 <= i < old(ids)@.len() ==> old(ids)@[i] > base + local,
        forall|i:int,j:int| 0 <= i < j < old(ids)@.len() ==> old(ids)@[i] > old(ids)@[j],
    ensures
        final(ids)@ == old(ids)@.push((base + local) as usize),
        forall|i:int| 0 <= i < final(ids)@.len() ==> final(ids)@[i] >= base + local,
        forall|i:int,j:int| 0 <= i < j < final(ids)@.len() ==> final(ids)@[i] > final(ids)@[j],
))]
pub(crate) fn wide_defer(ids: &mut Vec<usize>, base: usize, local: usize) {
    ids.push(base + local);
}

// A leaf spans reference slots. Its IDs address the original mesh, and
// can repeat even within the same span. Post-pass holes lie outside it.
#[cfg_attr(verus_keep_ghost, verus_spec(span =>
    requires first + count <= ids.len(),
    ensures span@ == ids@.subrange(first as int, first + count),
))]
#[inline]
pub(crate) fn leaf_ids<T>(ids: &[T], first: usize, count: usize) -> &[T] {
    ids.split_at(first).1.split_at(count).0
}

// Translate a global sibling span into the worker's child row. No slot
// can alias another band's row, even if the intervening bands are empty.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r.is_some() == (base <= first && first + count <= base + len),
        r.is_some() ==> (
            base + r.unwrap().0 == first &&
            r.unwrap().0 + count == r.unwrap().1 &&
            r.unwrap().1 <= len
        ),
))]
pub(crate) fn band_children(
    base: usize,
    len: usize,
    first: usize,
    count: usize,
) -> Option<(usize, usize)> {
    let start = first.checked_sub(base)?;
    let end = crate::decode_order::child_range(start, count, len)?;
    Some((start, end))
}
