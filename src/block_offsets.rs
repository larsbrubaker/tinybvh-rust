#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// Both sizing passes reject an unrepresentable block count before emission.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires cursor + blocks <= u32::MAX,
    ensures r == cursor + blocks,
))]
pub(crate) fn advance(cursor: u32, blocks: u32) -> u32 {
    cursor.checked_add(blocks).expect("block count exceeds u32")
}

// Once the containing span has been checked, add a relative offset within it.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires base + relative <= u32::MAX,
    ensures r == base + relative,
))]
pub(crate) fn relocate(base: u32, relative: u32) -> u32 {
    base + relative
}

// Closing a subtree measures its length. Walking backwards subtracts the
// same length from its exclusive end to recover its starting position.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires amount <= end,
    ensures r + amount == end,
))]
pub(crate) fn subtract(end: u32, amount: u32) -> u32 {
    end - amount
}

// Nine coordinate rows followed by one primitive index row. Every
// four-lane row fits inside a single cache line at either precision.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires row < 10, slot < 4, size == 4 || size == 8,
    ensures
        r == (row * 4 + slot) * size,
        r + size <= 40 * size,
        r % 64 + size <= 64,
))]
#[inline(always)]
pub(crate) fn tri4_offset(row: usize, slot: usize, size: usize) -> usize {
    (row * 4 + slot) * size
}

// Replace child counts with first-child offsets. Every successful range
// ends exactly where the next starts, including zero-width leaf ranges.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        final(counts)@.len() == old(counts)@.len(),
        r.is_some() ==> (if final(counts)@.len() == 0 {r.unwrap() == base}
            else {final(counts)@[0] == base}),
        r.is_some() ==> forall |j:int| 0 <= j < final(counts)@.len() ==>
            #[trigger] final(counts)@[j] + old(counts)@[j] ==
                (if j+1 == final(counts)@.len() {r.unwrap()} else {final(counts)@[j+1]}),
))]
pub(crate) fn wide_offsets(counts: &mut [usize], base: usize) -> Option<usize> {
    let mut next = base;
    let mut i = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            i <= counts@.len(),
            counts@.len() == old(counts)@.len(),
            if i == 0 { next == base } else { counts@[0] == base },
            forall |j:int| i <= j < counts@.len() ==> #[trigger] counts@[j] == old(counts)@[j],
            forall |j:int| 0 <= j < i ==> #[trigger] counts@[j] + old(counts)@[j] ==
                (if j+1 == i {next} else {counts@[j+1]}),
        decreases counts@.len() - i,
    ))]
    while i < counts.len() {
        let end = next.checked_add(counts[i])?;
        counts[i] = next;
        next = end;
        i += 1;
    }
    Some(next)
}

// Exclusive end of one CPU interior node and its consecutive Tri4 leaves.
// A child address has 29 offset bits. Only the exclusive end may reach 2^29.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires 1 <= node <= 7, 1 <= stride <= 5, count <= 8,
    ensures
        r.is_some() == (base + node + stride * count <= 536870912),
        r.is_some() ==> r.unwrap() == base + node + stride * count,
))]
#[inline]
pub(crate) fn emission_end(base: u32, node: u32, stride: u32, count: u32) -> Option<u32> {
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(stride * count <= 40) by(nonlinear_arith)
            requires stride <= 5, count <= 8;
    }
    let length = node + stride * count;
    if base <= 536870912 - length {
        Some(base + length)
    } else {
        None
    }
}
