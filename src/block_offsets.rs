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
