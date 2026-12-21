use crate::decode_order::{as_leaf, child_range};
use vstd::prelude::*;
verus! {

// With any representable capacity, a successful check means each
// addition in DecodeEmit is representable and indexes the output.
fn child_index(first:usize, count:usize, capacity:usize, j:usize)
    requires j < count,
{
    if let Some(end) = child_range(first, count, capacity) {
        let child = first + j;
        assert(first <= child < end <= capacity);
    }
}

// DecodeCount puts each span immediately after its predecessor.
// This also covers intervening empty ranges and spans at capacity.
fn adjacent_ranges(first:usize, left:usize, right:usize, capacity:usize, i:usize, j:usize) {
    if let Some(next) = child_range(first, left, capacity) {
        if let Some(end) = child_range(next, right, capacity) {
            assert(end == first + left + right);
            if i < left && j < right {
                let a = first + i;
                let b = next + j;
                assert(a < next <= b < end <= capacity);
            }
        }
    }
}

// Altering any subset of the seven unrelated bits leaves ASLEAF intact.
fn leaf_mask(flags:u8, changes:u8) {
    let before = as_leaf(flags);
    let after = as_leaf(flags ^ (changes & 0xfbu8));
    assert(before == after && before == (((flags >> 2) & 1u8) == 1u8)) by(bit_vector)
        requires before == ((flags & 4u8) != 0),
                 after == (((flags ^ (changes & 0xfbu8)) & 4u8) != 0);
}
}
