use crate::block_offsets::emission_end;
use vstd::prelude::*;

verus! {

// Each leaf starts at the end of the preceding prefix. The final leaf
// therefore ends exactly at the checked span boundary, even at 2^29.
fn leaf_interval(base:u32, node:u32, stride:u32, leaves:u32, lane:u32, capacity:usize)
    requires 1 <= node <= 7, 1 <= stride <= 5, lane < leaves <= 8,
{
    let end = emission_end(base,node,stride,leaves);
    if let Some(stop) = end {
        if stop as usize <= capacity {
            assert(stride * lane <= stride * leaves) by(nonlinear_arith)
                requires lane < leaves, stride > 0;
            assert(stride * (lane+1) <= stride * leaves) by(nonlinear_arith)
                requires lane < leaves, stride > 0;
            let start = emission_end(base,node,stride,lane).unwrap();
            let next = emission_end(base,node,stride,lane+1).unwrap();
            assert(stride * (lane+1) == stride * lane + stride) by(nonlinear_arith);
            assert(base + node <= start < next <= stop <= capacity);
            assert(next == start + stride);
            assert(start <= 0x1fffffff);
            assert(lane + 1 == leaves ==> next == stop);
        }
    }
}

// Tri4 emission writes the vertex and both edges by coordinate, then
// the four primitive IDs. Independent slots can be written in any order.
fn distinct_words(row:usize, lane:usize, other:usize, slot:usize, size:usize)
    requires row < 10, other < 10, lane < 4, slot < 4,
        row != other || lane != slot, size == 4 || size == 8,
{
    let a = crate::block_offsets::tri4_offset(row,lane,size);
    let b = crate::block_offsets::tri4_offset(other,slot,size);
    if size == 4 {
        assert(a + size <= b || b + size <= a);
        assert(a + size <= 160 && b + size <= 160);
    } else {
        assert(a + size <= b || b + size <= a);
        assert(a + size <= 320 && b + size <= 320);
    }
}

// Every active byte has a corresponding coordinate or ID store, and
// every padded lane reads exactly the final occupied primitive's slot.
fn covered_byte(byte:usize, size:usize, first:usize, count:usize)
    requires size == 4 || size == 8, byte < 40 * size,
        1 <= count <= 4, first + count <= usize::MAX,
{
    let word = byte / size;
    let row = word / 4;
    let lane = word % 4;
    if size == 4 { assert(word < 40); } else { assert(word < 40); }
    let offset = crate::block_offsets::tri4_offset(row,lane,size);
    if size == 4 { assert(offset <= byte < offset + 4); }
    else { assert(offset <= byte < offset + 8); }
    if row != 9 {
        let k = row % 3;
        assert(k < 3 && (row == k || row == 3+k || row == 6+k));
    }
    let src = crate::partition::leaf_slot(first,count,lane);
    let occupied = if lane < count { lane } else { count-1 };
    let original = crate::partition::leaf_slot(first,count,occupied);
    assert(src == original && src < first + count);
}
}
