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
}
