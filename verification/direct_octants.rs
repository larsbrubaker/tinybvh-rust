use crate::octant_sort::{index,permutation_lane};
use vstd::prelude::*;

verus! {

// All triples select different two-bit fields of the same permutation word.
fn distinct_fields(x:bool,y:bool,z:bool,a:bool,b:bool,c:bool)
    requires x != a || y != b || z != c,
{
    let i = index(x,y,z);
    let j = index(a,b,c);
    assert(i != j);
    assert(2*i+1 < 16 && 2*j+1 < 16);
    assert(2*i+1 < 2*j || 2*j+1 < 2*i);
}

// A sign triple always selects the lane EmitNode stored at that octant.
// The nonselected fields are unconstrained.
fn read_emitted_lane(x:bool,y:bool,z:bool,word:u32,lane:u32)
    requires lane < 4,
{
    let oct = index(x,y,z);
    let shift = 2usize * oct;
    let packed = (word & !(3u32 << shift)) | (lane << shift);
    let chosen = permutation_lane(packed,oct);
    assert(((packed >> shift) & 3u32) == lane) by(bit_vector)
        requires shift <= 14, lane < 4,
            packed == ((word & !(3u32 << shift)) | (lane << shift));
    assert(chosen == lane);
}
}
