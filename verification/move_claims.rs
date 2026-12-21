use crate::{move_order, partition};
use vstd::prelude::*;
verus! {

fn claim_order(a:u32,b:u32,x:u32,y:u32){
    let lo=partition::move_claim(a,x);
    let hi=partition::move_claim(b,y);
    assert((lo<hi)==(a<b || (a==b && x<y))) by(bit_vector)
        requires lo==(((a as u64)<<32)|(x as u64)),hi==(((b as u64)<<32)|(y as u64));
    assert(lo as u32 == x) by(bit_vector)
        requires lo==(((a as u64)<<32)|(x as u64));
}

// Assumes the optimizer's input ID fits the low word, including in the
// double-precision layout. Gain bits need no floating-point assumptions.
fn claim_round_trip(bits:u32, input:u32, other:u32) {
    let packed = partition::move_claim(bits, input);
    let accepted = move_order::owns(packed, other);
    assert((packed >> 32) == bits as u64 && accepted == (other == input)) by(bit_vector)
        requires packed == (((bits as u64) << 32) | input as u64),
                 accepted == ((packed & 0xffff_ffffu64) == other as u64);
}

fn claim_unique(a:u32, b:u32, x:u32, y:u32) {
    let left = partition::move_claim(a, x);
    let right = partition::move_claim(b, y);
    assert((left == right) == (a == b && x == y)) by(bit_vector)
        requires left == (((a as u64) << 32) | x as u64),
                 right == (((b as u64) << 32) | y as u64);
}

// Both candidates read the same completed reduction. Any shared slot,
// at any pair of positions in the six touched nodes, prevents one of
// the candidates from passing its all-slots check. Cycle removal can
// only shrink the resulting set. This does not prove cycle freedom.
fn shared_slot(claims:&[u64], left:&[usize;6], right:&[usize;6],
               i:usize, j:usize, x:u32, y:u32)
    requires x != y, i < 6, j < 6,
             left[i as int] == right[j as int],
             left[i as int] < claims.len(),
{
    let a = move_order::owns(claims[left[i]], x);
    let b = move_order::owns(claims[right[j]], y);
    assert(!(a && b));
}
}
