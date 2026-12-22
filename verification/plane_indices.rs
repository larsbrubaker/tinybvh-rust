use crate::plane_sides::sweep;
use vstd::prelude::*;

verus! {

// The two writes use distinct slots and both predecessors are available
// from the previous step, including the seed pair at step zero.
fn sweep_step(j: usize)
    requires 0 < j < 7,
{
    let (l,r) = sweep(j);
    let (previous_l,previous_r) = sweep(j - 1);
    assert(l != r);
    assert(l - 2 == previous_l && r + 2 == previous_r);
    assert(0 < 7 - j < 7);
}

// Each candidate reads precisely the prefix through bin p and the suffix
// from bin p + 1. There are no uninitialized score slots.
fn score_pair(p: usize)
    requires p < 7,
{
    let (left,_) = sweep(p);
    let (_,right) = sweep(6 - p);
    let i = 2 * p;
    assert(i == left && i + 1 == right);
    assert(i + 1 < 14);
    assert(7 - (6 - p) == p + 1);
}
}
