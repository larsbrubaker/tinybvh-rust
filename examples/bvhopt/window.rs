#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
verus! {
pub open spec fn fits(count:usize,side:usize,k:usize)->bool{
    0<k<count && k<=side && count as int-k<=side
}
}

// A child can have at most side leaves. The caller has already raised
// the remaining depth to fit a balanced tree over count inputs.
#[cfg_attr(verus_keep_ghost, verus_spec(w =>
    requires count>=2, side>=count-count/2,
    ensures 1<=w.0<=count/2<=w.1<count,
        forall|k:usize| (w.0<=k<=w.1) <==>
            #[trigger] fits(count,side,k),
))]
pub fn window(count: usize, side: usize) -> (usize, usize) {
    let lo = if count > side { count - side } else { 1 };
    let hi = if count - 1 > side { side } else { count - 1 };
    (lo, hi)
}

// Descending proper subsets. A nonzero result and its complement both
// index earlier, nonempty rows of the dynamic programming table.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    requires 0 < current <= set,
    ensures out < current, out & set == out,
        out > 0 ==> 0 < (out ^ set) < set,
        (out & (out ^ set)) == 0, (out | (out ^ set)) == set,
))]
pub fn next_part(set: usize, current: usize) -> usize {
    let lower = current - 1;
    let out = lower & set;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(out<=lower && out & set == out) by(bit_vector)
            requires out==lower&set;
        assert((out>0 ==> 0<(out^set)<set) && (out & (out^set))==0 && (out | (out^set))==set) by(bit_vector)
            requires out<set, out & set == out;
    }
    out
}

// The exact bottom DP has at most 14 references. Once a descending
// partition is smaller than its complement, all remaining rows are too.
#[cfg(verus_keep_ghost)]
verus! {
proof fn remaining_are_mirrors(set:usize,p:usize,q:usize)
    requires set<16384, p & set == p, q & set == q, q<p, p<(set^p),
    ensures q < (set^q),
{
    assert(q < (set^q)) by(bit_vector)
        requires set<16384, p & set == p, q & set == q, q<p, p<(set^p);
}
}

#[test]
fn treelet_partitions() {
    for set in 1usize..(1 << 14) {
        let mut p = next_part(set, set);
        let mut count = 0;
        while p > (p ^ set) {
            assert!(p < set && (p ^ set) > 0 && (p & set) == p);
            count += 1;
            let next = next_part(set, p);
            assert!(next < p);
            p = next;
        }
        assert_eq!(count, (1 << (set.count_ones() - 1)) - 1);
    }
}
