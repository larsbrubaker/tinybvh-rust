#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// TimeInterleaved visits all eight configurations once per pass. k is
// the position in this pass, not the index of the result slot.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r.0 < 8, r.1 < 2, r.0 == (k as int + pass as int) % 8,
        r.1 == pass as int % 2,
))]
pub fn turn(k: usize, pass: usize) -> (usize, usize) {
    ((k % 8 + pass % 8) % 8, pass % 2)
}

// The original uses a fixed stride of four. Rust stores only the groups
// retained by the minimum-ray check.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires tree < 8, groups <= 4, bucket < groups,
    ensures r == tree as int * groups as int + bucket as int,
        r < 8 * groups as int,
        r / groups == tree, r % groups == bucket,
))]
pub fn slot(tree: usize, groups: usize, bucket: usize) -> usize {
    #[cfg(verus_keep_ghost)]
    proof! {
        let t = tree as int;
        let g = groups as int;
        let b = bucket as int;
        let index = t * g + b;
        assert(index < 8 * g && index / g == t && index % g == b) by {
            if g == 1 {} else if g == 2 {} else if g == 3 {} else { assert(g == 4); }
        }
    }
    tree * groups + bucket
}
