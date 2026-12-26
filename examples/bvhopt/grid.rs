#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg_attr(verus_keep_ghost, verus_spec(i =>
    requires x < s, y < s, z < s, s as int * s * s <= usize::MAX,
    ensures i == (z as int * s + y) * s + x, i < s as int * s * s,
))]
#[inline]
pub fn offset(x: usize, y: usize, z: usize, s: usize) -> usize {
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(s as int * s <= s as int * s * s) by(nonlinear_arith)
            requires s>0;
        assert(z as int * s + y < s as int * s) by(nonlinear_arith)
            requires z<s, y<s;
        assert((z as int * s + y)*s + x < s as int * s * s) by(nonlinear_arith)
            requires z as int * s + y < s as int * s, x<s;
    }
    (z * s + y) * s + x
}
