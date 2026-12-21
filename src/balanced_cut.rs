#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// SplitLeafs assigns half the groups to the left child. Count groups
// from the last primitive so the ceiling works even at u64::MAX.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires 0 < limit < total,
    ensures 0 < r < total,
        r == (((total - 1) / (limit as int) + 1) / 2) * limit,
))]
pub(crate) fn balanced_cut(total: u64, limit: u64) -> u64 {
    let groups = (total - 1) / limit + 1;
    let left = groups / 2;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(2 <= groups <= total) by(nonlinear_arith)
            requires 0 < limit < total, groups == (total - 1) / (limit as int) + 1;
        assert(0 < left < groups);
        assert(0 < left * limit < total) by(nonlinear_arith)
            requires 0 < left < groups, groups == (total - 1) / (limit as int) + 1, 0 < limit < total;
    }
    left * limit
}

// Compute the second leaf's primitive span in the original permutation.
#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    requires 0 < left < total, first + total <= u64::MAX,
    ensures r.0 == first + left,
            r.0 + r.1 == first + total,
            0 < r.1 < total,
))]
pub(crate) fn right_span(first: u64, total: u64, left: u64) -> (u64, u64) {
    (first + left, total - left)
}
