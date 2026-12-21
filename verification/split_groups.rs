use crate::partition::{balanced_cut, right_span};
use vstd::prelude::*;

verus! {

// Use mathematical addition for the C++ ceiling. This comparison to
// the header assumes its unsigned numerator did not wrap.
proof fn group_count(n:int, limit:int)
    requires 0 < limit < n,
    ensures (n + limit - 1) / limit == (n - 1) / limit + 1,
{
    assert((n + limit - 1) / limit == (n - 1) / limit + 1)
        by(nonlinear_arith) requires 0 < limit < n;
}

// Both children contain fewer primitives than their parent. Only the
// right child may contain the final partial group.
fn check_split(first:u64, total:u64, limit:u64)
    requires 0 < limit < total, first + total <= u64::MAX,
{
    let cut = balanced_cut(total,limit);
    let (start,len) = right_span(first,total,cut);
    assert(first < start < first + total);
    assert(0 < cut < total && 0 < len < total);
    assert(start + len == first + total);
    proof {
        let n = total as int;
        let k = limit as int;
        group_count(n,k);
        let groups = (n+k-1)/k;
        let left = groups/2;
        let right = groups-left;
        assert(cut == left*k);
        vstd::arithmetic::div_mod::lemma_mod_multiples_basic(left,k);
        assert(cut % limit == 0);
        assert(groups >= 2) by(nonlinear_arith)
            requires k > 0, n > k, groups == (n+k-1)/k;
        assert(left <= right <= left + 1);
        assert(0 < left < groups && 0 < right < groups);
        assert((right-1)*k < len <= right*k) by(nonlinear_arith)
            requires k > 0, n > k, groups == (n+k-1)/k, right == groups-left,
                     len == n-left*k;
        assert(first + total <= u32::MAX ==> start <= u32::MAX && len <= u32::MAX && cut <= u32::MAX);
    }
}
}
