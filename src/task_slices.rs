// BVHBase::SliceStart. EPO and Optimize partition their sums by these
// boundaries, so changing the rounding rule can change the result bits.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
verus! {
pub open spec fn cut(n: int, s: int, slices: int) -> int {
    n * s / slices
}

// Equal cuts are legal when there are more slices than primitives.
proof fn ordered(n: int, i: int, j: int, slices: int)
    requires n >= 0, 0 <= i <= j <= slices, slices > 0,
    ensures cut(n, i, slices) <= cut(n, j, slices),
{
    assert(n * i <= n * j) by(nonlinear_arith)
        requires n >= 0, 0 <= i <= j;
    vstd::arithmetic::div_mod::lemma_div_is_ordered(n * i, n * j, slices);
}

// Every item in the prefix ending at boundary k has a slice. Monotone
// boundaries make those half-open slices disjoint, including empty ones.
proof fn covers_prefix(n: int, slices: int, k: int, x: int)
    requires n >= 0, slices > 0, 0 <= k <= slices, 0 <= x < cut(n, k, slices),
    ensures exists |i: int| 0 <= i < k &&
        #[trigger] cut(n, i, slices) <= x < cut(n, i + 1, slices),
    decreases k,
{
    endpoints(n, slices);
    assert(k > 0);
    let last = k - 1;
    if x < cut(n, last, slices) {
        covers_prefix(n, slices, last, x);
    } else {
        assert(0 <= last < k && cut(n, last, slices) <= x < cut(n, last + 1, slices));
    }
}

proof fn endpoints(n: int, slices: int)
    requires n >= 0, slices > 0,
    ensures cut(n, 0, slices) == 0, cut(n, slices, slices) == n,
{
    assert(n * 0 / slices == 0 && n * slices / slices == n) by(nonlinear_arith)
        requires n >= 0, slices > 0;
}
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    requires 0 < slices <= 256, s <= slices, n <= u64::MAX as int / 256,
    ensures
        out == cut(n as int, s as int, slices as int),
        out <= n,
        s == 0 ==> out == 0,
        s == slices ==> out == n,
))]
pub(crate) fn slice_start(n: usize, s: usize, slices: usize) -> usize {
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(0 <= n * s <= u64::MAX) by(nonlinear_arith)
            requires n <= u64::MAX as int / 256, s <= 256;
        endpoints(n as int, slices as int);
        ordered(n as int, 0, s as int, slices as int);
        ordered(n as int, s as int, slices as int, slices as int);
    }
    let product = (n as u64).wrapping_mul(s as u64);
    (product / slices as u64) as usize
}

#[test]
fn metric_boundaries() {
    for n in [
        0,
        1,
        5,
        255,
        256,
        257,
        8191,
        8192,
        8193,
        (u64::MAX / 256) as usize,
    ] {
        for slices in 1..=256 {
            let mut previous = 0;
            for s in 0..=slices {
                let start = slice_start(n, s, slices);
                assert_eq!(start as u128, n as u128 * s as u128 / slices as u128);
                assert!(previous <= start && start <= n);
                previous = start;
            }
            assert_eq!(previous, n);
        }
    }
    #[cfg(target_pointer_width = "64")]
    assert_eq!(slice_start(usize::MAX, 2, 2), usize::MAX / 2);
}
