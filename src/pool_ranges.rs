// Partition the upstream parallel_for indices 0..n into contiguous worker ranges.
// Assign one extra index to each of the first n % parts workers.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
verus! {
pub open spec fn cut(q: int, r: int, i: int) -> int {
    i * q + if i < r { i } else { r }
}

proof fn increasing(q: int, r: int, i: int, j: int)
    requires q > 0, 0 <= i < j,
    ensures cut(q, r, i) < cut(q, r, j),
{
    assert(i * q < j * q) by(nonlinear_arith)
        requires q > 0, 0 <= i < j;
}

// Existence by induction on the number of workers. The last worker
// takes the suffix starting at the previous prefix's end.
proof fn coverage(q: int, r: int, count: int, x: int)
    requires q > 0, r >= 0, count >= 0, 0 <= x < cut(q, r, count),
    ensures exists |i: int| 0 <= i < count && #[trigger] cut(q, r, i) <= x < cut(q, r, i + 1),
    decreases count,
{
    assert(0 * q == 0) by(nonlinear_arith);
    assert(cut(q, r, 0) == 0);
    assert(count > 0);
    let last = count - 1;
    if x < cut(q, r, last) {
        coverage(q, r, last, x);
    } else {
        assert(0 <= last < count && cut(q, r, last) <= x < cut(q, r, last + 1));
    }
}

// Every earlier worker finishes before any later worker starts.
proof fn disjoint(q: int, r: int, i: int, j: int)
    requires q > 0, 0 <= i < j,
    ensures cut(q, r, i + 1) <= cut(q, r, j),
{
    if i + 1 < j { increasing(q, r, i + 1, j); }
}
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    requires 0 < parts <= n, part < parts,
    ensures
        out.start == cut(n as int / parts as int, n as int % parts as int, part as int),
        out.end == cut(n as int / parts as int, n as int % parts as int, part + 1),
        out.start < out.end <= n,
        part == 0 ==> out.start == 0,
        part + 1 == parts ==> out.end == n,
        out.end - out.start == n as int / parts as int
            + if part < n as int % parts as int { 1int } else { 0int },
))]
pub(crate) fn range(n: u32, parts: u32, part: u32) -> std::ops::Range<u32> {
    let q = n / parts;
    let r = n % parts;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(q > 0 && r < parts && parts * q + r == n) by(nonlinear_arith)
            requires 0 < parts <= n, q == n as int / parts as int, r == n as int % parts as int;
        assert(0 * q == 0) by(nonlinear_arith);
        assert(cut(q as int, r as int, parts as int) == n);
        increasing(q as int, r as int, part as int, parts as int);
        assert((part + 1) * q == part * q + q) by(nonlinear_arith);
        if part + 1 < parts {
            increasing(q as int, r as int, part + 1, parts as int);
        }
    }
    let start = part * q + if part < r { part } else { r };
    let extra: u32 = if part < r { 1 } else { 0 };
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(start == cut(q as int, r as int, part as int));
        assert(start + q + extra == cut(q as int, r as int, part + 1));
        assert(start + q + extra <= n);
    }
    let end = start + q + extra;
    start..end
}

#[test]
fn balanced_ranges_cover_parallel_for_in_order() {
    for n in 1..=64 {
        for parts in 1..=n {
            let mut cursor = 0;
            for part in 0..parts {
                let span = range(n, parts, part);
                assert_eq!(span.start, cursor);
                assert_eq!(span.end - cursor, n / parts + u32::from(part < n % parts));
                cursor = span.end;
            }
            assert_eq!(cursor, n);
        }
    }
    let max = u32::MAX;
    assert_eq!(range(max, 1, 0), 0..max);
    assert_eq!(range(max, 2, 0), 0..(1 << 31));
    assert_eq!(range(max, 2, 1), (1 << 31)..max);
    assert_eq!(range(max, max, max - 1), max - 1..max);
}
