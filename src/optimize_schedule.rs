#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// BVHBase::TaskCount uses PoolAvailable, independent of the physical CPU
// count. Even one worker must preserve these partial sums for convergence.
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures
        1 <= result.0 <= 256,
        result.0 == if threads == 1 || n / 8192 < 2 { 1 }
            else if n / 8192 > 256 { 256 }
            else { n / 8192 },
        (result.0 > 1) == (threads != 1 && n >= 16384),
        (result.0 == 256) == (threads != 1 && n >= 2097152),
        n > 0 ==> result.0 <= n,
        result.1 == if available < result.0 { available } else { result.0 },
        available > 0 ==> 1 <= result.1 <= result.0,
))]
pub(crate) fn schedule(n: usize, threads: usize, available: usize) -> (usize, usize) {
    let slices = if threads == 1 {
        1
    } else {
        (n / 8192).clamp(1, 256)
    };
    (slices, available.min(slices))
}

#[cfg(verus_keep_ghost)]
verus! {
use crate::task_slices::{cut, slice_start};

// Each SliceStart interval owns either floor(n / p) entries or one more.
// With at least p entries the half-open intervals are strictly nonempty.
proof fn balanced(n: int, p: int, i: int)
    requires 0 < p <= n, 0 <= i < p,
    ensures
        1 <= n / p <= cut(n, i+1, p) - cut(n, i, p) <= n / p + 1,
{
    let a = cut(n,i,p);
    let b = cut(n,i+1,p);
    let q = n / p;
    assert(1 <= q && q*p <= n < (q+1)*p) by(nonlinear_arith)
        requires 0 < p <= n, q == n / p;
    assert(a*p <= n*i < (a+1)*p) by(nonlinear_arith)
        requires p > 0, a == n*i / p;
    assert(b*p <= n*(i+1) < (b+1)*p) by(nonlinear_arith)
        requires p > 0, b == n*(i+1) / p;
    assert(q <= b-a <= q+1) by(nonlinear_arith)
        requires p > 0, q*p <= n < (q+1)*p,
            a*p <= n*i < (a+1)*p, b*p <= n*(i+1) < (b+1)*p;
}

// The two nested partitions use identical cuts at adjacent boundaries.
// Every input belongs to a unique slice and every slice to a unique worker.
proof fn owner(n: int, p: int, end: int, x: int) -> (i: int)
    requires 0 < p <= n, 0 < end <= p, 0 <= x < cut(n,end,p),
    ensures
        0 <= i < end,
        cut(n,i,p) <= x < cut(n,i+1,p),
    decreases end,
{
    let last = end - 1;
    balanced(n,p,last);
    if x < cut(n,last,p) {
        assert(cut(n,0,p) == 0);
        owner(n,p,last,x)
    } else {
        last
    }
}

proof fn disjoint(n: int, p: int, i: int, j: int)
    requires 0 < p <= n, 0 <= i < j < p,
    ensures cut(n,i+1,p) <= cut(n,j,p),
{
    assert(n*(i+1) <= n*j) by(nonlinear_arith)
        requires n > 0, i < j;
    vstd::arithmetic::div_mod::lemma_div_is_ordered(n*(i+1), n*j, p);
}

// Verify the two applications of the production boundary function. The
// product limit matches the uint64_t multiply in BVHBase::SliceStart.
fn ranges(n: usize, threads: usize, available: usize, worker: usize, item: usize)
    requires 0 < available, 0 < n <= u64::MAX as int / 256, item < n,
{
    let (slices, workers) = schedule(n, threads, available);
    if worker < workers {
        let a = slice_start(slices, worker, workers);
        let b = slice_start(slices, worker+1, workers);
        proof {
            balanced(slices as int, workers as int, worker as int);
            assert(1 <= b-a <= slices / workers + 1);
        }
        let lo = slice_start(n, a, slices);
        let hi = slice_start(n, b, slices);
        proof {
            balanced(n as int, slices as int, a as int);
            if a + 1 < b {
                disjoint(n as int, slices as int, a as int, b as int - 1);
                balanced(n as int, slices as int, b as int - 1);
            }
            assert(lo < hi <= n);
            assert(worker == 0 ==> lo == 0);
            assert(worker + 1 == workers ==> hi == n);
        }
    }
    let end = slice_start(n, slices, slices);
    let last = slice_start(slices, workers, workers);
    proof {
        let s = owner(n as int, slices as int, slices as int, item as int);
        let w = owner(slices as int, workers as int, workers as int, s);
        assert(0 <= w < workers);
        assert(cut(slices as int, w, workers as int) <= s < cut(slices as int, w+1, workers as int));
        assert(cut(n as int, s, slices as int) <= item < cut(n as int, s+1, slices as int));
    }
}
}

// Winners form a prefix of each slice. Moving that prefix down to the
// next open output slot cannot reach a later slice.
#[cfg_attr(verus_keep_ghost,verus_spec(end =>
    requires used <= start <= n, count <= n-start,
    ensures end==used+count, end<=start+count<=n, end>=used,
))]
pub(crate) fn winner_end(n: usize, used: usize, start: usize, count: usize) -> usize {
    debug_assert!(used <= start && start <= n && count <= n - start);
    used + count
}

pub(crate) fn pack_winners<'a>(slots: &'a mut [usize], counts: &[usize]) -> &'a [usize] {
    let mut used = 0;
    for (k, &len) in counts.iter().enumerate() {
        let start = crate::task_slices::slice_start(slots.len(), k, counts.len());
        let end = winner_end(slots.len(), used, start, len);
        slots.copy_within(start..start + len, used);
        used = end;
    }
    &slots[..used]
}

// SortIndices writes the reachable references only. The rest of the
// original array is observable in saved presplit and root-only trees.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires ids@.len() <= old(out)@.len(),
    ensures
        final(out)@ == ids@ + old(out)@.skip(ids@.len() as int),
        final(out)@.len() == old(out)@.len(),
        forall|i: int| ids@.len() <= i < old(out)@.len() ==> final(out)@[i] == old(out)@[i],
))]
pub(crate) fn publish_sorted<T: Copy>(out: &mut [T], ids: &[T]) {
    crate::spawn_rules::publish(out, 0, ids);
}
