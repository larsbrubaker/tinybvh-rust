// Default threaded build thresholds from tiny_bvh.h.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// BVHBase::UseThreads tests both job hooks independently of parallel_for.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(active =>
    ensures active == (enabled && n >= 50000 && spawn && barrier),
))]
pub(crate) fn threaded(n: usize, enabled: bool, spawn: bool, barrier: bool) -> bool {
    enabled && n >= 50_000 && spawn && barrier
}

// BuildFullSweep increments depth only in the submitted job. Equal-sized
// children send the right subtree to the pool and keep the left locally.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(side =>
    ensures
        side.is_some() == (depth < 9 && (left > 5000 || right > 5000)),
        side.is_some() ==> side.unwrap() == (left > right),
        side.is_some() ==> depth + 1 <= 9,
))]
pub(crate) fn spawn_left(left: usize, right: usize, depth: u32) -> Option<bool> {
    if depth >= 9 || (left <= 5000 && right <= 5000) {
        None
    } else {
        Some(left > right)
    }
}

#[cfg(verus_keep_ghost)]
verus! {
// Every nonempty split reduces the local and submitted spans. At the
// depth limit, neither branch can generate another submitted job.
fn split_progress(n: usize, left: usize, depth: u32)
    requires 0 < left < n,
{
    let right = n - left;
    if let Some(side) = spawn_left(left, right, depth) {
        let job = if side { left } else { right };
        let local = if side { right } else { left };
        let next = depth + 1;
        assert(0 < local <= job < n);
        assert(5000 < job);
        assert(local + job == n);
        assert(left == right ==> !side);
        assert(depth < next <= 9);
        if next == 9 {
            let at_limit = spawn_left(left, right, next);
            assert(at_limit.is_none());
        }
    }
}
}

#[test]
fn sweep_thresholds() {
    assert!(!threaded(49_999, true, true, true));
    for mask in 0..8 {
        assert_eq!(
            threaded(50_000, mask & 1 != 0, mask & 2 != 0, mask & 4 != 0),
            mask == 7
        );
    }
    assert_eq!(spawn_left(5000, 5000, 0), None);
    assert_eq!(spawn_left(5001, 5000, 8), Some(true));
    assert_eq!(spawn_left(5000, 5001, 8), Some(false));
    assert_eq!(spawn_left(5001, 5001, 8), Some(false));
    assert_eq!(spawn_left(5001, 5001, 9), None);
}

// BuildBonsaiTrees uses a bounded number of consumers for the cell queue.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(tasks =>
    ensures tasks == if n <= 128 { n } else { 128 },
            tasks <= n, tasks <= 128, (tasks > 1) == (n > 1),
))]
pub(crate) fn cell_tasks(n: usize) -> usize {
    n.min(128)
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(submit =>
    ensures submit == (count > 10000 && count > total / 128),
            submit ==> count > 2 * 5000,
))]
pub(crate) fn spawn_cell(total: usize, count: usize) -> bool {
    count > (total / 128).max(10_000)
}

#[test]
fn bonsai_thresholds() {
    assert_eq!(cell_tasks(129), 128);
    assert!(!spawn_cell(50_000, 10_000));
    assert!(spawn_cell(50_000, 10_001));
    assert!(!spawn_cell(1_280_128, 10_001));
    assert!(spawn_cell(1_280_128, 10_002));
}

// After hq_capacity has distributed all spare slots, each submitted
// child retains a unique interval within the parent, even if it clips.
#[inline]
#[cfg_attr(verus_keep_ghost,verus_spec(mid =>
    requires left > 0, right > 0, start + left + right <= usize::MAX,
    ensures start < mid < start + left + right,
            mid - start == left, mid + right == start + left + right,
))]
pub(crate) fn right_start(start: usize, left: usize, right: usize) -> usize {
    debug_assert!(left > 0 && right > 0);
    start + left
}

#[cfg(verus_keep_ghost)]
verus! {
fn ordered_descendants(start:usize,left:usize,right:usize,i:usize,j:usize)
    requires left > 0, right > 0, start + left + right <= usize::MAX,
             i < left, j < right,
{
    let mid=right_start(start,left,right);
    assert(start <= start+i < mid <= mid+j < start+left+right);
}
}

// Each scheduled subtree publishes its final permutation once, under
// the output lock. Its destination is relative to the original root.
#[inline]
#[cfg_attr(verus_keep_ghost,verus_spec(
    requires base + ids@.len() <= old(out)@.len(),
    ensures final(out)@ == old(out)@.take(base as int) + ids@ +
        old(out)@.skip(base as int + ids@.len() as int),
))]
pub(crate) fn publish<T: Copy>(out: &mut [T], base: usize, ids: &[T]) {
    let (_, tail) = out.split_at_mut(base);
    let (span, _) = tail.split_at_mut(ids.len());
    span.copy_from_slice(ids);
}

// H-PLOC reuses the final 3*N index words as pairs. After the current
// interior node is popped, pending = prior branches - emitted leaves.
#[inline]
#[cfg_attr(verus_keep_ghost,verus_spec(next =>
    requires top + 2 <= old(stack)@.len(),
    ensures next == top + 2,
        final(stack)@ == old(stack)@.update(top as int, right).update(top as int + 1, left),
        final(stack)@[next as int-1] == left,
        final(stack)@[next as int-2] == right,
))]
pub(crate) fn hploc_children<T: Copy>(stack: &mut [T], top: usize, right: T, left: T) -> usize {
    stack[top] = right;
    stack[top + 1] = left;
    top + 2
}

#[cfg(verus_keep_ghost)]
verus! {
proof fn hploc_capacity(n:nat, branches:nat, leaves:nat, pending:nat)
    requires branches+1 < n, pending+leaves == branches,
    ensures pending+2 <= (3*n)/2,
            pending+2+leaves == (branches+1)+1,
{
    assert(pending+2 <= n);
}
}
