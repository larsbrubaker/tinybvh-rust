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
