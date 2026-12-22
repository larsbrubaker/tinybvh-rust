// Default MT_CONVERT settings shared by Compact and FitLeafs.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// TaskCount rounds down before capping the number of parallel slices.
// The scheduler sees this count regardless of the number of CPUs.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(tasks =>
    ensures
        1 <= tasks <= 32,
        (tasks > 1) == (enabled && nodes >= 8192),
        tasks == if !enabled || nodes / 4096 < 2 { 1 }
            else if nodes / 4096 > 32 { 32 }
            else { nodes / 4096 },
))]
pub(crate) fn count(nodes: usize, enabled: bool) -> usize {
    if !enabled || nodes < 8192 {
        return 1;
    }
    let slices = nodes / 4096;
    if slices > 32 {
        32
    } else {
        slices
    }
}

// Compact reserves twice the target for the next frontier. A binary
// level below the target can produce at most two children per root.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(roots =>
    requires 1 <= tasks <= 32,
    ensures
        roots == tasks * 64,
        64 <= roots <= 2048,
        2 * roots <= 4096,
))]
pub(crate) fn target(tasks: usize) -> usize {
    tasks * 64
}

#[cfg(verus_keep_ghost)]
verus! {
fn frontier_capacity(nodes: usize, enabled: bool, level: usize, children: usize)
    requires children <= 2 * level,
{
    let tasks = count(nodes, enabled);
    if tasks > 1 {
        let roots = target(tasks);
        let cap = 2 * roots;
        if level < roots {
            assert(children < cap <= 4096);
        }
    }
}
}

#[test]
fn conversion_thresholds() {
    for (n, expected) in [
        (0, 1),
        (8191, 1),
        (8192, 2),
        (12287, 2),
        (12288, 3),
        (131071, 31),
        (131072, 32),
        (usize::MAX, 32),
    ] {
        assert_eq!(count(n, false), 1);
        let tasks = count(n, true);
        assert_eq!(tasks, expected);
        assert_eq!(target(tasks), expected * 64);
    }
}
