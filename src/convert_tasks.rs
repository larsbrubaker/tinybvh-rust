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
    requires 1 <= tasks <= u32::MAX / 128,
    ensures
        roots == tasks * 64,
        64 <= roots,
        2 * roots <= u32::MAX,
        tasks <= 32 ==> 2 * roots <= 4096,
))]
pub(crate) fn target(tasks: usize) -> usize {
    tasks * 64
}

#[cfg(verus_keep_ghost)]
verus! {
fn frontier_capacity(nodes: usize, minimum: u32, per: u32, cap: u32, level: usize, children: usize)
    requires children <= 2 * level, per > 0, 0 < cap <= u32::MAX / 128,
{
    let tasks = crate::hq_tasks::tasks(nodes, minimum, per, cap);
    if tasks > 1 {
        let roots = target(tasks);
        let cap = 2 * roots;
        if level < roots {
            assert(children < cap <= u32::MAX);
            if tasks <= 32 { assert(cap <= 4096); }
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
        assert_eq!(block_target(tasks as u32), expected * 16);
    }
}

// BlockLayoutParallel uses a smaller target than the binary collapse.
// The public scratch API also accepts arbitrary u32 task counts, for which
// the reference performs the multiplication in unsigned 32-bit arithmetic.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(roots =>
    ensures 1 <= tasks <= 32 ==> (roots == tasks * 16 && 16 <= roots <= 512),
))]
pub(crate) fn block_target(tasks: u32) -> usize {
    tasks.wrapping_mul(16) as usize
}

#[cfg(verus_keep_ghost)]
verus! {
// At most M children per live interior node. A level below the target
// therefore fits the C++ level buffer and the callback's u32 count.
fn wide_frontier_capacity(nodes: usize, enabled: bool, width: usize, level: usize, children: usize)
    requires width == 4 || width == 8, children <= width * level,
{
    let tasks = count(nodes, enabled);
    if tasks > 1 {
        let roots = block_target(tasks as u32);
        let cap = width * roots + width;
        if level < roots {
            if width == 4 {
                assert(children <= 4 * level);
            } else {
                assert(children <= 8 * level);
            }
            assert(children < cap <= 4104);
            assert(children < 4096);
        }
    }
}
}

// MBVH::ConvertFrom reserves two entries per level plus four spare
// slots. After popping a branch, push its marker and both children.
#[derive(Debug)]
pub(crate) struct TooDeep;

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(fits =>
    ensures fits == (pending + 3 <= 2 * 128 + 4),
))]
pub(crate) fn can_expand(pending: usize) -> bool {
    pending <= 2 * 128 + 4 - 3
}

#[test]
fn collapse_stack_boundary() {
    assert!(can_expand(257));
    assert!(!can_expand(258));
}

// After popping the current node the work list contains exactly the
// deferred right children. SAH saves one index per child, verbose
// conversion saves an index and its parent in twice the space.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(ok =>
    ensures
        ok == (!bounded || old(work)@.len() + 1 <= 128),
        ok == (!bounded || 2 * old(work)@.len() + 2 <= 256),
        ok ==> final(work)@ == old(work)@.push(right).push(left),
        !ok ==> final(work)@ == old(work)@,
))]
pub(crate) fn push_children<T>(work: &mut Vec<T>, left: T, right: T, bounded: bool) -> bool {
    if !defer_right(work, right, bounded) {
        return false;
    }
    work.push(left);
    true
}

// The fused conversion descends left immediately, so only a deferred
// right branch occupies a slot in the reference stack.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(ok =>
    ensures
        ok == (!bounded || 2 * old(work)@.len() + 2 <= 256),
        ok ==> final(work)@ == old(work)@.push(right),
        !ok ==> final(work)@ == old(work)@,
))]
pub(crate) fn defer_right<T>(work: &mut Vec<T>, right: T, bounded: bool) -> bool {
    if bounded && work.len() >= 128 {
        return false;
    }
    work.push(right);
    true
}

// A cache stores enableThreading as a byte. Zero workers in the Rust
// interface selects automatic scheduling, one forces serial execution.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(limit =>
    ensures limit == if flag == 0 { 1usize } else { 0usize },
))]
pub(crate) fn cache_threads(flag: u8) -> usize {
    if flag == 0 {
        1
    } else {
        0
    }
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(enabled =>
    ensures enabled == (limit != 1 && has_loop),
))]
pub(crate) fn pool_available(limit: usize, has_loop: bool) -> bool {
    limit != 1 && has_loop
}

#[cfg(verus_keep_ghost)]
verus! {
fn saved_collapse_tasks(flag: u8, has_loop: bool, nodes: usize) {
    let limit = cache_threads(flag);
    let available = pool_available(limit, has_loop);
    let tasks = count(nodes, available);
    assert((tasks > 1) == (flag != 0 && has_loop && nodes >= 8192));
    assert(tasks <= 32);
    if flag == 0 || !has_loop {
        assert(tasks == 1);
    }
}
}
