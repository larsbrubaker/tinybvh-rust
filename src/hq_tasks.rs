// BuildHQ's threaded path, with the default MT_PREP_* and MT_HQ_* settings.
// Slice counts depend on primitive counts, independent of the worker supply.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(tasks =>
    ensures
        1 <= tasks <= 32,
        tasks == if n / 16384 < 2 { 1 } else if n / 16384 > 32 { 32 } else { n / 16384 },
        (tasks > 1) == (n >= 32768),
        (tasks == 32) == (n >= 524288),
        n > 0 ==> tasks <= n,
))]
pub(crate) fn prep(n: usize) -> usize {
    (n / 16384).clamp(1, 32)
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(slices =>
    ensures
        1 <= slices <= 32,
        slices == if n < 50000 { 1 } else if n / 8192 > 32 { 32 } else { n / 8192 },
        (slices > 1) == (n >= 50000),
        (slices == 32) == (n >= 262144),
        n >= 50000 ==> 18 <= 3 * slices <= 96,
        n > 0 ==> slices <= n,
))]
pub(crate) fn bins(n: usize) -> usize {
    if n < 50000 {
        1
    } else {
        (n / 8192).min(32)
    }
}

// Axis masking skips work inside a job, preserving all three slots per slice.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(job =>
    ensures
        job == (i / 3, i % 3),
        job.1 < 3,
        i == 3 * job.0 + job.1,
))]
pub(crate) fn axis_job(i: usize) -> (usize, usize) {
    (i / 3, i % 3)
}

#[cfg(verus_keep_ghost)]
verus! {
// Each dispatched job owns one in-range pair. Conversely every legal pair
// encodes to an in-range job and decodes to its original coordinates.
fn spatial_jobs(n: usize, i: usize, s: usize, axis: usize) {
    let slices = bins(n);
    if slices > 1 {
        let jobs = 3 * slices;
        assert(18 <= jobs <= 96);
        if i < jobs {
            let (slice, a) = axis_job(i);
            assert(slice < slices && a < 3);
            assert(3 * slice + a == i);
        }
        if s < slices && axis < 3 {
            let id = 3 * s + axis;
            assert(id < jobs);
            let pair = axis_job(id);
            assert(pair == (s, axis));
        }
    }
}
}

// A task's root replaces a slot in the existing pool. Only its descendants
// are appended. A deferred job can occupy either side of a local pair.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    requires 0 < start, 0 < slot < length, start + length - 1 <= usize::MAX,
    ensures start <= result < start + length - 1,
            result == start + slot - 1,
))]
pub(crate) fn joined_slot(start: usize, slot: usize, length: usize) -> usize {
    debug_assert!(slot > 0 && slot < length);
    start + (slot - 1)
}

#[test]
fn upstream_thresholds_and_axis_slots() {
    for (n, tasks, slices) in [
        (0, 1, 1),
        (32767, 1, 1),
        (32768, 2, 1),
        (49999, 3, 1),
        (50000, 3, 6),
        (57343, 3, 6),
        (57344, 3, 7),
        (262143, 15, 31),
        (262144, 16, 32),
        (524287, 31, 32),
        (524288, 32, 32),
        (usize::MAX, 32, 32),
    ] {
        assert_eq!((prep(n), bins(n)), (tasks, slices));
    }
    for s in 0..32 {
        for a in 0..3 {
            assert_eq!(axis_job(3 * s + a), (s, a));
        }
    }
}

// BuildSIMDSubtree uses a strict threshold, unlike scalar HQ. Deeper
// levels already have independent subtrees, so use two fewer slices.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(tasks =>
    ensures
        1 <= tasks <= 24,
        (tasks > 1) == (n > 50000 && depth < 12),
        tasks > 1 ==> tasks + 2 * depth == 24,
        n > 0 ==> tasks <= n,
))]
pub(crate) fn simd(n: usize, depth: u32) -> usize {
    if n <= 50000 || depth >= 12 {
        1
    } else {
        24 - 2 * depth as usize
    }
}

#[test]
fn simd_slices_follow_both_children() {
    for depth in 0..12 {
        assert_eq!(simd(50000, depth), 1);
        assert_eq!(simd(50001, depth), 24 - 2 * depth as usize);
    }
    assert_eq!(simd(50001, 12), 1);
    assert_eq!(simd(usize::MAX, u32::MAX), 1);
}
