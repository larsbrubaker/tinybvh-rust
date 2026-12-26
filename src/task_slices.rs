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

// For either EPO list, every valid position belongs to one task.
// Some primitive slices are empty when there are more nodes than faces.
proof fn unique_task(n: int, slices: int, x: int)
    requires 0 <= x < n, slices > 0,
    ensures exists |i:int| 0 <= i < slices &&
        #[trigger] cut(n,i,slices) <= x < cut(n,i+1,slices) &&
        (forall |j:int| 0 <= j < slices &&
            #[trigger] cut(n,j,slices) <= x < cut(n,j+1,slices) ==> j == i),
{
    endpoints(n,slices);
    covers_prefix(n,slices,slices,x);
    let i = choose |i:int| 0 <= i < slices &&
        #[trigger] cut(n,i,slices) <= x < cut(n,i+1,slices);
    assert forall |j:int| 0 <= j < slices &&
        #[trigger] cut(n,j,slices) <= x < cut(n,j+1,slices) implies j == i by {
        if j < i { ordered(n,j+1,i,slices); }
        if j > i { ordered(n,i+1,j,slices); }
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
    requires 0 < slices, s <= slices,
        (slices <= 256 && n <= u64::MAX as int / 256)
        || (slices <= u32::MAX && n <= u32::MAX),
    ensures
        out == cut(n as int, s as int, slices as int),
        out <= n,
        s == 0 ==> out == 0,
        s == slices ==> out == n,
))]
pub(crate) fn slice_start(n: usize, s: usize, slices: usize) -> usize {
    #[cfg(verus_keep_ghost)]
    proof! {
        if slices <= 256 && n <= u64::MAX as int / 256 {
            assert(0 <= n * s <= u64::MAX) by(nonlinear_arith)
                requires n <= u64::MAX as int / 256, s <= 256;
        } else {
            assert(0 <= n * s <= u64::MAX) by(nonlinear_arith)
                requires n <= u32::MAX, s <= u32::MAX;
        }
        endpoints(n as int, slices as int);
        ordered(n as int, 0, s as int, slices as int);
        ordered(n as int, s as int, slices as int, slices as int);
    }
    let product = (n as u64).wrapping_mul(s as u64);
    (product / slices as u64) as usize
}

// Use the same task number for the node and primitive lists, but derive
// each pair of endpoints from the corresponding list length.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    requires task < tasks <= 256, list.len() <= u64::MAX as int / 256,
    ensures out@ == list@.subrange(
        cut(list@.len() as int, task as int, tasks as int),
        cut(list@.len() as int, task + 1, tasks as int)),
))]
pub(crate) fn metric_slice<T>(list: &[T], task: usize, tasks: usize) -> &[T] {
    let first = slice_start(list.len(), task, tasks);
    let last = slice_start(list.len(), task + 1, tasks);
    #[cfg(verus_keep_ghost)]
    proof! {
        ordered(list@.len() as int, task as int, task + 1, tasks as int);
    }
    &list[first..last]
}

// EPO normalizes by PrimArea(slot) over the first triCount slots. Spatial
// duplicates beyond that prefix are excluded, while a compacted array
// can have fewer entries than the original presplit count.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    requires task < tasks <= 256, list.len() <= u64::MAX as int / 256,
    ensures ({
        let n = if count < list.len() { count as int } else { list@.len() as int };
        out@ == list@.subrange(cut(n, task as int, tasks as int),
                              cut(n, task + 1, tasks as int))
    }),
))]
pub(crate) fn primitive_slice<T>(list: &[T], count: usize, task: usize, tasks: usize) -> &[T] {
    let n = if count < list.len() {
        count
    } else {
        list.len()
    };
    #[cfg(verus_keep_ghost)]
    proof! {
        ordered(n as int,task as int,task + 1,tasks as int);
        ordered(n as int,task + 1,tasks as int,tasks as int);
        endpoints(n as int,tasks as int);
        ordered(n as int,0,task as int,tasks as int);
    }
    metric_slice(&list[..n], task, tasks)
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

#[test]
fn metric_tasks_preserve_both_input_orders() {
    for (nodes, slots) in [
        (1, 1),
        (13, 7),
        (255, 128),
        (256, 129),
        (257, 129),
        (997, 500),
        (513, 1024),
    ] {
        let tasks = nodes.min(256);
        for n in [nodes, slots] {
            let input: Vec<_> = (0..n).collect();
            let mut seen = 0;
            for task in 0..tasks {
                let slice = metric_slice(&input, task, tasks);
                assert_eq!(slice, &input[n * task / tasks..n * (task + 1) / tasks]);
                for &id in slice {
                    assert_eq!(id, seen);
                    seen += 1;
                }
            }
            assert_eq!(seen, n);
            for count in [0, 1, n / 2, n, n + 1, usize::MAX] {
                let prefix: Vec<_> = (0..tasks)
                    .flat_map(|i| primitive_slice(&input, count, i, tasks))
                    .copied()
                    .collect();
                assert_eq!(prefix, input[..count.min(n)]);
            }
        }
    }
}
