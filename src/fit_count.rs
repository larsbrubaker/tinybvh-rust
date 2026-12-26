#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// Scoped native workers each process a batch of complete logical slices.
// Keep two-way parallelism for small threaded trees, subject to the limit.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    requires workers > 0,
    ensures 1 <= out <= workers,
        workers >= 2 ==> out >= 2,
        out > 2 ==> out * 32768 <= nodes,
        nodes / 32768 >= workers ==> out == workers,
))]
pub(crate) fn scan_workers(nodes: usize, workers: usize) -> usize {
    workers.min((nodes / 32768).max(2))
}

#[test]
fn scan_worker_limits() {
    for (nodes, expected) in [
        (8192, 2),
        (98303, 2),
        (98304, 3),
        (139264, 4),
        (327680, 10),
        (usize::MAX, 10),
    ] {
        assert_eq!(scan_workers(nodes, 10), expected);
        assert_eq!(scan_workers(nodes, 1), 1);
    }
}

// A zero child count denotes a resolved interior node. Only two leaves
// can collapse. Both positive counts fit the original primitive span.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    requires left + right <= u64::MAX,
    ensures result == if left != 0 && right != 0 && left + right <= limit {
        left + right
    } else { 0 },
))]
pub(crate) fn merged_count(left: u64, right: u64, limit: u64) -> u64 {
    if left != 0 && right != 0 && left + right <= limit {
        left + right
    } else {
        0
    }
}

// MT_FIT_PENDING. The default list stores 128 descending IDs. Once the
// list overflows, only its endpoints are used to bound the reverse scan.
pub(crate) const PENDING: usize = 128;

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(next =>
    requires
        old(ids).len() >= 2,
        count < usize::MAX,
        count > 0 ==> id < old(ids)@[0],
    ensures
        next == count + 1,
        count < old(ids).len() ==> final(ids)@ == old(ids)@.update(count as int, id),
        count >= old(ids).len() ==> final(ids)@ == old(ids)@.update(old(ids)@.len() - 1, id),
        count > 0 ==> final(ids)@[0] == old(ids)@[0],
        next > old(ids).len() ==> final(ids)@[old(ids)@.len()-1] == id && id < final(ids)@[0],
))]
pub(crate) fn defer(ids: &mut [usize], count: usize, id: usize) -> usize {
    let slot = if count < ids.len() {
        count
    } else {
        ids.len() - 1
    };
    ids[slot] = id;
    count + 1
}

// The same slot receives the newest ID and supplies the low endpoint.
// In particular a zero budget can overflow on the very first insertion.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(slot =>
    requires count > 0, capacity >= 2,
    ensures slot < capacity, slot < count,
        count <= capacity ==> slot == count - 1,
        count > capacity ==> slot == capacity - 1,
        (slot == 0) == (count == 1),
))]
pub(crate) fn low_slot(count: usize, capacity: usize) -> usize {
    count.min(capacity) - 1
}

#[cfg(verus_keep_ghost)]
verus! {
fn newest_pending(ids: &mut [usize], count: usize, id: usize)
    requires old(ids).len() >= 2, count < usize::MAX,
        count > 0 ==> id < old(ids)@[0],
{
    let next = defer(ids, count, id);
    let slot = low_slot(next, ids.len());
    assert(ids@[slot as int] == id);
    assert(ids@[slot as int] <= ids@[0]);
}
}

#[test]
fn bounded_descending_list() {
    let mut ids = [0; PENDING];
    let mut count = 0;
    for i in (0..4095).rev() {
        count = defer(&mut ids, count, 3 * i);
        if count <= PENDING {
            assert!(ids[..count]
                .iter()
                .copied()
                .eq((i..4095).rev().map(|j| 3 * j)));
        } else {
            assert_eq!((ids[PENDING - 1], ids[0]), (3 * i, 3 * 4094));
        }
    }
    assert_eq!(count, 4095);
}

// A slice owns ceil(node_count / 64) words. A local index selects exactly
// one word and a shift in range, including a partially filled last word.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(pos =>
    ensures pos.0 == i / 64, pos.1 < 64, 64 * pos.0 + pos.1 == i,
))]
pub(crate) fn marker(i: usize) -> (usize, usize) {
    (i / 64, i % 64)
}

#[cfg(verus_keep_ghost)]
verus! {
fn disjoint_markers(i: usize, j: usize, n: usize)
    requires i < j < n,
{
    let (a, b) = marker(i);
    let (c, d) = marker(j);
    assert(a < (n + 63) / 64 && c < (n + 63) / 64);
    if a == c {
        assert(b != d);
        assert((1u64 << b) & (1u64 << d) == 0) by(bit_vector)
            requires b < 64, d < 64, b != d;
    }
}
}
