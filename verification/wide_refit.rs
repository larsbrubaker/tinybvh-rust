use vstd::prelude::*;

verus! {
// Decoder::link appends the next pool ID to the active child slots.
// The serial decoder uses nodes.len() and the parallel decoder uses
// the worker's base plus cursor. Both advance by one per emitted child.
spec fn consecutive(ids: Seq<usize>, first: int) -> bool {
    forall|k:int| 0 <= k < ids.len() ==> #[trigger] ids[k] == first + k
}

proof fn link(ids: Seq<usize>, first: int, next: usize)
    requires consecutive(ids, first), next == first + ids.len(),
    ensures consecutive(ids.push(next), first),
{
    assert forall|k:int| 0 <= k < ids.push(next).len()
        implies #[trigger] ids.push(next)[k] == first + k by {
        if k == ids.len() {
            assert(ids.push(next)[k] == next);
        } else {
            assert(ids.push(next)[k] == ids[k]);
        }
    }
}

// For every active slot, reading the checked sibling slice visits exactly
// the same node as following the stored ID, including the initial child.
fn refit_slot(pool: &[usize], ids: &[usize], slot: usize)
    requires
        slot < ids.len(),
        consecutive(ids@, ids@[0] as int),
        ids@[0] + ids@.len() <= pool@.len(),
{
    let first = ids[0];
    let end = crate::decode_order::child_range(first, ids.len(), pool.len()).unwrap();
    let siblings = &pool[first..end];
    let id = ids[slot];
    assert(id == first + slot);
    let sliced = siblings[slot];
    let indexed = pool[id];
    assert(sliced == indexed);
}

// A range contains precisely the deferred interior nodes in descending
// pool order. This permits empty worker lists and an uneven final slice.
spec fn range(ids: Seq<usize>, leaf: Seq<bool>, start: int, end: int) -> bool {
    &&& 0 <= start <= end <= leaf.len()
    &&& forall|i:int| 0 <= i < ids.len() ==> start <= #[trigger] ids[i] < end
    &&& forall|i:int,j:int| 0 <= i < j < ids.len() ==> #[trigger] ids[i] > #[trigger] ids[j]
    &&& forall|k:usize| start <= k < end ==> (#[trigger] ids.contains(k) == !leaf[k as int])
}

// Model each worker with the immutable leaf flags it reads. This uses the
// production append operation, without modeling the floating-point writes.
fn worker(leaf:&[bool], base:usize, end:usize) -> (ids:Vec<usize>)
    requires base <= end <= leaf.len(),
    ensures range(ids@,leaf@,base as int,end as int),
{
    let mut ids=Vec::new();
    let mut i=end;
    while i > base
        invariant
            base <= i <= end <= leaf.len(),
            range(ids@,leaf@,i as int,end as int),
        decreases i,
    {
        i -= 1;
        let ghost prev=ids@;
        if !leaf[i] {
            crate::refit_order::wide_defer(&mut ids,base,i-base);
        }
        assert forall|k:usize| i <= k < end implies (#[trigger] ids@.contains(k) == !leaf@[k as int]) by {
            if k == i {
                if !leaf@[i as int] {
                    assert(ids@[prev.len() as int] == k);
                } else if ids@.contains(k) {
                    let j=choose|j:int| 0 <= j < ids.len() && ids@[j] == k;
                    assert(prev[j] > i);
                }
            } else {
                assert(prev.contains(k) == !leaf@[k as int]);
                if prev.contains(k) {
                    let j=choose|j:int| 0 <= j < prev.len() && prev[j] == k;
                    assert(ids@[j] == k);
                } else if ids@.contains(k) {
                    let j=choose|j:int| 0 <= j < ids.len() && ids@[j] == k;
                    assert(j < prev.len());
                    assert(prev[j] == k);
                }
            }
        }
    }
    ids
}

// reverse_chunks yields the higher worker's list first. Repeated application
// joins any number of adjacent ranges without dropping or duplicating parents.
proof fn join(high:Seq<usize>, low:Seq<usize>, leaf:Seq<bool>, a:int, b:int, c:int)
    requires range(high,leaf,b,c), range(low,leaf,a,b),
    ensures range(high+low,leaf,a,c),
{
    let both = high+low;
    assert forall|i:int,j:int| 0 <= i < j < both.len() implies #[trigger] both[i] > #[trigger] both[j] by {
        if j < high.len() {
            assert(high[i] > high[j]);
        } else if i >= high.len() {
            assert(low[i-high.len()] > low[j-high.len()]);
        } else {
            assert(high[i] >= b > low[j-high.len()]);
        }
    }
    assert forall|k:usize| a <= k < c implies (#[trigger] both.contains(k) == !leaf[k as int]) by {
        if both.contains(k) {
            let i=choose|i:int| 0 <= i < both.len() && both[i] == k;
            if i < high.len() {
                assert(high[i] == k);
                assert(high.contains(k));
            } else {
                assert(low[i-high.len()] == k);
                assert(low.contains(k));
            }
        } else if !leaf[k as int] {
            if k >= b {
                assert(high.contains(k));
                let i=choose|i:int| 0 <= i < high.len() && high[i] == k;
                assert(both[i] == k);
            } else {
                assert(low.contains(k));
                let i=choose|i:int| 0 <= i < low.len() && low[i] == k;
                assert(both[high.len()+i] == k);
            }
        }
    }
}

// A valid wide edge goes to a larger node ID. Leaves were evaluated before
// the join. Every interior child is already in the completed prefix.
proof fn child_ready(ids:Seq<usize>, leaf:Seq<bool>, pos:int, child:usize)
    requires
        range(ids,leaf,0,leaf.len() as int),
        0 <= pos < ids.len(),
        ids[pos] < child < leaf.len(),
    ensures leaf[child as int] || exists|j:int| 0 <= j < pos && ids[j] == child,
{
    if !leaf[child as int] {
        assert(ids.contains(child));
        let j=choose|j:int| 0 <= j < ids.len() && ids[j] == child;
        assert(j < pos);
    }
}

// In breadth-first emission edge[i] is the queue length before node i
// appends its children. A leaf appends none. Thus the difference between
// two edges is the number of children emitted by that entire interval.
spec fn ordered_edges(edge:Seq<usize>) -> bool {
    forall|i:int,j:int| 0 <= i <= j < edge.len() ==> #[trigger] edge[i] <= #[trigger] edge[j]
}

// A scan finding its first branch at stop (or none before end) may
// skip every leading leaf without changing the projected boundary.
proof fn skip_leaves(edge:Seq<usize>, start:int, stop:int, end:int)
    requires
        0 <= start <= stop <= end < edge.len(),
        forall|i:int| start <= i < stop ==> #[trigger] edge[i] == edge[i+1],
    ensures
        edge[start] == edge[stop],
        stop == end ==> edge[start] == edge[end],
    decreases stop - start,
{
    if start < stop {
        skip_leaves(edge,start+1,stop,end);
        assert(edge[start] == edge[start+1]);
    }
}

// Adjacent source intervals have disjoint images. A zero-width band
// cannot acquire descendants, and a nonempty sibling group is read
// from precisely the same slot as in the serial reverse sweep.
fn projected_child(edge:&[usize], lo:usize, mid:usize, hi:usize, parent:usize, slot:usize)
    requires
        ordered_edges(edge@),
        lo <= parent < mid <= hi < edge.len(),
        edge@[parent as int] + slot < edge@[parent + 1],
{
    let base = edge[lo];
    let limit = edge[mid];
    let first = edge[parent];
    let end = edge[parent+1];
    assert(base <= first < end <= limit <= edge@[hi as int]);
    let (a,b) = crate::refit_order::band_children(base,limit-base,first,end-first).unwrap();
    assert(a + slot < b);
    assert(base + a + slot == first + slot);
    assert(base + a + slot < edge@[mid as int]);
}
}
