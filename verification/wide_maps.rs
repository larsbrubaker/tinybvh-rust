use crate::wide_state::{after_rebuild, pool_bound, rebuild_pool};
use vstd::prelude::*;

verus! {

// A smaller owned build keeps the existing binary pool. The same build
// after a load or release must not inherit the previous allocation.
fn rebuild_then_convert(large:usize, small:usize, used:usize)
    requires used <= small <= large, large <= usize::MAX - 2,
{
    let retained = rebuild_pool(large, small, true);
    let fresh = rebuild_pool(large, small, false);
    let a = pool_bound(used, retained, false).unwrap();
    let b = pool_bound(used, fresh, false).unwrap();
    let compact_a = pool_bound(used, retained, true);
    let compact_b = pool_bound(used, fresh, true);
    let larger = rebuild_pool(fresh, large, true);
    assert(a == large + 2);
    assert(b == small + 2);
    assert(compact_a == compact_b);
    assert(larger == large);
}


// The collapse emits at most one output per binary node, except for
// the synthetic parent above a leaf root. Assume a valid binary pool.
fn pool_covers_collapse(used: usize, allocated: usize, emitted: usize)
    requires
        used <= allocated,
        emitted <= used + 1,
        allocated <= usize::MAX - 2,
{
    let small = pool_bound(used, allocated, true).unwrap();
    let large = pool_bound(used, allocated, false).unwrap();
    assert(emitted < small <= large);
}

fn reject_pool_overflow(used: usize, allocated: usize)
    requires used <= usize::MAX - 2, allocated > usize::MAX - 2,
{
    let small = pool_bound(used, allocated, true);
    assert(small.is_some());
    let large = pool_bound(used, allocated, false);
    assert(large.is_none());
}


// MBVH::ReleaseOwnership and its nested BVH::ReleaseOwnership release
// buffers but leave both map resolutions and ownBVH unchanged. Take those
// three retained values as the input to the first subsequent Build.
fn rebuild_after_release(owns:bool, wide:u32, binary:u32) {
    let (outer, inner) = after_rebuild(owns, wide, binary);
    assert(wide != 0 ==> outer == wide);
    assert(inner != 0 ==> outer != 0);
    if owns {
        assert(inner == binary);
        assert(wide == 0 ==> outer == binary);
    } else {
        // Build drops the nested reference even when its map was present.
        assert(inner == 0 && outer == wide);
    }

    // Build now owns the nested BVH. Repeating release and build cannot
    // cause a dropped map to reappear or propagate a wide-only map down.
    let again = after_rebuild(true, outer, inner);
    assert(again == (outer, inner));
}

// DropReference resets both layouts. No attachment can survive that reset.
fn rebuild_after_drop_reference() {
    let maps = after_rebuild(true, 0, 0);
    assert(maps == (0, 0));
}
}
