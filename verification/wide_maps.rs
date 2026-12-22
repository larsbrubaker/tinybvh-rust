use crate::wide_state::{after_rebuild, pool_bound};
use vstd::prelude::*;

verus! {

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
// buffers but leave both map flags and ownBVH unchanged. Take those
// three retained values as the input to the first subsequent Build.
fn rebuild_after_release(owns:bool, wide:bool, binary:bool) {
    let (outer, inner) = after_rebuild(owns, wide, binary);
    assert(wide ==> outer);
    assert(inner ==> outer);
    if owns {
        assert(inner == binary);
        assert(!wide ==> outer == binary);
    } else {
        // Build drops the nested reference even when its map was present.
        assert(!inner && outer == wide);
    }

    // Build now owns the nested BVH. Repeating release and build cannot
    // cause a dropped map to reappear or propagate a wide-only map down.
    let again = after_rebuild(true, outer, inner);
    assert(again == (outer, inner));
}

// DropReference resets both layouts. No attachment can survive that reset.
fn rebuild_after_drop_reference() {
    let maps = after_rebuild(true, false, false);
    assert(maps == (false, false));
}
}
