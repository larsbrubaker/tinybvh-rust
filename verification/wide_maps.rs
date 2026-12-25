use crate::wide_state::{after_rebuild, pool_bound, rebuild_pool, reuse_supplied, cpu_lines, gpu8_initial, gpu_growth};
use vstd::prelude::*;

verus! {

// Applying the same map source again cannot change a successful result.
// For a missing destination the second pass sees the inherited address.
// Otherwise the original address comparison still applies.
fn repeat_conversion(dst: u32, src: u32, same_start: bool) {
    if !crate::wide_state::map_conflict(dst, src, same_start) {
        let chosen = crate::wide_state::map_resolution(dst, src);
        let conflict = crate::wide_state::map_conflict(chosen, src, dst == 0 || same_start);
        let repeated = crate::wide_state::map_resolution(chosen, src);
        assert(!conflict);
        assert(repeated == chosen);
    }
}


// More fragments cannot lower the initial request. Both encoders can
// place their root and the largest possible first emission in that pool.
// GFX12 additionally limits the entire address space to 2^28 blocks.
fn first_gpu_emission(original: u32, fragments: u32, amd: bool)
    requires original <= fragments,
{
    let initial = gpu8_initial(fragments);
    let original_size = gpu8_initial(original);
    assert(original_size <= initial);
    let limit: usize = if amd { 268435456 } else { u32::MAX as usize };
    let root: usize = if amd { 8 } else { 5 };
    let emission: usize = if amd { 64 } else { 45 };
    let next = gpu_growth(initial, root, emission, limit);
    assert(initial <= limit ==> next == Some(initial));
    assert(initial > limit ==> next.is_none());
    let reuse = reuse_supplied(original_size, initial);
    assert(initial > original_size ==> !reuse);
}

// If the previous caller allocation is reused, every emitted line,
// including the BVH8 null leaf, fits in the allocation. Extra physical
// capacity cannot turn a logical growth request into a reuse.
fn packed_reuse(interiors: usize, leaves: usize, node: usize, leaf: usize,
    eight: bool, slots: usize, capacity: usize, index: usize)
    requires 1 <= node <= 8, 1 <= leaf <= 8, slots <= capacity,
{
    if let Some(lines) = cpu_lines(interiors, leaves, node, leaf, eight) {
        let reuse = reuse_supplied(slots, lines);
        assert(reuse ==> lines <= capacity);
        assert(reuse && index < lines ==> index < slots);
        assert(slots < lines <= capacity ==> !reuse);
        if eight && reuse {
            assert((leaves + 1) * leaf == leaves * leaf + leaf) by(nonlinear_arith);
            assert(interiors * node + leaves * leaf + leaf <= slots);
        }
    }
}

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
