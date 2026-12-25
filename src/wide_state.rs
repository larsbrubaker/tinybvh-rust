#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// The caller supplies the equality of the first word addresses. The source
// and destination are active when their respective resolutions are nonzero.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r == (source != 0 && destination != 0 && (!same_start || source != destination)),
        !r && source != 0 && destination != 0 ==> same_start && source == destination,
))]
pub(crate) fn map_conflict(destination: u32, source: u32, same_start: bool) -> bool {
    destination != 0 && source != 0 && !(same_start && destination == source)
}

// BVHBase::CopyBasePropertiesFrom for compatible source and destination
// maps. A destination with maps retains them across internal conversions.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r == if destination == 0 { source } else { destination },
        (r == 0) == (source == 0 && destination == 0),
))]
pub(crate) fn map_resolution(destination: u32, source: u32) -> u32 {
    if destination == 0 {
        source
    } else {
        destination
    }
}

// MBVH::Build replaces a borrowed BVH before PassSettingsTo, which
// never forwards maps. ConvertFrom then inherits any surviving binary
// map if the wide layout has none. Assumes simultaneously attached
// maps are compatible, as required by CopyBasePropertiesFrom.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r.1 == (if owns_binary { binary_map } else { 0 }),
        r.0 == (if wide_map != 0 { wide_map } else { r.1 }),
))]
pub(crate) fn after_rebuild(owns_binary: bool, wide_map: u32, binary_map: u32) -> (u32, u32) {
    let retained = if owns_binary { binary_map } else { 0 };
    (map_resolution(wide_map, retained), retained)
}

// ConvertFrom reserves two spare slots unless the compact count is exact.
// A compact source is indexed by usedNodes, a noncompact one by allocatedNodes.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r.is_none() == ((if compact {used as int} else {allocated as int}) + 2 > usize::MAX),
        r.is_some() ==> r.unwrap() == (if compact {used as int} else {allocated as int}) + 2,
))]
pub(crate) fn pool_bound(used: usize, allocated: usize, compact: bool) -> Option<usize> {
    (if compact { used } else { allocated }).checked_add(2)
}

// ReserveNodes can keep the old pool only when the receiver owns both
// primitive indices and fragments. Load and fresh verbose conversion lack
// fragments. A borrowed binary is detached before the next Build.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r == if reusable && previous >= requested { previous } else { requested },
        r >= requested,
        reusable ==> r >= previous,
))]
pub(crate) fn rebuild_pool(previous: usize, requested: usize, reusable: bool) -> usize {
    if reusable && previous >= requested {
        previous
    } else {
        requested
    }
}

// A branch owns the next count entries of the breadth-first queue.
// Its successor starts immediately after the last child.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(end =>
    requires
        1 <= first <= nodes,
        1 <= count <= 8,
        first + count <= nodes,
    ensures
        first < end <= nodes,
        end == first + count,
        forall |slot: usize| slot < count ==> first <= #[trigger] (first + slot) < end,
))]
pub(crate) fn child_end(first: usize, count: u8, nodes: usize) -> usize {
    let end = first + count as usize;
    debug_assert!(end <= nodes);
    end
}

// CWBVH and GFX12 reserve enough space for every child before emitting
// a node. GFX12 has a smaller limit because it stores byte addresses.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires used <= capacity,
    ensures
        r.is_some() == (capacity <= limit && used + extra <= limit),
        r.is_some() ==> used + extra <= r.unwrap() <= limit,
        r.is_some() ==> capacity <= r.unwrap(),
        used + extra <= capacity <= limit ==> r == Some(capacity),
        r.is_some() && capacity < used + extra ==> r.unwrap() ==
            (if capacity + capacity / 2 > limit { limit as int }
             else if capacity + capacity / 2 < used + extra { used + extra }
             else { capacity + capacity / 2 }),
))]
#[inline]
pub(crate) fn gpu_growth(
    capacity: usize,
    used: usize,
    extra: usize,
    limit: usize,
) -> Option<usize> {
    if capacity > limit || extra > limit - used {
        return None;
    }
    let need = used + extra;
    if need <= capacity {
        return Some(capacity);
    }
    if capacity / 2 > limit - capacity {
        return Some(limit);
    }
    Some(need.max(capacity + capacity / 2))
}

// CWBVH and GFX12 start with at least 128 blocks. tri_count is the
// count after presplitting, independent of the live SBVH index count.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r == if tri_count < 256 { 128int } else { (tri_count as int) / 2 },
        128 <= r <= u32::MAX / 2,
))]
pub(crate) fn gpu8_initial(tri_count: u32) -> usize {
    if tri_count < 256 {
        128
    } else {
        (tri_count / 2) as usize
    }
}

// GPU4 reserves four blocks per wide node and six per triangle.
// BOX32 includes worst-case alignment padding and caps its pool at 4 GiB.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures ({
        let n = if amd { 12 * nodes + 4 * triangles } else { 4 * nodes + 6 * triangles };
        (r.is_some() == (n <= if amd {268435456int} else {4294967295int})) &&
        (r.is_some() ==> r.unwrap() == n)
    }),
))]
pub(crate) fn gpu4_pool(nodes: usize, triangles: usize, amd: bool) -> Option<usize> {
    let count = nodes
        .checked_mul(if amd { 12 } else { 4 })?
        .checked_add(triangles.checked_mul(if amd { 4 } else { 6 })?)?;
    if count > if amd { 268_435_456 } else { u32::MAX as usize } {
        return None;
    }
    Some(count)
}

#[test]
fn packed_pool_limits() {
    let limit = 1 << 28;
    assert_eq!(gpu_growth(128, 64, 64, limit), Some(128));
    assert_eq!(gpu_growth(128, 65, 64, limit), Some(192));
    assert_eq!(gpu_growth(limit - 1, limit - 64, 64, limit), Some(limit));
    assert_eq!(gpu_growth(limit, limit - 63, 64, limit), None);
    assert_eq!(gpu_growth(limit + 1, 0, 64, limit), None);
    assert_eq!(gpu4_pool(1, limit / 4 - 3, true), Some(limit));
    assert_eq!(gpu4_pool(1, limit / 4 - 2, true), None);
    assert_eq!(gpu4_pool(usize::MAX, 1, false), None);
    assert_eq!(gpu4_pool(1, usize::MAX, true), None);
}

// Both wide and packed buffers are sized in logical slots. The allocator
// may supply extra capacity, which must never affect reuse decisions.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r == (requested <= slots),
))]
pub(crate) fn reuse_supplied(slots: usize, requested: usize) -> bool {
    slots >= requested
}

// The high bits of a CPU child reference hold flags. BVH8 also stores
// one null leaf at the end of the traversal data.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires 1 <= node_lines <= 8, 1 <= leaf_lines <= 8,
    ensures
        r.is_some() == (interiors * node_lines + (leaves + (if eight {1int} else {0int})) * leaf_lines <= 0x1fffffff),
        r.is_some() ==> r.unwrap() == interiors * node_lines + (leaves + (if eight {1int} else {0int})) * leaf_lines,
))]
pub(crate) fn cpu_lines(
    interiors: usize,
    leaves: usize,
    node_lines: usize,
    leaf_lines: usize,
    eight: bool,
) -> Option<usize> {
    #[cfg(verus_keep_ghost)]
    proof! {
        let slots = leaves + (if eight {1int} else {0int});
        assert(slots * leaf_lines >= slots) by(nonlinear_arith)
            requires slots >= 0, leaf_lines >= 1;
    }
    let nodes = interiors.checked_mul(node_lines)?;
    let slots = leaves.checked_add(if eight { 1 } else { 0 })?;
    let total = nodes.checked_add(slots.checked_mul(leaf_lines)?)?;
    if total > 0x1fffffff {
        None
    } else {
        Some(total)
    }
}

#[test]
fn cpu_line_limits() {
    assert_eq!(cpu_lines(1, 0x1ffffffd, 2, 1, false), Some(0x1fffffff));
    assert_eq!(cpu_lines(1, 0x1ffffffd, 2, 1, true), None);
    assert_eq!(cpu_lines(1, usize::MAX, 2, 3, true), None);
    assert_eq!(cpu_lines(usize::MAX, 1, 2, 3, false), None);
}

// The conversion stacks allocate all columns together and copy exactly
// the previous number of entries before pushing one more node.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires capacity > 0,
    ensures
        r.is_some() == (2 * capacity <= u32::MAX),
        r.is_some() ==> r.unwrap() == 2 * capacity,
        r.is_some() ==> capacity + 1 <= r.unwrap(),
))]
pub(crate) fn doubled_stack(capacity: usize) -> Option<usize> {
    if capacity > (u32::MAX / 2) as usize {
        None
    } else {
        Some(capacity * 2)
    }
}

// GatherSlots walks down the table until splitting is cheaper than reusing
// the result for a smaller budget. A one-slot result emits the node itself.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires 1 <= budget <= 8,
        forall|i:int| 1 <= i < 8 ==> left@[i] <= i,
    ensures
        r.is_none() == (forall|i:int| 1 <= i < budget ==> left@[i] == 0),
        r.is_some() ==> 0 < r.unwrap().0 < budget && 0 < r.unwrap().1 < budget,
        r.is_some() ==> r.unwrap().0 + r.unwrap().1 <= budget,
        r.is_some() ==> left@[r.unwrap().0 + r.unwrap().1 - 1] == r.unwrap().0,
        r.is_some() ==> forall|i:int| r.unwrap().0 + r.unwrap().1 <= i < budget ==> left@[i] == 0,
))]
pub(crate) fn dobb_slots(left: &[u8; 8], budget: usize) -> Option<(usize, usize)> {
    let mut slots = budget;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant 1 <= slots <= budget <= 8,
            forall|i:int| 1 <= i < 8 ==> left@[i] <= i,
            forall|i:int| slots <= i < budget ==> left@[i] == 0,
        decreases slots,
    ))]
    while slots > 1 {
        let take = left[slots - 1] as usize;
        if take != 0 {
            return Some((take, slots - take));
        }
        slots -= 1;
    }
    None
}

#[test]
fn dobb_slot_fallback() {
    let choices = [0, 0, 1, 0, 3, 0, 0, 0];
    assert_eq!(dobb_slots(&choices, 8), Some((3, 2)));
    assert_eq!(dobb_slots(&choices, 4), Some((1, 2)));
    assert_eq!(dobb_slots(&choices, 2), None);
}

#[cfg(verus_keep_ghost)]
verus! {
pub(crate) open spec fn slot_set(mask: u8, j: u8) -> bool {
    (mask & (1u8 << j)) != 0
}
}

// OccupiedMask excludes no slots. LeafMask excludes the interior slots.
// A metadata byte contributes one bit regardless of its encoded offset.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(mask =>
    ensures forall|j:u8| j < 8 ==> #[trigger] slot_set(mask, j) ==
        (meta@[j as int] != 0 && (exclude & (1u8 << j)) == 0),
))]
pub(crate) fn dobb_mask(meta: &[u8; 8], exclude: u8) -> u8 {
    #[cfg(verus_keep_ghost)]
    proof! {
        assert forall|j:u8| !slot_set(0, j) by {
            assert(0u8 & (1u8 << j) == 0) by(bit_vector);
        }
    }
    let mut mask = 0u8;
    let mut i = 0u8;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant i <= 8,
            forall|j:u8| j < 8 ==> #[trigger] slot_set(mask, j) ==
                (j < i && meta@[j as int] != 0),
        decreases 8 - i,
    ))]
    while i < 8 {
        let bit = (meta[i as usize] != 0) as u8;
        let next = mask | (bit << i);
        #[cfg(verus_keep_ghost)]
        proof! {
            assert forall|j:u8| j < 8 implies #[trigger] slot_set(next, j) ==
                (j <= i && meta@[j as int] != 0) by {
                assert(slot_set(mask, j) == (j < i && meta@[j as int] != 0));
                assert((bit != 0) == (meta@[i as int] != 0));
                assert(((next & (1u8 << j)) != 0) ==
                    ((mask & (1u8 << j)) != 0 || (j == i && bit != 0))) by(bit_vector)
                    requires next == mask | (bit << i), bit <= 1, i < 8, j < 8;
            }
        }
        mask = next;
        i += 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert forall|j:u8| j < 8 implies #[trigger] slot_set(mask & !exclude, j) ==
            (meta@[j as int] != 0 && (exclude & (1u8 << j)) == 0) by {
            assert(slot_set(mask, j) == (meta@[j as int] != 0));
            assert((((mask & !exclude) & (1u8 << j)) != 0) ==
                ((mask & (1u8 << j)) != 0 && (exclude & (1u8 << j)) == 0)) by(bit_vector);
        }
    }
    mask & !exclude
}

// DOBB_LUT::BuildRotationLUT can reuse an existing component even when
// the table is full. Only a fresh insertion needs a spare entry.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires used <= 44, found.is_some() ==> found.unwrap() < used,
    ensures
        r.is_none() == (used == 44 && found.is_none()),
        r.is_some() ==> r.unwrap().0 < r.unwrap().1 <= 44,
        found.is_some() ==> r.is_some() && r.unwrap().0 == found.unwrap() && r.unwrap().1 == used,
        found.is_none() && used < 44 ==> r.is_some() && r.unwrap().0 == used && r.unwrap().1 == used + 1,
))]
pub(crate) fn dobb_component(used: usize, found: Option<usize>) -> Option<(u8, usize)> {
    if let Some(index) = found {
        Some((index as u8, used))
    } else if used < 44 {
        Some((used as u8, used + 1))
    } else {
        None
    }
}

#[test]
fn rotation_table_capacity() {
    for used in 0..=44 {
        for index in 0..used {
            assert_eq!(dobb_component(used, Some(index)), Some((index as u8, used)));
        }
        assert_eq!(
            dobb_component(used, None),
            (used < 44).then_some((used as u8, used + 1))
        );
    }
}
