#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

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
    (if wide_map != 0 { wide_map } else { retained }, retained)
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
