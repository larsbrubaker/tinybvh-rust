#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// MBVH::Build replaces a borrowed BVH before PassSettingsTo, which
// never forwards maps. ConvertFrom then inherits any surviving binary
// map if the wide layout has none. Assumes simultaneously attached
// maps are compatible, as required by CopyBasePropertiesFrom.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r.1 == (owns_binary && binary_map),
        r.0 == (wide_map || r.1),
))]
pub(crate) fn after_rebuild(owns_binary: bool, wide_map: bool, binary_map: bool) -> (bool, bool) {
    let retained = owns_binary && binary_map;
    (wide_map || retained, retained)
}
