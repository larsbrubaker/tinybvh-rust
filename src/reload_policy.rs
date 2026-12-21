#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// Member BVH::Load checks external counts before releasing the old
// storage. The remaining incompatibilities are checked after release.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) enum Action {
    Keep,
    Clear,
    Decode,
}

#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        (r is Keep) == (supplied.is_some() && supplied.unwrap().0 != count),
        (r is Clear) == (
            (supplied.is_none() || supplied.unwrap().0 == count) &&
            (tlas || (if supplied.is_some() { supplied.unwrap().1 != indexed } else { !embedded }))
        ),
        (r is Decode) == (!tlas &&
            (if supplied.is_some() { supplied.unwrap() == (count,indexed) } else { embedded })),
))]
pub(crate) fn action(
    supplied: Option<(usize, bool)>,
    count: usize,
    indexed: bool,
    embedded: bool,
    tlas: bool,
) -> Action {
    if let Some((expected, want_indices)) = supplied {
        if expected != count {
            return Action::Keep;
        }
        if want_indices != indexed {
            return Action::Clear;
        }
    } else if !embedded {
        return Action::Clear;
    }
    if tlas {
        Action::Clear
    } else {
        Action::Decode
    }
}

// As in the C++ slice overload, a partial final triple is not a face.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        3 * r <= vertices < 3 * r + 3,
        forall |i: usize| i < r ==> #[trigger] (3 * i + 2) < vertices,
))]
#[inline]
pub(crate) fn triangle_count(vertices: usize) -> usize {
    vertices / 3
}
