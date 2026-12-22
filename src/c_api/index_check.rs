#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// The C protocol reports the flattened index of the first bad corner.
// Return the length if every corner can be looked up.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r <= ids@.len(),
        forall|j: int| 0 <= j < r ==> ids@[j] < vertices,
        r < ids@.len() ==> ids@[r as int] >= vertices,
))]
pub(super) fn valid_prefix(ids: &[u64], vertices: u64) -> usize {
    let mut i = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            i <= ids@.len(),
            forall|j: int| 0 <= j < i ==> ids@[j] < vertices,
        decreases ids@.len() - i,
    ))]
    while i < ids.len() {
        if ids[i] >= vertices {
            return i;
        }
        i += 1;
    }
    i
}

// The single-precision ABI counts vertices and corners with u32 indices.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r <= ids@.len(),
        forall|j: int| 0 <= j < r ==> ids@[j] < vertices,
        r < ids@.len() ==> ids@[r as int] >= vertices,
))]
pub(super) fn valid_prefix_single(ids: &[u32], vertices: u32) -> usize {
    let mut i = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            i <= ids@.len(),
            forall|j: int| 0 <= j < i ==> ids@[j] < vertices,
        decreases ids@.len() - i,
    ))]
    while i < ids.len() {
        if ids[i] >= vertices {
            return i;
        }
        i += 1;
    }
    i
}

/// A placement record for [crate::c_api::DoubleHandle::build_tlas]. The caller sets
/// transform, BLAS index and mask. A successful build writes the inverse
/// and world-space bounds back into this record.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DoubleInstance {
    pub transform: [f64; 16],
    pub inverse: [f64; 16],
    pub aabb_min: [f64; 3],
    pub blas_index: u64,
    pub aabb_max: [f64; 3],
    pub mask: u32,
}

// Validate every reference before the caller updates placement records.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r <= items@.len(),
        forall|j: int| 0 <= j < r ==> #[trigger] items@[j].blas_index < count,
        r < items@.len() ==> items@[r as int].blas_index >= count,
))]
pub(super) fn valid_placements(items: &[DoubleInstance], count: usize) -> usize {
    let mut i = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            i <= items@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] items@[j].blas_index < count,
        decreases items@.len() - i,
    ))]
    while i < items.len() {
        if items[i].blas_index >= count as u64 {
            return i;
        }
        i += 1;
    }
    i
}

/// A placement record for [crate::c_api::SingleHandle::build_tlas]. The caller sets
/// transform, BLAS index and mask. A successful build writes the inverse
/// and world-space bounds back into this record.
#[cfg_attr(verus_keep_ghost, verus_verify)]
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SingleInstance {
    pub transform: [f32; 16],
    pub inverse: [f32; 16],
    pub aabb_min: [f32; 3],
    pub blas_index: u32,
    pub aabb_max: [f32; 3],
    pub mask: u32,
}

// Validate every reference before the caller updates placement records.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r <= items@.len(),
        forall|j: int| 0 <= j < r ==> #[trigger] items@[j].blas_index < count,
        r < items@.len() ==> items@[r as int].blas_index >= count,
))]
pub(super) fn valid_single_placements(items: &[SingleInstance], count: usize) -> usize {
    let mut i = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            i <= items@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] items@[j].blas_index < count,
        decreases items@.len() - i,
    ))]
    while i < items.len() {
        if items[i].blas_index as usize >= count {
            return i;
        }
        i += 1;
    }
    i
}
