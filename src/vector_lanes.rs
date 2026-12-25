// W may hold a primitive ID or packed metadata. Preserve it independently
// of the coordinate lanes, even when it encodes a floating-point NaN.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r[0] == xyz[0], r[1] == xyz[1], r[2] == xyz[2], r[3] == w,
))]
pub(crate) fn pack<T: Copy>(xyz: [T; 3], w: T) -> [T; 4] {
    [xyz[0], xyz[1], xyz[2], w]
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r[0] == v[0], r[1] == v[1], r[2] == v[2],
))]
pub(crate) fn xyz<T: Copy>(v: [T; 4]) -> [T; 3] {
    [v[0], v[1], v[2]]
}

// Bounds are relative to the slice, independent of the base alignment.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires width == 4 || width == 8,
    ensures r.is_some() == (lane * width + width <= bytes),
        r.is_some() ==> r.unwrap() == lane * width,
        r.is_some() ==> r.unwrap() + width <= bytes,
))]
pub(crate) fn offset(bytes: usize, lane: usize, width: usize) -> Option<usize> {
    let start = lane.checked_mul(width)?;
    let end = start.checked_add(width)?;
    if end <= bytes {
        Some(start)
    } else {
        None
    }
}
