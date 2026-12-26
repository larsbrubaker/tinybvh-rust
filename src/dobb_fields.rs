#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// The floating-point comparison is an input. A forced internal box never
// rotates unless at least one child is a leaf.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires candidate < 104,
    ensures
        (r == 255) == (!below || (force && !has_leaf)),
        r != 255 ==> r == candidate && r < 104,
))]
#[inline]
pub(crate) fn dobb_rotation(candidate: u8, force: bool, has_leaf: bool, below: bool) -> u8 {
    if below && (!force || has_leaf) {
        candidate
    } else {
        255
    }
}

// Interior offsets use the low 24 bits. The high byte selects a frame,
// with 255 denoting the identity transform.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r == ((base & 0xffffff) | ((rotation as u32) << 24)),
))]
#[inline]
pub(crate) fn dobb_address(base: u32, rotation: u8) -> u32 {
    (base & 0xffffff) | ((rotation as u32) << 24)
}

// Linear address of a rotation sample in the 16 × 16 × 32 grid.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires angle < 16, polar < 16, azimuth < 32,
    ensures r < 8192, r / 512 == angle, (r / 32) % 16 == polar, r % 32 == azimuth,
))]
#[inline]
pub(crate) fn dobb_cell(angle: usize, polar: usize, azimuth: usize) -> usize {
    (angle * 16 + polar) * 32 + azimuth
}
