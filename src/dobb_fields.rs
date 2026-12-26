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

// Interleaved minima and maxima for the thirteen proxy axes.
#[cfg_attr(verus_keep_ghost, verus_spec(e =>
    requires axis < 13,
    ensures e < 26, e / 2 == axis, (e % 2 == 1) == positive,
))]
#[inline]
pub(crate) fn dobb_endpoint(axis: u8, positive: bool) -> u8 {
    axis * 2 + positive as u8
}

// The slab test produces one low bit per byte. Shift these to the top
// byte in ascending slot order, then split the mask as in IsOccluded.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(m =>
    requires lanes & 0x0101010101010101u64 == lanes,
    ensures m.0 & m.1 == 0, m.0 & interior == 0, m.1 & interior == m.1,
        forall|i:u32| #![auto] i < 8 ==> (((m.0 | m.1) >> i) & 1u8) as u64
            == (lanes >> (8 * i)) & 1u64,
))]
pub(crate) fn dobb_shadow_masks(lanes: u64, interior: u8) -> (u8, u8) {
    let product = lanes.wrapping_mul(0x0102_0408_1020_4080);
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(product >> 56 <= 255u64) by(bit_vector);
    }
    let hits = (product >> 56) as u8;
    let leaves = hits & !interior;
    let branches = hits & interior;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(leaves & branches == 0 && leaves & interior == 0
            && branches & interior == branches && leaves | branches == hits)
            by(bit_vector)
            requires leaves == hits & !interior, branches == hits & interior;
        assert forall|i:u32| #![auto] i < 8 implies (((leaves | branches) >> i) & 1u8) as u64
            == (lanes >> (8 * i)) & 1u64 by {
            assert((((hits >> i) & 1u8) as u64) == ((lanes >> (8u32 * i)) & 1u64))
                by(bit_vector)
                requires i < 8, lanes & 0x0101010101010101u64 == lanes,
                    hits == ((lanes.wrapping_mul(0x0102040810204080u64) >> 56) as u8);
        }
    }
    (leaves, branches)
}

#[test]
fn shadow_slot_order() {
    for hits in 0..=255u8 {
        let lanes = u64::from_le_bytes(std::array::from_fn(|i| (hits >> i) & 1));
        for interior in 0..=255u8 {
            let (leaf, branch) = dobb_shadow_masks(lanes, interior);
            assert_eq!((leaf, branch), (hits & !interior, hits & interior));
        }
    }
}
