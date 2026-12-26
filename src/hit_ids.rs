// Ray::SetHitPrim writes both fields from the current BLAS, regardless
// of which primitive or instance was in the previous hit.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(
    ensures *final(prim) == id, *final(inst) == instance,
))]
pub(crate) fn set32(prim: &mut u32, inst: &mut u32, id: u32, instance: u32) {
    *prim = id;
    *inst = instance;
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(
    ensures *final(prim) == id, *final(inst) == instance,
))]
pub(crate) fn set64(prim: &mut u64, inst: &mut u64, id: u64, instance: u64) {
    *prim = id;
    *inst = instance;
}

// The native wide SIMD kernels add the unmasked leaf ID in uint32_t.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires 0 < shift < 32,
    ensures r == (((instance << shift) as u64 + primitive as u64) as u32),
))]
pub(crate) fn pack_simd_leaf(instance: u32, primitive: u32, shift: u32) -> u32 {
    (u64::from(instance << shift) + u64::from(primitive)) as u32
}

#[cfg(verus_keep_ghost)]
verus! {
fn simd_leaf_agrees_when_id_fits(instance:u32, id:u32, shift:u32)
    requires 0 < shift < 32,
        id <= (u32::MAX >> (32u32 - shift)),
{
    let native = pack_simd_leaf(instance, id, shift);
    let scalar = crate::partition::pack(instance, id, shift);
    assert(native == scalar) by(bit_vector)
        requires 0 < shift < 32,
            id <= (u32::MAX >> ((32u32 - shift) as u32)),
            native == (((instance << shift) as u64 + id as u64) as u32),
            scalar == ((instance << shift) | (id & (u32::MAX >> ((32u32 - shift) as u32))));
}

// C++ adds a masked primitive to a pre-shifted instance. Rust keeps the
// two full IDs until packing. The disjoint fields make addition exact.
fn packed_set_hit(mut prim: u32, mut inst: u32, id: u32, instance: u32, shift: u32)
    requires 0 < shift < 32,
{
    set32(&mut prim, &mut inst, id, instance);
    let word = crate::partition::pack(inst, prim, shift);
    let mask = u32::MAX >> (32u32 - shift);
    assert(word == (instance << shift) + (id & mask)) by(bit_vector)
        requires 0 < shift < 32,
            mask == u32::MAX >> ((32u32 - shift) as u32),
            word == ((instance << shift) | (id & mask));
}
}
