#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// Padding is per primitive. An edge can select a word after that primitive's
// nominal range, so check the absolute word against the entire supplied map.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r.is_some() == (prim * stride + index / 32 <= usize::MAX),
        r.is_some() ==> r.unwrap().0 == prim * stride + index / 32,
        r.is_some() ==> r.unwrap().1 == index % 32,
        r.is_some() ==> r.unwrap().1 < 32,
))]
pub(crate) fn location(prim: usize, stride: usize, index: u32) -> Option<(usize, u32)> {
    let (word, bit) = crate::partition::map_bit(index);
    let base = prim.checked_mul(stride)?;
    Some((base.checked_add(word as usize)?, bit))
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires bit < 32,
    ensures r == (((word >> bit) & 1u32) == 1u32),
))]
pub(crate) fn opaque(word: u32, bit: u32) -> bool {
    #[cfg(verus_keep_ghost)]
    proof! {
        assert((word & (1u32 << bit) != 0u32) == (((word >> bit) & 1u32) == 1u32))
            by(bit_vector) requires bit < 32u32;
    }
    word & (1u32 << bit) != 0
}
