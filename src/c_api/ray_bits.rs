// tinybvh_isnan checks the IEEE-754 exponent and fraction after VALIDATE_RAY
// sums the ray components. The proof covers every encoding of the sum.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r == ((bits & 0x7fff_ffffu32) > 0x7f80_0000u32),
))]
pub(crate) fn nan32(bits: u32) -> bool {
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(((bits & 0x7f80_0000u32) == 0x7f80_0000u32 && (bits & 0x007f_ffffu32) != 0)
            <==> (bits & 0x7fff_ffffu32) > 0x7f80_0000u32) by(bit_vector);
    }
    (bits & 0x7f80_0000) == 0x7f80_0000 && (bits & 0x007f_ffff) != 0
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r == ((bits & 0x7fff_ffff_ffff_ffffu64) > 0x7ff0_0000_0000_0000u64),
))]
pub(crate) fn nan64(bits: u64) -> bool {
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(((bits & 0x7ff0_0000_0000_0000u64) == 0x7ff0_0000_0000_0000u64
            && (bits & 0x000f_ffff_ffff_ffffu64) != 0)
            <==> (bits & 0x7fff_ffff_ffff_ffffu64) > 0x7ff0_0000_0000_0000u64) by(bit_vector);
    }
    (bits & 0x7ff0_0000_0000_0000) == 0x7ff0_0000_0000_0000 && (bits & 0x000f_ffff_ffff_ffff) != 0
}
