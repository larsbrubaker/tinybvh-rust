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

// Compare the unsigned magnitude of the rounded reciprocal to the
// encoding of 2^100 or 2^1000. NaNs sort above infinity. Use the sign
// of the input on saturation, even if division changed a NaN's sign.

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    ensures
        (out & 0x7fff_ffffu32) <= 0x7180_0000u32,
        (reciprocal & 0x7fff_ffffu32) <= 0x7180_0000u32 ==> out == reciprocal,
        (reciprocal & 0x7fff_ffffu32) > 0x7180_0000u32 ==>
            (out & 0x7fff_ffffu32) == 0x7180_0000u32 &&
            (out & 0x8000_0000u32) == (input & 0x8000_0000u32),
))]
pub(crate) fn saturate32(input: u32, reciprocal: u32) -> u32 {
    let limit = 227u32 << 23;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(limit == 0x7180_0000u32) by(bit_vector) requires limit == (227u32 << 23);
    }
    if reciprocal & 0x7fff_ffffu32 <= limit {
        reciprocal
    } else {
        let saturated = limit | (input & 0x8000_0000u32);
        #[cfg(verus_keep_ghost)]
        proof! {
            assert((saturated & 0x7fff_ffffu32) == 0x7180_0000u32 &&
                (saturated & 0x8000_0000u32) == (input & 0x8000_0000u32)) by(bit_vector)
                requires saturated == ((227u32 << 23) | (input & 0x8000_0000u32));
        }
        saturated
    }
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    ensures
        (out & 0x7fff_ffff_ffff_ffffu64) <= 0x7e70_0000_0000_0000u64,
        (reciprocal & 0x7fff_ffff_ffff_ffffu64) <= 0x7e70_0000_0000_0000u64 ==> out == reciprocal,
        (reciprocal & 0x7fff_ffff_ffff_ffffu64) > 0x7e70_0000_0000_0000u64 ==>
            (out & 0x7fff_ffff_ffff_ffffu64) == 0x7e70_0000_0000_0000u64 &&
            (out & 0x8000_0000_0000_0000u64) == (input & 0x8000_0000_0000_0000u64),
))]
pub(crate) fn saturate64(input: u64, reciprocal: u64) -> u64 {
    let limit = 2023u64 << 52;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(limit == 0x7e70_0000_0000_0000u64) by(bit_vector) requires limit == (2023u64 << 52);
    }
    if reciprocal & 0x7fff_ffff_ffff_ffffu64 <= limit {
        reciprocal
    } else {
        let saturated = limit | (input & 0x8000_0000_0000_0000u64);
        #[cfg(verus_keep_ghost)]
        proof! {
            assert((saturated & 0x7fff_ffff_ffff_ffffu64) == 0x7e70_0000_0000_0000u64 &&
                (saturated & 0x8000_0000_0000_0000u64) == (input & 0x8000_0000_0000_0000u64)) by(bit_vector)
                requires saturated == ((2023u64 << 52) | (input & 0x8000_0000_0000_0000u64));
        }
        saturated
    }
}
