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

// Arithmetic on inactive SIMD lanes must also be defined. Regroup the
// two subtractions so a shared edge (row == n) needs no special case.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        row == 0x80000000 && diag == row && col == row && 1 <= n <= 46340 ==>
            r == 0x80000001 - n,
        row <= 46340 && diag <= 46340 && col <= 46340 && 1 <= n <= 46340 &&
            row * row + col + diag + row + 1 >= n ==>
            r == row * row + col + diag - (n - 1 - row),
))]
pub(crate) fn index(row: u32, diag: u32, col: u32, n: u32) -> u32 {
    #[cfg(verus_keep_ghost)]
    proof! {
        if row == 0x80000000 {
            assert(row.wrapping_mul(row) == 0u32) by(bit_vector) requires row == 0x80000000u32;
            assert(row.wrapping_add(row) == 0u32) by(bit_vector) requires row == 0x80000000u32;
        }
        assert(row <= 46340 ==> row * row <= 2147395600) by(nonlinear_arith);
    }
    row.wrapping_mul(row)
        .wrapping_add(row)
        .wrapping_add(col)
        .wrapping_add(diag)
        .wrapping_add(1)
        .wrapping_sub(n)
}
