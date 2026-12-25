#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// Compare the IEEE-754 words in a complete block. A non-short-circuit
// reduction allows LLVM to compare many lanes per instruction.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r == (exists|j: int| 0 <= j < 64 && words@[j] == 0x8000_0000u32),
))]
pub(super) fn contains_negative_zero(words: &[u32; 64]) -> bool {
    let mut i = 0;
    let mut seen = false;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            i <= 64,
            seen == (exists|j: int| 0 <= j < i && words@[j] == 0x8000_0000u32),
        decreases 64 - i,
    ))]
    while i < 64 {
        seen |= words[i] == 0x8000_0000;
        i += 1;
    }
    seen
}
