#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// wavefront2.cl stores a 24-bit pixel ID above the depth and flags.
// Generate starts at depth 0 with PATH_LAST_SPECULAR set.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires pixel < 0x1000000,
    ensures r == (pixel << 8) | 1u32,
))]
pub fn initial_state(pixel: u32) -> u32 {
    (pixel << 8) | 1
}

// One exponent parity and the 23 mantissa bits select a cubic interval
// and its local coordinate. Exponent scaling is handled separately.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r.0 == ((relative & 0xffffffu32) >> 14),
            r.1 == (relative & 0x3fffu32),
))]
pub fn interval(relative: u32) -> (u32, u32) {
    ((relative & 0xffffff) >> 14, relative & 0x3fff)
}

// Reuse the primary pixel ID when Shade updates the depth and material flags.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires depth < 16, flags < 16,
    ensures r == (primary & 0xffffff00u32) | (depth << 4) | flags,
))]
pub fn bounce(primary: u32, depth: u32, flags: u32) -> u32 {
    (primary & 0xffffff00) | (depth << 4) | flags
}
