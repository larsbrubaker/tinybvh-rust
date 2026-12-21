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
