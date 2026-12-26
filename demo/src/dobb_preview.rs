// The preview reuses the top-left 5 × 5 tiles of the 20 × 20 seed grid.
// Inverting each address recovers the tile and pixel, so no two writes alias.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg_attr(verus_keep_ghost, verus_spec(t =>
    requires id < 25,
    ensures t < 400, t / 20 == id / 5, t % 20 == id % 5,
))]
#[inline]
pub fn source(id: usize) -> usize {
    id / 5 * 20 + id % 5
}

#[cfg_attr(verus_keep_ghost, verus_spec(byte =>
    requires x < 100, y < 100,
    ensures byte + 4 <= 40000, byte % 4 == 0,
            byte / 400 == y, (byte / 4) % 100 == x,
))]
#[inline]
fn address(x: usize, y: usize) -> usize {
    (y * 100 + x) * 4
}

#[cfg_attr(verus_keep_ghost, verus_spec(byte =>
    requires id < 25, pixel < 400,
    ensures byte + 4 <= 40000, byte % 4 == 0,
        (byte / 400) / 20 == id / 5,
        ((byte / 4) % 100) / 20 == id % 5,
        (byte / 400) % 20 == pixel / 20,
        ((byte / 4) % 100) % 20 == pixel % 20,
))]
#[inline]
pub fn rgba(id: usize, pixel: usize) -> usize {
    let y = id / 5 * 20 + pixel / 20;
    let x = id % 5 * 20 + pixel % 20;
    address(x, y)
}
