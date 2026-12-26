#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg_attr(verus_keep_ghost, verus_spec(c =>
    requires tile < 20, pixel < 20,
    ensures c < 400, c / 20 == tile, c % 20 == pixel,
))]
#[inline]
fn coordinate(tile: usize, pixel: usize) -> usize {
    tile * 20 + pixel
}

// Each output coordinate recovers both the tile and the pixel within it.
#[cfg_attr(verus_keep_ghost, verus_spec(p =>
    requires tile < 400, pixel < 400,
    ensures p < 160000,
        (p / 400) / 20 == tile / 20,
        (p % 400) / 20 == tile % 20,
        (p / 400) % 20 == pixel / 20,
        (p % 400) % 20 == pixel % 20,
))]
#[inline]
pub fn offset(tile: usize, pixel: usize) -> usize {
    let y = coordinate(tile / 20, pixel / 20);
    let x = coordinate(tile % 20, pixel % 20);
    let p = y * 400 + x;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(p / 400 == y);
        assert(p % 400 == x);
    }
    p
}
