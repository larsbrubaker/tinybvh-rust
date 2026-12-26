#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// Recover the tile, pixel in tile and sample in pixel from a supersampled
// coordinate. In particular, taking every eighth sample selects (0,0), (0,2).
#[cfg_attr(verus_keep_ghost, verus_spec(p =>
    requires i < 2457600,
    ensures p.0 < 1920, p.1 < 1280,
        (p.1 / 16) * 120 + p.0 / 16 == i / 256,
        ((p.1 / 4) % 4) * 4 + (p.0 / 4) % 4 == (i / 16) % 16,
        (p.1 % 4) * 4 + p.0 % 4 == i % 16,
        ((p.1 / 16) * 120 + p.0 / 16) * 256
            + (((p.1 / 4) % 4) * 4 + (p.0 / 4) % 4) * 16
            + (p.1 % 4) * 4 + p.0 % 4 == i,
        i % 8 == 0 ==> p.0 % 4 == 0 && (p.1 % 4 == 0 || p.1 % 4 == 2),
))]
#[inline]
pub fn sample(i: usize) -> (usize, usize) {
    let tile = i / 256;
    let pixel = (i / 16) % 16;
    let x = (tile % 120) * 4 + pixel % 4;
    let y = (tile / 120) * 4 + pixel / 4;
    let u = x * 4 + i % 4;
    let v = y * 4 + (i % 16) / 4;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(u / 4 == x && v / 4 == y);
        assert(u / 16 == tile % 120 && v / 16 == tile / 120);
        assert((v / 16) * 120 + u / 16 == tile);
        assert((y % 4) * 4 + x % 4 == pixel);
        assert((v % 4) * 4 + u % 4 == i % 16);
        assert(tile * 16 + pixel == i / 16);
        assert((i / 16) * 16 + i % 16 == i);
    }
    (u, v)
}

#[test]
fn camera_visits_each_sample_once() {
    let mut seen = vec![false; 1920 * 1280];
    for i in 0..seen.len() {
        let (x, y) = sample(i);
        let at = y * 1920 + x;
        assert!(!seen[at], "duplicate sample ({x}, {y})");
        seen[at] = true;
        assert_eq!(i % 8 == 0, x % 4 == 0 && y % 2 == 0);
    }
    assert!(seen.into_iter().all(|visited| visited));
}
