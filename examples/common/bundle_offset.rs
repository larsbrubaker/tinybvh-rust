// A bundle occupies 16 columns on four consecutive rows of the local band.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(offset =>
    requires x <= 784, lane < 64,
    ensures offset + 4 <= 800 * 4 * 4,
        offset % 4 == 0,
        offset / 3200 == lane / 16,
        (offset % 3200) / 4 == x + lane % 16,
))]
pub fn byte_index(x: usize, lane: usize) -> usize {
    (x + lane % 16 + 800 * (lane / 16)) * 4
}

#[cfg(test)]
#[test]
fn all_bundles_cover_one_band_once() {
    let mut seen = [false; 800 * 4];
    for x in (0..800).step_by(16) {
        for lane in 0..64 {
            let offset = byte_index(x, lane);
            assert_eq!(offset % 4, 0);
            assert!(!std::mem::replace(&mut seen[offset / 4], true));
        }
    }
    assert!(seen.into_iter().all(|covered| covered));
}
