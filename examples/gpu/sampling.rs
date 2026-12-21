#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// wavefront.cl uses height for both the quotient and the remainder,
// even on a non-square frame. Each sample reads two consecutive pages.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires height > 0, 1 <= spp <= 4,
    ensures
        r.0 % 4 == 0,
        r.0 / 65536 == (spp - 1) * 2,
        (r.0 / 512) % 128 == (id / height) % 128,
        (r.0 / 4) % 128 == (id % height) % 128,
        r.1 == r.0 + 65536,
        r.1 + 4 <= 524288,
))]
#[inline]
pub fn noise_offsets(id: u32, height: u32, spp: u32) -> (usize, usize) {
    let x = (id % height) % 128;
    let y = (id / height) % 128;
    let first = ((spp - 1) * 131072 + y * 512 + x * 4) as usize;
    (first, first + 65536)
}

#[cfg(test)]
#[test]
fn cover_all_noise_words_once() {
    let mut seen = vec![false; 128 * 128 * 8];
    for spp in 1..=4 {
        for i in 0..128 * 128 {
            let (a, b) = noise_offsets(i, 128, spp);
            for at in [a, b] {
                assert_eq!(at % 4, 0);
                assert!(!std::mem::replace(&mut seen[at / 4], true));
            }
        }
    }
    assert!(seen.into_iter().all(|v| v));
    assert_eq!(noise_offsets(720, 720, 1), (512, 66048));
    assert_eq!(noise_offsets(u32::MAX, 128, 4), (458748, 524284));
}
