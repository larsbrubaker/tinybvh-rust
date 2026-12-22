// tiny_bvh_c.cpp reserves the last byte of its 512-byte diagnostic for NUL.
// Append bytes without interpreting them as characters.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg_attr(verus_keep_ghost, verus_spec(end =>
    requires used <= 511,
    ensures used <= end <= 511,
        end == if used + src@.len() <= 511 { used + src@.len() } else { 511int },
        forall |k: int| 0 <= k < 511 ==> #[trigger] final(dst)@[k] ==
            if used <= k < end { src@[k - used] } else { old(dst)@[k] },
))]
pub(crate) fn append(dst: &mut [u8; 511], used: usize, src: &[u8]) -> usize {
    // This guard also lets LLVM lower the verified loop to memcpy.
    assert!(used <= 511);
    let count = src.len().min(511 - used);
    let mut i = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant i <= count, count <= src@.len(), used + count <= 511,
            forall |k: int| 0 <= k < 511 ==> #[trigger] dst@[k] ==
                if used <= k < used + i { src@[k - used] } else { old(dst)@[k] },
        decreases count - i,
    ))]
    while i < count {
        dst[used + i] = src[i];
        i += 1;
    }
    used + count
}

#[test]
fn byte_prefix_at_every_remaining_capacity() {
    let src = [0xe2, 0x82, 0xac, 0xff].repeat(128);
    for used in 0..=511 {
        let room = 511usize - used;
        for n in [0, room.saturating_sub(1), room, room + 1, src.len()] {
            let mut dst = [0x55; 511];
            let end = append(&mut dst, used, &src[..n]);
            let expected = (used + n).min(511);
            assert_eq!(end, expected);
            assert!(dst[..used].iter().all(|&x| x == 0x55));
            assert_eq!(&dst[used..end], &src[..end - used]);
            assert!(dst[end..].iter().all(|&x| x == 0x55));
        }
    }
}
