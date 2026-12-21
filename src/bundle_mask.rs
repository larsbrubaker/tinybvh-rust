#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// One bit per packet of eight rays. Right-shifting the full mask avoids
// a shift by 32 when the bundle contains all 256 rays.
#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    requires 8 <= n <= 256, n % 8 == 0,
    ensures r == (0xffffffffu32 >> ((32u32 - (n / 8) as u32) as u32)),
))]
#[inline]
pub(crate) fn bundle_mask(n: usize) -> u32 {
    assert!(n != 0 && n <= 256 && n / 8 * 8 == n);
    u32::MAX >> (32 - (n / 8) as u32)
}

// Each group contains eight contiguous rays in the original bundle.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires packet < 32, lane < 8,
    ensures r < 256, r / 8 == packet, r % 8 == lane,
))]
#[inline]
pub(crate) fn bundle_lane(packet: usize, lane: usize) -> usize {
    packet * 8 + lane
}

// WiVeC visits occupied eight-ray packets from low to high.
#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    requires bits != 0,
    ensures r == (bits & ((bits-1u32) as u32)),
))]
#[inline]
pub(crate) fn remaining_packets(bits: u32) -> u32 {
    bits & (bits - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundle_walk_visits_every_ray_once_in_original_order() {
        for n in (8..=256).step_by(8) {
            let mut bits = bundle_mask(n);
            let mut next = 0;
            while bits != 0 {
                let p = bits.trailing_zeros() as usize;
                for k in 0..8 {
                    assert_eq!(bundle_lane(p, k), next);
                    next += 1;
                }
                bits = remaining_packets(bits);
            }
            assert_eq!(next, n);
        }
    }
}
