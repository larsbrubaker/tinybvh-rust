// Tick short-circuits the post-increment of frameIdx on camera motion.
// samples is the divisor of the displayed frame, before C++ increments spp.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[derive(Clone, Copy, Default)]
pub struct Progress {
    pub index: u32,
    pub samples: u32,
}

impl Progress {
    pub fn advance(self, moved: bool) -> Self {
        let (index, samples) = advance(self.index, self.samples, moved);
        Self { index, samples }
    }
}

#[cfg_attr(verus_keep_ghost, verus_spec(next =>
    requires index < u32::MAX, samples < u32::MAX,
    ensures next.0 == index + (if moved { 0int } else { 1int }),
        next.1 > 0,
        (moved || index == 0) ==> next.1 == 1,
        (!moved && index != 0) ==> next.1 == samples + 1,
))]
fn advance(index: u32, samples: u32, moved: bool) -> (u32, u32) {
    let n = if moved { index } else { index + 1 };
    let count = if moved || index == 0 { 1 } else { samples + 1 };
    (n, count)
}

// The original seed expression uses signed int arithmetic. Bound the proof
// by its last defined frame for all 40 x 30 tiles. Rust wraps beyond it.
#[cfg_attr(verus_keep_ghost, verus_spec(seed =>
    requires tile < 1200, index <= 1895088,
    ensures seed == (tile + 17) * 171717 + index * 1023,
        seed > 0, seed <= i32::MAX,
))]
pub fn tile_seed(tile: usize, index: u32) -> u32 {
    ((tile as u32 + 17) * 171717).wrapping_add(index.wrapping_mul(1023))
}

#[cfg(test)]
#[test]
fn movement_and_idle_runs() {
    // Independently count idle ticks and the suffix after the last reset.
    for motions in 0u32..4096 {
        let mut progress = Progress::default();
        let mut start = 0;
        for tick in 0..12 {
            let moved = motions & (1 << tick) != 0;
            if moved || (motions & ((1 << tick) - 1)).count_ones() == tick {
                start = tick;
            }
            progress = progress.advance(moved);
            assert_eq!(progress.samples, tick - start + 1);
            assert_eq!(
                progress.index,
                (!motions & ((1 << (tick + 1)) - 1)).count_ones()
            );
        }
    }
    for index in [0, 1, 1895088, 1895089, u32::MAX] {
        for tile in 0..1200 {
            let seed = (tile as u64 + 17) * 171717 + u64::from(index) * 1023;
            assert_eq!(tile_seed(tile, index), seed as u32);
        }
    }
}
