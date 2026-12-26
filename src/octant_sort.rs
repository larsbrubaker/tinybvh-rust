// BVH4_CPU::EmitNode sorts four signed integer keys independently in each
// octant. The lane bits have already been inserted into the keys.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

type Row = [i32; 8];

// OCTANT_DISPATCH and the explicit kernels must agree on which
// two-bit field of each BVH4 permutation word to use.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(o =>
    ensures
        o == (if x {1int} else {0int}) + (if y {2int} else {0int}) + (if z {4int} else {0int}),
        o < 8,
        (o & 1usize != 0) == x,
        (o & 2usize != 0) == y,
        (o & 4usize != 0) == z,
))]
pub(crate) fn index(x: bool, y: bool, z: bool) -> usize {
    let o = (if x { 1 } else { 0 }) + (if y { 2 } else { 0 }) + (if z { 4 } else { 0 });
    #[cfg(verus_keep_ghost)]
    proof! {
        assert((o & 1usize != 0) == x && (o & 2usize != 0) == y && (o & 4usize != 0) == z)
            by(bit_vector)
            requires o == (if x { 1usize } else { 0usize }) + (if y { 2usize } else { 0usize }) + (if z { 4usize } else { 0usize });
    }
    o
}

#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(lane =>
    requires oct<8,
    ensures lane == ((word >> (2 * oct)) & 3u32) as usize,
))]
pub(crate) fn permutation_lane(word: u32, oct: usize) -> usize {
    ((word >> (2 * oct)) & 3) as usize
}

// Called only when a deferred entry survives pruning. The SIMD BVH4
// counter in the pinned headers is unsigned even though Intersect returns i32.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(next =>
    ensures
        !after_leaf ==> next == steps,
        after_leaf && steps < u32::MAX ==> next == steps + 1,
        after_leaf && steps == u32::MAX ==> next == 0,
))]
pub(crate) fn resume_pass(steps: u32, after_leaf: bool) -> u32 {
    steps.wrapping_add(after_leaf as u32)
}

// DOBB, scalar BVH8 and SIMD BVH4 opacity lanes store one hit bit
// in the low bit of each byte.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires bits != 0,
    ensures r.0 == bits.trailing_zeros() / 8, r.0 < 8,
            r.1 == bits & ((bits - 1u64) as u64),
            r.1 < bits, r.1 & bits == r.1,
            (bits ^ r.1) & (((bits ^ r.1) - 1u64) as u64) == 0,
))]
pub(crate) fn next_shadow_lane(bits: u64) -> (usize, u64) {
    let rest = bits & (bits - 1);
    #[cfg(verus_keep_ghost)]
    proof! {
        // A strict subset with a power-of-two difference loses exactly one hit.
        assert(rest < bits && rest & bits == rest &&
            (bits ^ rest) & (((bits ^ rest) - 1u64) as u64) == 0)
            by(bit_vector)
            requires bits != 0, rest == bits & ((bits - 1u64) as u64);
    }
    ((bits.trailing_zeros() / 8) as usize, rest)
}

// A full byte mask lets LLVM narrow ARM vector comparisons together.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(byte =>
    ensures byte == (if hit { 255u8 } else { 0u8 }),
))]
pub(crate) fn slab_byte(hit: bool) -> u8 {
    if hit {
        255
    } else {
        0
    }
}

// BVH4 uses one bit per byte for AVX2 shadow slabs and SIMD opacity.
// Keeping other bits clear lets the gather consume each lane once.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(mask =>
    ensures mask == ((if hit[0] {1u32} else {0u32}) |
        (if hit[1] {0x100u32} else {0u32}) |
        (if hit[2] {0x10000u32} else {0u32}) |
        (if hit[3] {0x1000000u32} else {0u32})),
))]
pub(crate) fn shadow_mask(hit: [bool; 4]) -> u32 {
    (if hit[0] { 1u32 } else { 0 })
        | (if hit[1] { 0x100u32 } else { 0 })
        | (if hit[2] { 0x10000u32 } else { 0 })
        | (if hit[3] { 0x1000000u32 } else { 0 })
}

// Fused traversal packs one slab result per little-endian byte.
// EMPTY children can have arbitrary bounds when loading an existing cache.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(hit =>
    requires lane < 4,
    ensures hit == ((mask & (1u32 << (lane * 8)) != 0) && (child & 0x80000000u32 == 0)),
))]
pub(crate) fn active(mask: u32, lane: usize, child: u32) -> bool {
    (mask & (1 << (lane * 8)) != 0) & (child & 0x8000_0000 == 0)
}

// TinyBVH compares integer encodings even for signed zero or NaN words.
// Setting the two lane bits precedes reversing the magnitude for negatives.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    requires 0 <= lane < 4,
    ensures out == (((bits & !7i32) | lane) ^ ((((bits & !7i32) | lane) >> 31) & 0x7fffffffi32)),
))]
pub(crate) fn key(bits: i32, lane: i32) -> i32 {
    let raw = (bits & !7) | lane;
    raw ^ ((raw >> 31) & 0x7fff_ffff)
}

#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    ensures out == ((key ^ (key >> 31)) & 3i32),
))]
pub(crate) fn lane(key: i32) -> i32 {
    (key ^ (key >> 31)) & 3
}

#[cfg(verus_keep_ghost)]
verus! {
spec fn exchange(x:i32, y:i32, high:i32, low:i32) -> bool {
    high >= low && ((high == x && low == y) || (high == y && low == x))
}

pub(crate) open spec fn count(keys:[[i32;8];4], oct:int, value:i32) -> int {
    (if keys[0][oct] == value {1int} else {0int}) +
    (if keys[1][oct] == value {1int} else {0int}) +
    (if keys[2][oct] == value {1int} else {0int}) +
    (if keys[3][oct] == value {1int} else {0int})
}
}

#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    ensures forall |i:int| 0<=i<8 ==> exchange(x[i], y[i], #[trigger] out.0[i], out.1[i]),
))]
fn compare(x: Row, y: Row) -> (Row, Row) {
    let mut high = [0; 8];
    let mut low = [0; 8];
    let mut oct = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant oct<=8,
            forall |i:int| 0<=i<oct ==> exchange(x[i],y[i],#[trigger] high[i], low[i]),
        decreases 8-oct,
    ))]
    while oct < 8 {
        let (a, b) = (x[oct], y[oct]);
        high[oct] = a.max(b);
        low[oct] = a.min(b);
        oct += 1;
    }
    (high, low)
}

// Every octant is ordered from high key to low key. Counting each value
// proves the permutation property even for keys that occur more than once.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    ensures
       forall |i:int| 0<=i<8 ==> #[trigger] out[0][i]>=out[1][i]>=out[2][i]>=out[3][i],
       forall |i:int, v:i32| 0<=i<8 ==> #[trigger] count(out,i,v)==count(keys,i,v),
))]
pub(crate) fn sort(keys: [Row; 4]) -> [Row; 4] {
    let (a, c) = compare(keys[0], keys[2]);
    let (b, d) = compare(keys[1], keys[3]);
    let (a, b) = compare(a, b);
    let (c, d) = compare(c, d);
    let (b, c) = compare(b, c);
    [a, b, c, d]
}

#[cfg(test)]
#[test]
fn shadow_mask_filters_empty_children_in_lane_order() {
    for hits in 0..16 {
        let lanes = std::array::from_fn(|i| hits & (1 << i) != 0);
        let mask = shadow_mask(lanes);
        assert_eq!(mask == 0, hits == 0);
        let mut remaining = u64::from(mask);
        for (i, &hit) in lanes.iter().enumerate() {
            if hit {
                let (lane, rest) = next_shadow_lane(remaining);
                assert_eq!(lane, i);
                remaining = rest;
            }
        }
        assert_eq!(remaining, 0);
        for empty in 0..16 {
            for (i, overlap) in lanes.into_iter().enumerate() {
                let absent = empty & (1 << i) != 0;
                let child = if absent {
                    u32::MAX
                } else {
                    0x4000_0000 | i as u32
                };
                assert_eq!(active(mask, i, child), overlap && !absent);
            }
        }
    }
}

#[cfg(test)]
#[test]
fn octants_preserve_order_for_special_float_words() {
    // Include NaN payloads and values that tie when the low bits are cleared.
    let inputs = [
        0,
        0x8000_0000,
        0x7fc0_0011,
        0xffc0_0042,
        0x7f80_0000,
        0xff80_0000,
        0x3f80_0000,
        0x3f80_0007,
    ];
    for shift in 0..8 {
        let keys = std::array::from_fn(|i| {
            std::array::from_fn(|oct| {
                let bits: u32 = inputs[(oct + i * shift) % 8];
                let raw = ((bits & !7) | i as u32) as i32;
                let original = raw ^ ((raw >> 31) & 0x7fff_ffff);
                assert_eq!(key(bits as i32, i as i32), original);
                assert_eq!(lane(original), i as i32);
                original
            })
        });
        let sorted = sort(keys);
        for oct in 0..8 {
            let mut expected = keys.map(|row| row[oct]);
            expected.sort_unstable_by(|a, b| b.cmp(a));
            assert_eq!(sorted.map(|row| row[oct]), expected);
        }
    }
}
