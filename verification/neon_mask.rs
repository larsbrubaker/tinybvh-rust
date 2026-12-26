use crate::octant_sort::{active, permutation_lane, slab_byte};
use vstd::prelude::*;

verus! {

// A deferred child may cross the inline boundary. Only the prefix below
// top is live on return. The popped slot itself may contain stale data.
fn shadow_round_trip<const N: usize>(
    local: &mut [u32; N], spill: &mut Vec<u32>, top: usize, child: u32,
) -> (r: u32)
    requires old(spill)@.len() == if top > N { top - N } else { 0int },
    ensures
        r == child,
        final(spill)@ == old(spill)@,
        forall|i:int| 0 <= i < N && i < top ==> final(local)@[i] == old(local)@[i],
{
    crate::arm_stack::push(local, spill, top, child);
    crate::arm_stack::pop(local, spill, top)
}


// Model the low bit of each little-endian slab byte. The upper bits
// are unconstrained, so both 0/1 and 0/255 byte encodings are covered.
spec fn packed(a: bool, b: bool, c: bool, d: bool) -> u32 {
    (if a { 1u32 } else { 0u32 }) |
    (if b { 0x100u32 } else { 0u32 }) |
    (if c { 0x10000u32 } else { 0u32 }) |
    (if d { 0x1000000u32 } else { 0u32 })
}

// Express the little-endian layout explicitly to connect the production
// byte encoding to the low-bit assumption in rank_hit.
fn encode(a: bool, b: bool, c: bool, d: bool) -> (mask: u32)
    ensures mask & 0x01010101u32 == packed(a,b,c,d),
{
    let x = slab_byte(a) as u32;
    let y = slab_byte(b) as u32;
    let z = slab_byte(c) as u32;
    let w = slab_byte(d) as u32;
    let mask = x | (y << 8) | (z << 16) | (w << 24);
    assert((mask & 0x01010101u32) == ((if a {1u32} else {0u32}) |
        (if b {256u32} else {0u32}) | (if c {65536u32} else {0u32}) |
        (if d {16777216u32} else {0u32}))) by(bit_vector)
        requires
            mask == x | (y << 8) | (z << 16) | (w << 24),
            x == (if !a {0u32} else {255u32}),
            y == (if !b {0u32} else {255u32}),
            z == (if !c {0u32} else {255u32}),
            w == (if !d {0u32} else {255u32});
    mask
}

// AVX2 shadow traversal can break to the deferred stack before checking
// the child addresses. A nonempty mask still needs the EMPTY test.
fn shadow_lane(a: bool, b: bool, c: bool, d: bool, lane: usize, child: u32)
    requires lane < 4,
{
    let mask = crate::octant_sort::shadow_mask([a,b,c,d]);
    assert(mask == packed(a,b,c,d));
    let shift = lane * 8;
    assert((mask == 0) == !(a || b || c || d) &&
           ((mask & (1u32 << shift) != 0) ==
            (if shift == 0 { a } else if shift == 8 { b } else if shift == 16 { c } else { d })))
        by(bit_vector)
        requires shift == 0 || shift == 8 || shift == 16 || shift == 24,
            mask == ((if a {1u32} else {0u32}) | (if b {0x100u32} else {0u32}) |
                    (if c {0x10000u32} else {0u32}) | (if d {0x1000000u32} else {0u32}));
    let hit = active(mask, lane, child);
    assert(hit == ([a,b,c,d][lane as int] && (child & 0x80000000u32 == 0)));
    assert(mask == 0 ==> !hit);
}

// With no slab hits, all four ranks fail regardless of the stored
// permutation, even if a cache repeats a lane or marks a child empty.
fn empty_closest_rank(word: u32, oct: usize, children: [u32;4])
    requires oct < 8,
{
    assert(0u32 & 0x01010101u32 == packed(false,false,false,false)) by(compute);
    let hit = rank_hit(0, word, oct, children, false, false, false, false);
    let field = 2 * oct;
    assert(((word >> field) & 3u32) < 4) by(bit_vector);
    assert(!hit);
}

// Fixed-order f32 shadows combine two independently packed masks.
proof fn combine(ordered: u32, overlap: u32, lane: u32)
    requires lane < 4,
    ensures ((ordered & overlap) & (1u32 << (lane * 8)) != 0) ==
        ((ordered & (1u32 << (lane * 8)) != 0) && (overlap & (1u32 << (lane * 8)) != 0)),
{
    let bit = 1u32 << (lane * 8);
    assert(((ordered & overlap) & bit != 0) ==
        ((ordered & bit != 0) && (overlap & bit != 0))) by(bit_vector)
        requires bit == 1u32 << ((lane * 8) as u32), lane < 4;
}

// Each rank word selects the child used for both the slab predicate
// and EMPTY check. All other octant fields are unconstrained.
fn rank_hit(mask: u32, word: u32, oct: usize, children: [u32;4],
            a: bool, b: bool, c: bool, d: bool) -> (hit: bool)
    requires oct < 8, (mask & 0x01010101u32) == packed(a, b, c, d),
    ensures ({
        let lane = ((word >> (2 * oct)) & 3u32) as int;
        hit == ([a,b,c,d][lane] && (children[lane] & 0x80000000u32 == 0))
    }),
{
    let field = 2 * oct;
    assert(((word >> field) & 3u32) < 4) by(bit_vector);
    let lane = permutation_lane(word, oct);
    let shift = lane * 8;
    let hit = active(mask, lane, children[lane]);
    assert((mask & (1u32 << shift) != 0) ==
           (if shift == 0 { a } else if shift == 8 { b } else if shift == 16 { c } else { d }))
        by (bit_vector)
        requires shift == 0 || shift == 8 || shift == 16 || shift == 24,
            (mask & 0x01010101u32) == ((if a { 1u32 } else { 0u32 }) |
                     (if b { 0x100u32 } else { 0u32 }) |
                     (if c { 0x10000u32 } else { 0u32 }) |
                     (if d { 0x1000000u32 } else { 0u32 }));
    assert((mask & (1u32 << shift) != 0) == [a,b,c,d][lane as int]);
    hit
}

// Positions are far to near. The highest active rank descends immediately.
// Lower active ranks are pushed in increasing order, hence pop in decreasing
// order unless a closer hit has since pruned their distances.
proof fn visit(h0: bool, h1: bool, h2: bool, h3: bool) -> (out: (usize, Seq<usize>))
    ensures
        out.0 <= 4,
        out.0 == 4 <==> !(h0 || h1 || h2 || h3),
        out.0 < 4 ==> [h0,h1,h2,h3][out.0 as int],
        forall|i: int| 0 <= i < 4 ==>
            ([h0,h1,h2,h3][i] <==> (out.0 == i || #[trigger] out.1.contains(i as usize))),
        forall|i: int| 0 <= i < out.1.len() ==> #[trigger] out.1[i] < out.0,
        forall|i: int,j: int| 0 <= i < j < out.1.len() ==> #[trigger] out.1[i] < #[trigger] out.1[j],
{
    let mut deferred = Seq::<usize>::empty();
    let next = if h3 {
        if h0 { deferred = deferred.push(0); }
        if h1 { deferred = deferred.push(1); }
        if h2 { deferred = deferred.push(2); }
        3
    } else if h2 {
        if h0 { deferred = deferred.push(0); }
        if h1 { deferred = deferred.push(1); }
        2
    } else if h1 {
        if h0 { deferred = deferred.push(0); }
        1
    } else if h0 { 0 } else { 4 };
    assert forall|i: int| 0 <= i < 4 implies
        ([h0,h1,h2,h3][i] <==> (next == i || #[trigger] deferred.contains(i as usize))) by {
        if deferred.len() > 0 { assert(deferred.contains(deferred[0])); }
        if deferred.len() > 1 { assert(deferred.contains(deferred[1])); }
        if deferred.len() > 2 { assert(deferred.contains(deferred[2])); }
    }
    (next, deferred)
}

// Compare the packed word extraction with the byte shuffle used in
// tiny_bvh_arm_{float,double}.h. Each output byte must come from the
// same position inside the child lane that the scalar extraction selects.
fn shuffle_byte(word: u32, oct: usize, byte: u32)
    requires oct < 8, byte < 4,
{
    let lane = permutation_lane(word, oct);
    let shift = 2 * oct;
    let order = (word << (30 - shift)) >> 30;
    assert(order == ((word >> shift) & 3u32) && order < 4)
        by(bit_vector) requires shift <= 14, order == (word << ((30usize - shift) as usize)) >> 30;
    assert(order == lane);
    let indices = order * 0x04040404u32 + 0x03020100u32;
    let offset = (indices >> (byte * 8)) & 255;
    assert(offset == 4 * order + byte) by(bit_vector)
        requires order < 4, byte < 4,
            indices == order * 0x04040404u32 + 0x03020100u32,
            offset == ((indices >> ((byte * 8) as u32)) & 255u32);
    assert(offset == 4 * lane + byte && offset < 16);
}
}

// cpu_leaf::test checks 0 < t < limit after division on NEON. Thus all
// four masked distances have ordered ranks. Include the finite sentinel
// as an ordinary rank, even when a hit equals or exceeds that sentinel.
// Compare the forward scan with the C++ minimum and highest equality bit.
verus! {
spec fn rank_min(x: u64, y: u64) -> u64 { if x < y { x } else { y } }

fn closest_leaf_lane(dist: [u64; 4]) -> (lane: usize)
    ensures
        lane < 4,
        dist[lane as int] == rank_min(
            rank_min(dist[0], dist[2]), rank_min(dist[1], dist[3])),
        forall |j: int| 0 <= j < 4 && dist[j] == dist[lane as int] ==> j <= lane,
{
    let mut lane: usize = 0;
    let mut i: usize = 1;
    while i < 4
        invariant
            1 <= i <= 4, lane < i,
            forall |j: int| 0 <= j < i ==> dist[lane as int] <= dist[j],
            forall |j: int| lane < j < i ==> dist[lane as int] < dist[j],
        decreases 4 - i,
    {
        if dist[i] <= dist[lane] {
            lane = i;
        }
        i += 1;
    }
    lane
}
}

// The byte-mask proof in eight_lanes covers enumeration. Here the active
// predicates already include opacity, and ordered ranks stand in for t.
// Below the sentinel the minimum cannot be an inactive lane on a hit.
verus! {
fn opaque_closest(active: [bool;4], t: [u64;4], limit: u64, sentinel: u64) -> (r: Option<usize>)
    requires
        limit <= sentinel,
        forall |i:int| 0 <= i < 4 && #[trigger] active[i] ==> t[i] < limit,
    ensures
        r.is_none() <==> forall |i:int| 0 <= i < 4 ==> !active[i],
        r.is_some() ==> r.unwrap() < 4 && active[r.unwrap() as int],
        r.is_some() ==> forall |i:int| 0 <= i < 4 ==>
            t[r.unwrap() as int] <= (if active[i] { t[i] } else { sentinel }),
        r.is_some() ==> forall |i:int| 0 <= i < 4 &&
            t[r.unwrap() as int] == (if active[i] { t[i] } else { sentinel }) ==> i <= r.unwrap(),
{
    let mut best = limit;
    let mut winner = 0usize;
    let mut i = 0usize;
    while i < 4
        invariant
            i <= 4, limit <= sentinel, best <= limit,
            forall |j:int| 0 <= j < 4 && #[trigger] active[j] ==> t[j] < limit,
            best < limit ==> winner < i && active[winner as int] && t[winner as int] == best,
            forall |j:int| 0 <= j < i && active[j] ==> best <= t[j] && (best == t[j] ==> j <= winner),
        decreases 4 - i,
    {
        if active[i] && t[i] <= best {
            winner = i;
            best = t[i];
        }
        i += 1;
    }
    if best == limit { None } else { Some(winner) }
}
}
