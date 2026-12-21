#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// Both children must be nonempty and exactly cover the parent's index range.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires first <= mid, mid <= end,
    ensures
        r.is_some() == (first < mid && mid < end),
        r.is_some() ==> (first + r.unwrap().0 == mid &&
            mid + r.unwrap().1 == end && r.unwrap().0 > 0 && r.unwrap().1 > 0),
))]
pub(crate) fn split_counts(first: u64, mid: u64, end: u64) -> Option<(u64, u64)> {
    if first < mid && mid < end {
        Some((mid - first, end - mid))
    } else {
        None
    }
}

// The local root replaces an existing slot. Its descendants are appended at
// 'start', so local child index 1 becomes 'start' in the combined array.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires
        0 < local, local + 1 < length,
        0 < start, start + length - 1 <= usize::MAX,
    ensures
        start <= r, r + 1 < start + length - 1,
        r == start + local - 1,
))]
pub(crate) fn child_offset(start: usize, local: usize, length: usize) -> usize {
    debug_assert!(local > 0 && local + 1 < length);
    start + (local - 1)
}

// The budget is split only when both branches can get a worker.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires workers >= 2,
    ensures r.0 > 0, r.1 > 0, r.0 + r.1 == workers,
            r.0 < workers, r.1 < workers,
))]
pub(crate) fn worker_split(workers: usize) -> (usize, usize) {
    let right = workers / 2;
    (workers - right, right)
}

// TinyBVH halves the range when no centroid split separates a cluster.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires n >= 2, candidate <= n,
    ensures 0 < r < n,
        0 < candidate < n ==> r == candidate,
        candidate == 0 || candidate == n ==> r == n / 2,
))]
pub(crate) fn forced_cut(n: usize, candidate: usize) -> usize {
    if candidate == 0 || candidate == n {
        n / 2
    } else {
        candidate
    }
}

// As in SetHitPrim, high bits outside each field are discarded.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires 0 < shift < 32,
    ensures r == ((instance << shift) | (primitive & (u32::MAX >> (32u32 - shift)))),
))]
pub(crate) fn pack(instance: u32, primitive: u32, shift: u32) -> u32 {
    (instance << shift) | (primitive & (u32::MAX >> (32 - shift)))
}

// Compute the second leaf's primitive span in the original permutation.
#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    requires 0 < left < total, first + total <= u64::MAX,
    ensures r.0 == first + left,
            r.0 + r.1 == first + total,
            0 < r.1 < total,
))]
pub(crate) fn right_span(first: u64, total: u64, left: u64) -> (u64, u64) {
    (first + left, total - left)
}

// Top tree slot 1 is reserved. Each sibling pair maps to one entry in
// the concatenation of the reserved cell pairs and vacated child pairs.
#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    requires node>=2,
    ensures 2*(r.0+1)+r.1==node, r.1<2,
))]
pub(crate) fn pair_index(node: usize) -> (usize, usize) {
    (node / 2 - 1, node % 2)
}

// Coincident Morton codes are separated by the neighboring positions.
#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    requires i<u64::MAX,
    ensures r==if (a^b)==0 {i^((i+1) as u64)}else{a^b},
))]
pub(crate) fn morton_delta(a: u64, b: u64, i: u64) -> u64 {
    let d = a ^ b;
    if d == 0 {
        i ^ (i + 1)
    } else {
        d
    }
}

// Split a bit address into a 32-bit word and its within-word bit.
#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    ensures 32*r.0+r.1==bit, r.1<32,
))]
pub(crate) fn map_bit(bit: u32) -> (u32, u32) {
    (bit / 32, bit % 32)
}

#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    ensures r == (0x80000000u32 | ((if count>127{127u32}else{count}) << 24) | (start & 0x00ffffffu32)),
))]
pub(crate) fn compact_leaf(count: u32, start: u32) -> u32 {
    let size = if count > 127 { 127 } else { count };
    0x80000000 | (size << 24) | (start & 0xffffff)
}

// A wide-node split replaces one pending task with two smaller tasks.
#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    requires 0<left<slots, pending+slots<=width, width<=8,
    ensures r.0>0, r.0+left==slots, r.1==pending+2, r.1<=width,
))]
pub(crate) fn wide_split(
    pending: usize,
    slots: usize,
    left: usize,
    width: usize,
) -> (usize, usize) {
    debug_assert!(left > 0 && left < slots && pending + slots <= width);
    (slots - left, pending + 2)
}

#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    ensures r == (count < 32768 && offset <= 65535),
))]
pub(crate) fn wide_leaf_fits(count: u32, offset: usize) -> bool {
    count < 32768 && offset <= 65535
}

#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    ensures r == (count <= 127 && start <= 0xffffff),
))]
pub(crate) fn compact_leaf_fits(count: u32, start: u32) -> bool {
    count <= 127 && start <= 0xffffff
}

// BVH4_GPU stores the relative offset in blocks of 16 bytes.
#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    requires count<32768, offset<=65535,
    ensures r==(0x80000000u32 | (count<<16) | offset),
))]
pub(crate) fn wide_leaf(count: u32, offset: u32) -> u32 {
    0x80000000 | (count << 16) | offset
}

#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    ensures r==(((gain_bits as u64)<<32)|(id as u64)),
))]
pub(crate) fn move_claim(gain_bits: u32, id: u32) -> u64 {
    ((gain_bits as u64) << 32) | id as u64
}

// The cut must not remove a primitive from either occupied end.
#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    requires a<=b,
    ensures a<=r<=b, r-a<=b-r, b-r<=r-a+1,
))]
pub(crate) fn slack_cut(a: usize, b: usize) -> usize {
    a + (b - a) / 2
}

// SplitSmallExact uses three low bits as the fragment slot for tied keys.
#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    requires slot<8,
    ensures r==((ordered & !7u64) | slot),
))]
#[inline]
pub(crate) fn fragment_key(ordered: u64, slot: u64) -> u64 {
    (ordered & !7) | slot
}

// Wide CPU nodes reserve the top three bits of each child address.
#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    requires block<=0x1fffffff,
    ensures r==(block|0x40000000u32),
))]
#[inline]
pub(crate) fn cpu_leaf(block: u32) -> u32 {
    block | 0x40000000
}

// Each successful presplit consumes one unit and passes two strictly
// smaller, positive budgets to its children.
#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    requires total>=2,
    ensures 0<r.0<total,0<r.1<total,r.0+r.1==total,
))]
pub(crate) fn split_budget(total: usize, chosen: usize) -> (usize, usize) {
    let left = if chosen == 0 {
        1
    } else if chosen >= total {
        total - 1
    } else {
        chosen
    };
    (left, total - left)
}

// CWBVH packs the start slot below three unary count bits. Each node
// reserves the upper eight mask bits for interior children.
#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    requires 1<=size<=3, start+size<=24,
    ensures r==(((if size==1 {1u8} else if size==2 {3u8} else {7u8}) << 5) | start),
))]
#[inline]
pub(crate) fn cw_leaf(start: u8, size: u8) -> u8 {
    let mask = if size == 1 {
        1u8
    } else if size == 2 {
        3u8
    } else {
        7u8
    };
    (mask << 5) | start
}

// AMD node IDs count 8-byte units and store the type in three alignment bits.
#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    requires block<0x10000000,block&3==0,
    ensures r==((block<<1)|(if interior {5u32} else {0u32})),
))]
#[inline]
pub(crate) fn amd_address(block: u32, interior: bool) -> u32 {
    (block << 1) | if interior { 5 } else { 0 }
}

// In an ordered binary tree both children occur in the suffix already
// visited by the reverse refit sweep. Index 1 is reserved.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires _parent < left, 2 <= left, left + 1 < _len,
    ensures _parent < r.0, r.0 + 1 == r.1, r.1 < _len,
            r.0 != 1, r.1 != 1,
            _len - r.1 < _len - _parent, _len - r.0 < _len - _parent,
))]
#[inline]
pub(crate) fn refit_children(_parent: usize, left: usize, _len: usize) -> (usize, usize) {
    (left, left + 1)
}

// Check untrusted cache spans before slicing. Subtract first to avoid
// overflow for a maliciously large count or offset.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r == (start + count <= limit),
))]
pub(crate) fn cache_span(start: usize, count: usize, limit: usize) -> bool {
    start <= limit && count <= limit - start
}

// Each octant of a BVH4_CPU node selects each child exactly once.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r == (a != b && a != c && a != d && b != c && b != d && c != d),
))]
pub(crate) fn unique_ranks(a: u32, b: u32, c: u32, d: u32) -> bool {
    a != b && a != c && a != d && b != c && b != d && c != d
}

// Each GFX12 pair descriptor occupies 29 bits, last pair first.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires i < 8,
    ensures r + 29*(i+1) == 1024, 792 <= r, r + 29 <= 1024,
))]
pub(crate) fn pair_offset(i: u32) -> u32 {
    1024 - 29 * (i + 1)
}

#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires x<8, y<8, z<8,
    ensures r<512, r==x+8*y+64*z,
))]
pub(crate) fn voxel_offset(x: usize, y: usize, z: usize) -> usize {
    x + y * 8 + z * 64
}

// A child pair is local only when both entries are in this worker's slice.
// A crossing pair and every ancestor depending on it wait for the join.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires base <= _parent, _parent < left, _parent < base + len,
    ensures r.is_some() == (left + 1 < base + len),
            r.is_some() ==> (base + r.unwrap() == left &&
                              _parent < base + r.unwrap() &&
                              r.unwrap() + 1 < len),
))]
#[inline]
pub(crate) fn local_children(
    base: usize,
    _parent: usize,
    left: usize,
    len: usize,
) -> Option<usize> {
    let offset = left - base;
    if offset < len - 1 {
        Some(offset)
    } else {
        None
    }
}

// Interior offsets use the low 24 bits. The high byte selects a frame,
// with 255 denoting the identity transform.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r == ((base & 0xffffff) | ((rotation as u32) << 24)),
))]
#[inline]
pub(crate) fn dobb_address(base: u32, rotation: u8) -> u32 {
    (base & 0xffffff) | ((rotation as u32) << 24)
}

// Linear address of a rotation sample in the 16 × 16 × 32 grid.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires angle < 16, polar < 16, azimuth < 32,
    ensures r < 8192, r / 512 == angle, (r / 32) % 16 == polar, r % 32 == azimuth,
))]
#[inline]
pub(crate) fn dobb_cell(angle: usize, polar: usize, azimuth: usize) -> usize {
    (angle * 16 + polar) * 32 + azimuth
}

// AVX2 BVH8 ranks three or more entries by signed integer key. The
// original distance is retained separately for pruning after a leaf hit.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires lane < 8,
    ensures r == ((bits & 0xfffffff8) | lane),
))]
#[inline]
pub(crate) fn octant_key(bits: u32, lane: u32) -> u32 {
    (bits & 0xfffffff8) | lane
}

// Each group contains eight contiguous rays in the original bundle.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires packet < 8, lane < 8,
    ensures r < 64, r / 8 == packet, r % 8 == lane,
))]
#[inline]
pub(crate) fn bundle_lane(packet: usize, lane: usize) -> usize {
    packet * 8 + lane
}

// Before processing k, the left prefix ends at or before k. Its end is
// a valid swap target and advancing it preserves the next iteration's bound.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires prefix <= k, k < len,
    ensures r.0 == prefix, r.0 < len, r.1 <= k + 1, r.1 <= len,
            left ==> r.1 == prefix + 1, !left ==> r.1 == prefix,
))]
#[inline]
pub(crate) fn avx_step(prefix: usize, k: usize, len: usize, left: bool) -> (usize, usize) {
    debug_assert!(prefix <= k && k < len);
    (prefix, if left { prefix + 1 } else { prefix })
}

// The counting sort replaces each nonempty cell count by its write cursor.
// The cell node stores the original count and offset as 32-bit fields.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires count>0, start+count<=len, len<=u32::MAX,
    ensures r.0==start, r.1==count, r.2==start+count, start<r.2<=len,
))]
#[inline]
pub(crate) fn cell_span(start: usize, count: usize, len: usize) -> (u32, u32, usize) {
    debug_assert!(count > 0 && start + count <= len && len <= u32::MAX as usize);
    (start as u32, count as u32, start + count)
}

// Split the unoccupied fragment slots in proportion to the child sizes.
// Products widen before division, including on 32-bit targets.
#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    requires 0<left, 0<right, left+right<=cap, cap<=u32::MAX,
        (cap-(left+right))*left<=u64::MAX,
        (cap-(left+right))*left/(left+right)<=cap-(left+right),
    ensures r.0 + r.1 == cap, left<=r.0<cap, right<=r.1<cap,
        r.0==left+(cap-(left+right))*left/(left+right),
))]
#[inline]
pub(crate) fn hq_capacity(cap: usize, left: usize, right: usize) -> (usize, usize) {
    let used = left + right;
    let spare = cap - used;
    let first = left + ((spare as u64 * left as u64) / used as u64) as usize;
    (first, cap - first)
}

// A worker writes sibling pairs at even offsets in its own descendant
// range. Translating the pointer must leave both slots in the same range.
#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    requires base%2==0, offset%2==0, offset+1<len, base+len<=usize::MAX,
    ensures r==base+offset, r%2==0, base<=r, r+1<base+len,
))]
#[inline]
#[allow(clippy::manual_is_multiple_of)] // Keep the same remainder expression as the Verus contract.
pub(crate) fn compact_child(base: usize, offset: usize, len: usize) -> usize {
    debug_assert!(base % 2 == 0 && offset % 2 == 0 && offset + 1 < len);
    base + offset
}

#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    requires 0<limit<count,
    ensures r==(count-1)/(limit as int),
))]
#[inline]
pub(crate) fn fit_pairs(count: u64, limit: u64) -> u64 {
    (count - 1) / limit
}

#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires 0 < shift < 32,
    ensures r.0 == word >> shift, r.1 == (word & (u32::MAX >> (32u32 - shift))),
))]
pub(crate) fn unpack(word: u32, shift: u32) -> (u32, u32) {
    (word >> shift, word & (u32::MAX >> (32 - shift)))
}

// Pruning cannot remove the only usable spatial split axis.
#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    requires mask<8,smallest<3,
    ensures r==if skip && (mask & !(1u8<<smallest))!=0 {mask & !(1u8<<smallest)} else {mask},
))]
pub(crate) fn spatial_axes(mask: u8, smallest: u8, skip: bool) -> u8 {
    let rest = mask & !(1u8 << smallest);
    if skip && rest != 0 {
        rest
    } else {
        mask
    }
}

// MAXHQBINS limits the active count at every depth, including odd depths.
#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    requires 2<=base<=128, alternate ==> base<128,
    ensures r[0]==base, r[1]==base+if alternate {1int} else {0int},2<=r[0]<=r[1]<=128,
))]
pub(crate) fn hq_bins(base: u32, alternate: bool) -> [usize; 2] {
    assert!(
        base >= 2 && base <= if alternate { 127 } else { 128 },
        "SBVH requires 2..=128 bins at every depth"
    );
    [base as usize, base as usize + if alternate { 1 } else { 0 }]
}

// c_trav and c_int immediately follow the 44-byte settings block in both
// cache ABIs. Both f32 words precede the layout tag at byte 120.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires width == 4 || width == 8,
    ensures r.0 == 12 + width + 44, r.0 + 4 == r.1, r.1 + 4 <= 120,
))]
pub(crate) fn cost_offsets(width: usize) -> (usize, usize) {
    let traversal = 12 + width + 44;
    (traversal, traversal + 4)
}

// Ray's constructor applies RAY_MASK_INTERSECT_ALL. Assignments to the
// public fields after construction retain the entire uint32_t word.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r == (bits & 0xffffu32),
))]
pub(crate) fn constructor_mask(bits: u32) -> u32 {
    bits & 0xffff
}

#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r == ((ray & instance) != 0),
))]
pub(crate) fn instance_visible(ray: u32, instance: u32) -> bool {
    ray & instance != 0
}

// MBVH::LeafPrims. A partial quad consumes a full set of four lanes.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires count <= u64::MAX - 3,
    ensures count <= r <= count + 3, r % 4 == 0,
))]
pub(crate) fn quad_prims(count: u64) -> u64 {
    let end = count + 3;
    end - end % 4
}

// BVHTri4Leaf repeats the final primitive for each unused lane.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires 1 <= count <= 4, lane < 4, first + count <= usize::MAX,
    ensures first <= r < first + count,
        lane < count ==> r == first + lane,
        lane >= count ==> r + 1 == first + count,
))]
pub(crate) fn leaf_slot(first: usize, count: usize, lane: usize) -> usize {
    first + if lane < count { lane } else { count - 1 }
}

// SIMD minimum reduction resolves equal distances to the highest matching lane.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r < 4,
        (matched[0] || matched[1] || matched[2] || matched[3]) ==> matched[r as int],
        matched[1] ==> r >= 1, matched[2] ==> r >= 2, matched[3] ==> r == 3,
))]
#[inline]
pub(crate) fn highest_lane(matched: [bool; 4]) -> usize {
    if matched[3] {
        3
    } else if matched[2] {
        2
    } else if matched[1] {
        1
    } else {
        0
    }
}

// OpenCL unpack_q8x4 places each quantized bound in mantissa bits 22..15.
#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    ensures r == (0x3f800000u32 | ((q as u32) << 15)),
))]
#[inline]
pub(crate) fn cw_bound_bits(q: u8) -> u32 {
    0x3f800000 | ((q as u32) << 15)
}

// WiVeC visits occupied eight-ray packets from low to high.
#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    requires bits != 0,
    ensures r == (bits & ((bits-1u8) as u8)),
))]
#[inline]
pub(crate) fn remaining_packets(bits: u8) -> u8 {
    bits & (bits - 1)
}

// Upstream partitions in place. Rejecting a primitive replaces it with the
// last unclassified one, which must be tested again at the same cursor.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(cut =>
    requires forall |p: F, x: T| old(ids)@.contains(x) ==> p.requires((x,)),
    ensures cut <= final(ids)@.len(),
        final(ids)@.len() == old(ids)@.len(),
        final(ids)@.to_multiset() == old(ids)@.to_multiset(),
))]
pub(crate) fn partition_ids<T: Copy, F: FnMut(T) -> bool>(
    ids: &mut [T],
    mut predicate: F,
) -> usize {
    let (mut i, mut j) = (0, ids.len());
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant i <= j <= ids@.len(),
            ids@.len() == old(ids)@.len(),
            ids@.to_multiset() == old(ids)@.to_multiset(),
            forall |p: F, x: T| old(ids)@.contains(x) ==> p.requires((x,)),
        decreases j - i,
    ))]
    while i < j {
        #[cfg(verus_keep_ghost)]
        proof! {
            broadcast use vstd::seq_lib::group_to_multiset_ensures;
            assert(ids@.contains(ids@[i as int]));
            assert(ids@.to_multiset().count(ids@[i as int]) > 0);
            assert(old(ids)@.to_multiset().count(ids@[i as int]) > 0);
            assert(old(ids)@.contains(ids@[i as int]));
        }
        if predicate(ids[i]) {
            i += 1;
        } else {
            j -= 1;
            swap_ids(ids, i, j);
        }
    }
    i
}

// ForcedSplit instead scans forward, swapping accepted primitives into
// the prefix. This order matters even when forced_cut halves the range.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(cut =>
    requires forall |x: T| #[trigger] old(ids)@.contains(x) ==> predicate.requires((x,)),
    ensures cut <= final(ids)@.len(),
        final(ids)@.len() == old(ids)@.len(),
        final(ids)@.to_multiset() == old(ids)@.to_multiset(),
))]
pub(crate) fn forced_partition_ids<T: Copy, F: Fn(T) -> bool>(
    ids: &mut [T],
    predicate: F,
) -> usize {
    let (mut left, mut i) = (0, 0);
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant left <= i <= ids@.len(),
            ids@.len() == old(ids)@.len(),
            ids@.to_multiset() == old(ids)@.to_multiset(),
            forall |x: T| #[trigger] old(ids)@.contains(x) ==> predicate.requires((x,)),
        decreases ids@.len() - i,
    ))]
    while i < ids.len() {
        #[cfg(verus_keep_ghost)]
        proof! {
            broadcast use vstd::seq_lib::group_to_multiset_ensures;
            assert(ids@.contains(ids@[i as int]));
            assert(ids@.to_multiset().count(ids@[i as int]) > 0);
            assert(old(ids)@.to_multiset().count(ids@[i as int]) > 0);
            assert(old(ids)@.contains(ids@[i as int]));
        }
        if predicate(ids[i]) {
            swap_ids(ids, left, i);
            left += 1;
        }
        i += 1;
    }
    left
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires i <= j < old(ids)@.len(),
    ensures final(ids)@.len() == old(ids)@.len(),
        final(ids)@.to_multiset() == old(ids)@.to_multiset(),
))]
fn swap_ids<T: Copy>(ids: &mut [T], i: usize, j: usize) {
    ids.swap(i, j);
    #[cfg(verus_keep_ghost)]
    proof! {
        broadcast use vstd::seq_lib::group_to_multiset_ensures;
        let s = old(ids)@;
        let a = i as int;
        let b = j as int;
        assert(ids@ =~= s.update(a,s[b]).update(b,s[a]));
        assert(s.contains(s[a]));
        assert(ids@.to_multiset() =~= s.to_multiset());
    }
}

#[cfg(test)]
#[test]
fn every_partition_mask_preserves_multiplicity_and_visits_each_input_once() {
    for len in 0..=10 {
        for mask in 0..(1 << len) {
            let mut ids: Vec<_> = (0..len).collect();
            let original = ids.clone();
            let mut visits = Vec::new();
            let left = |id: &usize| mask & (1 << id) != 0;
            let mut forced = original.clone();
            let count = forced_partition_ids(&mut forced, |id| left(&id));
            let cut = partition_ids(&mut ids, |id| {
                visits.push(id);
                left(&id)
            });
            assert_eq!(count, cut);
            assert!(forced[..count].iter().all(left));
            assert!(forced[count..].iter().all(|id| !left(id)));
            forced.sort_unstable();
            assert_eq!(forced, original);
            assert!(ids[..cut].iter().all(left));
            assert!(ids[cut..].iter().all(|id| !left(id)));
            ids.sort_unstable();
            visits.sort_unstable();
            assert_eq!(ids, original);
            assert_eq!(visits, original);
        }
    }
    let mut ids = [5, 3, 3, 2, 5, 1];
    let cut = partition_ids(&mut ids, |id| id < 4);
    assert_eq!(cut, 4);
    assert_eq!(ids, [1, 3, 3, 2, 5, 5]);
}

// Scalar traversal descends immediately into the near subtree. Keep the
// first 64 far siblings inline and spill the rest in the same LIFO order.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) struct DeferredNodes {
    inline: [usize; 64],
    used: usize,
    spill: Vec<usize>,
}

#[cfg(verus_keep_ghost)]
verus! {
impl DeferredNodes {
    pub(crate) proof fn occupancy(&self)
        requires self.valid(),
        ensures self.spill_len() == if self.pending().len() <= 64 {
            0nat
        } else {
            (self.pending().len() - 64) as nat
        },
    {}

    pub(crate) closed spec fn valid(&self) -> bool {
        self.used <= 64 && (self.spill@.len() != 0 ==> self.used == 64)
    }

    pub(crate) closed spec fn spill_len(&self) -> nat {
        self.spill@.len()
    }

    pub(crate) closed spec fn pending(&self) -> Seq<usize> {
        self.inline@.take(self.used as int) + self.spill@
    }
}
}

#[cfg_attr(verus_keep_ghost, verus_verify)]
impl DeferredNodes {
    #[inline]
    #[cfg_attr(verus_keep_ghost, verus_spec(s =>
        ensures s.valid(), s.pending().len() == 0,
    ))]
    pub(crate) fn new() -> Self {
        Self {
            inline: [0; 64],
            used: 0,
            spill: Vec::new(),
        }
    }

    #[inline(always)]
    #[cfg_attr(verus_keep_ghost, verus_spec(
        requires old(self).valid(),
        ensures final(self).valid(), final(self).pending() == old(self).pending().push(id),
    ))]
    pub(crate) fn push(&mut self, id: usize) {
        if self.used < self.inline.len() {
            self.inline[self.used] = id;
            self.used += 1;
        } else {
            self.spill.push(id);
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(self.pending() =~= old(self).pending().push(id));
        }
    }

    #[inline(always)]
    #[cfg_attr(verus_keep_ghost, verus_spec(r =>
        requires old(self).valid(),
        ensures final(self).valid(),
            r.is_none() == (old(self).pending().len() == 0),
            r.is_none() ==> final(self).pending().len() == 0,
            r.is_some() ==> old(self).pending() == final(self).pending().push(r.unwrap()),
    ))]
    pub(crate) fn pop(&mut self) -> Option<usize> {
        let id = if let Some(next) = self.spill.pop() {
            next
        } else if self.used != 0 {
            self.used -= 1;
            self.inline[self.used]
        } else {
            return None;
        };
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(old(self).pending() =~= self.pending().push(id));
        }
        Some(id)
    }
}

// Tri4 leaves occupy three lines for f32 and five for f64. The side table
// stores four counts per byte, with each two-bit field written once.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires stride == 3 || stride == 5,
    ensures r == (blocks / stride + 3) / 4,
))]
#[allow(
    clippy::manual_div_ceil,
    reason = "Verus verifies the addition for both strides"
)]
pub(crate) fn count_bytes(blocks: usize, stride: usize) -> usize {
    (blocks / stride + 3) / 4
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires slot / 4 < old(data)@.len(), 1 <= n <= 4,
    ensures final(data)@ == old(data)@.update(slot as int / 4,
        old(data)@[slot as int / 4] | (((n - 1) as u8) << (2 * (slot % 4)))),
))]
pub(crate) fn write_count(data: &mut [u8], slot: usize, n: u8) {
    data[slot / 4] |= (n - 1) << (2 * (slot % 4));
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires slot as int / 4 < data@.len(),
    ensures 1 <= r <= 4, r == 1 + ((data@[slot as int / 4] >> (2 * (slot % 4))) & 3u8),
))]
pub(crate) fn read_count(data: &[u8], slot: usize) -> u8 {
    let bits = data[slot / 4] >> (2 * (slot % 4));
    #[cfg(verus_keep_ghost)]
    proof! { assert((bits & 3u8) <= 3) by(bit_vector); }
    1 + (bits & 3)
}
