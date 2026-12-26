// BuildHQ preparation and horizontal binning.
// Slice counts depend on primitive counts, independent of the worker supply.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(out =>
    requires per > 0, maximum > 0,
    ensures
        1 <= out <= maximum,
        out == if n < threshold || n / (per as usize) < 2 { 1 }
               else if n / (per as usize) > maximum { maximum as usize } else { n / (per as usize) },
        n > 0 ==> out <= n,
        maximum <= u32::MAX / 3 ==> 3 * out <= u32::MAX,
))]
pub(crate) fn tasks(n: usize, threshold: u32, per: u32, maximum: u32) -> usize {
    if n < threshold as usize {
        return 1;
    }
    let t = n / per as usize;
    #[cfg(verus_keep_ghost)]
    proof! { assert(n / (per as usize) <= n) by(nonlinear_arith) requires per > 0; }
    if t < 2 {
        1
    } else {
        t.min(maximum as usize)
    }
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(tasks =>
    ensures
        1 <= tasks <= 32,
        tasks == if n / 16384 < 2 { 1 } else if n / 16384 > 32 { 32 } else { n / 16384 },
        (tasks > 1) == (n >= 32768),
        (tasks == 32) == (n >= 524288),
        n > 0 ==> tasks <= n,
))]
pub(crate) fn prep(n: usize) -> usize {
    tasks(n, 0, 16384, 32)
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(slices =>
    ensures
        1 <= slices <= 32,
        slices == if n < 50000 { 1 } else if n / 8192 > 32 { 32 } else { n / 8192 },
        (slices > 1) == (n >= 50000),
        (slices == 32) == (n >= 262144),
        n >= 50000 ==> 18 <= 3 * slices <= 96,
        n > 0 ==> slices <= n,
))]
pub(crate) fn bins(n: usize) -> usize {
    tasks(n, 50000, 8192, 32)
}

// Axis masking skips work inside a job, preserving all three slots per slice.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(job =>
    ensures
        job == (i / 3, i % 3),
        job.1 < 3,
        i == 3 * job.0 + job.1,
))]
pub(crate) fn axis_job(i: usize) -> (usize, usize) {
    (i / 3, i % 3)
}

#[cfg(verus_keep_ghost)]
verus! {
// A Bonsai HQ split emits at most one piece per input on either side.
// Once a parent uses one preparation job, no descendant can need two.
fn serial_preparation_descends(n: usize, child: usize, per: u32, cap: u32)
    requires child <= n, per > 0, cap > 0,
{
    let parent_jobs = tasks(n, 0, per, cap);
    let child_jobs = tasks(child, 0, per, cap);
    proof { vstd::arithmetic::div_mod::lemma_div_is_ordered(child as int, n as int, per as int); }
    assert(child_jobs <= parent_jobs);
    if parent_jobs == 1 && n <= 5000 {
        assert(child_jobs == 1);
        assert(child <= 5000);
    }
}

// Each dispatched job owns one in-range pair. Conversely every legal pair
// encodes to an in-range job and decodes to its original coordinates.
fn spatial_jobs(n: usize, i: usize, s: usize, axis: usize, threshold: u32, per: u32, cap: u32)
    requires per > 0, 0 < cap <= u32::MAX / 3,
{
    let slices = tasks(n, threshold, per, cap);
    if slices > 1 {
        let jobs = 3 * slices;
        assert(6 <= jobs <= u32::MAX);
        if i < jobs {
            let (slice, a) = axis_job(i);
            assert(slice < slices && a < 3);
            assert(3 * slice + a == i);
        }
        if s < slices && axis < 3 {
            let id = 3 * s + axis;
            assert(id < jobs);
            let pair = axis_job(id);
            assert(pair == (s, axis));
        }
    }
}
}

// A task's root replaces a slot in the existing pool. Only its descendants
// are appended. A deferred job can occupy either side of a local pair.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    requires 0 < start, 0 < slot < length, start + length - 1 <= usize::MAX,
    ensures start <= result < start + length - 1,
            result == start + slot - 1,
))]
pub(crate) fn joined_slot(start: usize, slot: usize, length: usize) -> usize {
    debug_assert!(slot > 0 && slot < length);
    start + (slot - 1)
}

#[test]
fn upstream_thresholds_and_axis_slots() {
    for (n, tasks, slices) in [
        (0, 1, 1),
        (32767, 1, 1),
        (32768, 2, 1),
        (49999, 3, 1),
        (50000, 3, 6),
        (57343, 3, 6),
        (57344, 3, 7),
        (262143, 15, 31),
        (262144, 16, 32),
        (524287, 31, 32),
        (524288, 32, 32),
        (usize::MAX, 32, 32),
    ] {
        assert_eq!((prep(n), bins(n)), (tasks, slices));
    }
    for s in 0..32 {
        for a in 0..3 {
            assert_eq!(axis_job(3 * s + a), (s, a));
        }
    }
}

// BuildSIMDSubtree uses a strict threshold, unlike scalar HQ. Deeper
// levels already have independent subtrees, so use two fewer slices.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(tasks =>
    ensures
        1 <= tasks <= u32::MAX,
        (tasks > 1) == (n > 4 && n > threshold && 2 * depth + 1 < maximum),
        tasks > 1 ==> tasks + 2 * depth == maximum,
        maximum > 0 ==> tasks <= maximum,
))]
pub(crate) fn simd(n: usize, depth: u32, maximum: u32, threshold: u32) -> usize {
    // The specialized two-, three- and four-fragment paths precede binning.
    if n <= 4 || n <= threshold as usize || maximum / 2 <= depth {
        1
    } else {
        (maximum - 2 * depth) as usize
    }
}

#[cfg(verus_keep_ghost)]
verus! {
fn default_simd(n: usize, depth: u32) {
    let tasks = simd(n, depth, 24, 50000);
    assert(1 <= tasks <= 24);
    assert((tasks > 1) == (n > 50000 && depth < 12));
    assert(n > 0 ==> tasks <= n);
}
}

#[test]
fn simd_slices_follow_both_children() {
    for depth in 0..12 {
        assert_eq!(simd(50000, depth, 24, 50000), 1);
        assert_eq!(simd(50001, depth, 24, 50000), 24 - 2 * depth as usize);
    }
    assert_eq!(simd(50001, 12, 24, 50000), 1);
    assert_eq!(simd(usize::MAX, u32::MAX, u32::MAX, 0), 1);
    assert_eq!(simd(4, 0, 7, 0), 1);
    assert_eq!(simd(5, 0, 7, 0), 7);
    assert_eq!(simd(5, 2, 7, 0), 3);
    assert_eq!(simd(5, 3, 7, 0), 1);
}

// The AVX scratch slice fills from both ends. Only the chosen endpoint
// survives the C++ pair of speculative stores, so write that slot once.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(step =>
    requires left < right,
    ensures
        left <= step.0 < right,
        left <= step.1 <= step.2 <= right,
        step.2 - step.1 + 1 == right - left,
        move_left ==> step.0 == left && step.1 == left + 1 && step.2 == right,
        !move_left ==> step.0 == right - 1 && step.1 == left && step.2 == right - 1,
))]
pub(crate) fn avx_scatter(left: usize, right: usize, move_left: bool) -> (usize, usize, usize) {
    debug_assert!(left < right);
    if move_left {
        (left, left + 1, right)
    } else {
        (right - 1, left, right - 1)
    }
}

#[cfg(verus_keep_ghost)]
verus! {
// Track an arbitrary destination for every possible sequence of choices.
// The unfilled region is exactly [left, right) after each prefix.
fn fills_slot(choices: &[bool], target: usize)
    requires target < choices.len(),
{
    let mut left: usize = 0;
    let mut right = choices.len();
    let mut seen = false;
    let mut i: usize = 0;
    while i < choices.len()
        invariant
            target < choices.len(),
            i <= choices.len(),
            left <= right <= choices.len(),
            right - left == choices.len() - i,
            seen == (target < left || target >= right),
        decreases choices.len() - i,
    {
        let (slot, l, r) = avx_scatter(left, right, choices[i]);
        if slot == target {
            assert(!seen);
            seen = true;
        }
        left = l;
        right = r;
        i += 1;
    }
    assert(left == right);
    assert(seen);
}
}

#[test]
fn avx_scatter_endpoints() {
    for n in 0..=10 {
        for mask in 0..1usize << n {
            let is_left = |i: &usize| mask & (1 << *i) != 0;
            let mut ids = vec![usize::MAX; n];
            let (mut l, mut r) = (0, n);
            for i in 0..n {
                let slot;
                (slot, l, r) = avx_scatter(l, r, is_left(&i));
                ids[slot] = i;
            }
            assert_eq!(l, r);
            assert_eq!(l, mask.count_ones() as usize);
            let expected = (0..n)
                .filter(is_left)
                .chain((0..n).rev().filter(|i| !is_left(i)));
            assert!(ids.into_iter().eq(expected));
        }
    }
    let end = usize::MAX;
    for side in [false, true] {
        assert_eq!(avx_scatter(end - 1, end, side).0, end - 1);
    }
}

// SplitFrag uses the same three <= results for vertex routing and
// edge crossings. The floating comparisons themselves are inputs.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(side =>
    ensures
        side[0] == if a { 0int } else { 1int },
        side[1] == if b { 0int } else { 1int },
        side[2] == if c { 0int } else { 1int },
        forall |i: int| 0 <= i < 3 ==> side[i] < 2,
        (if side[0] != side[1] { 1int } else { 0int }) +
        (if side[1] != side[2] { 1int } else { 0int }) +
        (if side[2] != side[0] { 1int } else { 0int }) ==
            if a == b && b == c { 0int } else { 2int },
))]
pub(crate) fn split_sides(a: bool, b: bool, c: bool) -> [usize; 3] {
    [(!a) as usize, (!b) as usize, (!c) as usize]
}

// ClipFragToBins visits all polygon edges, including last to first.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(next =>
    requires j < n,
    ensures
        next < n,
        next as int == (j + 1) % (n as int),
        (next == 0) == (j + 1 == n),
))]
pub(crate) fn next_vertex(j: usize, n: usize) -> usize {
    #[cfg(verus_keep_ghost)]
    proof! {
        if j + 1 == n {
            assert(n as int % (n as int) == 0) by (nonlinear_arith)
                requires n > 0;
        } else {
            assert((j + 1) % (n as int) == j + 1) by (nonlinear_arith)
                requires 0 <= j < j + 1 < n;
        }
    }
    if j + 1 == n {
        0
    } else {
        j + 1
    }
}

#[cfg(verus_keep_ghost)]
verus! {
// Each edge emits its start vertex on the right if outside, followed by
// one intersection if it crosses. A quadrilateral from the previous cut
// has two adjacent vertices on that plane. Nondecreasing planes put
// both inside. The arithmetic here assumes those classifications.
fn clip_size(a: bool, b: bool, c: bool, d: bool) {
    let tri = (!a as usize) + (!b as usize) + (!c as usize)
        + ((a != b) as usize) + ((b != c) as usize) + ((c != a) as usize);
    assert(tri <= 4);
    let quad = (!a as usize) + (!b as usize) + (!c as usize) + (!d as usize)
        + ((a != b) as usize) + ((b != c) as usize) + ((c != d) as usize) + ((d != a) as usize);
    assert(quad <= 6);
    if (a && b) || (b && c) || (c && d) || (d && a) {
        assert(quad <= 4);
    }
}
}

// Bias the signed ordering in tinybvh_centroid_key into an unsigned one.
// Retain the original width until the three slot bits are inserted.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires wide || bits <= 0xffff_ffff,
    ensures wide ==> r == (if bits & 0x8000_0000_0000_0000u64 == 0 {
        bits ^ 0x8000_0000_0000_0000u64
    } else { !bits }),
    !wide ==> r == (if bits & 0x8000_0000u64 == 0 {
        bits ^ 0x8000_0000u64
    } else { bits ^ 0xffff_ffffu64 }),
))]
pub(crate) fn centroid_order(bits: u64, wide: bool) -> u64 {
    let sign = if wide {
        0x8000_0000_0000_0000u64
    } else {
        0x8000_0000u64
    };
    if bits & sign == 0 {
        bits ^ sign
    } else if wide {
        !bits
    } else {
        bits ^ 0xffff_ffff
    }
}

// BuildHQTask reserves the odd-depth bin even for fixed bin counts.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires 2 <= base < u32::MAX / 96,
    ensures r == 32 * 3 * (base + 1), r <= u32::MAX,
))]
pub(crate) fn bin_slots(base: usize) -> usize {
    32 * 3 * (base + 1)
}

#[cfg(verus_keep_ghost)]
verus! {
fn configured_scratch(n:usize, base:u32, alternate:bool)
    requires 2 <= base < u32::MAX / 96,
{
    let counts = crate::partition::hq_bins(base, alternate);
    spatial_scratch(n, base as usize, counts[0]);
    spatial_scratch(n, base as usize, counts[1]);
    if counts[1] <= 128 {
        assert(counts[0] <= 128);
    } else {
        assert(base >= 128);
    }
}

fn spatial_scratch(n:usize, base:usize, active:usize)
    requires 2 <= base < u32::MAX / 96, 2 <= active <= base+1,
{
    let capacity=bin_slots(base);
    let slices=bins(n);
    assert(slices*3*active <= 32*3*active) by(nonlinear_arith)
        requires slices <= 32;
    assert(slices*3*active <= u32::MAX);
    let len=slices*3*active;
    assert(len <= capacity) by(nonlinear_arith) requires len == slices*3*active, slices <= 32, active <= base+1, capacity == 32*3*(base+1);
}
}

// Subtrees have local ID vectors but share one absolute scratch array.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires start + len <= capacity,
    ensures r.start == start, r.end == start + len, r.end <= capacity,
))]
pub(crate) fn scatter_span(start: usize, len: usize, capacity: usize) -> std::ops::Range<usize> {
    assert!(start <= capacity && len <= capacity - start);
    start..start + len
}

#[cfg(verus_keep_ghost)]
verus! {
fn scatter_children(start:usize, len:usize, left:usize, cap:usize)
    requires start+len<=cap, left<=len,
{
    let parent=scatter_span(start,len,cap);
    let a=scatter_span(start,left,cap);
    let b=scatter_span(start+left,len-left,cap);
    assert(a.start==parent.start && a.end==b.start && b.end==parent.end);
}
}

// Graft the R-1 sibling pairs into the C-1 reserved pairs and then
// the R-C vacated pairs, in the exact order recorded during pruning.
#[cfg_attr(verus_keep_ghost,verus_spec(slot =>
    requires 2 <= cells <= roots, roots <= usize::MAX/2, q < roots-1, freed@.len()==roots-cells,
    ensures q < cells-1 ==> slot==2+2*q && 2<=slot<2*cells,
        q >= cells-1 ==> q-(cells-1)<freed@.len() && slot==freed@[q-(cells-1)],
))]
pub(crate) fn bonsai_pair(cells: usize, roots: usize, q: usize, freed: &[usize]) -> usize {
    debug_assert!(q < roots - 1);
    if q < cells - 1 {
        2 + 2 * q
    } else {
        freed[q - (cells - 1)]
    }
}

// A partition owns [first, first + count) in the bank selected by depth.
#[cfg_attr(verus_keep_ghost,verus_spec(start =>
    requires cap <= usize::MAX/2, first <= cap, count <= cap-first,
    ensures depth % 2 == 0 ==> start==first && start+count<=cap,
        depth % 2 == 1 ==> start==cap+first && start+count<=2*cap,
))]
pub(crate) fn mask_start(cap: usize, first: usize, count: usize, depth: u32) -> usize {
    debug_assert!(count <= cap - first);
    match depth % 2 {
        0 => first,
        _ => cap + first,
    }
}

// The SBVH fragment budget is at most 1.5 times the input length,
// which is bounded by one third of the index range. Packed CPU collapse
// also uses this price for candidate leaves of one to four triangles.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires count <= u64::MAX - 3,
    ensures
        !quads ==> r == count,
        quads ==> r == ((count + 3) / 4) * 4,
        1 <= count <= 4 ==> r == (if quads { 4int } else { count as int }),
        (r != count) == (quads && count % 4 != 0),
        count <= r <= count + 3,
        (r == 0) == (count == 0),
))]
pub(crate) fn priced_count(count: u64, quads: bool) -> u64 {
    if quads {
        crate::partition::quad_prims(count)
    } else {
        count
    }
}
