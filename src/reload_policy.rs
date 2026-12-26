#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// Native BVHBase flags sit just after leafsSplit and idxCount, outside
// BVHBuildSettings and the separate SBVH tuning fields.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires width == 4 || width == 8,
    ensures r.0 == 8 + width, r.0 < 12 + width,
        r.1 == 120 + 5 * width, r.1 + 4 + 12 <= 192,
        (width == 4 ==> r.0 == 12 && r.1 == 140),
        (width == 8 ==> r.0 == 16 && r.1 == 160),
))]
#[inline]
pub(crate) fn base_flag_offsets(width: usize) -> (usize, usize) {
    (8 + width, 120 + 5 * width)
}

// Member BVH::Load checks external counts before releasing the old
// storage. The remaining incompatibilities are checked after release.
#[cfg_attr(verus_keep_ghost, verus_verify)]
pub(crate) enum Action {
    Keep,
    Clear,
    Decode,
}

#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        (r is Keep) == (supplied.is_some() && supplied.unwrap().0 != count),
        (r is Clear) == (
            (supplied.is_none() || supplied.unwrap().0 == count) &&
            (tlas || (if supplied.is_some() { supplied.unwrap().1 != indexed } else { !embedded }))
        ),
        (r is Decode) == (!tlas &&
            (if supplied.is_some() { supplied.unwrap() == (count,indexed) } else { embedded })),
))]
pub(crate) fn action(
    supplied: Option<(usize, bool)>,
    count: usize,
    indexed: bool,
    embedded: bool,
    tlas: bool,
) -> Action {
    if let Some((expected, want_indices)) = supplied {
        if expected != count {
            return Action::Keep;
        }
        if want_indices != indexed {
            return Action::Clear;
        }
    } else if !embedded {
        return Action::Clear;
    }
    if tlas {
        Action::Clear
    } else {
        Action::Decode
    }
}

// Before reading nodes, assume embedded vertices are available. Only
// the missing-geometry decision must wait for the trailer.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r == (!tlas && (supplied.is_none() || supplied.unwrap() == (count, indexed))),
))]
pub(crate) fn needs_payload(
    supplied: Option<(usize, bool)>,
    count: usize,
    indexed: bool,
    tlas: bool,
) -> bool {
    matches!(action(supplied, count, indexed, true, tlas), Action::Decode)
}

// The tree buffers precede the geometry trailer in BVH::Load. The only
// failure after requesting them is an absent embedded vertex array.
// A short tree cannot supply embedded records. Do not allocate for it.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires
        embedded ==> complete,
        supplied.is_some() && !tlas && supplied.unwrap() == (count, indexed) ==> complete,
    ensures
        (r.0 is Keep) == (supplied.is_some() && supplied.unwrap().0 != count),
        (r.0 is Decode) == (!tlas &&
            (if supplied.is_some() { supplied.unwrap() == (count,indexed) } else { embedded })),
        r.1 == (complete && !tlas && (supplied.is_none() || supplied.unwrap() == (count,indexed))),
        (r.1 && (r.0 is Clear)) == (complete && !tlas && supplied.is_none() && !embedded),
        (r.0 is Decode) ==> r.1,
        (r.0 is Keep) ==> !r.1,
))]
pub(crate) fn load_plan(
    supplied: Option<(usize, bool)>,
    count: usize,
    indexed: bool,
    embedded: bool,
    tlas: bool,
    complete: bool,
) -> (Action, bool) {
    (
        action(supplied, count, indexed, embedded, tlas),
        complete && needs_payload(supplied, count, indexed, tlas),
    )
}

// The C++ reader initializes the four-byte vertex count to zero. A short
// read can only leave it zero if every available byte in that field is zero.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r == (forall |i: int| 0 <= i < 4 && i < bytes.len() ==> #[trigger] bytes@[i] == 0),
))]
pub(crate) fn no_vertices(bytes: &[u8]) -> bool {
    let mut i = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant i <= 4, i <= bytes.len(),
            forall |j: int| 0 <= j < i ==> #[trigger] bytes@[j] == 0,
        decreases 4 - i,
    ))]
    while i < 4 && i < bytes.len() {
        if bytes[i] != 0 {
            return false;
        }
        i += 1;
    }
    true
}

// As in the C++ slice overload, a partial final triple is not a face.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        3 * r <= vertices < 3 * r + 3,
        forall |i: usize| i < r ==> #[trigger] (3 * i + 2) < vertices,
))]
#[inline]
pub(crate) fn triangle_count(vertices: usize) -> usize {
    vertices / 3
}

// A fresh BVH converted from an indexed verbose tree keeps overIndices
// but lacks vertIdx. Its saved slice may hold spare records beyond the
// declared triangles. Ordinary soup still uses every complete triple.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        3 * r <= vertices,
        over_indices ==> r <= declared,
        (over_indices && 3 * declared <= vertices) ==> r == declared,
        (!over_indices || vertices < 3 * declared) ==> vertices < 3 * r + 3,
))]
#[inline]
pub(crate) fn unindexed_count(vertices: usize, declared: usize, over_indices: bool) -> usize {
    let complete = triangle_count(vertices);
    if over_indices && declared < complete {
        declared
    } else {
        complete
    }
}

// BVH_Verbose::ConvertFrom and the scalar SBVH builder price the
// spatial pool at three slots per input instead of two.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r.is_some() == (count as int * (if refittable { 2int } else { 3int }) <= usize::MAX),
        r.is_some() ==> r.unwrap() == count as int * (if refittable { 2int } else { 3int }),
))]
pub(crate) fn node_slots(count: usize, refittable: bool) -> Option<usize> {
    if refittable {
        count.checked_mul(2)
    } else {
        count.checked_mul(3)
    }
}

// PrepareBuild reserves two nodes per budgeted fragment, including
// fragments the presplit pass might never use.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r.is_some() == (2 * (n as int + extra) <= usize::MAX),
        r.is_some() ==> r.unwrap() == 2 * (n as int + extra),
))]
pub(crate) fn fragment_slots(n: usize, extra: usize) -> Option<usize> {
    match n.checked_add(extra) {
        Some(total) => node_slots(total, true),
        None => None,
    }
}

// File triCount may include stale presplit fragments. Limit allocations
// using the actual node and index records in the validated file instead.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r >= used,
        r <= used || r <= 3 * (slots as int),
        used <= declared ==> r <= declared,
        used <= declared <= 3 * (slots as int) ==> r == declared,
))]
pub(crate) fn imported_pool(declared: usize, used: usize, slots: usize) -> usize {
    let bound = slots.saturating_mul(3);
    let limited = if declared < bound { declared } else { bound };
    if limited < used {
        used
    } else {
        limited
    }
}

// BVH_GPU::ConvertFrom packs a pair of children per node. The extra
// record also covers a leaf-only source, which needs an interior root.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(slots =>
    ensures slots == count as int / 2 + 1,
))]
pub(crate) fn gpu_node_slots(count: usize) -> usize {
    count / 2 + 1
}

// A noncompact GPU conversion keeps the largest requested node pool.
// Extra storage from the allocator does not raise this high-water mark.
#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    ensures
        r.is_some() == (previous < source as int / 2 + 1),
        r.is_some() ==> r.unwrap() == source as int / 2 + 1,
        r.is_none() ==> previous >= 1 && 2 * (previous - 1) + 1 >= source,
))]
pub(crate) fn gpu_growth(previous: usize, source: usize) -> Option<usize> {
    let required = gpu_node_slots(source);
    if previous < required {
        Some(required)
    } else {
        None
    }
}

// Each reference contributes three float4 records, including duplicates
// created by spatial splitting.
#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    ensures
        r.is_some() == (3 * refs <= usize::MAX),
        r.is_some() ==> r.unwrap() == 3 * refs,
        r.is_some() && refs > 0 ==> 3 * (refs - 1) + 2 == r.unwrap() - 1,
))]
pub(crate) fn gpu_vertex_slots(refs: usize) -> Option<usize> {
    refs.checked_mul(3)
}

// A strided slice needs all coordinates of the last vertex but can omit
// its trailing padding. Checked arithmetic also handles untrusted counts.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r == (stride >= xyz && (count == 0 || (count - 1) * stride + xyz <= bytes)),
))]
#[inline]
pub(crate) fn records_fit(bytes: usize, count: usize, stride: usize, xyz: usize) -> bool {
    if stride < xyz {
        return false;
    }
    if count == 0 {
        return true;
    }
    let Some(start) = (count - 1).checked_mul(stride) else {
        return false;
    };
    let Some(end) = start.checked_add(xyz) else {
        return false;
    };
    end <= bytes
}

// Cache files store full records, including any padding on the last one.
// Reject overflowing products and truncated payloads before consuming bytes.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r.is_some() == (count * width <= bytes@.len()),
        r.is_some() ==> r.unwrap().0@ == bytes@.take(count * width),
        r.is_some() ==> r.unwrap().1@ == bytes@.skip(count * width),
))]
#[inline]
pub(crate) fn split_records(bytes: &[u8], count: usize, width: usize) -> Option<(&[u8], &[u8])> {
    let size = count.checked_mul(width)?;
    if size > bytes.len() {
        return None;
    }
    Some(bytes.split_at(size))
}

// CWBVH stores node and triangle blocks in separate arrays. Validate
// both before asking an allocator for either one. Other native GPU
// layouts store their triangles inline and have a zero second count.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r.is_some() == ((nodes + triangles) * 16 <= bytes@.len()),
        r.is_some() ==> r.unwrap().0@ == bytes@.take(nodes * 16),
        r.is_some() ==> r.unwrap().1@ == bytes@.skip(nodes * 16).take(triangles * 16),
        r.is_some() ==> r.unwrap().0@.len() == nodes * 16,
        r.is_some() ==> r.unwrap().1@.len() == triangles * 16,
))]
pub(crate) fn gpu_sections(bytes: &[u8], nodes: usize, triangles: usize) -> Option<(&[u8], &[u8])> {
    let (blocks, rest) = split_records(bytes, nodes, 16)?;
    let (tris, _) = split_records(rest, triangles, 16)?;
    Some((blocks, tris))
}

#[cfg(test)]
#[test]
fn cache_prefix_checks_all_record_bytes() {
    let payload: [u8; 192] = std::array::from_fn(|i| i as u8);
    for width in [4, 8, 16, 24, 32, 64] {
        let n = payload.len() / width;
        for available in 0..=payload.len() {
            for count in [0, 1, n - 1, n, n + 1, usize::MAX / width + 1, usize::MAX] {
                let bytes = &payload[..available];
                let expected = if count > available / width {
                    None
                } else {
                    let end = count * width;
                    Some((&bytes[..end], &bytes[end..]))
                };
                assert_eq!(split_records(bytes, count, width), expected);
            }
        }
    }
}

// Map the public C identifier to its BVHBase cache tag. Precision is
// encoded separately in the two width fields of the header.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        (r == Some(1)) == (raw == 1 || raw == 101),
        (r == Some(3)) == (raw == 2),
        (r == Some(5)) == (raw == 3 || raw == 102),
        (r == Some(6)) == (raw == 4),
        (r == Some(8)) == (raw == 5),
        (r == Some(7)) == (raw == 6),
        (r == Some(10)) == (raw == 7),
        (r == Some(11)) == (raw == 8),
        r.is_some() == ((1 <= raw && raw <= 8) || raw == 101 || raw == 102),
))]
pub(crate) fn cache_layout(raw: i32) -> Option<u32> {
    match raw {
        1 | 101 => Some(1),
        2 => Some(3),
        3 | 102 => Some(5),
        4 => Some(6),
        5 => Some(8),
        6 => Some(7),
        7 => Some(10),
        8 => Some(11),
        _ => None,
    }
}

// A binary node has eight words. The permutation has one per slot.
// Compute the byte limit before asking a reader for the payload.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires width == 4 || width == 8,
    ensures
        r.is_some() == ((8 * nodes + slots) * width <= usize::MAX),
        r.is_some() ==> r.unwrap() == (8 * nodes + slots) * width,
))]
pub(crate) fn tree_bytes(nodes: usize, slots: usize, width: usize) -> Option<usize> {
    let total = nodes.checked_mul(8)?.checked_add(slots)?;
    total.checked_mul(width)
}

#[test]
fn tree_byte_limits() {
    for width in [4, 8] {
        let words = usize::MAX / width;
        assert_eq!(tree_bytes(words / 8, words % 8, width), Some(words * width));
        assert_eq!(tree_bytes(words / 8, words % 8 + 1, width), None);
        assert_eq!(tree_bytes(1, usize::MAX, width), None);
        assert_eq!(tree_bytes(usize::MAX, 0, width), None);
    }
}

// An indexed Save can embed one face per fragment only if the caller
// supplied enough records. External geometry needs no such reads.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires active <= available,
    ensures
        !embed ==> r == fragments,
        embed ==> active <= r <= available,
        active <= fragments <= available ==> r == fragments,
        embed && fragments > available ==> r == active,
))]
pub(crate) fn indexed_save_count(
    active: usize,
    available: usize,
    fragments: usize,
    embed: bool,
) -> usize {
    if !embed || (active <= fragments && fragments <= available) {
        fragments
    } else {
        active
    }
}

// Settings can be changed between Build and Save. An indexed presplit
// cache then has no flag identifying its spare faces. Infer padding only
// from repeated live IDs and an unused final face, never from dead slots.
// valid_face_prefix still checks for gaps in the live ID range.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r == (indexed && repeated && declared > 0 &&
            (seen.len() < declared || !seen@[declared - 1])),
))]
pub(crate) fn indexed_padding(
    seen: &[bool],
    declared: usize,
    indexed: bool,
    repeated: bool,
) -> bool {
    indexed && repeated && declared > 0 && (seen.len() < declared || !seen[declared - 1])
}

// Every original primitive must occur. Spare faces supplied to satisfy
// triCount may form a suffix, never gaps between referenced IDs.
#[cfg_attr(verus_keep_ghost, verus_spec(ok =>
    ensures
        ok && !padded ==> forall|i:int| 0 <= i < seen.len() ==> seen@[i],
        ok ==> forall|i:int,j:int| 0 <= i < j < seen.len() && seen@[j] ==> seen@[i],
        !ok ==> exists|i:int| 0 <= i < seen.len() && !seen@[i] &&
            (!padded || exists|j:int| i < j < seen.len() && seen@[j]),
))]
pub(crate) fn valid_face_prefix(seen: &[bool], padded: bool) -> bool {
    let mut end = seen.len();
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            end <= seen.len(),
            !padded ==> end == seen.len(),
            forall|k:int| end <= k < seen.len() ==> !seen@[k],
        decreases end,
    ))]
    while padded && end != 0 && !seen[end - 1] {
        end -= 1;
    }
    let mut i = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            i <= end <= seen.len(),
            !padded ==> end == seen.len(),
            padded && end > 0 ==> seen@[end-1],
            forall|k:int| end <= k < seen.len() ==> !seen@[k],
            forall|k:int| 0 <= k < i ==> seen@[k],
        decreases end - i,
    ))]
    while i < end {
        if !seen[i] {
            #[cfg(verus_keep_ghost)]
            proof! {
                if padded { assert(i < end - 1 && seen@[end-1]); }
                assert(!seen@[i as int]);
            }
            return false;
        }
        i += 1;
    }
    true
}

// BVH::Build records a conservative upper bound after dispatch, even
// when the selected builder ignores hqLeafPrims. A direct BuildSIMD
// skips this step. Load also discards any hint from the file.
#[cfg_attr(verus_keep_ghost, verus_spec(limit =>
    ensures
        (limit == 0) == !force,
        force ==> limit >= 1 && limit >= hq,
        force ==> limit == 1 || limit == hq,
))]
pub(crate) fn build_leaf_hint(force: bool, hq: u32) -> u32 {
    if force {
        hq.max(1)
    } else {
        0
    }
}

// A native header carries a base count independent of the reader's
// compiled maximum. Check both levels before reserving a C build pool.
#[cfg_attr(verus_keep_ghost, verus_spec(ok =>
    ensures ok == (2 <= base && base + (if alternate {1int} else {0int}) <= 128),
))]
pub(crate) fn fits_c_hq(base: u32, alternate: bool) -> bool {
    base >= 2 && base <= if alternate { 127 } else { 128 }
}

#[cfg_attr(verus_keep_ghost, verus_spec(ok =>
    ensures ok == (2 <= base && 96 * (base + 1) <= u32::MAX),
))]
pub(crate) fn cache_hq_count(base: u32) -> bool {
    (2..u32::MAX / 96).contains(&base)
}

// The native header can express fixed counts and an extra bin at odd
// depths. Verify that decoding either upstream form restores both counts.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires 2 <= even < u32::MAX / 96, 2 <= odd < u32::MAX / 96,
    ensures r.0 == even, r.1 == (odd == even + 1),
        (odd == even || odd == even + 1) ==> odd == r.0 + if r.1 {1int} else {0int},
))]
pub(crate) fn hq_encoding(even: usize, odd: usize) -> (u32, bool) {
    (even as u32, odd == even + 1)
}

// The native BVHBase image puts opmapN after the two root bounds.
// The next pointer is caller-owned and must stay clear in our output.
#[cfg_attr(verus_keep_ghost, verus_spec(offset =>
    requires width == 4 || width == 8,
    ensures
        offset == 120 + 5 * width + 16 + 6 * width,
        width == 4 ==> offset + 4 <= 184,
        width == 8 ==> offset + 4 <= 232,
))]
pub(crate) fn opacity_offset(width: usize) -> usize {
    136 + 11 * width
}

// BuildBonsaiHQ reads the atomic fragment count into F for idxCount,
// leaving the receiver's counter at N even after a successful split.
#[cfg_attr(verus_keep_ghost, verus_spec(counter =>
    requires original <= emitted,
    ensures
        original <= counter <= emitted,
        counter == (if threaded { original } else { emitted }),
        counter < emitted <==> threaded && original < emitted,
))]
pub(crate) fn bonsai_counter(original: u32, emitted: u32, threaded: bool) -> u32 {
    if threaded {
        original
    } else {
        emitted
    }
}

// Float conversion may round the available split budget up. Clamp again
// in integer space before adding the original piece to the request.
#[inline]
#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    requires remaining < usize::MAX,
    ensures
        r.0 >= 1, r.1 <= remaining,
        r.0 + r.1 == remaining + 1,
        r.0 == 1 + if wanted < remaining { wanted as int } else { remaining as int },
))]
pub(crate) fn presplit_share(remaining: usize, wanted: usize) -> (usize, usize) {
    let extra = if wanted < remaining {
        wanted
    } else {
        remaining
    };
    (1 + extra, remaining - extra)
}

// After validating the floating-point conversion, bound the triangle,
// fragment and node counts for both protocol index widths.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r.is_some() == (3 * (n as int + extra) <= limit),
        r.is_some() ==> r.unwrap() == n + extra,
        r.is_some() ==> 2 * r.unwrap() <= limit,
))]
pub(crate) fn presplit_capacity(n: usize, extra: usize, limit: usize) -> Option<usize> {
    match n.checked_add(extra) {
        Some(c) if c <= limit / 3 => Some(c),
        _ => None,
    }
}

// The postpass can remove duplicate IDs without changing the declared
// fragment count. Bound the bitmap by both the header and the physical
// capacity of the records, even for an untrusted header.
#[cfg_attr(verus_keep_ghost, verus_spec(n =>
    ensures
        n <= declared && n <= capacity,
        n == declared || n == capacity,
))]
pub(crate) fn packed_id_slots(declared: usize, capacity: usize) -> usize {
    declared.min(capacity)
}

// A packed cache has no vertex array. Its triCount includes presplit
// fragments, while stored IDs still address a dense prefix of source
// triangles. The saved build flags may have changed since construction.
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    ensures
        result.is_some() ==> 0 < result.unwrap() <= seen.len() <= declared <= references,
        result.is_some() ==> forall|i:int| 0 <= i < seen.len() ==>
            (seen@[i] == (i < result.unwrap())),
        result.is_some() && declared != references ==> result.unwrap() == declared,
))]
pub(crate) fn packed_source_count(
    seen: &[bool],
    declared: usize,
    references: usize,
) -> Option<usize> {
    if seen.len() > declared
        || declared > references
        || (declared != references && seen.len() != declared)
    {
        return None;
    }
    let mut end = seen.len();
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            end <= seen.len() <= declared <= references,
            declared != references ==> end == declared,
            forall|k:int| end <= k < seen.len() ==> !seen@[k],
        decreases end,
    ))]
    while declared == references && end > 0 && !seen[end - 1] {
        end -= 1;
    }
    let prefix = &seen[..end];
    if end == 0 || !valid_face_prefix(prefix, false) {
        return None;
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert forall|i:int| 0 <= i < seen.len() implies
            (seen@[i] == (i < end)) by {
            if i < end {
                assert(prefix@[i]);
                assert(prefix@[i] == seen@[i]);
            }
        }
    }
    Some(end)
}

#[test]
fn packed_source_ids_are_contiguous() {
    assert_eq!(packed_id_slots(usize::MAX, 2), 2);
    assert_eq!(packed_source_count(&[true, true], 4, 4), Some(2));
    assert_eq!(packed_source_count(&[true, true], 4, 5), None);
    assert_eq!(packed_source_count(&[true, true], 1, 2), None);
    assert_eq!(
        packed_source_count(&[true, true, false, false], 4, 4),
        Some(2)
    );
    assert_eq!(packed_source_count(&[true, false, true, false], 4, 4), None);
    assert_eq!(packed_source_count(&[false, false], 2, 2), None);
    assert_eq!(packed_source_count(&[true, false], 2, 3), None);
    assert_eq!(packed_source_count(&[true, true], 2, 1), None);
    assert_eq!(packed_source_count(&[true, true], 2, 3), Some(2));
}
