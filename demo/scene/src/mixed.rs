//! Pack TinyBVH's descriptor-based TLAS traversal into eight WebGPU storage bindings.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// Two header words, eight words per BLASDesc, then the opacity map words.
// A binding's byte length must fit both usize and WebGPU's u32 indexing.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r.is_some() == ((2 + 8 * count + maps) * 4 <= usize::MAX &&
                        (2 + 8 * count + maps) * 4 <= u32::MAX),
        r.is_some() ==> r.unwrap().0 == 2 + 8 * count &&
            r.unwrap().1 == (2 + 8 * count + maps) * 4,
))]
fn metadata(count: usize, maps: usize) -> Option<(usize, usize)> {
    let base = count.checked_mul(8)?.checked_add(2)?;
    let bytes = base.checked_add(maps)?.checked_mul(4)?;
    if bytes > u32::MAX as usize {
        None
    } else {
        Some((base, bytes))
    }
}

#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r.is_some() == (count * 64 <= usize::MAX && count * 64 <= u32::MAX),
        r.is_some() ==> r.unwrap() == count * 64,
))]
fn ray_bytes(count: usize) -> Option<usize> {
    let bytes = count.checked_mul(64)?;
    if bytes > u32::MAX as usize {
        None
    } else {
        Some(bytes)
    }
}

#[cfg(verus_keep_ghost)]
verus! {
fn binding_offsets(count: usize, maps: usize, i: usize, j: usize)
    requires i < count, j < maps,
{
    if let Some((base, size)) = metadata(count, maps) {
        assert(2 + 8 * i + 7 < base);
        assert(4 * (base + j) + 3 < size);
    }
    if let Some(size) = ray_bytes(count) {
        assert(64 * i + 63 < size);
    }
}
}

fn word(bytes: &[u8], slot: usize) -> u32 {
    let pos = slot * 4;
    u32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap())
}

// traverse_tlas.cl advances the descriptor base by four float4 rows per
// unit, even when traverse_cwbvh.cl reads only three rows per triangle.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r == (64 * base + (if precomputed { 64int } else { 48int }) <= bytes),
))]
fn triangle_fits(bytes: usize, base: usize, precomputed: bool) -> bool {
    let size = if precomputed { 64 } else { 48 };
    bytes >= size && base <= (bytes - size) / 64
}

/// Pack a scene using precomputed compressed triangles.
pub fn pack(buffers: [Vec<u8>; 11]) -> Option<[Vec<u8>; 8]> {
    pack_with_format(buffers, true)
}

/// Accept little-endian builder output in the same order as the OpenCL probe.
/// Validate record sizes, descriptor bases and instance references. The tree's
/// internal links and triangle IDs must already be valid for the supplied arrays.
/// Edge triangles may have padding rows between trees for descriptor alignment.
pub fn pack_with_format(buffers: [Vec<u8>; 11], precomputed: bool) -> Option<[Vec<u8>; 8]> {
    let alignment = if precomputed { 64 } else { 16 };
    let strides = [64, 4, 192, 32, 64, 4, 48, 80, alignment, 4, 48];
    for (bytes, stride) in buffers.iter().zip(strides) {
        if !bytes.len().is_multiple_of(stride) || bytes.len() > u32::MAX as usize {
            return None;
        }
    }
    let [mut top, order, instances, desc, nodes, indices, tris, wide, cw, maps, probes] = buffers;
    let count = desc.len() / 32;
    let (map_base, size) = metadata(count, maps.len() / 4)?;
    let top_count = top.len() / 64;
    u32::try_from(top.len().checked_add(nodes.len())?).ok()?;
    if top_count == 0 || order.len() / 4 != instances.len() / 192 {
        return None;
    }
    for id in order.as_chunks::<4>().0 {
        if word(id, 0) as usize >= instances.len() / 192 {
            return None;
        }
    }
    for instance in instances.as_chunks::<192>().0 {
        // The descriptor ID occupies aabbMin.w after two 4x4 transforms.
        if word(instance, 35) as usize >= count {
            return None;
        }
    }
    for d in desc.as_chunks::<32>().0 {
        let offset = |i| word(d, i) as usize;
        match word(d, 7) {
            2 | 3 => {
                if offset(0) >= nodes.len() / 64
                    || offset(1) >= indices.len() / 4
                    || offset(2) >= tris.len() / 48
                    || (word(d, 4) != 0x9999_9999 && offset(4).checked_add(32)? > maps.len() / 4)
                {
                    return None;
                }
            }
            4 if offset(5) < wide.len() / 80 && triangle_fits(cw.len(), offset(6), precomputed) => {
            }
            _ => return None,
        }
    }

    // Binary leaves address ordered triangles directly. The original
    // primitive permutation is unnecessary once their vertices are packed.
    top.try_reserve_exact(nodes.len()).ok()?;
    top.extend(nodes);
    let mut meta = Vec::new();
    meta.try_reserve_exact(size).ok()?;
    meta.extend_from_slice(&(top_count as u32).to_le_bytes());
    meta.extend_from_slice(&(map_base as u32).to_le_bytes());
    meta.extend(desc);
    meta.extend(maps);

    let mut rays = Vec::new();
    rays.try_reserve_exact(ray_bytes(probes.len() / 48)?).ok()?;
    for r in probes.as_chunks::<48>().0 {
        rays.extend_from_slice(r);
        // Seed hit.t from origin.w without converting any floats.
        rays.extend_from_slice(&r[12..16]);
        rays.extend_from_slice(&[0; 12]);
    }
    let bindings = [top, tris, rays, meta, wide, cw, order, instances];
    bindings.iter().all(|b| !b.is_empty()).then_some(bindings)
}

/// Read hit distance, u, v, packed ID, shadow flag and traversal steps.
/// The shader writes the last two into the reciprocal and direction w lanes.
pub fn unpack(bytes: &[u8]) -> Option<Vec<[u32; 6]>> {
    if !bytes.len().is_multiple_of(64) {
        return None;
    }
    Some(
        bytes
            .as_chunks::<64>()
            .0
            .iter()
            .map(|r| [12, 13, 14, 15, 11, 7].map(|i| word(r, i)))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scene() -> [Vec<u8>; 11] {
        let mut b = [64, 8, 384, 64, 64, 4, 48, 80, 64, 128, 96].map(|n| vec![0; n]);
        b[1][0] = 1;
        b[2][192 + 140] = 1;
        b[3][28] = 3;
        b[3][60] = 4;
        b[4][0] = 17;
        b[9][0] = 42;
        b[10][15] = 0x80;
        b
    }

    #[test]
    fn binding_limits() {
        let limit = u32::MAX as usize;
        assert_eq!(ray_bytes(limit / 64), Some(limit - 63));
        assert_eq!(ray_bytes(limit / 64 + 1), None);
        assert_eq!(ray_bytes(usize::MAX), None);
        assert_eq!(metadata(1, limit / 4 - 10), Some((10, limit - 3)));
        assert_eq!(metadata(1, limit / 4 - 9), None);
        assert_eq!(metadata(usize::MAX, 1), None);
        assert_eq!(metadata(0, usize::MAX), None);
    }

    #[test]
    fn mixed_offsets_and_ray_lanes() {
        let b = pack(scene()).unwrap();
        assert_eq!(word(&b[3], 0), 1);
        assert_eq!(word(&b[3], 1), 18);
        assert_eq!(word(&b[3], 18), 42);
        assert_eq!(word(&b[0], 16), 17);
        assert_eq!(
            unpack(&b[2]).unwrap(),
            [[0x8000_0000, 0, 0, 0, 0, 0], [0; 6]]
        );
        let bytes: Vec<_> = (0u32..32).flat_map(u32::to_le_bytes).collect();
        assert_eq!(
            unpack(&bytes).unwrap(),
            [[12, 13, 14, 15, 11, 7], [28, 29, 30, 31, 27, 23]]
        );
        assert!(unpack(&bytes[..127]).is_none());
    }

    #[test]
    fn wide_triangle_bases_use_four_rows_even_for_edges() {
        let mut b = scene();
        b[3][56] = 1;
        // Three edge rows, one padding row, then three more edge rows.
        b[8].resize(112, 0);
        b[8][64] = 42;
        assert_eq!(pack_with_format(b.clone(), false).unwrap()[5], b[8]);
        assert!(pack(b.clone()).is_none());
        b[8].resize(128, 0);
        assert_eq!(pack_with_format(b.clone(), true), pack(b.clone()));
        assert!(pack(b.clone()).is_some());
        b[8].truncate(113);
        assert!(pack_with_format(b.clone(), false).is_none());
        b[8].truncate(96);
        assert!(pack_with_format(b.clone(), false).is_none());
        b[3][56..60].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(pack_with_format(b, false).is_none());
    }

    #[test]
    fn rejects_incomplete_records_and_out_of_range_bases() {
        for i in 0..11 {
            let mut b = scene();
            b[i].pop();
            assert!(pack(b).is_none());
        }
        for (i, pos) in [
            (1, 0),
            (2, 140),
            (3, 0),
            (3, 4),
            (3, 8),
            (3, 16),
            (3, 28),
            (3, 52),
            (3, 56),
        ] {
            let mut b = scene();
            b[i][pos] = 255;
            assert!(pack(b).is_none(), "buffer {i} offset {pos}");
        }
    }
}
