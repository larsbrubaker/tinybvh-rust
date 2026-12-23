//! Host buffer assembly from tmpl8/gltfdemo.cpp, before OpenCL upload.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

/// Little-endian BLAS and shading records. Use builder output with matching
/// primitive IDs. Spatial splits can produce more references than originals.
#[derive(Clone, Copy)]
pub struct Mesh<'a> {
    /// GPU_DYNAMIC (2), GPU_RIGID (3) or GPU_STATIC (4).
    pub kind: u32,
    /// Binary 64-byte nodes or compressed 80-byte nodes.
    pub nodes: &'a [u8],
    /// One u32 per binary reference, empty for static trees.
    pub indices: &'a [u8],
    /// Ordered 48-byte vertices or 64-byte precomputed triangles.
    pub triangles: &'a [u8],
    /// One TinyScene FatTri (192 bytes) per original triangle.
    pub fat: &'a [u8],
    /// Optional N=32 opacity maps, 128 bytes per original triangle.
    pub maps: &'a [u8],
}

// The C++ Buffer constructor uses a 32-bit byte length. For static
// triangles the allocation advances but the copy destination stays zero.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r.is_some() == (used + bytes <= usize::MAX && used + bytes <= u32::MAX),
        r.is_some() ==> r.unwrap().1 == used + bytes,
        r.is_some() ==> r.unwrap().0 == (if overwrite {0int} else {used as int}),
        r.is_some() ==> r.unwrap().0 + bytes <= r.unwrap().1,
))]
fn span(used: usize, bytes: usize, overwrite: bool) -> Option<(usize, usize)> {
    let end = used.checked_add(bytes)?;
    if end > u32::MAX as usize {
        return None;
    }
    Some((if overwrite { 0 } else { used }, end))
}

fn write(out: &mut Vec<u8>, data: &[u8], overwrite: bool) -> Option<()> {
    let (start, end) = span(out.len(), data.len(), overwrite)?;
    out.try_reserve(data.len()).ok()?;
    if overwrite {
        out.resize(end, 0);
        out[start..start + data.len()].copy_from_slice(data);
    } else {
        debug_assert_eq!(start, out.len());
        out.extend_from_slice(data);
    }
    Some(())
}

impl Mesh<'_> {
    fn valid(&self) -> bool {
        if self.fat.is_empty()
            || self.nodes.is_empty()
            || self.triangles.is_empty()
            || !self.fat.len().is_multiple_of(192)
            || (!self.maps.is_empty() && self.maps.len() != self.fat.len() / 192 * 128)
        {
            return false;
        }
        match self.kind {
            2 | 3 => {
                self.nodes.len().is_multiple_of(64)
                    && self.triangles.len().is_multiple_of(48)
                    && self.indices.len() == self.triangles.len() / 48 * 4
            }
            4 => {
                self.nodes.len().is_multiple_of(80)
                    && self.triangles.len().is_multiple_of(64)
                    && self.indices.is_empty()
            }
            _ => false,
        }
    }
}

/// Reproduce the pinned host writes, including holes and repeated writes at
/// triangle zero. Returns descriptors, binary nodes, indices, ordered vertices,
/// compressed nodes, compressed triangles, maps and FatTri records. Unwritten
/// storage starts at zero. Use [`traversal`] before submitting a mixed scene.
pub fn pack(meshes: &[Option<Mesh<'_>>]) -> Option<[Vec<u8>; 8]> {
    let [mut desc, mut nodes, mut idx, mut verts, mut wide, mut tris, mut maps, mut fat] =
        std::array::from_fn(|_| Vec::<u8>::new());
    for slot in meshes {
        let Some(mesh) = slot else {
            write(&mut desc, &[0; 32], false)?;
            continue;
        };
        if !mesh.valid() {
            return None;
        }
        let mut d = [
            0,
            (idx.len() / 4) as u32,
            (verts.len() / 48) as u32,
            (fat.len() / 192) as u32,
            if mesh.maps.is_empty() {
                0x9999_9999
            } else {
                (maps.len() / 4) as u32
            },
            0,
            0,
            mesh.kind,
        ];
        if mesh.kind == 4 {
            // Descriptor counts 16-byte blocks. Upstream does not copy static maps.
            d[5] = (wide.len() / 16) as u32;
            d[6] = (tris.len() / 64) as u32;
            write(&mut wide, mesh.nodes, false)?;
            write(&mut tris, mesh.triangles, true)?;
        } else {
            d[0] = (nodes.len() / 64) as u32;
            write(&mut nodes, mesh.nodes, false)?;
            write(&mut idx, mesh.indices, false)?;
            write(&mut verts, mesh.triangles, false)?;
            write(&mut maps, mesh.maps, false)?;
        }
        write(&mut fat, mesh.fat, false)?;
        write(&mut desc, d.map(u32::to_le_bytes).as_flattened(), false)?;
    }
    if maps.is_empty() {
        write(&mut maps, &[0; 128], false)?;
    }
    Some([desc, nodes, idx, verts, wide, tris, maps, fat])
}

/// Build the eleven mixed-query buffers from trusted trees and a TLAS
/// (nodes, order, instances, rays). Refuse holes, static opacity maps and
/// multiple static trees because the sample cannot upload these faithfully.
/// The shader still requires valid internal links and primitive indices.
pub fn traversal(
    meshes: &[Option<Mesh<'_>>],
    [top, order, instances, rays]: [Vec<u8>; 4],
) -> Option<[Vec<u8>; 11]> {
    let mut seen_static = false;
    let mut binary = false;
    for entry in meshes {
        let mesh = entry.as_ref()?;
        if mesh.kind == 4 {
            if seen_static || !mesh.maps.is_empty() {
                return None;
            }
            seen_static = true;
        } else {
            binary = true;
        }
    }
    if !binary || !seen_static {
        return None;
    }
    let [desc, nodes, idx, verts, wide, tris, maps, _] = pack(meshes)?;
    Some([
        top, order, instances, desc, nodes, idx, verts, wide, tris, maps, rays,
    ])
}
