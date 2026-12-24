// TinyBVH BVH4_GPU uncompressed triangle layout.
use super::{
    ray::sub,
    tree::{max, min},
    Bvh, Mbvh, Ray, Vec3, FAR,
};

const LEAF: u32 = 1 << 31;

/// Four-way GPU layout with conservative byte-quantized child bounds.
/// Each block contains four words. Leaves follow their parent immediately.
#[derive(Debug)]
pub struct Gpu4Bvh {
    pub(super) cache: super::gpu_cache::Metadata,
    pub(super) blocks: crate::packed_load::Data<[u32; 4]>,
}

impl Gpu4Bvh {
    pub fn blocks(&self) -> &[[u32; 4]] {
        &self.blocks
    }
    pub fn from_bvh(tree: &Bvh<'_>) -> Self {
        let wide = Mbvh::<4>::from_bvh(tree, 0);
        Self::pack_wide(tree, &wide)
    }
    /// Use the same binary tree and primitive permutation used to build wide.
    pub fn from_wide(tree: &Bvh<'_>, wide: &Mbvh<4>) -> Self {
        Self::from_wide_with_pool(tree, wide, true)
    }

    /// Size the GPU4 pool from used wide nodes when compact, or from
    /// all allocated wide slots otherwise. Only used blocks are uploaded.
    pub fn from_wide_with_pool(tree: &Bvh<'_>, wide: &Mbvh<4>, compact: bool) -> Self {
        let mut packed = Self::pack_into(tree, wide, compact, Vec::new());
        packed.cache.owns_wide = false;
        packed
    }
    pub(super) fn pack_wide(tree: &Bvh<'_>, wide: &Mbvh<4>) -> Self {
        Self::pack_into(tree, wide, true, Vec::new())
    }
    pub(super) fn pack_into(
        tree: &Bvh<'_>,
        wide: &Mbvh<4>,
        compact: bool,
        blocks: Vec<[u32; 4]>,
    ) -> Self {
        Self::try_from_wide(tree, wide, compact, blocks)
            .expect("split oversized leaves before GPU conversion")
    }
    pub(super) fn try_from_wide(
        tree: &Bvh<'_>,
        wide: &Mbvh<4>,
        compact: bool,
        mut blocks: Vec<[u32; 4]>,
    ) -> std::io::Result<Self> {
        let nodes = wide.nodes();
        let slots = if compact {
            nodes.len()
        } else {
            wide.allocated_nodes()
        };
        let capacity = crate::wide_state::gpu4_pool(slots, tree.geometry.view().count(), false)
            .ok_or_else(super::cache::invalid)?;
        blocks.clear();
        blocks.reserve_exact(capacity);
        Self::emit_blocks(tree, wide, &mut blocks)?;
        Ok(Self {
            blocks: blocks.into(),
            cache: super::gpu_cache::Metadata::new(tree, wide),
        })
    }

    pub(super) fn emit_blocks(
        tree: &Bvh<'_>,
        wide: &Mbvh<4>,
        blocks: &mut Vec<[u32; 4]>,
    ) -> std::io::Result<()> {
        let nodes = wide.nodes();
        let mut stack = vec![(0usize, None::<(usize, usize)>)];
        let pack = |[x, y, z]: Vec3, w: u32| [x.to_bits(), y.to_bits(), z.to_bits(), w];
        while let Some((i, parent)) = stack.pop() {
            let n = &nodes[i];
            let base = blocks.len();
            super::cache::require(base < LEAF as usize)?;
            if let Some((p, slot)) = parent {
                blocks[p][slot] = base as u32;
            }
            let extent = sub(n.max, n.min);
            let scale = extent.map(|e| if e > 1e-10 { 254.999 / e } else { 0. });
            blocks.extend([
                pack(n.min, 0),
                pack(extent.map(|v| v * (1. / 255.)), 0),
                [0; 4],
                [0; 4],
            ]);
            let mut bounds = [[0u8; 4]; 6];
            for (slot, &id) in n.child[..n.child_count as usize].iter().enumerate() {
                let c = &nodes[id as usize];
                for axis in 0..3 {
                    bounds[2 * axis][slot] =
                        ((c.min[axis] - n.min[axis]) * scale[axis]).floor() as u8;
                    bounds[2 * axis + 1][slot] =
                        ((c.max[axis] - n.min[axis]) * scale[axis]).ceil() as u8;
                }
                if !c.is_leaf() {
                    stack.push((id as usize, Some((base + 3, slot))));
                    continue;
                }
                let relative = blocks.len() - base;
                super::cache::require(crate::partition::wide_leaf_fits(c.tri_count, relative))?;
                blocks[base + 3][slot] = crate::partition::wide_leaf(c.tri_count, relative as u32);
                for &prim in &tree.primitive_indices()
                    [c.first_tri as usize..(c.first_tri + c.tri_count) as usize]
                {
                    let [a, b, c] = tree.geometry.view().triangle(prim);
                    let [wa, wb, wc] = tree.geometry.view().attributes(prim);
                    blocks.extend([
                        pack(a, prim),
                        pack(sub(b, a), (wb - wa).to_bits()),
                        pack(sub(c, a), (wc - wa).to_bits()),
                    ]);
                }
            }
            let [x0, x1, y0, y1, z0, z1] = bounds.map(u32::from_ne_bytes);
            blocks[base][3] = x0;
            blocks[base + 1][3] = x1;
            blocks[base + 2] = [y0, y1, z0, z1];
        }
        Ok(())
    }

    /// CPU emulation of the quantized traversal including the upstream sorting network.
    pub fn intersect(&self, ray: &mut Ray) -> i32 {
        let inv = ray.reciprocal();
        let mut cost = 0f32;
        let mut offset = 0usize;
        let mut pending = [0u32; 64];
        let mut len = 0;
        let mut overflow = Vec::new();
        let xyz = |[x, y, z, _]: [u32; 4]| [x, y, z].map(f32::from_bits);
        loop {
            cost += self.costs().traversal;
            let [a, b, c, info] = self.blocks[offset..].first_chunk::<4>().unwrap();
            let low = xyz(*a);
            let step = xyz(*b);
            let lo = [a[3], c[0], c[2]].map(u32::to_ne_bytes);
            let hi = [b[3], c[1], c[3]].map(u32::to_ne_bytes);
            let mut hits = [(FAR, 0); 4];
            for slot in 0..4 {
                let interval = |k: usize| {
                    let t0 = (low[k] + step[k] * lo[k][slot] as f32 - ray.origin[k]) * inv[k];
                    let t1 = (low[k] + step[k] * hi[k][slot] as f32 - ray.origin[k]) * inv[k];
                    (min(t0, t1), max(t0, t1))
                };
                let [(x, a), (y, b), (z, c)] = [0, 1, 2].map(interval);
                let enter = max(max(max(x, y), z), 0.);
                let exit = min(min(min(a, b), c), ray.hit.t);
                hits[slot] = (if enter > exit { FAR } else { enter }, info[slot]);
            }
            for (a, b) in [(0, 2), (1, 3), (0, 1), (2, 3), (1, 2)] {
                if hits[a].0 < hits[b].0 {
                    hits.swap(a, b);
                }
            }
            for (distance, id) in hits {
                if distance >= FAR || id == 0 {
                    continue;
                }
                if id & LEAF == 0 {
                    if len < pending.len() {
                        pending[len] = id;
                        len += 1;
                    } else {
                        overflow.push(id);
                    }
                } else {
                    let start = offset + (id & 65535) as usize;
                    let count = ((id >> 16) & 32767) as usize;
                    for &[v, e1, e2] in self.blocks[start..start + count * 3].as_chunks::<3>().0 {
                        cost += self.costs().intersection;
                        if let Some(hit) = ray.triangle_edges(xyz(v), xyz(e1), xyz(e2), v[3]) {
                            // Upstream writes t, uv and prim directly, leaving inst intact.
                            ray.hit = crate::Hit {
                                inst: ray.hit.inst,
                                ..hit
                            };
                        }
                    }
                }
            }
            if let Some(next) = overflow.pop() {
                offset = next as usize;
            } else if len > 0 {
                len -= 1;
                offset = pending[len] as usize;
            } else {
                break;
            }
        }
        cost as i32
    }
    pub fn is_occluded(&self, ray: &Ray) -> bool {
        let mut r = *ray;
        self.intersect(&mut r);
        r.hit.t < ray.hit.t
    }
}
crate::parallel::batch_queries!(Gpu4Bvh);
