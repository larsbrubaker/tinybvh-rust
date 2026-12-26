// Ylitie et al. compressed wide GPU layout, TinyBVH BVH8_CWBVH.
#[path = "cwbvh_dynamic.rs"]
mod dynamic;
#[path = "cwbvh_supplied.rs"]
mod supplied;
use super::{
    ray::{cross, dot, sub},
    tree::{max, min},
    Bvh, Hit, Mbvh, Ray, Vec3, WideNode, FAR,
};
pub use dynamic::DynamicCwBvh;

fn exponent(extent: f32) -> u8 {
    if extent <= 0. || extent.is_nan() {
        return 1;
    }
    let bits = (extent * (1. / 255.)).to_bits();
    let e = (bits >> 23) & 255;
    (e + u32::from(bits & 0x7fffff != 0)).clamp(1, 253) as u8
}
fn slots(n: &WideNode<8>, nodes: &[WideNode<8>]) -> [u8; 8] {
    let center = |n: &WideNode<8>| -> Vec3 { std::array::from_fn(|i| (n.min[i] + n.max[i]) * 0.5) };
    let origin = center(n);
    let mut costs = [[FAR; 8]; 8];
    for (i, &id) in n.child.iter().enumerate() {
        if id == 0 {
            continue;
        }
        let [x, y, z] = sub(center(&nodes[id as usize]), origin);
        for (s, row) in costs.iter_mut().enumerate() {
            row[i] = (if s & 4 != 0 { -x } else { x })
                + (if s & 2 != 0 { -y } else { y })
                + (if s & 1 != 0 { -z } else { z });
        }
    }
    // Stable scan order is significant for symmetric bounds.
    let mut out = [15; 8];
    let mut assigned = [false; 8];
    for _ in 0..n.child.iter().filter(|&&id| id != 0).count() {
        let mut best = FAR;
        let mut pair = None;
        for (s, row) in costs.iter().enumerate() {
            if out[s] != 15 {
                continue;
            }
            for (i, &c) in row.iter().enumerate() {
                if !assigned[i] && c < best {
                    best = c;
                    pair = Some((s, i));
                }
            }
        }
        let Some((slot, i)) = pair else { break };
        out[slot] = i as u8;
        assigned[i] = true;
    }
    out
}
// tiny_bvh_x86_float.h compares sortable integer keys. It drops three
// low bits to store the slot and resolves equal keys by lowest child lane.
// Negating the opposite octant preserves -0, significant for centered boxes.
fn avx_slots(n: &WideNode<8>, nodes: &[WideNode<8>]) -> [u8; 8] {
    let sum = |v: &WideNode<8>| -> Vec3 { std::array::from_fn(|i| v.min[i] + v.max[i]) };
    let origin = sum(n);
    let mut keys = [[u32::MAX; 8]; 8];
    for (i, &id) in n.child.iter().enumerate() {
        if id == 0 {
            continue;
        }
        let [x, y, z] = sub(sum(&nodes[id as usize]), origin);
        let [a, b, c, d] = [x + y + z, x + y - z, x - y + z, x - y - z];
        for (slot, cost) in [a, b, c, d, -d, -c, -b, -a].into_iter().enumerate() {
            let bits = cost.to_bits();
            let ordered = if cost.is_sign_negative() {
                !bits
            } else {
                bits ^ 0x80000000
            };
            keys[i][slot] = (ordered & !7) | slot as u32;
        }
    }
    let mut out = [15; 8];
    for _ in 0..n.child.iter().filter(|&&id| id != 0).count() {
        let mut best = u32::MAX;
        let mut lane = 0;
        for (i, row) in keys.iter().enumerate() {
            let k = *row.iter().min().unwrap();
            if k < best {
                best = k;
                lane = i
            }
        }
        let s = (best & 7) as usize;
        out[s] = lane as u8;
        keys[lane].fill(u32::MAX);
        for row in &mut keys {
            row[s] = u32::MAX
        }
    }
    out
}
type Block = [u32; 4];
fn pack(v: Vec3, w: u32) -> Block {
    crate::vector_lanes::pack(v.map(f32::to_bits), w)
}
fn xyz(a: Block) -> Vec3 {
    crate::vector_lanes::xyz(a).map(f32::from_bits)
}

// Baldwin and Weber's coordinate transform. The strict comparisons choose
// the last dominant axis on ties. Preserve the signed zeros in the rows.
fn precompute([a, b, c]: [Vec3; 3], id: u32) -> [Block; 4] {
    let e = sub(b, a);
    let f = sub(c, a);
    let n = cross(e, f);
    let [x, y, z] = n.map(f32::abs);
    let k = if x > y && x > z {
        0
    } else if y > z {
        1
    } else if z > 0. {
        2
    } else {
        return [[0; 4], [0; 4], [0; 4], [0, 0, 0, id]];
    };
    let (i, j) = ((k + 1) % 3, (k + 2) % 3);
    let inv = 1. / n[k];
    let mut u = [0.; 3];
    let mut v = [0.; 3];
    let mut plane = n.map(|component| component * inv);
    u[i] = f[j] * inv;
    u[j] = -f[i] * inv;
    v[i] = -e[j] * inv;
    v[j] = e[i] * inv;
    plane[k] = 1.;
    [
        pack(u, (cross(f, a)[k] * inv).to_bits()),
        pack(v, (-cross(e, a)[k] * inv).to_bits()),
        pack(plane, (-dot(a, n) * inv).to_bits()),
        [0, 0, 0, id],
    ]
}

fn transformed_hit<const CL: bool>(ray: &Ray, tri: &[Block]) -> Option<Hit> {
    let eval = |i: usize, p: Vec3| dot(xyz(tri[i]), p) + f32::from_bits(tri[i][3]);
    let d = dot(xyz(tri[2]), ray.direction);
    if d == 0. {
        return None;
    }
    let s = -eval(2, ray.origin);
    if CL && !(s * d > 0. && s.abs() < ray.hit.t * d.abs()) {
        return None;
    }
    let t = s / d;
    if !CL && !(t > 0. && t < ray.hit.t) {
        return None;
    }
    let p = std::array::from_fn(|k| ray.origin[k] + t * ray.direction[k]);
    let (u, v) = (eval(0, p), eval(1, p));
    (u >= 0. && v >= 0. && if CL { u + v < 1. } else { u + v <= 1. }).then_some(Hit {
        t,
        u,
        v,
        prim: tri[3][3],
        ..ray.hit
    })
}

// OpenCL cross and dot on Apple M5 use fused operations even with
// contraction of ordinary expressions disabled. Preserve their order.
fn fused_hit(ray: &Ray, tri: &[Block]) -> Option<Hit> {
    let cross = |a: Vec3, b: Vec3| -> Vec3 {
        std::array::from_fn(|k| {
            let i = (k + 1) % 3;
            let j = (k + 2) % 3;
            a[i].mul_add(b[j], -(a[j] * b[i]))
        })
    };
    let dot = |a: Vec3, b: Vec3| a[2].mul_add(b[2], a[1].mul_add(b[1], a[0] * b[0]));
    let (a, b) = (xyz(tri[0]), xyz(tri[1]));
    let r = cross(ray.direction, a);
    let f = 1. / dot(b, r);
    let s = sub(ray.origin, xyz(tri[2]));
    let u = f * dot(s, r);
    let q = cross(s, b);
    let v = f * dot(ray.direction, q);
    if !(u >= 0. && v >= 0. && u + v <= 1.) {
        return None;
    }
    let t = f * dot(a, q);
    (t > 0. && t < ray.hit.t).then_some(Hit {
        t,
        u,
        v,
        prim: tri[2][3],
        ..ray.hit
    })
}

/// Arithmetic for compressed wide traversal. Selection does not change
/// the packed buffers and is not serialized in the cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CwKernel {
    /// Scalar BVH8_CWBVH::Intersect in the C++ header.
    #[default]
    Host,
    /// traverse_cwbvh.cl with SIMD_AABBTEST, QUNPACK_BITTRICK, FP_CONTRACT
    /// disabled and fused vector builtins as observed on Apple M5.
    OpenClFused,
}

/// Eight-way GPU format. Nodes occupy five 16-byte blocks each. Triangles
/// store edges or a precomputed transform in leaf traversal order.
#[derive(Debug)]
pub struct CwBvh {
    pub(super) cache: super::gpu_cache::Metadata,
    pub(super) nodes: crate::packed_load::Data<Block>,
    pub(super) triangles: crate::packed_load::Data<Block>,
    pub(super) stride: usize,
    pub(super) kernel: CwKernel,
}

fn edges(tree: &Bvh<'_>, id: u32) -> [Block; 3] {
    let [a, b, c] = tree.geometry.view().triangle(id);
    let [wa, wb, wc] = tree.geometry.view().attributes(id);
    [
        pack(sub(c, a), (wc - wa).to_bits()),
        pack(sub(b, a), (wb - wa).to_bits()),
        pack(a, id),
    ]
}

struct Emitter<'a> {
    src: &'a [WideNode<8>],
    indices: &'a [u32],
    stride: usize,
    avx2: bool,
}
impl Emitter<'_> {
    // Both storage paths reserve room for every possible child before
    // entering this pass. The protocol stack can fail on a growth request.
    fn node(
        &self,
        [id, base]: [u32; 2],
        nodes: &mut Vec<Block>,
        order: &mut Vec<u32>,
        mut push: impl FnMut([u32; 2]) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        use std::io::ErrorKind::InvalidData;
        let base = base as usize;
        let src = self.src;
        let n = &src[id as usize];
        let exp = sub(n.max, n.min).map(exponent);
        let scale = exp.map(|e| f32::from_bits((254 - e as u32) << 23));
        let (permutation, bounds) = CwBvh::slot_permutation(src, id, n.min, scale, self.avx2);
        let mut meta = [0u8; 8];
        let mut mask = 0u8;
        let mut count = 0u8;
        for (s, byte) in meta.iter_mut().enumerate() {
            let lane = (permutation >> (s * 4)) & 15;
            if lane == 15 {
                continue;
            }
            let j = n.child[lane as usize];
            let child = &src[j as usize];
            if child.is_leaf() {
                if count == 0 {
                    nodes[base + 1][1] =
                        u32::try_from(self.stride * order.len()).map_err(|_| InvalidData)?;
                }
                let size = child.tri_count;
                if !(1..=3).contains(&size) || order.len() + size as usize > self.indices.len() {
                    return Err(InvalidData.into());
                }
                *byte = crate::partition::cw_leaf(count, size as u8);
                count += size as u8;
                let first = child.first_tri as usize;
                order.extend_from_slice(&self.indices[first..first + size as usize]);
            } else {
                if mask == 0 {
                    nodes[base + 1][0] =
                        u32::try_from(nodes.len() / 5).expect("node index overflow");
                }
                mask |= 1 << s;
                *byte = 32 + 24 + s as u8;
                push([j, nodes.len() as u32])?;
                nodes.extend([[0; 4]; 5]);
            }
        }
        nodes[base] = pack(n.min, u32::from_le_bytes([exp[0], exp[1], exp[2], mask]));
        for (j, bytes) in std::iter::once(meta)
            .chain(bounds.as_chunks::<8>().0.iter().copied())
            .enumerate()
        {
            let block = base + 1 + j.div_ceil(2);
            let lane = 2 * ((j + 1) % 2);
            nodes[block][lane] = u32::from_le_bytes(bytes[..4].try_into().unwrap());
            nodes[block][lane + 1] = u32::from_le_bytes(bytes[4..].try_into().unwrap());
        }

        Ok(())
    }
}

impl CwBvh {
    /// Assign the children of one MBVH8 node to octants and quantize their
    /// bounds. Pass [Mbvh::nodes], or an equivalent slice with valid child
    /// indices. A zero child index marks an empty lane regardless of child_count.
    ///
    /// Nibble `s` (least significant first) gives the source lane for slot
    /// `s`, or 15 for an empty slot. The six consecutive eight-byte rows
    /// hold minimum X/Y/Z followed by maximum X/Y/Z, with empty boxes inverted.
    /// As in the reference, use finite bounds and scales for which the rounded
    /// coordinates fit in signed 32-bit integers before clamping to bytes.
    /// `avx2_order` selects the AVX2 tie and key rules on any host.
    pub fn slot_permutation(
        nodes: &[WideNode<8>],
        node_idx: u32,
        node_lo: Vec3,
        scale: Vec3,
        avx2_order: bool,
    ) -> (u32, [u8; 48]) {
        let parent = &nodes[node_idx as usize];
        let lanes = if avx2_order {
            avx_slots(parent, nodes)
        } else {
            slots(parent, nodes)
        };
        let mut permutation = 0;
        let mut bounds = [0; 48];
        bounds[..24].fill(255);
        for (slot, lane) in lanes.into_iter().enumerate() {
            permutation |= u32::from(lane) << (4 * slot);
            if lane == 15 {
                continue;
            }
            let child = &nodes[parent.child[lane as usize] as usize];
            for k in 0..3 {
                bounds[slot + k * 8] = ((child.min[k] - node_lo[k]) * scale[k]).floor() as u8;
                bounds[slot + k * 8 + 24] = ((child.max[k] - node_lo[k]) * scale[k]).ceil() as u8;
            }
        }
        (permutation, bounds)
    }

    pub fn node_blocks(&self) -> &[Block] {
        &self.nodes
    }
    pub fn triangle_blocks(&self) -> &[Block] {
        &self.triangles
    }
    /// Split oversized leaves in the binary input before collapsing to BVH8.
    pub fn from_bvh(tree: &mut Bvh<'_>, threads: usize) -> Self {
        Self::convert(tree, threads, false, false)
    }
    /// Match CWBVH_COMPRESSED_TRIS. Each primitive stores three rows of a
    /// world-to-triangle transform and a fourth block for the original ID.
    pub fn from_bvh_precomputed(tree: &mut Bvh<'_>, threads: usize) -> Self {
        Self::convert(tree, threads, true, false)
    }
    /// Number of 16-byte blocks per primitive in the triangle stream.
    pub fn triangle_stride(&self) -> usize {
        self.stride
    }
    /// Match the AVX2 C++ slot ordering on any host. The final flag selects
    /// the precomputed four-block triangle format.
    pub fn from_bvh_avx2_order(tree: &mut Bvh<'_>, threads: usize, precomputed: bool) -> Self {
        Self::convert(tree, threads, precomputed, true)
    }
    fn convert(tree: &mut Bvh<'_>, threads: usize, transformed: bool, avx2: bool) -> Self {
        tree.split_leaves(3);
        let wide = Mbvh::<8>::with_threads(tree, 3, threads);
        Self::pack(tree, &wide, transformed, avx2, threads)
    }
    pub(super) fn pack(
        tree: &Bvh<'_>,
        wide: &Mbvh<8>,
        transformed: bool,
        avx2: bool,
        threads: usize,
    ) -> Self {
        Self::pack_with_pool(tree, wide, transformed, avx2, threads, true)
    }
    pub(super) fn pack_with_pool(
        tree: &Bvh<'_>,
        wide: &Mbvh<8>,
        transformed: bool,
        avx2: bool,
        threads: usize,
        compact: bool,
    ) -> Self {
        let stride = if transformed { 4 } else { 3 };
        let emit = Emitter {
            src: wide.nodes(),
            indices: tree.primitive_indices(),
            stride,
            avx2,
        };
        let mut nodes = Vec::with_capacity(crate::wide_state::gpu8_initial(tree.tri_count));
        nodes.resize(5, [0; 4]);
        let mut order = Vec::with_capacity(emit.indices.len());
        let mut stack = vec![[0, 0]];
        while let Some(entry) = stack.pop() {
            super::gpu_cache::reserve_children(&mut nodes, 45, u32::MAX as usize);
            emit.node(entry, &mut nodes, &mut order, |child| {
                stack.push(child);
                Ok(())
            })
            .expect("invalid CWBVH leaf or triangle offset");
        }
        if compact {
            nodes.shrink_to_fit();
        }
        let triangles = if transformed {
            crate::parallel::map_chunks(&order, threads, |ids, output| {
                for (&id, out) in ids.iter().zip(output) {
                    *out = precompute(tree.geometry.view().triangle(id), id);
                }
            })
            .into_flattened()
        } else {
            crate::parallel::map_chunks(&order, threads, |ids, output| {
                for (&id, out) in ids.iter().zip(output) {
                    *out = edges(tree, id);
                }
            })
            .into_flattened()
        };
        Self {
            cache: super::gpu_cache::Metadata::new(tree, wide),
            nodes: nodes.into(),
            triangles: triangles.into(),
            stride,
            kernel: CwKernel::Host,
        }
    }

    pub fn set_kernel(&mut self, kernel: CwKernel) {
        self.kernel = kernel;
    }
    /// Trace the packed records. The upstream kernel returns zero cost.
    pub fn intersect(&self, ray: &mut Ray) -> i32 {
        match self.kernel {
            CwKernel::Host => self.trace::<false, false>(ray),
            CwKernel::OpenClFused => self.trace::<true, false>(ray),
        };
        0
    }
    fn trace<const CL: bool, const ANY: bool>(&self, ray: &mut Ray) -> bool {
        let inv = if CL {
            ray.direction.map(|v| 1. / v)
        } else {
            ray.reciprocal()
        };
        let [x, y, z] = ray.direction;
        let oct = 7 - ((x < 0.) as usize * 4 + (y < 0.) as usize * 2 + (z < 0.) as usize);
        // Avoid an allocation per visited BLAS on the normal traversal path.
        let mut pending = [0usize; 64];
        let mut len = 1;
        let mut overflow = Vec::new();
        let mut found = false;
        while len != 0 {
            len -= 1;
            let index = if len < pending.len() {
                pending[len]
            } else {
                overflow.pop().unwrap()
            };
            let n = &self.nodes[index * 5..][..5];
            let [ex, ey, ez, mask] = n[0][3].to_le_bytes();
            let exp = [ex, ey, ez];
            let lo = xyz(n[0]);
            let scale: Vec3 = std::array::from_fn(|k| {
                f32::from_bits((exp[k] as u32) << 23) * if CL { inv[k] * 256. } else { inv[k] }
            });
            let offset: Vec3 = std::array::from_fn(|k| {
                if CL {
                    (lo[k] - ray.origin[k]) * inv[k] - scale[k]
                } else {
                    -(ray.origin[k] - lo[k]) * inv[k]
                }
            });
            let byte = |i: usize| n[i / 16][i % 16 / 4].to_le_bytes()[i % 4];
            let mut hits = 0u32;
            for s in 0..8 {
                let meta = byte(24 + s);
                if meta == 0 {
                    continue;
                }
                let slab = |k: usize| {
                    let v = |j| {
                        let q = if CL {
                            f32::from_bits(crate::partition::cw_bound_bits(byte(j)))
                        } else {
                            byte(j) as f32
                        };
                        q * scale[k] + offset[k]
                    };
                    let i = 32 + 8 * k + s;
                    let pair = (v(i), v(i + 24));
                    if inv[k] < 0. {
                        (pair.1, pair.0)
                    } else {
                        pair
                    }
                };
                let ((x, a), (y, b), (z, c)) = (slab(0), slab(1), slab(2));
                if max(max(max(x, y), z), 0.) <= min(min(min(a, b), c), ray.hit.t) {
                    let bit = if mask & (1 << s) == 0 {
                        (meta & 31) as usize
                    } else {
                        24 + (s ^ oct)
                    };
                    hits |= ((meta >> 5) as u32) << bit;
                }
            }
            // Push interior siblings in ascending priority, then process the
            // leaf group from the highest active triangle bit down.
            let mut inner = hits >> 24;
            while inner != 0 {
                let s = inner.trailing_zeros() as usize ^ oct;
                inner &= inner - 1;
                let rank = (mask & ((1 << s) - 1)).count_ones();
                let next = (n[1][0] + rank) as usize;
                if len < pending.len() {
                    pending[len] = next;
                } else {
                    overflow.push(next);
                }
                len += 1;
            }
            hits &= 0xffffff;
            while hits != 0 {
                let i = 31 - hits.leading_zeros();
                hits ^= 1 << i;
                let pos = n[1][1] as usize + self.stride * i as usize;
                let t = &self.triangles[pos..pos + self.stride];
                let hit = if self.stride == 4 {
                    transformed_hit::<CL>(ray, t)
                } else if CL {
                    fused_hit(ray, t)
                } else {
                    ray.triangle_edges(xyz(t[2]), xyz(t[1]), xyz(t[0]), t[2][3])
                };
                if let Some(hit) = hit {
                    if ANY {
                        return true;
                    }
                    // Upstream writes t, uv and prim directly, leaving inst intact.
                    ray.hit = crate::Hit {
                        inst: ray.hit.inst,
                        ..hit
                    };
                    found = true;
                }
            }
        }
        if !found && ray.hit.t < FAR {
            ray.hit.u = 0.;
            ray.hit.v = 0.;
            ray.hit.prim = 0;
        }
        found
    }
    pub fn is_occluded(&self, ray: &Ray) -> bool {
        match self.kernel {
            CwKernel::Host => self.trace::<false, true>(&mut { *ray }),
            CwKernel::OpenClFused => self.trace::<true, true>(&mut { *ray }),
        }
    }
}
crate::parallel::batch_queries!(CwBvh);

impl super::instance::SingleTraversal for CwBvh {
    fn intersect(&self, ray: &mut Ray) -> i32 {
        // Rust's TLAS adapter supplies the placement. Standalone CWBVH
        // traversal writes only the primitive, distance and barycentrics.
        // A standalone finite-limit miss clears uv and prim. A placement
        // must preserve the closest hit from earlier instances on a miss.
        let previous = ray.hit;
        let cost = self.intersect(ray);
        if ray.hit.t < previous.t {
            ray.hit.inst = ray.inst_idx;
        } else {
            ray.hit = previous;
        }
        cost
    }
    fn is_occluded(&self, ray: &Ray) -> bool {
        self.is_occluded(ray)
    }
}
impl<'a> super::Instance<'a> {
    /// Place a compressed eight-way GPU tree in a TLAS. Host queries use
    /// the CWBVH CPU reference and retain the full instance index.
    pub fn from_cwbvh(tree: &'a CwBvh, transform: [f32; 16]) -> Self {
        Self::place(
            super::instance::Blas::Single(tree),
            tree.cache.root,
            transform,
        )
    }
}
