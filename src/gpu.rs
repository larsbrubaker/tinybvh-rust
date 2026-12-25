// TinyBVH BVH_GPU. Aila & Laine's two child bounds per 64-byte record.
use super::{geometry::Geometry, ray::sub, Bvh, Node, Ray, Triangle, Vec3, VertexSlice, FAR};

use crate::{BuildSettings, SahCosts};

#[derive(Clone, Copy, Debug)]
struct GpuFlags {
    refittable: bool,
    ordered: bool,
    indexed: bool,
    opacity: bool,
    bounds: bool,
}

impl GpuFlags {
    fn from_tree(tree: &Bvh<'_>) -> Self {
        Self {
            refittable: tree.is_refittable(),
            ordered: tree.has_ordered_nodes(),
            indexed: tree.is_over_indices(),
            opacity: tree.has_opacity_micro_maps(),
            bounds: tree.is_over_aabbs(),
        }
    }
}

// BVH_GPU::ConvertFrom copies source properties, keeps the destination's
// rebuildable flag and emits contiguous nodes even for a sparse source.
macro_rules! base_queries {
    () => {
        /// BVH_GPU layout identifier. Load accepts an embedded BVH2 cache.
        pub fn cache_header(&self) -> u32 {
            crate::single::cache::HEADER + (2 << 24)
        }
        /// Source builder metadata. BVH_GPU has no direct refit operation.
        pub fn is_refittable(&self) -> bool {
            self.flags().refittable
        }
        pub fn is_rebuildable(&self) -> bool {
            true
        }
        pub fn may_have_holes(&self) -> bool {
            false
        }
        pub fn has_ordered_nodes(&self) -> bool {
            self.flags().ordered
        }
        pub fn is_over_aabbs(&self) -> bool {
            self.flags().bounds
        }
        pub fn is_over_indices(&self) -> bool {
            self.flags().indexed
        }
        /// Reports maps on this layout. GPU traversal ignores opacity.
        pub fn has_opacity_micro_maps(&self) -> bool {
            self.flags().opacity
        }
    };
}

#[path = "gpu_dynamic.rs"]
mod dynamic;
pub use dynamic::{DynamicGpuBvh, GpuBoundsBvh, GpuInstanceBvh};

#[derive(Clone, Copy, Default, Debug, PartialEq)]
#[repr(C)]
pub struct GpuNode {
    pub lmin: Vec3,
    pub left: u32,
    pub lmax: Vec3,
    pub right: u32,
    pub rmin: Vec3,
    pub tri_count: u32,
    pub rmax: Vec3,
    pub first_tri: u32,
}

const LEAF: u32 = 1 << 31;
fn leaf_ref(n: Node) -> u32 {
    crate::partition::compact_leaf(n.tri_count, n.left_first)
}

/// Owned single-precision GPU buffers and the host traversal reference.
/// As in TinyBVH, leaf references store at most 127 primitives and 24 bits
/// of offset. Split large leaves before conversion to retain all hits.
#[derive(Debug)]
pub struct GpuBvh {
    flags: GpuFlags,
    costs: SahCosts,
    nodes: Vec<GpuNode>,
    vertices: Vec<[f32; 4]>,
}
impl GpuBvh {
    base_queries!();
    /// BVH_GPU records map presence but does not sample the words.
    pub fn set_opacity_micro_maps(&mut self, _data: &[u32], resolution: u32) {
        self.flags.opacity = resolution != 0;
    }

    fn flags(&self) -> GpuFlags {
        self.flags
    }

    /// Convert a BVH2 cache with embedded geometry into owned GPU buffers.
    pub fn load(bytes: &[u8]) -> std::io::Result<Self> {
        Self::from_cache_source(&Bvh::load(bytes)?)
    }

    pub(crate) fn set_traversal_costs(&mut self, costs: SahCosts) {
        self.costs = costs;
    }

    fn from_cache_source(tree: &Bvh<'_>) -> std::io::Result<Self> {
        Self::validate_cache(tree)?;
        Ok(Self::from_bvh_with_pool(tree, Default::default(), false))
    }

    pub(crate) fn validate_cache(tree: &Bvh<'_>) -> std::io::Result<()> {
        for n in tree.nodes().iter().filter(|n| n.is_leaf()) {
            super::cache::require(crate::partition::compact_leaf_fits(
                n.tri_count,
                n.left_first,
            ))?;
        }
        Ok(())
    }
    pub fn nodes(&self) -> &[GpuNode] {
        &self.nodes
    }
    /// Reserved 64-byte records, including unused slots after optimization.
    pub fn allocated_nodes(&self) -> usize {
        self.nodes.capacity()
    }
    pub fn vertices(&self) -> &[[f32; 4]] {
        &self.vertices
    }
    /// BVH_GPU::Build passes the same costs to BVH2 construction and host traversal.
    pub fn build_configured(mesh: &[Triangle], settings: BuildSettings) -> Self {
        DynamicGpuBvh::build(mesh, settings).into_packed()
    }
    /// Build from shared vertices with original face IDs in the output buffer.
    pub fn build_indexed_configured(
        vertices: &[Vec3],
        faces: &[[u32; 3]],
        settings: BuildSettings,
    ) -> Self {
        DynamicGpuBvh::build_indexed(vertices, faces, settings).into_packed()
    }
    /// Build over interleaved XYZ or XYZW records with optional indices.
    pub fn build_strided_configured(
        vertices: VertexSlice<'_>,
        faces: Option<&[[u32; 3]]>,
        settings: BuildSettings,
    ) -> Self {
        DynamicGpuBvh::build_strided(vertices, faces, settings).into_packed()
    }
    /// Convert a triangle hierarchy. XYZ-only vertices supply zero for W.
    /// Single-leaf trees also receive usable vertex data, even though the
    /// original converter returns before filling that buffer in this case.
    pub fn from_bvh(tree: &Bvh<'_>) -> Self {
        Self::from_bvh_with_costs(tree, Default::default())
    }
    /// ConvertFrom retains the destination's costs. Changing them here leaves the
    /// source tree and the emitted node and vertex buffers unchanged.
    pub fn from_bvh_with_costs(tree: &Bvh<'_>, costs: SahCosts) -> Self {
        Self::from_bvh_with_pool(tree, costs, true)
    }

    /// Convert using the source's used slots for compact allocation, or
    /// its retained binary pool for noncompact allocation as in Build.
    pub fn from_bvh_with_pool(tree: &Bvh<'_>, costs: SahCosts, compact: bool) -> Self {
        assert!(!matches!(
            tree.geometry.view(),
            Geometry::Instances(_) | Geometry::Custom(..)
        ));
        Self::from_buffers(tree, costs, compact, Vec::new(), Vec::new())
    }

    pub(crate) fn into_buffers(self) -> (Vec<GpuNode>, Vec<[f32; 4]>) {
        (self.nodes, self.vertices)
    }
    pub(crate) fn from_buffers(
        tree: &Bvh<'_>,
        costs: SahCosts,
        compact: bool,
        nodes: Vec<GpuNode>,
        vertices: Vec<[f32; 4]>,
    ) -> Self {
        let mut gpu = Self {
            flags: GpuFlags::from_tree(tree),
            costs,
            nodes,
            vertices,
        };
        gpu.update(tree, compact);
        gpu
    }

    fn update(&mut self, tree: &Bvh<'_>, compact: bool) {
        // BVH_GPU::ConvertFrom allocates one record per possible sibling
        // pair plus one for the single-leaf case. Load bounds file claims.
        let slots = if compact {
            tree.nodes().len()
        } else {
            tree.bounded_pool()
        };
        convert_nodes_into(tree.nodes(), &mut self.nodes, slots);
        self.vertices.clear();
        self.vertices.reserve(tree.indices.len() * 3);
        for &id in tree.primitive_indices() {
            let [a, b, c] = tree.geometry.view().triangle(id);
            let [wa, wb, wc] = tree.geometry.view().attributes(id);
            let pack = |[x, y, z]: Vec3, w| [x, y, z, w];
            self.vertices.extend([
                pack(a, f32::from_bits(id)),
                pack(sub(b, a), wb),
                pack(sub(c, a), wc - wa),
            ]);
        }
    }
    /// Native-endian bytes in upstream field order. No layout casts.
    pub fn node_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.nodes.len() * 64);
        for n in &self.nodes {
            out.extend(n.to_ne_bytes());
        }
        out
    }
    pub fn vertex_bytes(&self) -> Vec<u8> {
        self.vertices
            .iter()
            .flatten()
            .flat_map(|v| v.to_ne_bytes())
            .collect()
    }
    pub fn is_occluded(&self, ray: &Ray) -> bool {
        let mut copy = *ray;
        self.intersect(&mut copy);
        copy.hit.t < ray.hit.t
    }
    pub fn intersect(&self, ray: &mut Ray) -> i32 {
        let mut pending = [0u32; 64];
        let mut len = 0;
        let mut overflow = Vec::new();
        let mut id = 0u32;
        let mut cost = 0f32;
        let inv = ray.reciprocal();
        loop {
            cost += self.costs.traversal;
            if id & LEAF != 0 {
                let start = (id & 0xffffff) as usize * 3;
                let n = ((id >> 24) & 127) as usize;
                for &[a, b, c] in self.vertices[start..start + 3 * n].as_chunks::<3>().0 {
                    let xyz = |[x, y, z, _]: [f32; 4]| [x, y, z];
                    if let Some(hit) = ray.triangle_edges(xyz(a), xyz(b), xyz(c), a[3].to_bits()) {
                        ray.hit = hit;
                    }
                    cost += self.costs.intersection;
                }
            } else {
                let node = self.nodes[id as usize];
                let mut left = (ray.slab_distance(node.lmin, node.lmax, inv), node.left);
                let mut right = (ray.slab_distance(node.rmin, node.rmax, inv), node.right);
                if left.0 > right.0 {
                    std::mem::swap(&mut left, &mut right);
                }
                if left.0 != FAR {
                    if right.0 != FAR {
                        if len < pending.len() {
                            pending[len] = right.1;
                            len += 1;
                        } else {
                            overflow.push(right.1);
                        }
                    }
                    id = left.1;
                    continue;
                }
            }
            if let Some(next) = overflow.pop() {
                id = next;
            } else if len > 0 {
                len -= 1;
                id = pending[len];
            } else {
                break;
            }
        }
        cost as i32
    }
}
// GPU conversion preserves the fourth component when a strided record
// contains a complete float4. XYZ-only and truncated final records use zero.
impl Geometry<'_> {
    pub(super) fn attributes(self, id: u32) -> [f32; 3] {
        let Self::Strided(v, faces) = self else {
            return [0.; 3];
        };
        if v.stride < 16 {
            return [0.; 3];
        }
        std::array::from_fn(|k| {
            let index =
                faces.map_or_else(|| id as usize * 3 + k, |f| f.get(id as usize)[k] as usize);
            let start = index * v.stride + 12;
            v.bytes
                .get(start..start + 4)
                .map_or(0., |b| f32::from_ne_bytes(b.try_into().unwrap()))
        })
    }
}
crate::parallel::batch_queries!(GpuBvh);

impl GpuNode {
    /// Upstream node-level leaf flag. Packed child references have their
    /// own high bit and can point to triangles even when this is false.
    pub fn is_leaf(&self) -> bool {
        self.tri_count > 0
    }

    pub fn to_ne_bytes(&self) -> [u8; 64] {
        let mut out = [0; 64];
        let mut words = out.as_chunks_mut::<4>().0.iter_mut();
        for (p, w) in [
            (self.lmin, self.left),
            (self.lmax, self.right),
            (self.rmin, self.tri_count),
            (self.rmax, self.first_tri),
        ] {
            for v in p {
                *words.next().unwrap() = v.to_ne_bytes();
            }
            *words.next().unwrap() = w.to_ne_bytes();
        }
        out
    }
}
impl Bvh<'_> {
    /// Export BVH_GPU nodes for a top-level tree. Leaf offsets address
    /// `self.primitive_indices()`, which stores the original instance IDs.
    pub fn gpu_instance_nodes(&self) -> Vec<GpuNode> {
        assert!(self.is_tlas(), "expected an instance hierarchy");
        convert_nodes(self.nodes())
    }
}
impl super::BoundsBvh {
    /// As in BVH_GPU::BuildAABB, leaf offsets address the source permutation.
    pub fn gpu_nodes(&self) -> Vec<GpuNode> {
        convert_nodes(self.nodes())
    }
}
fn convert_nodes(source: &[Node]) -> Vec<GpuNode> {
    let mut nodes = Vec::new();
    convert_nodes_into(source, &mut nodes, source.len());
    nodes
}

fn convert_nodes_into(source: &[Node], nodes: &mut Vec<GpuNode>, slots: usize) {
    let root = source[0];
    nodes.clear();
    nodes.reserve_exact(crate::reload_policy::gpu_node_slots(slots));
    nodes.push(GpuNode::default());
    if root.is_leaf() {
        nodes[0] = GpuNode {
            lmin: root.min,
            lmax: root.max,
            left: leaf_ref(root),
            rmin: root.min,
            rmax: root.min,
            right: LEAF,
            ..Default::default()
        };
    } else {
        let mut stack = vec![(0usize, 0usize)];
        while let Some((i, dst)) = stack.pop() {
            let j = source[i].left_first as usize;
            let mut pair = [j, j + 1];
            if source[j].surface_area() <= source[j + 1].surface_area() {
                pair.swap(0, 1);
            }
            let [a, b] = pair.map(|id| source[id]);
            let [left, right] = [a, b].map(|child| {
                if child.is_leaf() {
                    leaf_ref(child)
                } else {
                    let slot = nodes.len() as u32;
                    nodes.push(GpuNode::default());
                    slot
                }
            });
            nodes[dst] = GpuNode {
                lmin: a.min,
                lmax: a.max,
                left,
                right,
                rmin: b.min,
                rmax: b.max,
                ..Default::default()
            };
            if !b.is_leaf() {
                stack.push((pair[1], right as usize));
            }
            if !a.is_leaf() {
                stack.push((pair[0], left as usize));
            }
        }
    }
}
