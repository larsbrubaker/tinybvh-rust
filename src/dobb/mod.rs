// Discrete oriented bounding boxes, TinyBVH 1.9.2 BVH_DOBB.
use super::{
    geometry::Geometry,
    ray::{cross, dot, sub},
    tree::{max, min},
    triangle::{MapSnapshot, Opacity},
    Bvh, Mbvh, Ray, Triangle, Vec3, VertexSlice, WideNode, FAR,
};
use crate::packed_load::Data;

mod build;
mod lut;
mod projection;
mod protocol;
mod slabs;
pub(crate) use build::Decision;
pub use lut::DobbLut;
pub(crate) use protocol::ProtocolDobb;

fn unit(v: Vec3) -> Vec3 {
    let len = dot(v, v).sqrt();
    let inv = if len == 0. { 0. } else { 1. / len };
    v.map(|x| x * inv)
}
fn basis(a: Triangle, b: Option<Triangle>) -> [Vec3; 3] {
    let frame = |x, y| {
        let x = unit(x);
        let z = unit(cross(x, y));
        [x, unit(cross(z, x)), z]
    };
    if let Some(b) = b {
        let mut first = None;
        let mut second = None;
        for (i, &v) in a.iter().enumerate() {
            for (j, &w) in b.iter().enumerate() {
                if v != w {
                    continue;
                }
                if let Some((p, q)) = first {
                    if i != p && j != q {
                        second = Some((i, j))
                    }
                } else {
                    first = Some((i, j))
                }
            }
        }
        if let (Some((p, q)), Some((r, s))) = (first, second) {
            return frame(sub(a[3 - p - r], a[p]), sub(b[3 - q - s], a[p]));
        }
    }
    let edges = [sub(a[1], a[0]), sub(a[2], a[1]), sub(a[0], a[2])];
    let len = edges.map(|v| dot(v, v));
    let mut longest = usize::from(len[0] <= len[1]);
    if len[2] > len[longest] {
        longest = 2
    }
    let i = (longest + 2) % 3;
    let j = (i + 2) % 3;
    let x = edges[i];
    let y = edges[j].map(|v| -v);
    if len[i] < len[j] {
        frame(x, y)
    } else {
        frame(y, x)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Side {
    extent: [[f32; 2]; 13],
    rotation: u8,
    area: f32,
}
impl Default for Side {
    fn default() -> Self {
        Self {
            extent: [[FAR, -FAR]; 13],
            rotation: 0,
            area: 0.,
        }
    }
}
impl Side {
    fn include(&mut self, i: usize, lo: f32, hi: f32) {
        self.extent[i][0] = min(lo, self.extent[i][0]);
        self.extent[i][1] = max(hi, self.extent[i][1]);
    }
    fn axis_bounds(&self) -> [Vec3; 2] {
        std::array::from_fn(|i| std::array::from_fn(|d| self.extent[d][i]))
    }
    #[cfg(test)]
    fn oriented(&self, lut: &DobbLut, rotation: usize) -> [Vec3; 2] {
        let axes = lut::columns(lut.rotations[rotation]);
        let h: [f32; 6] = std::array::from_fn(|i| {
            let proj = lut.reprojections[rotation][i];
            let [a, b, c] = proj.map(|(k, s)| lut.axes[k as usize].map(|v| v * s as f32));
            let [x, y, z] = proj.map(|(k, s)| {
                if s == 1 {
                    self.extent[k as usize][1]
                } else {
                    -self.extent[k as usize][0]
                }
            });
            let u = cross(b, c);
            let v = cross(c, a);
            let w = cross(a, b);
            let denom = dot(a, u);
            let apex = std::array::from_fn(|d| (u[d] * x + v[d] * y + w[d] * z) / denom);
            let dir = axes[i / 2];
            dot(if i % 2 == 0 { dir } else { dir.map(|f| -f) }, apex)
        });
        [[-h[1], -h[3], -h[5]], [h[0], h[2], h[4]]]
    }
}
fn project(tree: &Bvh<'_>, nodes: &[WideNode<8>], lut: &DobbLut, threads: usize, all: &mut [Side]) {
    crate::parallel::map_into(nodes, all, threads, |part, out: &mut [Side]| {
        for (n, s) in part.iter().zip(out) {
            if !n.is_leaf() {
                continue;
            }
            assert!(
                n.tri_count <= 3,
                "DOBB accepts at most three triangles per leaf"
            );
            let tri = |i: usize| {
                tree.geometry
                    .view()
                    .triangle(tree.indices[n.first_tri as usize + i])
            };
            s.rotation = lut.rotation_for_basis(basis(tri(0), (n.tri_count > 1).then(|| tri(1))));
            for t in 0..n.tri_count as usize {
                for v in tri(t) {
                    for (k, &axis) in lut.axes.iter().enumerate() {
                        let p = dot(axis, v);
                        s.include(k, p, p)
                    }
                }
            }
        }
    });
    for (i, n) in nodes.iter().enumerate().rev() {
        if n.is_leaf() {
            continue;
        }
        let mut s = Side::default();
        let mut largest = 0.;
        for &child in &n.child[..n.child_count as usize] {
            assert!(
                child as usize > i,
                "DOBB requires parent-before-child order"
            );
            let b = &all[child as usize];
            for (k, &[lo, hi]) in b.extent.iter().enumerate() {
                s.include(k, lo, hi)
            }
            let [lo, hi] = b.axis_bounds();
            let [x, y, z] = sub(lo, hi).map(f32::abs);
            let area = 2. * (x * y + y * z + z * x);
            s.area += area;
            if area > largest {
                largest = area;
                s.rotation = b.rotation
            }
        }
        all[i] = s;
    }
}

/// An 80-byte, eight-way node. Rotation 255 uses the world axes.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DobbNode {
    pub min: Vec3,
    pub exponent: [i8; 3],
    pub interior_mask: u8,
    pub child_rotation: u32,
    pub triangle_base: u32,
    pub meta: [u8; 8],
    pub lo: [[u8; 8]; 3],
    pub hi: [[u8; 8]; 3],
}
impl DobbNode {
    /// Store the low 24 bits of the child index and the eight-bit rotation.
    pub fn set_child_base_index_rotation(&mut self, base: u32, rotation: u8) {
        self.child_rotation = crate::partition::dobb_address(base, rotation);
    }

    pub fn rotation(&self) -> u8 {
        (self.child_rotation >> 24) as u8
    }
    pub fn child_base(&self) -> u32 {
        self.child_rotation & 0xffffff
    }
    pub fn occupied_mask(&self) -> u8 {
        crate::wide_state::dobb_mask(&self.meta, 0)
    }
    pub fn leaf_mask(&self) -> u8 {
        crate::wide_state::dobb_mask(&self.meta, self.interior_mask)
    }
    pub fn to_ne_bytes(&self) -> [u8; 80] {
        let mut bytes = [0; 80];
        bytes[..12].copy_from_slice(self.min.map(f32::to_ne_bytes).as_flattened());
        bytes[12..15].copy_from_slice(&self.exponent.map(|e| e as u8));
        bytes[15] = self.interior_mask;
        bytes[16..20].copy_from_slice(&self.child_rotation.to_ne_bytes());
        bytes[20..24].copy_from_slice(&self.triangle_base.to_ne_bytes());
        bytes[24..32].copy_from_slice(&self.meta);
        bytes[32..56].copy_from_slice(self.lo.as_flattened());
        bytes[56..].copy_from_slice(self.hi.as_flattened());
        bytes
    }
    fn quantize(&mut self, boxes: &[[Vec3; 2]]) {
        let mut lo = [FAR; 3];
        let mut hi = [-FAR; 3];
        for [a, b] in boxes {
            for d in 0..3 {
                lo[d] = min(lo[d], a[d]);
                hi[d] = max(hi[d], b[d])
            }
        }
        self.min = lo;
        for d in 0..3 {
            let extent = hi[d] - lo[d];
            let mut e = if extent > 0. {
                ((extent / 255.).log2().ceil() as i32).clamp(-126, 127)
            } else {
                -126
            };
            if e < 127 && 255. * power(e) < extent {
                e += 1
            }
            self.exponent[d] = e as i8;
            let inv = power(-e);
            for (i, [a, b]) in boxes.iter().enumerate() {
                self.lo[d][i] = ((a[d] - lo[d]) * inv).floor() as u8;
                self.hi[d][i] = ((b[d] - lo[d]) * inv).ceil() as u8;
            }
        }
    }
}
fn power(e: i32) -> f32 {
    if e == -127 {
        f32::from_bits(1 << 22)
    } else {
        f32::from_bits(((e + 127) as u32) << 23)
    }
}

#[derive(Debug)]
enum Maps<'a> {
    Direct(Opacity<'a>),
    Wide(MapSnapshot),
}

impl Maps<'_> {
    fn view(&self) -> Opacity<'_> {
        match self {
            Self::Direct(map) => *map,
            Self::Wide(snapshot) => snapshot.view(),
        }
    }
}

/// Rotation selection and worker limit for DOBB construction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DobbOptions<A = f32> {
    /// Upstream `DOBB_ALPHA`. Rotate only if the sum of oriented child
    /// areas is strictly below this factor times the axis-aligned sum.
    /// Use `DobbOptions<f64>` with the double-threshold constructors to
    /// match a C++ floating-point literal without the `f` suffix.
    pub alpha: A,
    /// Keep nodes without leaf children axis-aligned.
    pub force_internal_aabb: bool,
    /// Zero selects the available native workers.
    pub threads: usize,
}

// The sums are always accumulated in float. Only the final comparison
// and threshold multiplication follow the type of the macro expression.
trait Alpha: Copy {
    fn accepts(self, area: f32, axis: f32) -> bool;
}

impl Alpha for f32 {
    fn accepts(self, area: f32, axis: f32) -> bool {
        area < self * axis
    }
}

impl Alpha for f64 {
    fn accepts(self, area: f32, axis: f32) -> bool {
        f64::from(area) < self * f64::from(axis)
    }
}

impl Default for DobbOptions {
    fn default() -> Self {
        Self {
            alpha: 0.9,
            force_internal_aabb: false,
            threads: 0,
        }
    }
}

/// Single-precision discrete oriented BVH borrowing the original mesh.
#[derive(Debug)]
pub struct DobbBvh<'a> {
    geometry: super::geometry::Storage<'a>,
    opacity: Option<Maps<'a>>,
    refittable: bool,
    nodes: Data<DobbNode>,
    indices: Data<u32>,
    traversal: i32,
}
impl<'a> DobbBvh<'a> {
    /// Native cache header for LAYOUT_DOBB (12), relative to LAYOUT_BVH (1).
    pub fn cache_header(&self) -> u32 {
        super::cache::HEADER + (11 << 24)
    }
    /// Source builder metadata. A packed DOBB has no in-place refit operation.
    pub fn is_refittable(&self) -> bool {
        self.refittable
    }
    /// Upstream drops external references on rebuild and keeps this flag set.
    pub fn is_rebuildable(&self) -> bool {
        true
    }
    pub fn may_have_holes(&self) -> bool {
        false
    }
    /// Both widening paths place each child after its parent.
    pub fn has_ordered_nodes(&self) -> bool {
        true
    }
    pub fn is_over_aabbs(&self) -> bool {
        false
    }
    pub fn is_over_indices(&self) -> bool {
        matches!(
            self.geometry.view(),
            Geometry::Indexed(..) | Geometry::Strided(_, Some(_))
        )
    }
    pub fn has_opacity_micro_maps(&self) -> bool {
        self.opacity.is_some()
    }
    /// Attach maps in original primitive order, or pass resolution zero to clear them.
    pub fn set_opacity_micro_maps(&mut self, data: &'a [u32], resolution: u32) {
        self.opacity =
            Opacity::new(data, resolution, self.geometry.view().count()).map(Maps::Direct);
    }
    pub fn nodes(&self) -> &[DobbNode] {
        &self.nodes
    }
    pub fn primitive_indices(&self) -> &[u32] {
        &self.indices
    }
    pub fn build(mesh: &'a [Triangle], threads: usize) -> Self {
        Self::build_tree(Bvh::build_with_threads(mesh, threads), threads, false)
    }
    pub fn build_indexed(
        vertices: &'a [Vec3],
        faces: &'a [[u32; 3]],
        threads: usize,
        force_internal_aabb: bool,
    ) -> Self {
        Self::build_tree(
            Bvh::build_indexed_with_threads(vertices, faces, threads),
            threads,
            force_internal_aabb,
        )
    }
    pub fn build_strided(
        vertices: VertexSlice<'a>,
        faces: Option<&'a [[u32; 3]]>,
        threads: usize,
        force_internal_aabb: bool,
    ) -> Self {
        Self::build_tree(
            Bvh::build_strided(
                vertices,
                faces,
                crate::BuildOptions {
                    threads,
                    ..Default::default()
                },
            ),
            threads,
            force_internal_aabb,
        )
    }
    /// Compact, pair, refit and widen an existing triangle tree. This also
    /// uses the binary tree's SAH costs for widening and traversal. Bonsai
    /// input is supported. Spatial splits and presplitting are unsupported.
    pub fn from_bvh(tree: Bvh<'a>, force_internal_aabb: bool) -> Self {
        Self::build_tree(tree, 0, force_internal_aabb)
    }
    fn build_tree(tree: Bvh<'a>, threads: usize, force_internal_aabb: bool) -> Self {
        Self::from_bvh_configured(
            tree,
            DobbOptions {
                threads,
                force_internal_aabb,
                ..Default::default()
            },
        )
    }
    /// Like [Self::from_bvh], with a per-conversion `DOBB_ALPHA` and worker limit.
    pub fn from_bvh_configured(mut tree: Bvh<'a>, options: DobbOptions) -> Self {
        Self::build_from_source(&mut tree, options, None)
    }
    /// Like [Self::from_bvh_configured] for an unsuffixed C++ `DOBB_ALPHA`
    /// literal. Only the threshold comparison uses double precision.
    pub fn from_bvh_with_f64_alpha(mut tree: Bvh<'a>, options: DobbOptions<f64>) -> Self {
        Self::build_from_source(&mut tree, options, None)
    }
    fn build_from_source(
        tree: &mut Bvh<'a>,
        options: DobbOptions<impl Alpha>,
        ctx: Option<&crate::BvhContext<'_>>,
    ) -> Self {
        Self::pack_with_source_nodes(tree, options, ctx).0
    }

    /// Retain the intermediate MBVH8 used by tiny_bvh_dobb_test.cpp.
    /// The binary tree is compacted, paired and refitted in place. Wide
    /// leaves refer to its updated primitive permutation, not the packed one.
    #[cfg(feature = "diagnostics")]
    pub fn from_bvh_with_source_nodes(
        tree: &mut Bvh<'a>,
        options: DobbOptions,
    ) -> (Self, Vec<WideNode<8>>) {
        Self::pack_with_source_nodes(tree, options, None)
    }

    fn pack_with_source_nodes(
        tree: &mut Bvh<'a>,
        options: DobbOptions<impl Alpha>,
        ctx: Option<&crate::BvhContext<'_>>,
    ) -> (Self, Vec<WideNode<8>>) {
        let threads = options.threads;
        assert!(!tree.spatial, "DOBB cannot refit spatial splits");
        match ctx {
            Some(ctx) => tree.compact_with_context(threads != 1, ctx),
            None => tree.compact_with_threads(threads),
        }
        let wide = build::widen(tree, threads);
        (
            Self::pack(tree, &wide, options, tree.costs().traversal),
            wide,
        )
    }
    /// Convert an ordered MBVH8 of the same geometry with at most three
    /// triangles per leaf. The root must be an interior node. Like a fresh
    /// C++ ConvertFrom destination, the result uses unit traversal cost.
    pub fn from_wide(tree: &Bvh<'a>, wide: &Mbvh<8>, force_internal_aabb: bool) -> Self {
        Self::from_wide_configured(
            tree,
            wide,
            DobbOptions {
                force_internal_aabb,
                ..Default::default()
            },
        )
    }
    /// Like [Self::from_wide], with a per-conversion `DOBB_ALPHA` and worker limit.
    pub fn from_wide_configured(tree: &Bvh<'a>, wide: &Mbvh<8>, options: DobbOptions) -> Self {
        Self::pack_wide(tree, wide, options)
    }
    /// Like [Self::from_wide_configured] for an unsuffixed C++ `DOBB_ALPHA`
    /// literal. Only the threshold comparison uses double precision.
    pub fn from_wide_with_f64_alpha(
        tree: &Bvh<'a>,
        wide: &Mbvh<8>,
        options: DobbOptions<f64>,
    ) -> Self {
        Self::pack_wide(tree, wide, options)
    }
    fn pack_wide(tree: &Bvh<'a>, wide: &Mbvh<8>, options: DobbOptions<impl Alpha>) -> Self {
        let mut result = Self::pack(tree, wide.nodes(), options, 1.);
        result.opacity = wide.opacity.clone().map(Maps::Wide);
        if let Some(map) = &result.opacity {
            assert!(
                map.view().covers(tree.geometry.view().count()),
                "insufficient wide opacity maps"
            );
        }
        result
    }
    fn pack(
        tree: &Bvh<'a>,
        wide: &[WideNode<8>],
        options: DobbOptions<impl Alpha>,
        traversal: f32,
    ) -> Self {
        assert!(!wide[0].is_leaf());
        let lut = DobbLut::get();
        let mut side = vec![Side::default(); wide.len()];
        project(tree, wide, lut, options.threads, &mut side);
        let mut nodes = Vec::new();
        let mut indices = Vec::with_capacity(tree.indices.len());
        Self::emit(tree, wide, &side, options, &mut nodes, &mut indices);
        Self::from_buffers(tree, nodes.into(), indices.into(), traversal)
    }

    fn emit(
        tree: &Bvh<'a>,
        wide: &[WideNode<8>],
        side: &[Side],
        options: DobbOptions<impl Alpha>,
        nodes: &mut Vec<DobbNode>,
        indices: &mut Vec<u32>,
    ) {
        let frames = projection::Frame::table();
        let mut stack = vec![(0, 0)];
        nodes.clear();
        nodes.push(DobbNode::default());
        indices.clear();
        while let Some((i, out)) = stack.pop() {
            let n: &WideNode<8> = &wide[i];
            let children = &n.child[..n.child_count as usize];
            let mut boxes = [[[0.; 3]; 2]; 8];
            let mut rotation = side[i].rotation;
            let frame = &frames[rotation as usize];
            let mut area = 0.;
            let mut has_leaf = false;
            for (k, &j) in children.iter().enumerate() {
                let j = j as usize;
                let [lo, hi] = frame.bounds(&side[j]);
                boxes[k] = [lo, hi];
                let [x, y, z] = sub(hi, lo);
                area += 2. * (x * y + x * z + y * z);
                has_leaf |= wide[j].is_leaf();
            }
            rotation = crate::partition::dobb_rotation(
                rotation,
                options.force_internal_aabb,
                has_leaf,
                options.alpha.accepts(area, side[i].area),
            );
            if rotation == 255 {
                for (k, &j) in children.iter().enumerate() {
                    boxes[k] = side[j as usize].axis_bounds()
                }
            }
            let mut packed = DobbNode::default();
            packed.quantize(&boxes[..children.len()]);
            let mut base = 0;
            let mut count = 0;
            for (slot, &j) in children.iter().enumerate() {
                let c = &wide[j as usize];
                if c.is_leaf() {
                    if count == 0 {
                        packed.triangle_base = indices.len() as u32
                    }
                    packed.meta[slot] = crate::partition::cw_leaf(count, c.tri_count as u8);
                    count += c.tri_count as u8;
                    let first = c.first_tri as usize;
                    indices.extend_from_slice(&tree.indices[first..first + c.tri_count as usize]);
                } else {
                    if base == 0 {
                        base = nodes.len() as u32
                    }
                    assert!(nodes.len() < 0xffffff);
                    stack.push((j as usize, nodes.len()));
                    nodes.push(DobbNode::default());
                    packed.interior_mask |= 1 << slot;
                    packed.meta[slot] = 56 + slot as u8;
                }
            }
            packed.set_child_base_index_rotation(base, rotation);
            nodes[out] = packed;
        }
    }

    fn from_buffers(
        tree: &Bvh<'a>,
        nodes: Data<DobbNode>,
        indices: Data<u32>,
        traversal: f32,
    ) -> Self {
        Self {
            traversal: traversal as i32,
            geometry: tree.geometry.clone(),
            opacity: tree.opacity.map(Maps::Direct),
            refittable: tree.is_refittable(),
            nodes,
            indices,
        }
    }
}

impl DobbBvh<'_> {
    pub fn intersect(&self, ray: &mut Ray) -> i32 {
        self.trace::<false>(ray, |_, _| {}).0
    }
    pub fn is_occluded(&self, ray: &Ray) -> bool {
        let mut copy = *ray;
        self.trace::<true>(&mut copy, |_, _| {}).1
    }
    /// Visit each entered node with None and each tested leaf with its
    /// slot in that node. Each visited interior adds the integer part of the traversal cost.
    #[cfg(feature = "diagnostics")]
    pub fn intersect_with_visit(
        &self,
        ray: &mut Ray,
        visit: impl FnMut(usize, Option<usize>),
    ) -> i32 {
        self.trace::<false>(ray, visit).0
    }
    fn trace<const ANY: bool>(
        &self,
        ray: &mut Ray,
        mut visit: impl FnMut(usize, Option<usize>),
    ) -> (i32, bool) {
        let opacity = self.opacity.as_ref().map(Maps::view);
        let mut steps = 0i32;
        // Child addresses fit in 24 bits. Spill only on exceptionally deep
        // traversals rather than clearing 512 entries for every ray.
        let mut stack = [(0u32, 0f32); 32];
        let mut spill = Vec::new();
        let world_inv = ray.reciprocal();
        stack[0] = (0, -FAR);
        let mut len = 1;
        while len != 0 {
            len -= 1;
            let (index, entry) = if len < stack.len() {
                stack[len]
            } else {
                spill.pop().unwrap()
            };
            let i = index as usize;
            if !ANY && entry >= ray.hit.t {
                continue;
            }
            steps = steps.wrapping_add(self.traversal);
            visit(i, None);
            let n = &self.nodes[i];
            let mut local = *ray;
            let inv = if n.rotation() != 255 {
                let axes = lut::columns(DobbLut::get().rotations[n.rotation() as usize]);
                local.origin = axes.map(|a| dot(a, ray.origin));
                local.direction = axes.map(|a| dot(a, ray.direction));
                local.reciprocal()
            } else {
                world_inv
            };
            let (near, mut mask) = n.child_hits(&local, inv);
            let mut test_leaf = |s: usize, ray: &mut Ray| {
                visit(i, Some(s));
                let first = (n.triangle_base + (n.meta[s] & 31) as u32) as usize;
                let num = (n.meta[s] >> 5).count_ones() as usize;
                for &id in &self.indices[first..first + num] {
                    if let Some(hit) = ray.triangle(self.geometry.view().triangle(id), id) {
                        if opacity.is_some_and(|map| !map.opaque(hit)) {
                            continue;
                        }
                        if ANY {
                            return true;
                        }
                        ray.hit = hit;
                    }
                }
                false
            };
            let mut push = |s: usize, dist: f32| {
                let offset = (n.interior_mask & ((1 << s) - 1)).count_ones();
                let next = (n.child_base() + offset, dist);
                if len < stack.len() {
                    stack[len] = next;
                } else {
                    spill.push(next);
                }
                len += 1;
            };
            if ANY {
                let (mut leaves, mut branches) =
                    crate::partition::dobb_shadow_masks(mask, n.interior_mask);
                while leaves != 0 {
                    let s = leaves.trailing_zeros() as usize;
                    if test_leaf(s, ray) {
                        return (steps, true);
                    }
                    leaves &= leaves - 1;
                }
                while branches != 0 {
                    push(branches.trailing_zeros() as usize, 0.);
                    branches &= branches - 1;
                }
                continue;
            }
            let mut slots = [(0usize, 0f32); 8];
            let mut count = 0;
            // Consume low lanes first so equal distances retain C++ slot order.
            while mask != 0 {
                let (s, rest) = crate::octant_sort::next_shadow_lane(mask);
                mask = rest;
                let dist = near[s];
                let mut p = count;
                while p > 0 && slots[p - 1].1 > dist {
                    slots[p] = slots[p - 1];
                    p -= 1
                }
                slots[p] = (s, dist);
                count += 1;
            }
            for &(s, dist) in &slots[..count] {
                if n.interior_mask & (1 << s) != 0 {
                    continue;
                }
                if dist >= ray.hit.t {
                    break;
                }
                test_leaf(s, ray);
            }
            for &(s, dist) in slots[..count].iter().rev() {
                if n.interior_mask & (1 << s) != 0 && dist < ray.hit.t {
                    push(s, dist);
                }
            }
        }
        (steps, false)
    }
}
crate::parallel::batch_queries!(DobbBvh<'_>);
