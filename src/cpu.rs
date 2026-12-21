// BVH4_CPU / BVH8_CPU cache-line representation, including interleaved Tri4 leaves.
use super::{
    geometry::{Faces, Geometry},
    ray::sub,
    tree::{max, min},
    triangle::Opacity,
    BlockLayout, Bvh, Float, Hit, Index, Mbvh, Ray, Triangle, Vec3, WideNode, FAR,
};
use crate::{BuildSettings, CpuKernel, SahCosts};
#[path = "dynamic.rs"]
mod dynamic;
#[path = "cpu_leaf.rs"]
mod leaf;
#[path = "cpu_neon.rs"]
mod neon;
#[path = "cpu_sah.rs"]
mod sah;
pub use dynamic::DynamicCpuBvh;
pub use leaf::Tri4Leaf;

const LEAF: u32 = 1 << 30;
const EMPTY: u32 = 1 << 31;
const MASK: u32 = 0x1fffffff;
const S: usize = size_of::<Float>();
const LEAF_LINES: usize = (40 * S).div_ceil(64);

/// One native-endian cache line. Padding is zeroed.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct CacheLine(pub [u8; 64]);

fn octant(inv: Vec3) -> usize {
    usize::from(inv[0] >= 0.) | (usize::from(inv[1] >= 0.) << 1) | (usize::from(inv[2] >= 0.) << 2)
}

fn write<const N: usize>(lines: &mut [CacheLine], pos: usize, data: [u8; N]) {
    let at = pos % 64;
    lines[pos / 64].0[at..at + N].copy_from_slice(&data);
}
fn read<const N: usize>(lines: &[CacheLine], pos: usize) -> [u8; N] {
    let at = pos % 64;
    lines[pos / 64].0[at..at + N].try_into().unwrap()
}

/// Self-contained four- or eight-way packed triangle hierarchy. Only optional
/// opacity data is borrowed. Conversion splits oversized binary leaves.
#[derive(Debug)]
pub struct CpuBvh<'a, const M: usize> {
    data: Vec<CacheLine>,
    info: super::cache::PackedInfo,
    opacity: Option<Opacity<'a>>,
    cost: Float,
    locations: std::sync::OnceLock<Box<[u32]>>,
    spatial_counts: Box<[u8]>,
    nodes: usize,
    kernel: CpuKernel,
    pub(super) root: super::Node,
}
impl<'a, const M: usize> CpuBvh<'a, M> {
    /// Build the binary tree and collapse it using the same SAH weights.
    /// The CPU layout forces splits and caps SBVH leaves at four primitives.
    pub fn build_configured(mesh: &[Triangle], settings: BuildSettings) -> Self {
        Self::configured(Geometry::Soup(mesh), settings)
    }
    pub fn build_indexed_configured(
        vertices: &[Vec3],
        faces: &[[Index; 3]],
        settings: BuildSettings,
    ) -> Self {
        Self::configured(Geometry::Indexed(vertices, faces), settings)
    }
    pub fn build_strided_configured(
        vertices: super::VertexSlice<'_>,
        faces: Option<&[[Index; 3]]>,
        settings: BuildSettings,
    ) -> Self {
        Self::configured(
            Geometry::Strided(vertices, faces.map(Faces::Native)),
            settings,
        )
    }
    fn binary(g: Geometry<'_>, settings: BuildSettings) -> Bvh<'_> {
        // PassSettingsTo copies BVHBuildSettings and costs. The binary
        // tree keeps its own SBVH bin counts and CPU-specific leaf limit.
        Bvh::configured(
            g,
            BuildSettings {
                keep_splitting: true,
                hq_leaf_prims: 4,
                hq_bins: 8,
                hq_odd_even: false,
                ..settings
            },
        )
    }
    fn configured(g: Geometry<'_>, settings: BuildSettings) -> Self {
        let mut tree = Self::binary(g, settings);
        let mut packed = Self::pack(&mut tree, settings.threads, None, settings.costs);
        packed.info.saved_settings = Some(Box::new(settings.into()));
        packed
    }
    pub fn costs(&self) -> SahCosts {
        self.info.costs
    }

    pub fn build(mesh: &[Triangle], threads: usize) -> Self {
        Self::construct(Geometry::Soup(mesh), threads)
    }
    pub fn build_indexed(vertices: &[Vec3], faces: &[[Index; 3]], threads: usize) -> Self {
        Self::construct(Geometry::Indexed(vertices, faces), threads)
    }
    /// Pack a triangle tree from interleaved records. No vertex data is retained.
    pub fn build_strided(
        vertices: super::VertexSlice<'_>,
        faces: Option<&[[Index; 3]]>,
        threads: usize,
    ) -> Self {
        Self::construct(
            Geometry::Strided(vertices, faces.map(Faces::Native)),
            threads,
        )
    }
    fn construct(g: Geometry<'_>, threads: usize) -> Self {
        let mut tree = Bvh::build_geometry(
            g,
            crate::BuildOptions {
                threads,
                keep_splitting: true,
                ..Default::default()
            },
        );
        Self::pack(&mut tree, threads, None, Default::default())
    }
    pub fn build_hq(mesh: &[Triangle], threads: usize) -> Self {
        Self::construct_hq(Geometry::Soup(mesh), threads)
    }
    pub fn build_hq_indexed(vertices: &[Vec3], faces: &[[Index; 3]], threads: usize) -> Self {
        Self::construct_hq(Geometry::Indexed(vertices, faces), threads)
    }
    pub fn build_hq_strided(
        vertices: super::VertexSlice<'_>,
        faces: Option<&[[Index; 3]]>,
        threads: usize,
    ) -> Self {
        Self::construct_hq(
            Geometry::Strided(vertices, faces.map(Faces::Native)),
            threads,
        )
    }
    fn construct_hq(geometry: Geometry<'_>, threads: usize) -> Self {
        let mut tree = Bvh::spatial_build::<8, 8>(
            geometry,
            crate::HqOptions {
                leaf_prims: 4,
                threads,
                keep_splitting: true,
            },
        );
        Self::pack(&mut tree, threads, None, Default::default())
    }
}
impl<'a, const M: usize> CpuBvh<'a, M> {
    const NODE_LINES: usize = (M * (6 * S + 8)).div_ceil(64);
    const CHILD: usize = 6 * M * S;
    /// Attach one packed bit map per original triangle without rebuilding.
    /// A resolution of zero disables opacity testing.
    pub fn set_opacity_micro_maps(&mut self, data: &'a [u32], resolution: u32) {
        self.opacity = Opacity::new(data, resolution, self.info.triangles);
    }
    /// First word of the native packed CPU cache.
    pub fn cache_header(&self) -> u32 {
        let layout = super::cache::PackedInfo::layout(M).unwrap();
        super::cache::HEADER + ((layout - 1) << 24)
    }
    /// Source builder flag. Refitting also needs the retained binary tree in
    /// [DynamicCpuBvh], which is absent after loading packed blocks.
    pub fn is_refittable(&self) -> bool {
        !self.info.spatial
    }
    /// Mirrors upstream ownership metadata. External conversions report
    /// false because C++ would edit the caller's intermediate tree in place.
    /// Rust owns the packed blocks and retains no mutable link to that tree.
    pub fn is_rebuildable(&self) -> bool {
        self.info.rebuildable
    }
    /// MBVH collapse emits a contiguous list of active nodes.
    pub fn may_have_holes(&self) -> bool {
        false
    }
    pub fn has_ordered_nodes(&self) -> bool {
        self.info.ordered
    }
    /// Packed CPU blocks only accept triangle geometry.
    pub fn is_over_aabbs(&self) -> bool {
        false
    }
    pub fn is_over_indices(&self) -> bool {
        self.info.indexed
    }
    pub fn has_opacity_micro_maps(&self) -> bool {
        self.opacity.is_some()
    }
    pub fn lines(&self) -> &[CacheLine] {
        &self.data
    }
    pub fn node_count(&self) -> usize {
        self.nodes
    }
    pub fn sah_cost(&self) -> Float {
        self.cost
    }
    pub fn from_bvh(tree: &mut Bvh<'a>, threads: usize) -> Self {
        Self::from_bvh_with_costs(tree, threads, Default::default())
    }
    /// Apply destination costs during CPU collapse without rebuilding the binary tree.
    pub fn from_bvh_with_costs(tree: &mut Bvh<'a>, threads: usize, costs: SahCosts) -> Self {
        let mut packed = Self::pack(tree, threads, tree.opacity, costs);
        packed.info.rebuildable = false;
        packed
    }
    fn pack(
        tree: &mut Bvh<'_>,
        threads: usize,
        opacity: Option<Opacity<'a>>,
        costs: SahCosts,
    ) -> Self {
        Self::pack_into(tree, threads, opacity, costs, Vec::new())
    }
    fn pack_into(
        tree: &mut Bvh<'_>,
        threads: usize,
        opacity: Option<Opacity<'a>>,
        costs: SahCosts,
        mut data: Vec<CacheLine>,
    ) -> Self {
        assert!(matches!(
            tree.geometry,
            Geometry::Soup(_)
                | Geometry::Triples(..)
                | Geometry::Indexed(..)
                | Geometry::Strided(..)
        ));
        let wide = Mbvh::<M>::for_cpu_with_costs(tree, threads, costs);
        let layout =
            wide.block_layout_with_threads(Self::NODE_LINES as u32, LEAF_LINES as u32, threads);
        let len = layout.blocks[0] as usize + if M == 8 { LEAF_LINES } else { 0 };
        assert!(len <= MASK as usize);
        // Reuse the allocation across edits. Workers overwrite the active fields
        // and padding, leaving just the BVH8 null leaf outside their spans.
        data.resize(len, CacheLine([0; 64]));
        if M == 8 {
            data[len - LEAF_LINES..].fill(CacheLine([0; 64]));
        }
        let n = layout.order.len();
        let workers = if n >= 4096 {
            crate::parallel::workers(threads).min(n / 1024)
        } else {
            1
        };
        let emit = |out: &mut [CacheLine], order: &[Index]| {
            let base = layout.base[order[0] as usize] as usize;
            for &i in order {
                let start = layout.base[i as usize] as usize - base;
                Self::emit(&mut out[start..], i as usize, &layout, wide.nodes(), tree);
            }
        };
        if workers == 1 {
            emit(&mut data, &layout.order)
        } else {
            // Block order gives each worker exclusive access to a contiguous range.
            std::thread::scope(|scope| {
                let end = layout.blocks[0] as usize;
                let mut remaining = &mut data[..end];
                for ids in layout.order.chunks(n.div_ceil(workers)).rev() {
                    let start = layout.base[ids[0] as usize] as usize;
                    let (before, chunk) = remaining.split_at_mut(start);
                    remaining = before;
                    if start == 0 {
                        emit(chunk, ids)
                    } else {
                        scope.spawn(move || emit(chunk, ids));
                    }
                }
            });
        }
        Self {
            data,
            info: super::cache::PackedInfo::from_tree(tree, costs),
            opacity,
            cost: wide.sah_cost(0),
            locations: Default::default(),
            spatial_counts: if tree.spatial {
                Self::spatial_counts(&wide, &layout)
            } else {
                Box::default()
            },
            nodes: wide.nodes().len(),
            kernel: CpuKernel::Scalar,
            root: tree.nodes()[0],
        }
    }
    fn emit(
        out: &mut [CacheLine],
        id: usize,
        layout: &BlockLayout,
        nodes: &[WideNode<M>],
        tree: &Bvh<'_>,
    ) {
        let node = &nodes[id];
        if M == 4 {
            // Gather each child once and sort all eight octants with the
            // reference's five compare-exchanges, preserving the lane bits.
            let mut keys = [[0i32; 8]; 4];
            for (i, row) in keys.iter_mut().enumerate() {
                let j = node.child[i] as usize;
                if j == 0 {
                    row.fill(((1e30f32.to_bits() & !3) | i as u32) as i32);
                    continue;
                }
                let child = &nodes[j];
                for (oct, key) in row.iter_mut().enumerate() {
                    let p = |k: usize| {
                        if oct & (1 << k) != 0 {
                            child.min[k]
                        } else {
                            -child.max[k]
                        }
                    };
                    // TinyBVH uses 32-bit sort keys even on double-precision trees.
                    let distance: Float = p(0) + p(1) + p(2);
                    let bits = (distance as f32).to_bits();
                    *key = crate::octant_sort::key(bits as i32, i as i32);
                }
            }
            let keys = crate::octant_sort::sort(keys);
            for (i, row) in keys.into_iter().enumerate() {
                let mut perm = 0u32;
                for (oct, k) in row.into_iter().enumerate() {
                    perm |= (crate::octant_sort::lane(k) as u32) << (2 * oct);
                }
                write(out, Self::CHILD + 16 + i * 4, perm.to_ne_bytes());
            }
        }
        // Four-way f32 fills its last line. Every other node has a half-line
        // of alignment padding or unused BVH8 words after its active fields.
        if M == 8 || S == 8 {
            out[Self::NODE_LINES - 1].0[32..].fill(0);
        }
        let mut cursor = Self::NODE_LINES;
        for (i, &index) in node.child.iter().enumerate() {
            let j = index as usize;
            let c = &nodes[j];
            let (lo, hi, addr) = if j == 0 {
                (
                    [FAR; 3],
                    [-FAR; 3],
                    if M == 4 {
                        EMPTY
                    } else {
                        crate::partition::cpu_leaf(layout.blocks[0])
                    },
                )
            } else if c.is_leaf() {
                let addr = layout.base[id] + cursor as u32;
                let leaf = &mut out[cursor..cursor + LEAF_LINES];
                cursor += LEAF_LINES;
                if S == 4 {
                    leaf[LEAF_LINES - 1].0[32..].fill(0);
                }
                for lane in 0..4 {
                    let slot = crate::partition::leaf_slot(
                        c.first_tri as usize,
                        c.tri_count as usize,
                        lane,
                    );
                    let p = tree.primitive_indices()[slot];
                    let [a, b, d] = tree.geometry.triangle(p);
                    leaf::store(leaf, a, sub(b, a), sub(d, a), p, lane);
                }
                (c.min, c.max, crate::partition::cpu_leaf(addr))
            } else {
                (c.min, c.max, layout.base[j])
            };
            for k in 0..3 {
                write(out, (2 * k * M + i) * S, lo[k].to_ne_bytes());
                write(out, ((2 * k + 1) * M + i) * S, hi[k].to_ne_bytes());
            }
            write(out, Self::CHILD + 4 * i, addr.to_ne_bytes());
        }
    }
}
impl<const M: usize> CpuBvh<'_, M> {
    /// Match the ARM release kernels' fused arithmetic and tie order.
    /// BVH8 stays scalar, as in the upstream ARM build.
    /// The ARM BVH4 kernels return zero for closest-hit traversal cost.
    pub fn set_arm_kernel(&mut self, enabled: bool) {
        self.set_kernel(if enabled {
            CpuKernel::Neon
        } else {
            CpuKernel::Scalar
        });
    }
    /// Choose an upstream release kernel without changing the cache bytes.
    pub fn set_kernel(&mut self, kernel: CpuKernel) {
        self.kernel = match kernel {
            CpuKernel::Neon if M == 4 => kernel,
            CpuKernel::Avx2 if M == 4 || S == 4 => kernel,
            CpuKernel::Sse42 if M == 4 && S == 4 => kernel,
            _ => CpuKernel::Scalar,
        };
    }

    pub fn intersect(&self, ray: &mut Ray) -> i32 {
        self.trace::<false>(ray, &mut Vec::with_capacity(32))
    }
    pub fn is_occluded(&self, ray: &Ray) -> bool {
        let mut copy = *ray;
        self.trace::<true>(&mut copy, &mut Vec::with_capacity(32)) != 0
    }
    fn trace<const ANY: bool>(&self, ray: &mut Ray, stack: &mut Vec<(u32, Float)>) -> i32 {
        let inv = ray.reciprocal();
        match self.kernel {
            CpuKernel::Scalar => self.kernel::<ANY, false, false>(ray, stack, inv),
            CpuKernel::Neon => {
                // As in upstream IntersectOctant, specialize the ARM loop so
                // each axis can use fixed offsets for its near and far faces.
                match octant(inv) {
                    0 => self.neon::<ANY, 0>(ray, stack, inv),
                    1 => self.neon::<ANY, 1>(ray, stack, inv),
                    2 => self.neon::<ANY, 2>(ray, stack, inv),
                    3 => self.neon::<ANY, 3>(ray, stack, inv),
                    4 => self.neon::<ANY, 4>(ray, stack, inv),
                    5 => self.neon::<ANY, 5>(ray, stack, inv),
                    6 => self.neon::<ANY, 6>(ray, stack, inv),
                    7 => self.neon::<ANY, 7>(ray, stack, inv),
                    _ => unreachable!(),
                }
            }
            CpuKernel::Sse42 => self.kernel::<ANY, true, false>(ray, stack, inv),
            CpuKernel::Avx2 => self.kernel::<ANY, true, true>(ray, stack, inv),
        }
    }
    fn kernel<const ANY: bool, const X86: bool, const FUSED: bool>(
        &self,
        ray: &mut Ray,
        stack: &mut Vec<(u32, Float)>,
        inv: Vec3,
    ) -> i32 {
        let mut steps = 0;
        let offset: Vec3 = std::array::from_fn(|k| ray.origin[k] * inv[k]);
        let octant = octant(inv);
        let shift = 2 * octant;
        stack.clear();
        stack.push((0, 0.));
        while let Some((addr, d)) = stack.pop() {
            if !ANY && d > ray.hit.t {
                continue;
            }
            let data = &self.data[(addr & MASK) as usize..];
            if addr & LEAF != 0 {
                let data = &data[..LEAF_LINES];
                if leaf::test::<M, ANY, X86, X86, FUSED>(data, ray, self.opacity) && ANY {
                    return 1;
                }
                continue;
            }
            steps += 1;
            // Gather a complete axis at once before applying the lane permutation.
            // Fixed-width contiguous reads let LLVM vectorize the slab products.
            let data = &data[..Self::NODE_LINES];
            let axis = |k: usize| {
                let plane = |side: usize| -> [Float; M] {
                    std::array::from_fn(|i| {
                        let pos = ((2 * k + side) * M + i) * S;
                        let x = Float::from_ne_bytes(read(data, pos));
                        if FUSED {
                            x.mul_add(inv[k], -offset[k])
                        } else {
                            x * inv[k] - offset[k]
                        }
                    })
                };
                let pair = (plane(0), plane(1));
                if octant & (1 << k) != 0 {
                    pair
                } else {
                    (pair.1, pair.0)
                }
            };
            let ((x, a), (y, b), (z, c)) = (axis(0), axis(1), axis(2));
            let near: [Float; M] = std::array::from_fn(|i| {
                if X86 && M == 4 {
                    max(max(0., x[i]), max(y[i], z[i]))
                } else {
                    max(max(x[i], y[i]), max(z[i], 0.))
                }
            });
            let far: [Float; M] = std::array::from_fn(|i| {
                if X86 && M == 4 {
                    min(min(a[i], ray.hit.t), min(b[i], c[i]))
                } else {
                    min(min(a[i], b[i]), min(c[i], ray.hit.t))
                }
            });
            let word = |i: usize| u32::from_ne_bytes(read(data, Self::CHILD + i * 4));
            if X86 && M == 8 && !ANY {
                // One or two hits use exact distances. Larger sets use the
                // upstream bitonic sort keys, with the lower lane winning ties.
                let mut mask = 0u32;
                for lane in 0..8 {
                    mask |= u32::from(near[lane] <= far[lane]) << lane;
                }
                if mask.count_ones() > 2 {
                    let mut keys = [i32::MAX; 8];
                    let mut count = 0;
                    while mask != 0 {
                        let lane = mask.trailing_zeros();
                        mask &= mask - 1;
                        keys[count] = crate::partition::octant_key(
                            (near[lane as usize] as f32).to_bits(),
                            lane,
                        ) as i32;
                        count += 1;
                    }
                    keys[..count].sort_unstable();
                    for &key in keys[..count].iter().rev() {
                        let lane = (key & 7) as usize;
                        stack.push((word(lane), near[lane]));
                    }
                    continue;
                }
            }
            let base = stack.len();
            for rank in 0..M {
                let lane = if M == 4 && !ANY {
                    ((word(4 + rank) >> shift) & 3) as usize
                } else if X86 && M == 4 && ANY {
                    3 - rank
                } else {
                    rank
                };
                let child = word(lane);
                if child & EMPTY != 0 {
                    continue;
                }
                let enter = near[lane];
                if enter > far[lane] || (X86 && (enter.is_nan() || far[lane].is_nan())) {
                    continue;
                }
                let mut j = stack.len();
                if M == 8 && !ANY {
                    while j > base && stack[j - 1].1 <= enter {
                        j -= 1;
                    }
                }
                if M == 8 && !ANY {
                    stack.insert(j, (child, enter));
                } else {
                    stack.push((child, enter));
                }
            }
        }
        if ANY || X86 {
            0
        } else {
            steps
        }
    }
}
impl<const M: usize> CpuBvh<'_, M> {
    /// Trace in input order, sharing a traversal stack across each worker's rays.
    pub fn intersect_batch(&self, rays: &mut [Ray], threads: usize) -> Vec<i32> {
        let mut costs = vec![0; rays.len()];
        crate::parallel::chunks(rays, &mut costs, threads, |chunk, results| {
            let mut stack = Vec::with_capacity(32);
            for (r, out) in chunk.iter_mut().zip(results) {
                *out = self.trace::<false>(r, &mut stack);
            }
        });
        costs
    }
    pub fn occluded_batch(&self, rays: &[Ray], threads: usize) -> Vec<bool> {
        let run = |chunk: &[Ray], out: &mut [bool]| {
            let mut stack = Vec::with_capacity(32);
            for (&r, flag) in chunk.iter().zip(out) {
                let mut copy = r;
                *flag = self.trace::<true>(&mut copy, &mut stack) != 0;
            }
        };
        crate::parallel::map_chunks(rays, threads, run)
    }
}

#[path = "packets.rs"]
pub(super) mod packets;

impl CpuBvh<'_, 4> {
    /// The single precision AVX2 path groups eight-ray packets by octant.
    pub fn intersect_bundle(&self, rays: &mut [Ray; 64]) -> i32 {
        if S == 4 && self.kernel == CpuKernel::Avx2 {
            return packets::run::<false>(
                super::instance::Blas::Four(self),
                rays,
                &mut [false; 64],
            );
        }
        let mut stack = Vec::with_capacity(32);
        rays.iter_mut()
            .map(|ray| self.trace::<false>(ray, &mut stack))
            .sum()
    }
    pub fn is_occluded_bundle(&self, rays: &[Ray; 64], occluded: &mut [bool; 64]) -> i32 {
        if S == 4 && self.kernel == CpuKernel::Avx2 {
            return packets::run::<true>(
                super::instance::Blas::Four(self),
                &mut { *rays },
                occluded,
            );
        }
        let mut stack = Vec::with_capacity(32);
        for (mut_flag, &ray) in occluded.iter_mut().zip(rays) {
            let mut copy = ray;
            *mut_flag = self.trace::<true>(&mut copy, &mut stack) != 0;
        }
        64
    }
}

impl<const M: usize> CpuBvh<'_, M> {
    /// Save the self-contained BVH4_CPU or BVH8_CPU traversal blocks.
    pub fn save(&self, out: impl std::io::Write) -> std::io::Result<()> {
        self.info.write(out, M, self.root, &self.data)
    }
}
impl<'a, const M: usize> CpuBvh<'a, M> {
    /// Read native traversal blocks or collapse a BVH2 cache with embedded geometry.
    pub fn load(bytes: &[u8]) -> std::io::Result<Self> {
        if bytes.starts_with(&super::cache::HEADER.to_ne_bytes()) {
            super::cache::require(matches!(M, 4 | 8))?;
            let mut tree = Bvh::load(bytes)?;
            let threads = tree.conversion_threads();
            let mut result = Self::pack(&mut tree, threads, None, Default::default());
            result.info.saved_settings = tree.conversion_settings();
            return Ok(result);
        }
        Self::load_native(bytes)
    }

    /// Replace this tree from a native packed cache with the expected triangle
    /// count, retaining the traversal kernel and any borrowed opacity maps.
    /// Unlike [Self::load], this refuses BVH2 conversion. An incompatible
    /// layout, invalid payload or insufficient map capacity leaves it unchanged.
    pub fn reload(&mut self, bytes: &[u8], expected_triangles: Index) -> std::io::Result<()> {
        super::cache::require(
            bytes.get(4..4 + S) == Some(expected_triangles.to_ne_bytes().as_slice()),
        )?;
        let mut next = Self::load_native(bytes)?;
        if let Some(map) = self.opacity {
            super::cache::require(map.covers(next.info.triangles))?;
        }
        next.opacity = self.opacity;
        next.kernel = self.kernel;
        *self = next;
        Ok(())
    }

    fn load_native(bytes: &[u8]) -> std::io::Result<Self> {
        let (info, root, data) = super::cache::PackedInfo::read(bytes, M)?;
        let (nodes, cost) =
            Self::inspect(&data, root, info.triangles, info.costs).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "invalid packed TinyBVH blocks",
                )
            })?;
        Ok(Self {
            info,
            root,
            data,
            nodes,
            cost,
            locations: Default::default(),
            spatial_counts: Box::default(),
            kernel: CpuKernel::Scalar,
            opacity: None,
        })
    }

    // Check the reachable block graph before traversal. Reconstruct the
    // wide tree's breadth-first SAH sum in the original accumulation order.
    fn inspect(
        data: &[CacheLine],
        root: super::Node,
        triangles: usize,
        costs: SahCosts,
    ) -> Option<(usize, Float)> {
        use std::collections::VecDeque;
        let end = data
            .len()
            .checked_sub(if M == 8 { LEAF_LINES } else { 0 })?;
        if M == 8 && data[end..].iter().any(|line| line.0 != [0; 64]) {
            return None;
        }
        let mut used = vec![false; end];
        let mut seen = vec![false; triangles];
        let mut queue = VecDeque::from([(0u32, root.surface_area())]);
        let mut cost = 0f64;
        let mut nodes = 0;
        while let Some((addr, area)) = queue.pop_front() {
            let i = (addr & MASK) as usize;
            let leaf = addr & LEAF != 0;
            let count = if leaf { LEAF_LINES } else { Self::NODE_LINES };
            if !crate::partition::cache_span(i, count, end) {
                return None;
            }
            let span = &mut used[i..i + count];
            if span.iter().any(|&x| x) {
                return None;
            }
            span.fill(true);
            let lines = &data[i..i + count];
            nodes += 1;
            if leaf {
                let mut ids = [0; 4];
                for (k, id) in ids.iter_mut().enumerate() {
                    *id = Index::from_ne_bytes(read(lines, (36 + k) * S));
                    *seen.get_mut(usize::try_from(*id).ok()?)? = true;
                }
                cost += super::wide::weighted_area(costs, area, sah::unpadded_count(ids));
                continue;
            }
            if M == 4 {
                let ranks: [u32; 4] = std::array::from_fn(|k| {
                    u32::from_ne_bytes(read(lines, Self::CHILD + 16 + 4 * k))
                });
                for octant in 0..8 {
                    let [a, b, c, d] = ranks.map(|p| (p >> (2 * octant)) & 3);
                    if !crate::partition::unique_ranks(a, b, c, d) {
                        return None;
                    }
                }
            }
            cost += super::wide::weighted_area(costs, area, 0);
            let mut children = 0;
            for lane in 0..M {
                let child = u32::from_ne_bytes(read(lines, Self::CHILD + 4 * lane));
                if (M == 4 && child == EMPTY)
                    || (M == 8 && child == crate::partition::cpu_leaf(end as u32))
                {
                    continue;
                }
                if child & !(LEAF | MASK) != 0 {
                    return None;
                }
                queue.push_back((child, Self::child_area(lines, lane)));
                children += 1;
            }
            if children == 0 {
                return None;
            }
        }
        if !used.into_iter().all(|x| x) || !seen.into_iter().all(|x| x) {
            return None;
        }
        Some((nodes, (cost / root.surface_area() as f64) as Float))
    }
}

#[test]
fn native_reload_keeps_cpu_kernel() {
    let mesh: Vec<Triangle> = (0..17)
        .map(|i| {
            let x = i as Float;
            [[x, 0., 0.], [x + 0.5, 0., 0.], [x, 1., 0.]]
        })
        .collect();
    let mut tree = CpuBvh::<4>::build(&mesh, 1);
    let mut bytes = Vec::new();
    tree.save(&mut bytes).unwrap();
    tree.set_kernel(CpuKernel::Neon);
    assert!(tree.reload(&bytes, 16).is_err());
    assert_eq!(tree.kernel, CpuKernel::Neon);
    tree.reload(&bytes, 17).unwrap();
    assert_eq!(tree.kernel, CpuKernel::Neon);
}
