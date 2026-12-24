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
#[path = "cpu_emit.rs"]
mod emit;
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

// BlockLayout belongs to the retained MBVH. EmitNode belongs to the
// destination CPU tree, whose threading setting can change after Build.
#[derive(Clone, Copy, Debug)]
struct PackThreads {
    source: usize,
    destination: usize,
}

impl PackThreads {
    fn new(threads: usize) -> Self {
        Self {
            source: threads,
            destination: threads,
        }
    }
}

/// One native-endian cache line. Padding is zeroed.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct CacheLine(pub [u8; 64]);

#[path = "cpu_traversal.rs"]
mod traversal;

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
    data: crate::packed_load::Data<CacheLine>,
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
        let wide = Self::cpu_wide(
            &mut tree,
            settings.threads,
            settings.costs,
            settings.minimize_mem_use,
        );
        if settings.discard_intermediates {
            tree.nodes.truncate(1);
            tree.nodes.shrink_to_fit();
        }
        let mut packed = Self::pack_into(
            &tree,
            &wide,
            settings.threads,
            None,
            settings.costs,
            Vec::new(),
        );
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
    /// Number of cache lines occupied by one interior node.
    pub const NODE_LINES: usize = (M * (6 * S + 8)).div_ceil(64);
    /// Number of cache lines occupied by one four-triangle leaf.
    pub const LEAF_LINES: usize = LEAF_LINES;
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
    /// Number of original input triangles.
    pub fn source_count(&self) -> usize {
        self.info.triangles
    }
    /// Primitive references, including duplicates introduced by splitting.
    pub fn reference_count(&self) -> usize {
        self.info.references
    }
    /// Bounds of the source binary root.
    pub fn root_bounds(&self) -> (Vec3, Vec3) {
        (self.root.min, self.root.max)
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
        let wide = Mbvh::<M>::for_cpu_with_costs(tree, threads, costs);
        Self::pack_into(tree, &wide, threads, opacity, costs, Vec::new())
    }
    fn cpu_wide(tree: &mut Bvh<'_>, threads: usize, costs: SahCosts, minimize: bool) -> Mbvh<M> {
        Mbvh::for_cpu_layout_with_pool(
            tree,
            super::WideOptions {
                quads: true,
                costs,
                threads,
                ..Default::default()
            },
            minimize,
        )
    }
    /// Convert a caller-owned wide tree in place. Its binary and wide pools
    /// stay with the caller even if the destination requests discard.
    pub fn from_mbvh(source: &mut super::DynamicMbvh<'a, M>, settings: BuildSettings) -> Self {
        source.prepare_cpu(settings.costs);
        let mut packed = Self::pack_into(
            source.binary(),
            source.wide(),
            settings.threads,
            source.binary().opacity,
            settings.costs,
            Vec::new(),
        );
        packed.info.rebuildable = false;
        packed.info.saved_settings = Some(Box::new(settings.into()));
        packed
    }
    fn pack_into(
        tree: &Bvh<'_>,
        wide: &Mbvh<M>,
        threads: usize,
        opacity: Option<Opacity<'a>>,
        costs: SahCosts,
        data: Vec<CacheLine>,
    ) -> Self {
        Self::pack_using(
            tree,
            wide,
            PackThreads::new(threads),
            opacity,
            costs,
            data,
            None,
        )
    }
    fn pack_using(
        tree: &Bvh<'_>,
        wide: &Mbvh<M>,
        threads: PackThreads,
        opacity: Option<Opacity<'a>>,
        costs: SahCosts,
        mut data: Vec<CacheLine>,
        ctx: Option<&crate::BvhContext<'_>>,
    ) -> Self {
        assert!(matches!(
            tree.geometry.view(),
            Geometry::Soup(_)
                | Geometry::Triples(..)
                | Geometry::Indexed(..)
                | Geometry::Strided(..)
        ));
        let tasks_for = |limit| {
            crate::convert_tasks::count(
                wide.nodes().len(),
                crate::convert_tasks::pool_available(
                    limit,
                    ctx.is_some_and(|c| c.parallel_for.is_some()),
                ),
            )
        };
        let layout = match ctx {
            Some(c) => wide.scheduled_layout(
                Self::NODE_LINES as u32,
                LEAF_LINES as u32,
                tasks_for(threads.source),
                c,
            ),
            None => wide.block_layout_with_threads(
                Self::NODE_LINES as u32,
                LEAF_LINES as u32,
                threads.source,
            ),
        };
        let tasks = tasks_for(threads.destination);
        let len = layout.blocks[0] as usize + if M == 8 { LEAF_LINES } else { 0 };
        assert!(len <= MASK as usize);
        // Reuse the allocation across edits. Workers overwrite the active fields
        // and padding, leaving just the BVH8 null leaf outside their spans.
        // Save records allocatedBlocks separately. Match the upstream high
        // water mark without Vec's geometric growth when a refit needs more.
        data.reserve_exact(len.saturating_sub(data.len()));
        data.resize(len, CacheLine([0; 64]));
        if M == 8 {
            data[len - LEAF_LINES..].fill(CacheLine([0; 64]));
        }
        let n = layout.order.len();
        let workers = if ctx.is_none() && n >= 4096 {
            crate::parallel::workers(threads.destination).min(n / 1024)
        } else {
            1
        };
        let emit = |out: &mut [CacheLine], order: &[Index]| {
            let base = layout.base[order[0] as usize] as usize;
            for &i in order {
                let start = layout.base[i as usize] as usize - base;
                Self::emit::<false>(
                    &mut out[start..],
                    i as usize,
                    &layout.base,
                    layout.blocks[0],
                    wide.nodes(),
                    tree,
                );
            }
        };
        if let Some(ctx) = ctx.filter(|_| tasks > 1) {
            // Each slice owns its cache lines, excluding the BVH8 null leaf.
            let end = layout.blocks[0] as usize;
            let mut remaining = &mut data[..end];
            let mut jobs = Vec::with_capacity(tasks);
            let mut first = 0;
            let mut offset = 0;
            for t in 1..=tasks {
                let last = crate::task_slices::slice_start(n, t, tasks);
                let limit = layout
                    .order
                    .get(last)
                    .map_or(end, |&id| layout.base[id as usize] as usize);
                let (out, tail) = remaining.split_at_mut(limit - offset);
                jobs.push((out, &layout.order[first..last]));
                remaining = tail;
                first = last;
                offset = limit;
            }
            crate::context::dispatch(&mut jobs, 1, Some(ctx), |batch| {
                for (out, ids) in batch {
                    if !ids.is_empty() {
                        emit(out, ids);
                    }
                }
            });
        } else if workers == 1 {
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
            data: data.into(),
            info: super::cache::PackedInfo::from_tree(tree, costs),
            opacity,
            cost: wide.sah_cost(0),
            locations: Default::default(),
            spatial_counts: if tree.spatial {
                Self::spatial_counts(wide, &layout)
            } else {
                Box::default()
            },
            nodes: wide.nodes().len(),
            kernel: CpuKernel::Scalar,
            root: tree.nodes()[0],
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
}
impl<const M: usize> CpuBvh<'_, M> {
    /// Trace in input order, sharing a traversal stack across each worker's rays.
    pub fn intersect_batch(&self, rays: &mut [Ray], threads: usize) -> Vec<i32> {
        let mut costs = vec![0; rays.len()];
        crate::parallel::chunks(rays, &mut costs, threads, |chunk, results| {
            let mut stack = self.traversal_stack();
            for (r, out) in chunk.iter_mut().zip(results) {
                *out = self.trace::<false>(r, &mut stack);
            }
        });
        costs
    }
    pub fn occluded_batch(&self, rays: &[Ray], threads: usize) -> Vec<bool> {
        let run = |chunk: &[Ray], out: &mut [bool]| {
            let mut stack = self.traversal_stack();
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
        self.intersect_bundle_sized(rays)
    }

    /// Like [Self::intersect_bundle] for any multiple of eight rays from 8 to 256.
    /// Panics if the bundle size is outside that set.
    pub fn intersect_bundle_sized<const N: usize>(&self, rays: &mut [Ray; N]) -> i32 {
        if S == 4 && self.kernel == CpuKernel::Avx2 {
            return packets::run::<false, N>(
                super::instance::Blas::Four(self),
                rays,
                &mut [false; N],
            );
        }
        crate::partition::bundle_mask(N);
        let mut stack = self.traversal_stack();
        rays.iter_mut()
            .map(|ray| self.trace::<false>(ray, &mut stack))
            .sum()
    }
    pub fn is_occluded_bundle(&self, rays: &[Ray; 64], occluded: &mut [bool; 64]) -> i32 {
        self.is_occluded_bundle_sized(rays, occluded)
    }

    /// Like [Self::is_occluded_bundle] for any multiple of eight rays from 8 to 256.
    /// Panics if the bundle size is outside that set.
    pub fn is_occluded_bundle_sized<const N: usize>(
        &self,
        rays: &[Ray; N],
        occluded: &mut [bool; N],
    ) -> i32 {
        if S == 4 && self.kernel == CpuKernel::Avx2 {
            return packets::run::<true, N>(
                super::instance::Blas::Four(self),
                &mut { *rays },
                occluded,
            );
        }
        crate::partition::bundle_mask(N);
        let mut stack = self.traversal_stack();
        for (mut_flag, &ray) in occluded.iter_mut().zip(rays) {
            let mut copy = ray;
            *mut_flag = self.trace::<true>(&mut copy, &mut stack) != 0;
        }
        N as i32
    }
}

impl<const M: usize> CpuBvh<'_, M> {
    pub(crate) fn protocol_trace<const ANY: bool>(
        &self,
        ray: &mut Ray,
    ) -> Result<(i32, bool), crate::c_api::Code> {
        use crate::c_api::Layout;
        ray.validate_protocol(if M == 4 { Layout::Cpu4 } else { Layout::Cpu8 }, ANY)?;
        Ok(if ANY {
            (0, self.is_occluded(ray))
        } else {
            (self.intersect(ray), false)
        })
    }

    /// Save the self-contained BVH4_CPU or BVH8_CPU traversal blocks.
    pub fn save(&self, out: impl std::io::Write) -> std::io::Result<()> {
        self.info.write(
            out,
            M,
            self.root,
            &self.data,
            self.data.capacity(),
            self.opacity.map_or(0, Opacity::resolution),
        )
    }
}
impl<'a, const M: usize> CpuBvh<'a, M> {
    /// Read native traversal blocks or collapse a BVH2 cache with embedded geometry.
    pub fn load(bytes: &[u8]) -> std::io::Result<Self> {
        Self::load_in(bytes, None, None).map_err(crate::packed_load::Error::into_io)
    }

    /// Convert BVH2 caches with the caller's scheduler and the saved threading
    /// flag. Native packed files require no conversion or callbacks.
    pub fn load_with_context(bytes: &[u8], ctx: &crate::BvhContext<'_>) -> std::io::Result<Self> {
        Self::load_in(bytes, Some(ctx), None).map_err(crate::packed_load::Error::into_io)
    }

    pub(crate) fn load_in(
        bytes: &[u8],
        ctx: Option<&crate::BvhContext<'_>>,
        owner: crate::packed_load::Allocator<'_>,
    ) -> crate::packed_load::Result<Self> {
        if bytes.starts_with(&super::cache::HEADER.to_ne_bytes()) {
            super::cache::require(matches!(M, 4 | 8))?;
            let mut tree = Bvh::load(bytes)?;
            let threads = tree.conversion_threads();
            let minimize = tree.memory_settings().1;
            tree.ensure_ordered(threads, ctx);
            tree.split_leaves(4);
            let options = super::WideOptions {
                leaf_limit: 4,
                quads: true,
                threads,
                ..Default::default()
            };
            let wide = Mbvh::convert_using(&tree, options, true, minimize, None, ctx)?;
            let mut result = Self::pack_using(
                &tree,
                &wide,
                PackThreads::new(threads),
                None,
                Default::default(),
                Vec::new(),
                ctx,
            );
            result.info.saved_settings = tree.conversion_settings();
            return Ok(result);
        }
        Ok(Self::load_native(bytes, owner)?)
    }

    /// Replace this tree from a native packed cache with the expected triangle
    /// count, retaining the traversal kernel and any borrowed opacity maps.
    /// Unlike [Self::load], this refuses BVH2 conversion. An incompatible
    /// layout, invalid payload or insufficient map capacity leaves it unchanged.
    pub fn reload(&mut self, bytes: &[u8], expected_triangles: Index) -> std::io::Result<()> {
        super::cache::require(
            bytes.get(4..4 + S) == Some(expected_triangles.to_ne_bytes().as_slice()),
        )?;
        let mut next = Self::load_native(bytes, None)?;
        if let Some(map) = self.opacity {
            super::cache::require(map.covers(next.info.triangles))?;
        }
        next.opacity = self.opacity;
        next.kernel = self.kernel;
        *self = next;
        Ok(())
    }

    fn load_native(
        bytes: &[u8],
        owner: crate::packed_load::Allocator<'_>,
    ) -> std::io::Result<Self> {
        let (info, root, data) = super::cache::PackedInfo::read(bytes, M, owner)?;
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
