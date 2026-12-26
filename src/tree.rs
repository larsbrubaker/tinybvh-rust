use super::geometry::{Geometry, Storage};
pub(super) use super::math::{max, min};
use super::{sah, Float, Index, Triangle, Vec3, FAR};
use crate::partition;
use crate::{BuildMethod, BuildOptions};

/// Binary node. For a leaf, left_first indexes the primitive permutation.
/// Otherwise it indexes two consecutive children.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Node {
    pub min: Vec3,
    pub left_first: Index,
    pub max: Vec3,
    pub tri_count: Index,
}

impl Node {
    pub fn is_leaf(&self) -> bool {
        self.tri_count > 0
    }
    pub(super) fn empty() -> Self {
        // One constant copy avoids two small pattern fills per empty
        // box in the inner spatial clipping loop on Apple Silicon.
        const EMPTY: Node = Node {
            min: [FAR; 3],
            max: [-FAR; 3],
            left_first: 0,
            tri_count: 0,
        };
        EMPTY
    }
    pub(super) fn grow(&mut self, lo: Vec3, hi: Vec3) {
        for i in 0..3 {
            self.min[i] = min(self.min[i], lo[i]);
            self.max[i] = max(self.max[i], hi[i]);
        }
    }
}

// NEON vmin/vmax prefer negative/positive zero respectively.
pub(super) fn grow<const SIGNED: bool>(n: &mut Node, lo: Vec3, hi: Vec3) {
    if !SIGNED {
        n.grow(lo, hi);
        return;
    }
    for k in 0..3 {
        if lo[k].total_cmp(&n.min[k]).is_lt() {
            n.min[k] = lo[k];
        }
        if hi[k].total_cmp(&n.max[k]).is_gt() {
            n.max[k] = hi[k];
        }
    }
}

// Only an owned, previously built tree can supply construction storage.
// The logical size is independent of allocator rounding and Vec growth.
#[derive(Default)]
pub(super) struct BuildPool<'p> {
    pub(super) hq_slicing: crate::HqSlicing,
    #[allow(dead_code, reason = "only the f32 specialization builds SIMD trees")]
    pub(super) slicing: crate::SimdSlicing,
    pub(super) supplied: Option<&'p mut super::protocol_binary::BinaryBuffers>,
    // A caller-supplied pool is scoped to construction, never retained by a tree.
    pub(super) context: Option<crate::BvhContext<'static>>,
    pub(super) capacity: usize,
    pub(super) previous_threaded: Option<bool>,
    pub(super) leaf_quads: bool,
    // A non-spatial rebuild leaves the receiver's previous counter intact.
    pub(super) next_frag: Index,
    pub(super) nodes: Vec<Node>,
    pub(super) indices: Vec<Index>,
}
impl BuildPool<'_> {
    pub(super) fn scheduled(ctx: &crate::BvhContext<'static>) -> Self {
        Self {
            context: Some(*ctx),
            ..Self::default()
        }
    }

    pub(super) fn threaded_build(&self, count: usize, options: BuildOptions) -> bool {
        match options.method {
            // Neither path reaches UseThreads. A fresh receiver starts
            // with BVHBase's default even when threading is disabled.
            BuildMethod::Midpoint => self.previous_threaded.unwrap_or(true),
            BuildMethod::FullSweep if count < 2 => self.previous_threaded.unwrap_or(true),
            BuildMethod::Hploc => false,
            _ => self.use_threads(count, options.threads),
        }
    }

    pub(super) fn use_threads(&self, count: usize, threads: usize) -> bool {
        crate::spawn_rules::threaded(
            count,
            threads != 1,
            self.context.is_none_or(|c| c.spawn.is_some()),
            self.context.is_none_or(|c| c.barrier.is_some()),
        )
    }

    pub(super) fn buffers(mut self, requested: usize) -> (Vec<Node>, Vec<Index>) {
        self.nodes.clear();
        self.indices.clear();
        self.nodes.reserve_exact(requested);
        self.indices.reserve_exact(requested / 2);
        (self.nodes, self.indices)
    }
}

/// Binary hierarchy borrowing its geometry.
#[derive(Debug)]
pub struct Bvh<'a> {
    pub(super) geometry: Storage<'a>,
    pub(super) nodes: Vec<Node>,
    // None is the ordinary two-slot-per-input allocation. The logical
    // C++ pool differs from Rust Vec capacity and never exposes spare nodes.
    pub(super) pool: Option<usize>,
    pub(super) reusable_pool: bool,
    // BVHBase::threadedBuild records the builder's choice. It is distinct
    // from the enableThreading setting and the actual number of workers.
    pub(super) threaded_build: bool,
    // BVH::nextFrag is saved build state, never a bound for allocation
    // or traversal. It can refer to an earlier tree on this receiver.
    pub(super) next_frag: Index,
    pub(super) indices: Vec<Index>,
    pub(super) ordered: bool,
    // CopyBasePropertiesFrom copies this flag independently of vertIdx.
    pub(super) over_indices: bool,
    pub(super) costs: crate::SahCosts,
    pub(super) saved_settings: Option<Box<super::cache::SavedSettings>>,
    // TinyBVH leafsSplit. Zero means no known upper bound.
    pub(super) leaf_limit: Index,
    // Full-sweep presplits can report refittable while still duplicating IDs.
    pub(super) refittable: bool,
    // Upstream triCount counts fragments after presplitting, original primitives for HQ.
    pub(super) tri_count: Index,
    pub(super) spatial: bool,
    pub(super) watertight: bool,
    pub(super) opacity: Option<super::triangle::Opacity<'a>>,
}

impl<'a> Bvh<'a> {
    /// Number of input primitives before spatial splits or presplitting.
    pub fn source_count(&self) -> usize {
        self.geometry.view().count()
    }

    /// TinyBVH node pool size, including spare slots retained by maintenance.
    /// This is the capacity stored in a binary cache. Use [Self::nodes] for
    /// the initialized slots available to traversal.
    pub fn allocated_nodes(&self) -> usize {
        self.pool
            .unwrap_or_else(|| {
                crate::reload_policy::node_slots(self.geometry.view().count(), true)
                    .expect("binary pool overflow")
            })
            .max(self.nodes.len())
    }

    // Preserve file metadata for Save, but never use a file's claimed
    // spare capacity directly to size a conversion.
    pub(crate) fn bounded_pool(&self) -> usize {
        if !self.reusable_pool && self.saved_settings.is_some() {
            crate::reload_policy::imported_pool(
                self.allocated_nodes(),
                self.nodes.len(),
                self.indices.len(),
            )
        } else {
            self.allocated_nodes()
        }
    }

    pub(super) fn into_build_pool<'p>(self) -> BuildPool<'p> {
        if !self.has_build_pool() {
            return BuildPool {
                next_frag: self.next_frag,
                leaf_quads: self.leaf_quads(),
                previous_threaded: Some(self.threaded_build),
                ..Default::default()
            };
        }
        BuildPool {
            supplied: None,
            slicing: Default::default(),
            hq_slicing: Default::default(),
            context: None,
            leaf_quads: self.leaf_quads(),
            previous_threaded: Some(self.threaded_build),
            next_frag: self.next_frag,
            capacity: self.allocated_nodes(),
            nodes: self.nodes,
            indices: self.indices,
        }
    }

    pub(super) fn has_build_pool(&self) -> bool {
        self.reusable_pool
    }

    /// Root at zero, unused slot at one, then sibling pairs.
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }
    /// Original triangle numbers in leaf order.
    pub fn primitive_indices(&self) -> &[Index] {
        &self.indices
    }

    /// TinyBVH BuildQuick with default split settings.
    ///
    /// # Panics
    /// Panics for empty meshes or vertex counts exceeding the index width.
    pub fn build_quick(triangles: &'a [Triangle]) -> Self {
        Self::build_quick_with_threads(triangles, 0)
    }

    /// Scalar Build with eight SAH bins and default costs.
    ///
    /// # Panics
    /// Panics for empty meshes or vertex counts exceeding the index width.
    pub fn build(triangles: &'a [Triangle]) -> Self {
        Self::build_with_threads(triangles, 0)
    }

    /// Use up to the requested number of native workers. Zero selects the
    /// available CPU count, one forces sequential execution.
    pub fn build_with_threads(triangles: &'a [Triangle], threads: usize) -> Self {
        Self::construct(Geometry::Soup(triangles), true, threads)
    }
    /// Midpoint builder with the same worker policy as build_with_threads.
    pub fn build_quick_with_threads(triangles: &'a [Triangle], threads: usize) -> Self {
        Self::construct(Geometry::Soup(triangles), false, threads)
    }
    pub fn build_with_options(triangles: &'a [Triangle], options: BuildOptions) -> Self {
        Self::build_geometry(Geometry::Soup(triangles), options)
    }

    pub(super) fn construct(geometry: Geometry<'a>, sah: bool, threads: usize) -> Self {
        Self::build_geometry(
            geometry,
            BuildOptions {
                method: if sah {
                    BuildMethod::Binned
                } else {
                    BuildMethod::Midpoint
                },
                threads,
                keep_splitting: false,
            },
        )
    }
    pub(super) fn build_geometry(geometry: Geometry<'a>, options: BuildOptions) -> Self {
        Self::scalar_options(geometry, options, Default::default(), 8, Default::default())
    }

    /// Weights used by the builder, statistics and closest-hit traversal.
    pub fn costs(&self) -> crate::SahCosts {
        self.costs
    }

    pub(super) fn build_weighted(
        geometry: Geometry<'a>,
        options: BuildOptions,
        costs: crate::SahCosts,
        bins: u32,
    ) -> Self {
        Self::build_in(geometry, options, costs, bins, BuildPool::default())
    }

    pub(super) fn build_in(
        source: impl Into<Storage<'a>>,
        options: BuildOptions,
        costs: crate::SahCosts,
        bins: u32,
        mut pool: BuildPool,
    ) -> Self {
        let source = source.into();
        let geometry = source.view();
        let prepared = pool.supplied.as_deref_mut().and_then(|b| b.presplit.take());
        let count = prepared.map_or_else(|| geometry.count(), |root| root.tri_count as usize);
        let next_frag = pool.next_frag;
        let threaded_build = pool.threaded_build(count, options);
        let (nodes, indices) =
            if let Some(sweep) = pool.supplied.as_deref_mut().and_then(|b| b.sweep.take()) {
                let counter = pool.supplied.take().unwrap().counter.take();
                sweep.finish(
                    options.keep_splitting,
                    costs,
                    pool.buffers(2 * count),
                    counter,
                )
            } else {
                let mut fragments = pool
                    .supplied
                    .as_deref_mut()
                    .map(|s| std::mem::take(s.fragments.vector()))
                    .unwrap_or_default();
                let root = prepared.unwrap_or_else(|| prepare_into(geometry, &mut fragments));
                build_fragments(root, fragments, options, costs, bins, pool, 2 * count)
            };
        BoundsBvh {
            nodes,
            indices,
            costs,
            threaded_build,
            next_frag,
            leaf_limit: Index::from(options.keep_splitting),
        }
        .attach(source)
    }

    /// Build a hierarchy over min/max pairs without retaining the source.
    pub fn build_aabb(boxes: &[[Vec3; 2]]) -> BoundsBvh {
        Self::build_aabb_with_threads(boxes, 0)
    }
    pub fn build_aabb_with_threads(boxes: &[[Vec3; 2]], threads: usize) -> BoundsBvh {
        Self::build_aabb_configured(
            boxes,
            crate::BuildSettings {
                threads,
                ..Default::default()
            },
        )
    }

    /// BuildAABB uses scalar binned SAH with the given costs, worker limit and forced split flag.
    pub fn build_aabb_configured(boxes: &[[Vec3; 2]], settings: crate::BuildSettings) -> BoundsBvh {
        Self::aabb_in(boxes, settings, BuildPool::default())
    }

    pub(super) fn aabb_in(
        boxes: &[[Vec3; 2]],
        settings: crate::BuildSettings,
        pool: BuildPool,
    ) -> BoundsBvh {
        assert!(!boxes.is_empty() && boxes.len() <= Index::MAX as usize / 2);
        let mut root = Node {
            tri_count: boxes.len() as Index,
            ..Node::empty()
        };
        let fragments = boxes
            .iter()
            .map(|&[min, max]| {
                root.grow(min, max);
                Node {
                    min,
                    max,
                    ..Node::default()
                }
            })
            .collect();
        let costs = settings.costs;
        let next_frag = pool.next_frag;
        let threaded_build = pool.threaded_build(boxes.len(), settings.bounds_options());
        let (nodes, indices) = build_fragments(
            root,
            fragments,
            settings.bounds_options(),
            costs,
            settings.bins,
            pool,
            2 * boxes.len(),
        );
        BoundsBvh {
            nodes,
            indices,
            costs,
            threaded_build,
            next_frag,
            leaf_limit: Index::from(settings.keep_splitting),
        }
    }
}

/// A bounds-only tree has a primitive order and no built-in triangle intersections.
#[derive(Debug)]
pub struct BoundsBvh {
    next_frag: Index,
    threaded_build: bool,
    pub(super) leaf_limit: Index,
    pub(super) costs: crate::SahCosts,
    pub(super) nodes: Vec<Node>,
    pub(super) indices: Vec<Index>,
}
impl BoundsBvh {
    pub(super) fn detach(tree: Bvh<'_>) -> Self {
        Self {
            threaded_build: tree.threaded_build,
            next_frag: tree.next_frag,
            leaf_limit: tree.leaf_limit,
            costs: tree.costs,
            nodes: tree.nodes,
            indices: tree.indices,
        }
    }

    /// Optimize using the available native workers and the current bounds.
    pub fn optimize(&mut self, iterations: u32, mu: u32, epsilon: Float) {
        self.optimize_with_threads(iterations, mu, epsilon, 0);
    }

    /// Reinsert nodes using their existing bounds, then sort the primitive
    /// permutation in leaf order. No geometry is required.
    pub fn optimize_with_threads(
        &mut self,
        iterations: u32,
        mu: u32,
        epsilon: Float,
        threads: usize,
    ) {
        self.nodes = super::VerboseBvh::optimize_bounds(
            &self.nodes,
            &mut self.indices,
            self.costs,
            iterations,
            mu,
            epsilon,
            threads,
        );
        self.leaf_limit = 0;
    }

    /// Optimize a bounds hierarchy using the supplied parallel loop.
    /// Use [crate::BvhContext::serial] to suppress parallel reductions.
    pub fn optimize_with_context(
        &mut self,
        iterations: u32,
        mu: u32,
        epsilon: Float,
        ctx: &crate::BvhContext<'_>,
    ) {
        self.nodes = super::VerboseBvh::optimize_bounds_with_context(
            &self.nodes,
            &mut self.indices,
            self.costs,
            iterations,
            mu,
            epsilon,
            ctx,
        );
        self.leaf_limit = 0;
    }

    /// Attach custom intersection and occlusion callbacks without rebuilding.
    ///
    /// The supplied boxes must enclose the corresponding primitives in their
    /// original order. This consumes the hierarchy and never calls
    /// [CustomGeometry::bounds](super::CustomGeometry::bounds).
    ///
    /// # Panics
    /// Panics if the number of primitives differs from the number of boxes.
    pub fn with_custom_geometry(self, primitives: &dyn super::CustomGeometry) -> Bvh<'_> {
        assert_eq!(primitives.primitive_count(), self.indices.len());
        self.attach(Geometry::Custom(
            Some(primitives),
            primitives.primitive_count(),
        ))
    }

    pub(super) fn attach<'a>(self, source: impl Into<Storage<'a>>) -> Bvh<'a> {
        let geometry = source.into();
        Bvh {
            over_indices: geometry.view().indexed(),
            geometry,
            watertight: false,
            opacity: None,
            ordered: true,
            costs: self.costs,
            threaded_build: self.threaded_build,
            next_frag: self.next_frag,
            saved_settings: None,
            pool: None,
            reusable_pool: true,
            leaf_limit: self.leaf_limit,
            refittable: true,
            tri_count: self.indices.len() as Index,
            spatial: false,
            nodes: self.nodes,
            indices: self.indices,
        }
    }

    pub fn costs(&self) -> crate::SahCosts {
        self.costs
    }
    pub fn primitive_count(&self) -> Index {
        self.indices.len() as Index
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }
    pub fn primitive_indices(&self) -> &[Index] {
        &self.indices
    }
}

pub(super) fn build_fragments(
    root: Node,
    mut fragments: Vec<Node>,
    options: BuildOptions,
    costs: crate::SahCosts,
    bins: u32,
    mut pool: BuildPool,
    slots: usize,
) -> (Vec<Node>, Vec<Index>) {
    let n = root.tri_count;
    let BuildOptions {
        method,
        threads,
        keep_splitting,
    } = options;
    if method == BuildMethod::Binned {
        assert!(
            (2..=i32::MAX as u32).contains(&bins),
            "invalid scalar SAH bin count"
        );
    }
    // PrepareBuild can increase triCount. Only the final fragment count
    // determines UseThreads, irrespective of the reserved split budget.
    if let Some(ctx) = pool.context {
        if pool.use_threads(fragments.len(), threads) {
            match method {
                BuildMethod::FullSweep => {
                    return super::sweep::scheduled(root, fragments, keep_splitting, costs, ctx)
                }
                BuildMethod::Binned => {
                    return super::binned_context::build(
                        root,
                        fragments,
                        keep_splitting,
                        costs,
                        bins,
                        ctx,
                        pool,
                    )
                }
                // BuildHPLOC and BuildQuick do not submit jobs.
                _ => {}
            }
        }
    }
    let workers = if pool.context.is_some() || n < 5000 || (threads == 0 && n < 50000) {
        1
    } else {
        crate::parallel::workers(threads)
    };
    let retained = pool.supplied.take();
    let (mut nodes, mut indices) = pool.buffers(slots);
    nodes.extend([root, Node::default()]);
    indices.extend(0..n);
    if method == BuildMethod::Hploc {
        if let Some(storage) = retained {
            let scratch = storage.hploc.take().expect("reserved H-PLOC workspace");
            scratch.build(&fragments, root, &mut indices, &mut nodes, workers);
            *storage.fragments.vector() = fragments;
        } else {
            super::hploc::build(fragments, root, &mut indices, &mut nodes, workers);
        }
        return (nodes, indices);
    } else if method == BuildMethod::FullSweep {
        super::sweep::build(
            &mut fragments,
            root,
            &mut indices,
            &mut nodes,
            keep_splitting,
            workers,
            costs,
        );
    } else {
        // Each worker clones the initially empty scratch buffer once. It is
        // allocated lazily only for nondefault bin counts and reused per node.
        let mut scratch = Vec::new();
        Builder {
            root,
            fragments: &fragments,
            split: move |node, root, frags: &[Node], ids: &mut [Index], _, _| {
                if bins == 8 {
                    sah::split::<true>(node, root, frags, ids, costs, bins, &mut scratch)
                } else {
                    sah::split::<false>(node, root, frags, ids, costs, bins, &mut scratch)
                }
            },
            sah: method == BuildMethod::Binned,
            force: keep_splitting,
        }
        .run(&mut nodes, 0, &mut indices, workers, 0, 0);
    }
    if let Some(storage) = retained {
        *storage.fragments.vector() = fragments;
    }
    (nodes, indices)
}

pub(super) struct Builder<'a, S> {
    pub(super) split: S,
    pub(super) root: Node,
    pub(super) fragments: &'a [Node],
    pub(super) force: bool,
    pub(super) sah: bool,
}

pub(super) fn longest_axis(n: Node) -> usize {
    super::math::max_dim(std::array::from_fn(|k| n.max[k] - n.min[k]))
}
pub(super) fn prepare_into(geometry: Geometry<'_>, fragments: &mut Vec<Node>) -> Node {
    let count = geometry.count();
    assert!(count > 0 && count <= Index::MAX as usize / 3);
    let n = count as Index;
    let mut root = Node {
        tri_count: n,
        ..Node::empty()
    };
    fragments.clear();
    fragments.extend((0..n).map(|id| {
        let f = geometry.fragment(id);
        root.grow(f.min, f.max);
        f
    }));
    root
}
pub(super) fn forced(fragments: &[Node], node: Node, ids: &mut [Index]) -> (Node, Node, Index) {
    let k = longest_axis(node);
    let mid = node.min[k] + node.max[k];
    let candidate = partition::forced_partition_ids(ids, |id| {
        let f = fragments[id as usize];
        f.min[k] + f.max[k] < mid
    });
    let left = partition::forced_cut(ids.len(), candidate);
    let bounds = |span: &[Index]| {
        let mut n = Node::empty();
        for &id in span {
            let f = fragments[id as usize];
            n.grow(f.min, f.max)
        }
        n
    };
    (
        bounds(&ids[..left]),
        bounds(&ids[left..]),
        node.left_first + left as Index,
    )
}

impl<S> Builder<'_, S>
where
    S: FnMut(Node, Node, &[Node], &mut [Index], u32, usize) -> Option<(Node, Node, Index)>
        + Clone
        + Sync,
{
    pub(super) fn run(
        &self,
        nodes: &mut Vec<Node>,
        start: usize,
        indices: &mut [Index],
        workers: usize,
        deferred: usize,
        depth: u32,
    ) {
        let mut split_node = self.split.clone();
        // The SIMD slice count uses tree depth, independent of how many
        // siblings remain on this worker's stack.
        let mut tasks = vec![(start, depth)];
        let base = nodes[start].left_first;
        while let Some((i, depth)) = tasks.pop() {
            let node = nodes[i];
            let first = node.left_first;
            let end = first + node.tri_count;
            let (mut left, mut right, src) = if self.sah {
                let split = split_node(
                    node,
                    self.root,
                    self.fragments,
                    &mut indices[(first - base) as usize..(end - base) as usize],
                    depth,
                    workers,
                );
                if let Some(plan) = split {
                    plan
                } else if self.force && node.tri_count > 1 {
                    forced(
                        self.fragments,
                        node,
                        &mut indices[(first - base) as usize..(end - base) as usize],
                    )
                } else {
                    continue;
                }
            } else {
                let [x, y, z]: Vec3 = std::array::from_fn(|k| node.max[k] - node.min[k]);
                // Even a y/z tie falls back to x in BuildQuick.
                let axis = if y > x && y > z {
                    1
                } else if z > x && z > y {
                    2
                } else {
                    0
                };
                let split = node.min[axis] + [x, y, z][axis] * 0.5;
                let (mut left, mut right) = (Node::empty(), Node::empty());
                let ids = &mut indices[(first - base) as usize..(end - base) as usize];
                let cut = partition::partition_ids(ids, |id| {
                    let f = self.fragments[id as usize];
                    let to_left = (f.min[axis] + f.max[axis]) * 0.5 < split;
                    if to_left {
                        left.grow(f.min, f.max);
                    } else {
                        right.grow(f.min, f.max);
                    }
                    to_left
                });
                let src = first + cut as Index;
                if self.force && node.tri_count > 1 && (src == first || src == end) {
                    forced(
                        self.fragments,
                        node,
                        &mut indices[(first - base) as usize..(end - base) as usize],
                    )
                } else {
                    (left, right, src)
                }
            };
            // Failed partitions still change the primitive order.
            let Some((l, r)) = partition::split_counts(first as u64, src as u64, end as u64) else {
                continue;
            };
            if deferred + tasks.len() == 128 {
                continue;
            }
            left.left_first = first;
            left.tri_count = l as Index;
            right.left_first = src;
            right.tri_count = r as Index;
            let child = nodes.len();
            nodes[i].left_first = child as Index;
            nodes[i].tri_count = 0;
            nodes.extend([left, right]);
            // Build disjoint primitive spans concurrently. A right subtree
            // uses private node numbers until the exact left size is known.
            // Rebase only branch links. Leaf offsets already use global IDs.
            if workers > 1 && i == start && node.tri_count >= 5000 {
                let (a, b) = indices.split_at_mut(l as usize);
                let (left_workers, right_workers) = partition::worker_split(workers);
                std::thread::scope(|scope| {
                    let task = scope.spawn(move || {
                        let mut part = vec![right];
                        self.run(&mut part, 0, b, right_workers, deferred, depth + 1);
                        part
                    });
                    self.run(nodes, child, a, left_workers, deferred + 1, depth + 1);
                    merge_subtree(nodes, child + 1, task.join().unwrap());
                });
                return;
            }
            if node.tri_count > 2 {
                tasks.extend([(child + 1, depth + 1), (child, depth + 1)]);
            }
        }
    }
}

// The private root replaces its reserved slot. Its descendants follow the
// first subtree in exactly the order of the serial depth-first traversal.
pub(super) fn merge_subtree(nodes: &mut Vec<Node>, slot: usize, mut part: Vec<Node>) {
    let length = part.len();
    for n in &mut part {
        if !n.is_leaf() {
            n.left_first =
                partition::child_offset(nodes.len(), n.left_first as usize, length) as Index;
        }
    }
    nodes[slot] = part[0];
    nodes.extend_from_slice(&part[1..]);
}

#[test]
fn unordered_y_keeps_second_axis() {
    let n = Node {
        max: [4., Float::NAN, 5.],
        ..Node::default()
    };
    assert_eq!(longest_axis(n), 1);
}
