// The C++ pool assigns physical sibling pairs at the instant of a split.
// Keep that allocation order even when a caller defers all jobs until the
// root barrier. Geometry stays borrowed on the host, jobs own their spans.
use super::geometry::{Faces, Geometry, Storage};
use super::tree::BuildPool;
use super::{BoundsBvh, Bvh, Index, Node, Triangle};
use super::{CustomGeometry, Instance, Vec3, VertexSlice};
use crate::BuildSettings;
use crate::{spawn_rules, BuildMethod, BuildOptions, BvhContext, SahCosts};
use std::ops::Range;
use std::sync::{
    atomic::{AtomicUsize, Ordering::Relaxed},
    Arc, Mutex,
};

pub(super) trait Work: Send + Sized + 'static {
    const SMALL_FIRST: bool = false;
    // Scalar builders count submitted ancestors. SIMD also advances depth
    // for the child retained by this job and for each deferred sibling.
    const LOCAL_DEPTH: bool = false;
    fn split(&mut self, node: &mut Node, range: Range<usize>, depth: u32) -> Option<[Node; 2]>;
    fn split_off(&mut self, cut: usize) -> Self;
    fn into_ids(self) -> Vec<Index>;
}

struct Output {
    nodes: Vec<Node>,
    ids: Vec<Index>,
}

pub(super) type Counter = crate::c_api::allocation::Storage<AtomicUsize>;

pub(super) struct Group {
    counter: Option<Counter>,
    ctx: BvhContext<'static>,
    next: AtomicUsize,
    output: Mutex<Output>,
    pending: AtomicUsize,
}

pub(super) fn run(
    root: Node,
    work: impl Work,
    ctx: BvhContext<'static>,
) -> (Vec<Node>, Vec<Index>) {
    run_into(root, work, ctx, (Vec::new(), Vec::new()))
}

pub(super) fn run_into(
    root: Node,
    work: impl Work,
    ctx: BvhContext<'static>,
    buffers: (Vec<Node>, Vec<Index>),
) -> (Vec<Node>, Vec<Index>) {
    run_counted(root, work, ctx, buffers, None)
}

pub(super) fn run_counted(
    root: Node,
    work: impl Work,
    ctx: BvhContext<'static>,
    buffers: (Vec<Node>, Vec<Index>),
    counter: Option<Counter>,
) -> (Vec<Node>, Vec<Index>) {
    let group = start_counted(root, work, ctx, buffers, counter);
    ctx.barrier();
    group.finish()
}

pub(super) fn start_counted(
    root: Node,
    work: impl Work,
    ctx: BvhContext<'static>,
    (mut nodes, mut ids): (Vec<Node>, Vec<Index>),
    counter: Option<Counter>,
) -> Arc<Group> {
    let n = root.tri_count as usize;
    nodes.resize(2 * n, Node::default());
    ids.resize(n, 0);
    let mut group = Group::new(ctx, nodes, ids, 2, 1);
    group.set_counter(counter, 2);
    group.task::<_, true>(work, 0, root, 0);
    group
}

impl Group {
    pub(super) fn new(
        ctx: BvhContext<'static>,
        nodes: Vec<Node>,
        ids: Vec<Index>,
        first_pair: usize,
        roots: usize,
    ) -> Arc<Self> {
        Arc::new(Self {
            ctx,
            counter: None,
            next: AtomicUsize::new(first_pair),
            output: Mutex::new(Output { nodes, ids }),
            pending: AtomicUsize::new(roots),
        })
    }
    pub(super) fn set_counter(self: &mut Arc<Self>, counter: Option<Counter>, first: usize) {
        if let Some(c) = &counter {
            c.store(first, Relaxed);
        }
        Arc::get_mut(self).unwrap().counter = counter;
    }
    pub(super) fn finish(self: Arc<Self>) -> (Vec<Node>, Vec<Index>) {
        self.finish_retaining(&mut None)
    }
    pub(super) fn finish_retaining(
        self: Arc<Self>,
        retained: &mut Option<Counter>,
    ) -> (Vec<Node>, Vec<Index>) {
        let group = Arc::into_inner(self).expect("barrier returned with outstanding jobs");
        assert_eq!(
            group.pending.into_inner(),
            0,
            "scheduler dropped a build job"
        );
        let used = group
            .counter
            .as_deref()
            .unwrap_or(&group.next)
            .load(Relaxed);
        let mut out = group.output.into_inner().unwrap();
        out.nodes.truncate(used);
        *retained = group.counter;
        (out.nodes, out.ids)
    }

    pub(super) fn task<W: Work, const ALLOW: bool>(
        self: &Arc<Self>,
        mut work: W,
        slot: usize,
        root: Node,
        depth: u32,
    ) {
        let mut stack = vec![(slot, root, depth)];
        let mut base = root.left_first as usize;
        let mut completed = Vec::new();
        while let Some((slot, mut node, depth)) = stack.pop() {
            let start = node.left_first as usize - base;
            let range = start..start + node.tri_count as usize;
            if let Some([left, right]) = work.split(&mut node, range, depth) {
                // The partition has already permuted IDs when the upstream
                // fixed-size deferred stack refuses a further child pair.
                if stack.len() == 128 {
                    completed.push((slot, node));
                    continue;
                }
                let pair = self
                    .counter
                    .as_deref()
                    .unwrap_or(&self.next)
                    .fetch_add(2, Relaxed);
                node.left_first = pair as Index;
                node.tri_count = 0;
                let l = left.tri_count as usize;
                let r = right.tri_count as usize;
                let next_depth = depth + u32::from(W::LOCAL_DEPTH);
                let mut a = (pair, left, next_depth);
                let mut b = (pair + 1, right, next_depth);
                if let Some(spawn_left) = spawn_rules::spawn_left(l, r, depth).filter(|_| ALLOW) {
                    // A local deferred sibling means both children were already
                    // below threshold or depth-limited. Neither can spawn again.
                    debug_assert!(stack.is_empty() && start == 0);
                    let mut submitted = work.split_off(l);
                    if spawn_left {
                        std::mem::swap(&mut submitted, &mut work);
                        std::mem::swap(&mut a, &mut b);
                    }
                    base = a.1.left_first as usize;
                    self.pending.fetch_add(1, Relaxed);
                    let child = Arc::clone(self);
                    self.ctx
                        .spawn(move || child.task::<_, true>(submitted, b.0, b.1, depth + 1));
                } else {
                    if W::SMALL_FIRST && l > r {
                        std::mem::swap(&mut a, &mut b);
                    }
                    stack.push(b);
                }
                stack.push(a);
            }
            completed.push((slot, node));
        }
        // Publish once per task. No locks are held by the split or scheduler.
        let ids = work.into_ids();
        let mut out = self.output.lock().unwrap();
        spawn_rules::publish(&mut out.ids, base, &ids);
        for (slot, node) in completed {
            out.nodes[slot] = node;
        }
        self.pending.fetch_sub(1, Relaxed);
    }
}

impl<'a> Bvh<'a> {
    /// Build with full-sweep SAH and the upstream scheduler thresholds.
    /// Owned jobs can submit descendants, so the callbacks must be static.
    /// The triangle slice remains borrowed only by the host and result.
    pub fn build_full_sweep_with_context(
        mesh: &'a [Triangle],
        force: bool,
        costs: SahCosts,
        enabled: bool,
        ctx: &BvhContext<'static>,
    ) -> Self {
        Self::scalar_options(
            Geometry::Soup(mesh),
            BuildOptions {
                method: BuildMethod::FullSweep,
                keep_splitting: force,
                threads: usize::from(!enabled),
            },
            costs,
            8,
            BuildPool::scheduled(ctx),
        )
    }

    /// Build with scalar binned SAH and the upstream scheduler thresholds.
    /// The root barrier must complete all submitted jobs and their descendants.
    pub fn build_binned_with_context(
        mesh: &'a [Triangle],
        force: bool,
        costs: SahCosts,
        bins: u32,
        enabled: bool,
        ctx: &BvhContext<'static>,
    ) -> Self {
        Self::scalar_options(
            Geometry::Soup(mesh),
            BuildOptions {
                method: BuildMethod::Binned,
                keep_splitting: force,
                threads: usize::from(!enabled),
            },
            costs,
            bins,
            BuildPool::scheduled(ctx),
        )
    }

    /// Use the scalar Build dispatcher with caller scheduling for binned,
    /// full-sweep and spatial subdivision. Set threads to one for serial
    /// execution. Spatial builds copy the triangle positions for owned jobs.
    /// Final compaction and post-optimization use the loop hook independently
    /// of the threshold for submitting subtrees.
    pub fn build_scalar_with_context(
        mesh: &'a [Triangle],
        settings: BuildSettings,
        ctx: &BvhContext<'static>,
    ) -> Self {
        Self::scalar_in(Geometry::Soup(mesh), settings, ctx)
    }

    /// Like [Self::build_scalar_with_context] with shared vertices.
    pub fn build_scalar_indexed_with_context(
        vertices: &'a [Vec3],
        faces: &'a [[Index; 3]],
        settings: BuildSettings,
        ctx: &BvhContext<'static>,
    ) -> Self {
        Self::scalar_in(Geometry::Indexed(vertices, faces), settings, ctx)
    }

    /// Like [Self::build_scalar_with_context] with interleaved vertex records.
    pub fn build_scalar_strided_with_context(
        vertices: VertexSlice<'a>,
        faces: Option<&'a [[Index; 3]]>,
        settings: BuildSettings,
        ctx: &BvhContext<'static>,
    ) -> Self {
        Self::scalar_in(
            Geometry::Strided(vertices, faces.map(Faces::Native)),
            settings,
            ctx,
        )
    }

    fn scalar_in(g: Geometry<'a>, mut settings: BuildSettings, ctx: &BvhContext<'static>) -> Self {
        settings.simd = None;
        Self::configured_with_pool(g, settings, BuildPool::scheduled(ctx))
    }

    /// Scheduled BuildHQ with per-build preparation and binning limits.
    /// Pass [BvhContext::default] for the built-in pool. Explicit BuildHQ
    /// selects spatial subdivision even if other build flags were set.
    pub fn build_hq_with_context(
        mesh: &'a [Triangle],
        settings: BuildSettings,
        slicing: crate::HqSlicing,
        ctx: &BvhContext<'static>,
    ) -> Self {
        Self::scheduled_hq(Geometry::Soup(mesh), settings, slicing, ctx)
    }

    /// Scheduled [Self::build_hq_with_context] with shared vertices.
    pub fn build_hq_indexed_with_context(
        vertices: &'a [Vec3],
        faces: &'a [[Index; 3]],
        settings: BuildSettings,
        slicing: crate::HqSlicing,
        ctx: &BvhContext<'static>,
    ) -> Self {
        Self::scheduled_hq(Geometry::Indexed(vertices, faces), settings, slicing, ctx)
    }

    /// Scheduled [Self::build_hq_with_context] with interleaved vertex records.
    pub fn build_hq_strided_with_context(
        vertices: VertexSlice<'a>,
        faces: Option<&'a [[Index; 3]]>,
        settings: BuildSettings,
        slicing: crate::HqSlicing,
        ctx: &BvhContext<'static>,
    ) -> Self {
        Self::scheduled_hq(
            Geometry::Strided(vertices, faces.map(Faces::Native)),
            settings,
            slicing,
            ctx,
        )
    }

    fn scheduled_hq(
        g: Geometry<'a>,
        mut settings: BuildSettings,
        slicing: crate::HqSlicing,
        ctx: &BvhContext<'static>,
    ) -> Self {
        settings.use_full_sweep = false;
        settings.use_hploc = false;
        settings.use_spatial_splits = true;
        settings.binned_bvh = true;
        let mut pool = BuildPool::scheduled(ctx);
        pool.hq_slicing = slicing;
        Self::configured_with_pool(g, settings, pool)
    }

    /// BuildAABB uses the scalar binned builder regardless of triangle flags.
    pub fn build_aabb_with_context(
        boxes: &[[Vec3; 2]],
        settings: BuildSettings,
        ctx: &BvhContext<'static>,
    ) -> BoundsBvh {
        Self::aabb_in(boxes, settings, BuildPool::scheduled(ctx))
    }

    /// Read custom bounds on the caller in primitive order, then schedule
    /// scalar binned subdivision without moving the callback into a worker.
    pub fn build_custom_with_context(
        primitives: &'a dyn CustomGeometry,
        settings: BuildSettings,
        ctx: &BvhContext<'static>,
    ) -> Self {
        Self::bounds_in(
            Geometry::Custom(Some(primitives), primitives.primitive_count()),
            settings,
            ctx,
        )
    }

    /// Schedule TLAS construction over borrowed, precomputed placements.
    pub fn build_instances_with_context(
        instances: &'a [Instance<'a>],
        settings: BuildSettings,
        ctx: &BvhContext<'static>,
    ) -> Self {
        Self::bounds_in(Geometry::Instances(instances), settings, ctx)
    }

    /// Schedule TLAS construction while retaining ownership of the placements.
    pub fn build_owned_instances_with_context(
        instances: Vec<Instance<'a>>,
        settings: BuildSettings,
        ctx: &BvhContext<'static>,
    ) -> Self {
        Self::bounds_in(Storage::Instances(instances.into()), settings, ctx)
    }

    fn bounds_in(
        source: impl Into<Storage<'a>>,
        settings: BuildSettings,
        ctx: &BvhContext<'static>,
    ) -> Self {
        Self::build_in(
            source,
            settings.bounds_options(),
            settings.costs,
            settings.bins,
            BuildPool::scheduled(ctx),
        )
    }
}
