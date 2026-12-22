// The C++ pool assigns physical sibling pairs at the instant of a split.
// Keep that allocation order even when a caller defers all jobs until the
// root barrier. Geometry stays borrowed on the host, jobs own their spans.
use super::geometry::Geometry;
use super::{BoundsBvh, Bvh, Index, Node, Triangle};
use crate::{spawn_rules, BuildMethod, BuildOptions, BvhContext, SahCosts};
use std::ops::Range;
use std::sync::{
    atomic::{AtomicUsize, Ordering::Relaxed},
    Arc, Mutex,
};

pub(super) trait Work: Send + Sized + 'static {
    const SMALL_FIRST: bool = false;
    fn split(&mut self, node: &mut Node, range: Range<usize>) -> Option<[Node; 2]>;
    fn split_off(&mut self, cut: usize) -> Self;
    fn into_ids(self) -> Vec<Index>;
}

struct Output {
    nodes: Vec<Node>,
    ids: Vec<Index>,
}

struct Group {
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
    let n = root.tri_count as usize;
    let group = Arc::new(Group {
        ctx,
        next: AtomicUsize::new(2),
        output: Mutex::new(Output {
            nodes: vec![Node::default(); 2 * n],
            ids: vec![0; n],
        }),
        pending: AtomicUsize::new(1),
    });
    group.task(work, 0, root, 0);
    ctx.barrier();
    let group = Arc::into_inner(group).expect("barrier returned with outstanding jobs");
    assert_eq!(
        group.pending.into_inner(),
        0,
        "scheduler dropped a build job"
    );
    let mut out = group.output.into_inner().unwrap();
    out.nodes.truncate(group.next.into_inner());
    (out.nodes, out.ids)
}

impl Group {
    fn task<W: Work>(self: &Arc<Self>, mut work: W, slot: usize, root: Node, depth: u32) {
        let mut stack = vec![(slot, root)];
        let mut base = root.left_first as usize;
        let mut completed = Vec::new();
        while let Some((slot, mut node)) = stack.pop() {
            let start = node.left_first as usize - base;
            let range = start..start + node.tri_count as usize;
            if let Some([left, right]) = work.split(&mut node, range) {
                // The partition has already permuted IDs when the upstream
                // fixed-size deferred stack refuses a further child pair.
                if stack.len() == 128 {
                    completed.push((slot, node));
                    continue;
                }
                let pair = self.next.fetch_add(2, Relaxed);
                node.left_first = pair as Index;
                node.tri_count = 0;
                let l = left.tri_count as usize;
                let r = right.tri_count as usize;
                let mut a = (pair, left);
                let mut b = (pair + 1, right);
                if let Some(spawn_left) = spawn_rules::spawn_left(l, r, depth) {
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
                        .spawn(move || child.task(submitted, b.0, b.1, depth + 1));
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
        out.ids[base..base + ids.len()].copy_from_slice(&ids);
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
        Self::scheduled(
            Geometry::Soup(mesh),
            BuildOptions {
                method: BuildMethod::FullSweep,
                keep_splitting: force,
                threads: 1,
            },
            costs,
            8,
            enabled,
            ctx,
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
        assert!(
            (2..=i32::MAX as u32).contains(&bins),
            "invalid scalar SAH bin count"
        );
        Self::scheduled(
            Geometry::Soup(mesh),
            BuildOptions {
                method: BuildMethod::Binned,
                keep_splitting: force,
                threads: 1,
            },
            costs,
            bins,
            enabled,
            ctx,
        )
    }

    fn scheduled(
        geometry: Geometry<'a>,
        options: BuildOptions,
        costs: SahCosts,
        bins: u32,
        enabled: bool,
        ctx: &BvhContext<'static>,
    ) -> Self {
        let n = geometry.count();
        if !spawn_rules::threaded(n, enabled, ctx.spawn.is_some(), ctx.barrier.is_some()) {
            return Self::build_weighted(geometry, options, costs, bins);
        }
        let (root, fragments) = super::tree::prepare(geometry);
        let force = options.keep_splitting;
        let (nodes, indices) = if options.method == BuildMethod::FullSweep {
            super::sweep::scheduled(root, fragments, force, costs, *ctx)
        } else {
            super::binned_context::build(root, fragments, force, costs, bins, *ctx)
        };
        BoundsBvh {
            nodes,
            indices,
            costs,
            leaf_limit: Index::from(force),
        }
        .attach(geometry)
    }
}
