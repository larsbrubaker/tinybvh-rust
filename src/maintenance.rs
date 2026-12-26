use super::{Bvh, Float, Index, Node};
use crate::MaintenanceSlicing;
#[path = "compact.rs"]
pub(crate) mod compact;
pub(super) use compact::frontier;
#[path = "fit.rs"]
mod fit;

impl Bvh<'_> {
    pub(super) fn ensure_ordered(&mut self, threads: usize, ctx: Option<&crate::BvhContext<'_>>) {
        if !self.ordered {
            match ctx {
                Some(ctx) => self.compact_with_context(threads != 1, ctx),
                None => self.compact_with_threads(threads),
            }
        }
    }

    /// Divide oversized leaves into balanced groups of at most limit primitives.
    pub fn split_leaves(&mut self, limit: Index) {
        assert_ne!(limit, 0);
        if !self.ordered {
            self.compact();
        }
        split_leaves(&mut self.nodes, &mut self.leaf_limit, limit);
    }
    // A presplit post-pass can leave gaps between adjacent leaves. Collapsing
    // their ranges by count is only valid after removing those gaps.
    fn needs_compact(&self) -> bool {
        !self.ordered || (self.spatial && self.primitive_count() as usize != self.indices.len())
    }

    fn prepare_collapse(&mut self, threads: usize) {
        if self.needs_compact() {
            self.compact_with_threads(threads);
        }
    }

    /// Collapse subtrees that fit the limit, then split off full groups from
    /// large leaves. As in FitLeafs, collapsed descendants remain in storage.
    pub fn fit_leaves(&mut self, limit: Index) {
        self.fit_leaves_with_threads(limit, 0);
    }
    /// Fit leaves with a native worker limit. The output retains the
    /// original node numbering and appends split pairs in source order.
    pub fn fit_leaves_with_threads(&mut self, limit: Index, threads: usize) {
        self.fit_leaves_with_slicing(limit, MaintenanceSlicing::default(), threads, None);
    }

    /// Fit leaves with TinyBVH's slice counts and a caller-supplied scheduler.
    /// Disabled threading or a missing loop runs the operation serially.
    pub fn fit_leaves_with_context(
        &mut self,
        limit: Index,
        enabled: bool,
        ctx: &crate::BvhContext<'_>,
    ) {
        self.fit_leaves_with_slicing(
            limit,
            MaintenanceSlicing::default(),
            usize::from(!enabled),
            Some(ctx),
        );
    }

    /// Apply FitLeafs with custom conversion and pending-list limits.
    /// One thread disables scheduling. Otherwise a supplied context owns
    /// the loop, or the native pool uses the thread limit (zero for automatic).
    pub fn fit_leaves_with_slicing(
        &mut self,
        limit: Index,
        slicing: MaintenanceSlicing,
        threads: usize,
        ctx: Option<&crate::BvhContext<'_>>,
    ) {
        assert_ne!(limit, 0);
        if self.needs_compact() {
            self.compact_with_slicing(slicing, threads, ctx);
        }
        fit::run(&mut self.nodes, limit, slicing, threads, ctx);
        self.leaf_limit = limit;
    }

    /// Merge subtrees when the unsplit SAH cost is no greater, up to limit.
    pub fn merge_leaves(&mut self, limit: Index) {
        self.prepare_collapse(0);
        merge_leaves(&mut self.nodes, &mut self.indices, self.costs, limit);
        self.leaf_limit = 0;
    }
    /// Rewrite reachable sibling pairs and leaf primitive spans in depth-first order.
    /// TinyBVH leaves storage unchanged when the root alone is a leaf.
    pub fn compact(&mut self) {
        self.compact_with_threads(0);
    }
    /// Compact with a native worker limit. One uses a single walk, zero
    /// selects available CPUs. All worker counts produce the same order.
    pub fn compact_with_threads(&mut self, threads: usize) {
        self.compact_with_slicing(MaintenanceSlicing::default(), threads, None);
    }

    /// Compact using the supplied parallel loop for both subtree passes.
    /// Disabled threading or a missing loop uses a serial walk.
    pub fn compact_with_context(&mut self, enabled: bool, ctx: &crate::BvhContext<'_>) {
        self.compact_with_slicing(
            MaintenanceSlicing::default(),
            usize::from(!enabled),
            Some(ctx),
        );
    }

    /// Compact with the conversion limits and worker selection described
    /// by [Self::fit_leaves_with_slicing].
    pub fn compact_with_slicing(
        &mut self,
        slicing: MaintenanceSlicing,
        threads: usize,
        ctx: Option<&crate::BvhContext<'_>>,
    ) {
        if !self.nodes[0].is_leaf() {
            reorder(&mut self.nodes, &mut self.indices, slicing, threads, ctx);
        }
        self.ordered = true;
    }
}

impl super::BoundsBvh {
    /// Split large leaves into balanced groups. Children inherit the parent
    /// bounds because BuildAABB does not retain the input boxes.
    pub fn split_leaves(&mut self, limit: Index) {
        assert_ne!(limit, 0);
        split_leaves(&mut self.nodes, &mut self.leaf_limit, limit);
    }

    /// Collapse fitting subtrees and split oversized leaves into full groups.
    pub fn fit_leaves(&mut self, limit: Index) {
        self.fit_leaves_with_threads(limit, 0);
    }

    /// Fit leaves in source order. Zero selects the available native workers.
    pub fn fit_leaves_with_threads(&mut self, limit: Index, threads: usize) {
        self.fit_leaves_with_slicing(limit, MaintenanceSlicing::default(), threads, None);
    }

    /// Fit leaves with TinyBVH's slice counts and a caller-supplied scheduler.
    /// Disabled threading or a missing loop runs the operation serially.
    pub fn fit_leaves_with_context(
        &mut self,
        limit: Index,
        enabled: bool,
        ctx: &crate::BvhContext<'_>,
    ) {
        self.fit_leaves_with_slicing(
            limit,
            MaintenanceSlicing::default(),
            usize::from(!enabled),
            Some(ctx),
        );
    }

    /// Apply FitLeafs with custom conversion and pending-list limits.
    /// One thread disables scheduling. Otherwise a supplied context owns
    /// the loop, or the native pool uses the thread limit (zero for automatic).
    pub fn fit_leaves_with_slicing(
        &mut self,
        limit: Index,
        slicing: MaintenanceSlicing,
        threads: usize,
        ctx: Option<&crate::BvhContext<'_>>,
    ) {
        assert_ne!(limit, 0);
        fit::run(&mut self.nodes, limit, slicing, threads, ctx);
        self.leaf_limit = limit;
    }

    /// Merge subtrees up to the given size when their SAH cost does not increase.
    pub fn merge_leaves(&mut self, limit: Index) {
        merge_leaves(&mut self.nodes, &mut self.indices, self.costs, limit);
        self.leaf_limit = 0;
    }

    /// Reorder reachable pairs and primitive IDs in depth-first order.
    /// A root leaf keeps its original storage, including detached children.
    pub fn compact(&mut self) {
        self.compact_with_threads(0);
    }

    /// Compact using at most the requested workers. Zero selects available CPUs.
    pub fn compact_with_threads(&mut self, threads: usize) {
        self.compact_with_slicing(MaintenanceSlicing::default(), threads, None);
    }

    /// Compact using the supplied parallel loop for both subtree passes.
    /// Disabled threading or a missing loop uses a serial walk.
    pub fn compact_with_context(&mut self, enabled: bool, ctx: &crate::BvhContext<'_>) {
        self.compact_with_slicing(
            MaintenanceSlicing::default(),
            usize::from(!enabled),
            Some(ctx),
        );
    }

    /// Compact with the conversion limits and worker selection described
    /// by [Self::fit_leaves_with_slicing].
    pub fn compact_with_slicing(
        &mut self,
        slicing: MaintenanceSlicing,
        threads: usize,
        ctx: Option<&crate::BvhContext<'_>>,
    ) {
        if !self.nodes[0].is_leaf() {
            reorder(&mut self.nodes, &mut self.indices, slicing, threads, ctx);
        }
    }
}

pub(super) fn split_at(nodes: &mut Vec<Node>, i: usize, count: Index) {
    let leaf = nodes[i];
    let child = nodes.len();
    debug_assert!(count > 0 && count < leaf.tri_count);
    nodes[i].left_first = Index::try_from(child).expect("node index overflow");
    nodes[i].tri_count = 0;
    // Children deliberately inherit both bounds until the next refit.
    let (start, remaining) =
        crate::partition::right_span(leaf.left_first as u64, leaf.tri_count as u64, count as u64);
    nodes.extend([
        Node {
            tri_count: count,
            ..leaf
        },
        Node {
            left_first: start as Index,
            tri_count: remaining as Index,
            ..leaf
        },
    ]);
}

fn split_leaves(nodes: &mut Vec<Node>, leaf_limit: &mut Index, limit: Index) {
    if *leaf_limit != 0 && *leaf_limit <= limit {
        return;
    }
    *leaf_limit = limit;
    let mut reachable = vec![0; nodes.len()];
    assert!(split_into(nodes, limit, &mut reachable, usize::MAX));
}

// A supplied pool must never be reallocated, even when a cache has
// insufficient spare slots for the children of oversized leaves.
pub(super) fn split_into(
    nodes: &mut Vec<Node>,
    limit: Index,
    reachable: &mut [u8],
    slots: usize,
) -> bool {
    let original = nodes.len();
    reachable[0] = 1;
    let mut i = 0;
    while i < nodes.len() {
        if i >= original || reachable[i] != 0 {
            let n = nodes[i];
            if !n.is_leaf() {
                let child = n.left_first as usize;
                if child < original {
                    reachable[child..child + 2].fill(1);
                }
            } else if n.tri_count > limit {
                if slots.saturating_sub(nodes.len()) < 2 {
                    return false;
                }
                let left = crate::partition::balanced_cut(n.tri_count as u64, limit as u64);
                split_at(nodes, i, left as Index);
            }
        }
        i += 1;
    }
    true
}

fn subtree_counts(nodes: &[Node]) -> Vec<Index> {
    let mut counts = vec![0; nodes.len()];
    for (i, n) in nodes.iter().enumerate().rev() {
        if i == 1 {
            continue;
        }
        let first = n.left_first as usize;
        counts[i] = if n.is_leaf() {
            n.tri_count
        } else {
            counts[first] + counts[first + 1]
        };
    }
    counts
}

fn merge_leaves(
    nodes: &mut Vec<Node>,
    indices: &mut Vec<Index>,
    costs: crate::SahCosts,
    limit: Index,
) {
    let counts = subtree_counts(nodes);
    let mut work = vec![0];
    while let Some(i) = work.pop() {
        let node = nodes[i];
        if node.is_leaf() {
            continue;
        }
        let child = node.left_first as usize;
        let weighted = |j: usize| nodes[j].surface_area() * counts[j] as Float;
        if counts[i] <= limit
            && super::sah::prefer_merge(
                costs,
                node.surface_area(),
                counts[i],
                weighted(child),
                weighted(child + 1),
            )
        {
            let mut first = child;
            while !nodes[first].is_leaf() {
                first = nodes[first].left_first as usize;
            }
            nodes[i].left_first = nodes[first].left_first;
            nodes[i].tri_count = counts[i];
        } else {
            work.extend([child + 1, child]);
        }
    }
    reorder(nodes, indices, MaintenanceSlicing::default(), 0, None);
}

fn reorder(
    source: &mut Vec<Node>,
    indices: &mut Vec<Index>,
    slicing: MaintenanceSlicing,
    threads: usize,
    ctx: Option<&crate::BvhContext<'_>>,
) {
    reorder_into(
        source,
        indices,
        slicing,
        threads,
        ctx,
        &mut compact::Buffers::default(),
    );
}
pub(super) fn reorder_into(
    source: &mut Vec<Node>,
    indices: &mut Vec<Index>,
    slicing: MaintenanceSlicing,
    threads: usize,
    ctx: Option<&crate::BvhContext<'_>>,
    buffers: &mut compact::Buffers,
) {
    let enabled = threads != 1 && ctx.is_none_or(|c| c.parallel_for.is_some());
    let tasks = slicing.count(source.len(), enabled);
    if tasks > 1 && !source[0].is_leaf() {
        let workers = if ctx.is_some() {
            1
        } else {
            crate::parallel::workers(threads).min(tasks)
        };
        if (ctx.is_some() || workers > 1)
            && compact::parallel(source, indices, buffers, tasks, workers, ctx)
        {
            return;
        }
    }
    let mut nodes = std::mem::take(&mut buffers.nodes);
    nodes.reserve_exact(source.len());
    nodes.extend_from_slice(&source[..2]);
    let mut ids = std::mem::take(&mut buffers.ids);
    ids.reserve_exact(indices.len());
    let mut stack = vec![0usize];
    while let Some(i) = stack.pop() {
        let n = nodes[i];
        let first = n.left_first as usize;
        if n.is_leaf() {
            nodes[i].left_first = ids.len() as Index;
            ids.extend_from_slice(&indices[first..first + n.tri_count as usize]);
        } else {
            let dest = nodes.len();
            nodes[i].left_first = dest as Index;
            nodes.extend_from_slice(&source[first..first + 2]);
            stack.extend([dest + 1, dest]);
        }
    }
    buffers.nodes = std::mem::replace(source, nodes);
    buffers.ids = std::mem::replace(indices, ids);
}

#[test]
fn split_respects_supplied_slot_count_even_with_spare_capacity() {
    let mut nodes = Vec::with_capacity(16);
    nodes.extend([
        Node {
            tri_count: 9,
            ..Node::default()
        },
        Node::default(),
    ]);
    let ptr = nodes.as_ptr();
    // Two more children fit, only one slot remains for the next pair.
    assert!(!split_into(&mut nodes, 4, &mut [0; 2], 5));
    assert_eq!(nodes.len(), 4);
    assert_eq!((nodes[2].tri_count, nodes[3].tri_count), (4, 5));
    assert!(split_into(&mut nodes, 4, &mut [0; 4], 6));
    assert_eq!(nodes.len(), 6);
    assert_eq!((nodes[4].tri_count, nodes[5].tri_count), (4, 1));
    assert_eq!(nodes.as_ptr(), ptr);
}
