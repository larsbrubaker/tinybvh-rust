// TinyBVH MBVH::ConvertFrom, following Ylitie et al. section 4.2.
use super::{Bvh, Float, Index, Node, Vec3, FAR};
#[path = "wide_decode.rs"]
mod decode;
#[path = "wide_refit.rs"]
mod refit;
#[path = "wide_schedule.rs"]
mod schedule;
#[path = "wide_supplied.rs"]
mod supplied;
pub use decode::WideDecode;
pub(crate) use supplied::SuppliedWide;

/// TinyBVH MBVH node. The supported widths are four and eight.
/// Only the first `child_count` child indices are active.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WideNode<const M: usize> {
    pub min: Vec3,
    pub first_tri: Index,
    pub max: Vec3,
    pub tri_count: Index,
    pub child: [Index; M],
    pub child_count: u32,
    /// Upstream reserves three words at both widths. Initialize them to zero.
    pub reserved: [u32; 3],
}
impl<const M: usize> WideNode<M> {
    pub(super) fn branch(n: Node) -> Self {
        Self {
            min: n.min,
            max: n.max,
            first_tri: 0,
            tri_count: 0,
            child: [0; M],
            child_count: 0,
            reserved: [0; 3],
        }
    }
    pub fn is_leaf(&self) -> bool {
        self.tri_count > 0
    }
    fn area(&self) -> Float {
        Node {
            min: self.min,
            max: self.max,
            ..Default::default()
        }
        .surface_area()
    }
}

/// Destination settings for MBVH::ConvertFrom. These are independent of
/// the binary tree's original build settings.
#[derive(Clone, Copy, Debug, Default)]
pub struct WideOptions<'a> {
    pub costs: crate::SahCosts,
    /// Maximum size for merged leaves. Zero disables merging.
    pub leaf_limit: Index,
    /// Optional per-node weights in place of surface areas.
    pub probabilities: Option<&'a [Float]>,
    /// Round primitive counts up to full groups of four during collapse.
    pub quads: bool,
    /// Zero selects available native workers. One selects serial conversion.
    pub threads: usize,
}

/// A breadth-first hierarchy. Leaf spans address the original BVH's primitive permutation.
#[derive(Debug)]
pub struct Mbvh<const M: usize> {
    costs: crate::SahCosts,
    nodes: Vec<WideNode<M>>,
    refittable: bool,
    over_aabbs: bool,
    indexed: bool,
    pub(super) opacity: Option<super::triangle::MapSnapshot>,
    primitive_count: usize,
}

#[derive(Clone, Copy)]
struct Plan<const M: usize> {
    costs: [Float; M],
    split: [u8; M],
    first: Index,
    count: Index,
    contiguous: bool,
    leaf: bool,
}
impl<const M: usize> Plan<M> {
    const EMPTY: Self = Self {
        costs: [0.; M],
        split: [0; M],
        first: 0,
        count: 0,
        contiguous: false,
        leaf: false,
    };
    #[inline(always)]
    fn collapse<const QUADS: bool>(
        node: Node,
        plans: &[Self],
        limit: Index,
        area: Float,
        costs: crate::SahCosts,
    ) -> Self {
        let intersection = costs.intersection as Float;
        let fixed = 0.8 * intersection;
        let leaf_cost = |n: Index| {
            let prims = if QUADS {
                crate::partition::quad_prims(n as u64) as Float
            } else {
                n as Float
            };
            area * (fixed + intersection * prims)
        };
        if node.is_leaf() {
            return Self {
                first: node.left_first,
                count: node.tri_count,
                contiguous: true,
                leaf: true,
                costs: [leaf_cost(node.tri_count); M],
                ..Self::EMPTY
            };
        }
        let i = node.left_first as usize;
        let (a, b) = (&plans[i], &plans[i + 1]);
        let first = a.first.min(b.first);
        let count = a.count + b.count;
        let contiguous = a.contiguous
            && b.contiguous
            && first + count == (a.first + a.count).max(b.first + b.count);
        let mut p = Self {
            first,
            count,
            contiguous,
            ..Self::EMPTY
        };
        // Fixed slot counts let the compiler unroll the triangular search.
        // Preserve the first minimum on cost ties.
        let mut distribute = |slots: usize| {
            let mut best = FAR;
            let mut split = 1;
            for k in 1..slots {
                let c = a.costs[k - 1] + b.costs[slots - k - 1];
                if c < best {
                    best = c;
                    split = k as u8;
                }
            }
            p.costs[slots - 1] = best;
            p.split[slots - 1] = split;
        };
        distribute(2);
        distribute(3);
        distribute(4);
        if M == 8 {
            distribute(5);
            distribute(6);
            distribute(7);
            distribute(8);
        }
        let branch = area * costs.traversal as Float + p.costs[M - 1];
        let leaf = if contiguous && count <= limit {
            leaf_cost(count)
        } else {
            FAR
        };
        p.leaf = leaf < branch;
        p.costs[0] = if p.leaf { leaf } else { branch };
        for i in 1..M {
            if p.costs[0] < p.costs[i] {
                p.costs[i] = p.costs[0];
                p.split[i] = 0;
            }
        }
        p
    }
}

impl<const M: usize> Mbvh<M> {
    /// Collapse a BVH2 cache with embedded geometry. Keep the returned
    /// binary tree alongside the wide nodes for leaf indices and vertices.
    pub fn load(bytes: &[u8]) -> std::io::Result<(Self, Bvh<'_>)> {
        Self::load_in(bytes, None).map_err(crate::packed_load::Error::into_io)
    }
    /// Load the binary source and use the supplied loop for compaction and
    /// collapse when threading was enabled in the saved build settings.
    pub fn load_with_context<'a>(
        bytes: &'a [u8],
        ctx: &crate::BvhContext<'_>,
    ) -> std::io::Result<(Self, Bvh<'a>)> {
        Self::load_in(bytes, Some(ctx)).map_err(crate::packed_load::Error::into_io)
    }
    fn load_in<'a>(
        bytes: &'a [u8],
        ctx: Option<&crate::BvhContext<'_>>,
    ) -> crate::packed_load::Result<(Self, Bvh<'a>)> {
        super::cache::require(matches!(M, 4 | 8))?;
        let mut tree = Bvh::load(bytes)?;
        let threads = tree.conversion_threads();
        tree.ensure_ordered(threads, ctx);
        let wide = Self::convert_using(
            &tree,
            WideOptions {
                threads,
                ..Default::default()
            },
            true,
            tree.memory_settings().1,
            None,
            ctx,
        )?;
        Ok((wide, tree))
    }
    /// Both widths use LAYOUT_MBVH (4). Static load reads a BVH2 cache.
    pub fn cache_header(&self) -> u32 {
        super::cache::HEADER + (3 << 24)
    }
    /// The source builder's flag, including spatial split restrictions.
    pub fn is_refittable(&self) -> bool {
        self.refittable
    }
    /// External conversion leaves the destination rebuildable in MBVH.
    pub fn is_rebuildable(&self) -> bool {
        true
    }
    /// Collapse emits reachable nodes only, including the extra singleton root.
    pub fn may_have_holes(&self) -> bool {
        false
    }
    /// Children follow their parents even when the borrowed source is unordered.
    pub fn has_ordered_nodes(&self) -> bool {
        true
    }
    pub fn is_over_aabbs(&self) -> bool {
        self.over_aabbs
    }
    pub fn is_over_indices(&self) -> bool {
        self.indexed
    }
    /// Reports the maps on this wide layout.
    pub fn has_opacity_micro_maps(&self) -> bool {
        self.opacity.is_some()
    }
    /// Replace this layout's maps independently of the source BVH2.
    /// The wide tree owns a snapshot. A resolution of zero clears it.
    pub fn set_opacity_micro_maps(&mut self, data: &[u32], resolution: u32) {
        self.opacity = super::triangle::Opacity::new(data, resolution, self.primitive_count)
            .map(super::triangle::Opacity::snapshot);
    }
    pub fn nodes(&self) -> &[WideNode<M>] {
        &self.nodes
    }
    /// Convert using the destination's cost model and optional per-node probabilities.
    pub fn from_bvh_configured(tree: &Bvh<'_>, options: WideOptions<'_>) -> Self {
        Self::from_bvh_with_pool(tree, options, true, true)
    }
    /// Convert using TinyBVH's destination pool policy. A compact conversion
    /// with `minimize_mem_use` counts exactly the output nodes. Otherwise
    /// reserve the source's used (compact) or allocated (noncompact) node
    /// count plus two. Neither flag changes the emitted nodes.
    ///
    /// Noncompact conversion uses the retained binary pool. File-supplied
    /// spare capacity is capped using validated node and primitive counts.
    pub fn from_bvh_with_pool(
        tree: &Bvh<'_>,
        options: WideOptions<'_>,
        compact: bool,
        minimize_mem_use: bool,
    ) -> Self {
        Self::convert_into(tree, options, compact, minimize_mem_use, None)
    }

    pub(super) fn convert_into(
        tree: &Bvh<'_>,
        options: WideOptions<'_>,
        compact: bool,
        minimize_mem_use: bool,
        old: Option<&mut Self>,
    ) -> Self {
        Self::convert_using(tree, options, compact, minimize_mem_use, old, None)
            .expect("native conversion uses a growable stack")
    }

    pub(super) fn from_bvh_scheduled(
        tree: &Bvh<'_>,
        options: WideOptions<'_>,
        compact: bool,
        minimize_mem_use: bool,
        ctx: &crate::BvhContext<'_>,
    ) -> Result<Self, crate::convert_tasks::TooDeep> {
        Self::convert_using(tree, options, compact, minimize_mem_use, None, Some(ctx))
    }

    pub(super) fn convert_using(
        tree: &Bvh<'_>,
        options: WideOptions<'_>,
        compact: bool,
        minimize_mem_use: bool,
        old: Option<&mut Self>,
        ctx: Option<&crate::BvhContext<'_>>,
    ) -> Result<Self, crate::convert_tasks::TooDeep> {
        if let Some(weights) = options.probabilities {
            assert!(tree.ordered, "compact before assigning probabilities");
            assert_eq!(
                weights.len(),
                tree.nodes().len(),
                "probabilities must match the binary node count"
            );
        }
        if options.quads {
            Self::convert::<true>(tree, options, compact, minimize_mem_use, old, ctx)
        } else {
            Self::convert::<false>(tree, options, compact, minimize_mem_use, old, ctx)
        }
    }
    /// Number of reserved wide node slots, including unused storage.
    pub fn allocated_nodes(&self) -> usize {
        self.nodes.capacity()
    }
    pub(super) fn reconvert(
        &mut self,
        tree: &Bvh<'_>,
        options: WideOptions<'_>,
        minimize_mem_use: bool,
        ctx: Option<&crate::BvhContext<'_>>,
    ) -> Result<(), crate::convert_tasks::TooDeep> {
        *self = Self::convert_using(tree, options, true, minimize_mem_use, Some(self), ctx)?;
        Ok(())
    }
    pub fn costs(&self) -> crate::SahCosts {
        self.costs
    }

    /// Zero disables leaf merging. This never splits existing leaves.
    pub fn from_bvh(tree: &Bvh<'_>, leaf_limit: Index) -> Self {
        Self::with_threads(tree, leaf_limit, 0)
    }
    /// Zero selects the host's available CPUs. One forces serial conversion.
    pub fn with_threads(tree: &Bvh<'_>, leaf_limit: Index, threads: usize) -> Self {
        Self::from_bvh_configured(
            tree,
            WideOptions {
                leaf_limit,
                threads,
                ..Default::default()
            },
        )
    }
    /// Replace surface area weights with probabilities indexed by source node.
    pub fn with_probabilities(
        tree: &Bvh<'_>,
        leaf_limit: Index,
        probabilities: &[Float],
        threads: usize,
    ) -> Self {
        Self::from_bvh_configured(
            tree,
            WideOptions {
                leaf_limit,
                threads,
                probabilities: Some(probabilities),
                ..Default::default()
            },
        )
    }
    /// Split oversized leaves in the input, then price each group of four
    /// primitives as one full quad, as BVH4_CPU and BVH8_CPU do.
    pub fn for_cpu_layout(tree: &mut Bvh<'_>, threads: usize) -> Self {
        Self::for_cpu_with_costs(tree, threads, Default::default())
    }

    /// Standalone MBVH::ConvertForCPULayout. This always limits leaves to
    /// four primitives while preserving the caller's costs and quad pricing.
    /// Splitting first compacts unordered inputs and may append nodes. If
    /// supplied, probabilities must match the resulting binary node order
    /// and length. Call `tree.split_leaves(4)` before computing them.
    pub fn for_cpu_layout_configured(tree: &mut Bvh<'_>, options: WideOptions<'_>) -> Self {
        Self::for_cpu_layout_with_pool(tree, options, true)
    }

    pub(super) fn for_cpu_layout_with_pool(
        tree: &mut Bvh<'_>,
        mut options: WideOptions<'_>,
        minimize_mem_use: bool,
    ) -> Self {
        tree.split_leaves(4);
        options.leaf_limit = 4;
        Self::from_bvh_with_pool(tree, options, true, minimize_mem_use)
    }

    pub(super) fn for_cpu_with_costs(
        tree: &mut Bvh<'_>,
        threads: usize,
        costs: crate::SahCosts,
    ) -> Self {
        Self::for_cpu_layout_configured(
            tree,
            WideOptions {
                threads,
                costs,
                quads: true,
                ..Default::default()
            },
        )
    }
    fn convert<const QUADS: bool>(
        tree: &Bvh<'_>,
        options: WideOptions<'_>,
        compact: bool,
        minimize_mem_use: bool,
        old: Option<&mut Self>,
        ctx: Option<&crate::BvhContext<'_>>,
    ) -> Result<Self, crate::convert_tasks::TooDeep> {
        let WideOptions {
            leaf_limit,
            threads,
            probabilities,
            costs,
            ..
        } = options;
        assert!(M == 4 || M == 8);
        let source = tree.nodes();
        let weight = |i: usize| {
            probabilities.map_or_else(|| super::tree::max(0., source[i].surface_area()), |p| p[i])
        };
        let scheduled =
            ctx.filter(|c| crate::convert_tasks::pool_available(threads, c.parallel_for.is_some()));
        let threads = if ctx.is_some() { 1 } else { threads };
        let mut plans = vec![Plan::<M>::EMPTY; source.len()];
        let mut order = Vec::with_capacity(source.len());
        let collapsed = match scheduled {
            Some(ctx) if tree.ordered => {
                schedule::collapse::<M, QUADS>(source, &mut plans, options, weight, ctx)?
            }
            _ => false,
        };
        if collapsed {
            order.push(0);
        } else if tree.ordered {
            // Only reachable nodes have valid child links after merging.
            plans[0].contiguous = true;
            for (i, n) in source.iter().enumerate() {
                if plans[i].contiguous && !n.is_leaf() {
                    let j = n.left_first as usize;
                    plans[j].contiguous = true;
                    plans[j + 1].contiguous = true;
                }
            }
            let workers = if source.len() < 32768 {
                1
            } else {
                crate::parallel::workers(threads).min(source.len() / 16384)
            };
            if workers == 1 {
                for i in (0..source.len()).rev() {
                    if plans[i].contiguous {
                        plans[i] = Plan::collapse::<QUADS>(
                            source[i],
                            &plans,
                            leaf_limit,
                            weight(i),
                            costs,
                        );
                    }
                }
            } else {
                // Compute each complete local subtree in reverse node order.
                // A zero count means the child still needs another range.
                let process = |base: usize, local: &mut [Plan<M>]| {
                    let mut deferred = Vec::new();
                    for i in (0..local.len()).rev() {
                        if !local[i].contiguous {
                            continue;
                        }
                        let id = base + i;
                        let mut n = source[id];
                        if !n.is_leaf() {
                            let pair = crate::partition::local_children(
                                base,
                                id,
                                n.left_first as usize,
                                local.len(),
                            );
                            match pair {
                                Some(j) if local[j].count != 0 && local[j + 1].count != 0 => {
                                    n.left_first = j as Index
                                }
                                _ => {
                                    deferred.push(id);
                                    continue;
                                }
                            }
                        }
                        local[i] = Plan::collapse::<QUADS>(n, local, leaf_limit, weight(id), costs);
                    }
                    deferred
                };
                for i in crate::parallel::reverse_chunks(&mut plans, workers, process) {
                    plans[i] =
                        Plan::collapse::<QUADS>(source[i], &plans, leaf_limit, weight(i), costs);
                }
            }
            order.push(0);
        } else {
            // Reachability matters for edited trees with holes. Group by depth so
            // each layer reads completed, immutable child costs in either ordering.
            order.push(0);
            let mut levels = Vec::new();
            let mut start = 0;
            while start < order.len() {
                let end = order.len();
                levels.push(start..end);
                for k in start..end {
                    let n = source[order[k]];
                    if !n.is_leaf() {
                        let j = n.left_first as usize;
                        order.extend([j, j + 1]);
                    }
                }
                start = end;
            }
            let mut scratch = Vec::new();
            for range in levels.into_iter().rev() {
                let ids = &mut order[range];
                if ids.len() < 8192 || threads == 1 {
                    for &i in ids.iter() {
                        plans[i] = Plan::collapse::<QUADS>(
                            source[i],
                            &plans,
                            leaf_limit,
                            weight(i),
                            costs,
                        );
                    }
                } else {
                    scratch.resize(ids.len(), Plan::EMPTY);
                    // Avoid launching a worker for just a few hundred plans.
                    let limit = ids.len() / 4096;
                    let limit = if threads == 0 {
                        limit
                    } else {
                        limit.min(threads)
                    };
                    crate::parallel::chunks(ids, &mut scratch, limit, |src, dst| {
                        for (&i, out) in src.iter().zip(dst) {
                            *out = Plan::collapse::<QUADS>(
                                source[i],
                                &plans,
                                leaf_limit,
                                weight(i),
                                costs,
                            );
                        }
                    });
                    for (&i, p) in ids.iter().zip(&scratch) {
                        plans[i] = *p;
                    }
                }
            }
        }
        // Converting an unordered source would first compact its reachable
        // nodes in C++, retaining slot one for sibling alignment.
        // Compact leaves the source pool untouched for a leaf-only root.
        let used = if tree.ordered || source[0].is_leaf() {
            source.len()
        } else {
            order.len() + 1
        };
        order.truncate(1);
        let pool = if compact && minimize_mem_use {
            // Collapse never expands beyond the binary slots (including
            // the reserved slot for the extra parent above a leaf root).
            // Skip counting if the old allocation already covers that bound.
            old.as_ref()
                .filter(|w| w.allocated_nodes() >= used)
                .map(|_| used)
        } else {
            let allocated = if compact { used } else { tree.bounded_pool() };
            let bound = crate::wide_state::pool_bound(used, allocated, compact)
                .expect("wide pool overflow");
            assert!(
                Index::try_from(bound).is_ok(),
                "wide pool exceeds index width"
            );
            Some(bound)
        };
        // Reuse the destination snapshot on recollapse, including maps
        // supplied directly on the wide layout. No map words need recopying.
        let previous = old.as_ref().and_then(|wide| wide.opacity.clone());
        let nodes = decode::levels(
            source,
            &plans,
            order,
            threads,
            pool,
            old.map(|w| &mut w.nodes),
            scheduled,
        );
        Ok(Self::from_nodes(tree, nodes, costs, previous))
    }

    fn from_nodes(
        tree: &Bvh<'_>,
        nodes: Vec<WideNode<M>>,
        costs: crate::SahCosts,
        previous: Option<super::triangle::MapSnapshot>,
    ) -> Self {
        Self {
            nodes,
            costs,
            refittable: tree.is_refittable(),
            over_aabbs: tree.is_over_aabbs(),
            indexed: tree.is_over_indices(),
            opacity: previous.or_else(|| tree.opacity.map(super::triangle::Opacity::snapshot)),
            primitive_count: tree.geometry.view().count(),
        }
    }

    fn visit(&self, root: Index, mut f: impl FnMut(&WideNode<M>)) {
        if root == 0 {
            self.nodes.iter().for_each(f);
            return;
        }
        let mut stack = vec![root];
        while let Some(i) = stack.pop() {
            let n = &self.nodes[i as usize];
            f(n);
            stack.extend_from_slice(&n.child[..n.child_count as usize]);
        }
    }
    pub fn leaf_count(&self, root: Index) -> Index {
        let mut count = 0;
        self.visit(root, |n| count += n.is_leaf() as Index);
        count
    }
    /// The reference normalizes only the root cost.
    pub fn sah_cost(&self, root: Index) -> Float {
        let mut cost = 0f64;
        self.visit(root, |n| {
            cost += weighted_area(self.costs, n.area(), n.tri_count)
        });
        if root == 0 {
            cost /= self.nodes[0].area() as f64;
        }
        cost as Float
    }
}

// SAHCost multiplies the area before the primitive count, in f64.
// Unlike collapse, it charges only for the actual number of primitives.
pub(super) fn weighted_area(costs: crate::SahCosts, area: Float, count: Index) -> f64 {
    if count == 0 {
        costs.traversal as f64 * area as f64
    } else {
        costs.intersection as f64 * area as f64 * count as f64
    }
}

#[path = "block_layout.rs"]
mod block_layout;

/// Block offsets and lengths are meaningful for interior nodes only.
#[derive(Debug)]
pub struct BlockLayout {
    pub blocks: Vec<u32>,
    pub base: Vec<u32>,
    pub order: Vec<Index>,
}
impl<const M: usize> Mbvh<M> {
    /// Assign each node its own storage, its leaves and then its subtrees.
    pub fn block_layout(&self, node_blocks: u32, leaf_blocks: u32) -> BlockLayout {
        self.block_layout_with_threads(node_blocks, leaf_blocks, 0)
    }
    fn serial_layout(&self, node_blocks: u32, leaf_blocks: u32) -> BlockLayout {
        let mut layout = BlockLayout {
            blocks: Vec::new(),
            base: Vec::new(),
            order: Vec::new(),
        };
        self.serial_layout_into(node_blocks, leaf_blocks, &mut layout, &mut Vec::new());
        layout
    }

    pub(super) fn serial_layout_into(
        &self,
        node_blocks: u32,
        leaf_blocks: u32,
        layout: &mut BlockLayout,
        stack: &mut Vec<Index>,
    ) {
        use crate::block_offsets::{advance, relocate, subtract};
        let BlockLayout {
            blocks,
            base,
            order,
        } = layout;
        debug_assert!(blocks.is_empty() && base.is_empty() && order.is_empty() && stack.is_empty());
        blocks.resize(self.nodes.len(), 0);
        base.resize(self.nodes.len(), 0);
        for (i, n) in self.nodes.iter().enumerate().rev() {
            if n.is_leaf() {
                continue;
            }
            let mut size = node_blocks;
            for &id in &n.child[..n.child_count as usize] {
                let j = id as usize;
                let count = if self.nodes[j].is_leaf() {
                    leaf_blocks
                } else {
                    blocks[j]
                };
                size = advance(size, count);
            }
            blocks[i] = size;
        }
        stack.push(0);
        while let Some(id) = stack.pop() {
            order.push(id);
            let i = id as usize;
            let n = &self.nodes[i];
            // Subtract interior spans from the end to skip all leaf data.
            let mut end = relocate(base[i], blocks[i]);
            for &child in n.child[..n.child_count as usize].iter().rev() {
                let j = child as usize;
                if !self.nodes[j].is_leaf() {
                    end = subtract(end, blocks[j]);
                    base[j] = end;
                    stack.push(child);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reconversion_reuses_larger_pool_only_after_validation() {
        let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]; 32];
        let tree = Bvh::build(&mesh);
        let singleton = Bvh::build(&mesh[..1]);
        let options = WideOptions::default();
        let mut wide = Mbvh::<4>::from_bvh_with_pool(&tree, options, false, false);
        let address = wide.nodes().as_ptr();
        let capacity = wide.allocated_nodes();
        let original = wide.nodes().to_vec();
        let invalid = WideOptions {
            probabilities: Some(&[]),
            ..options
        };
        let rejected = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            wide.reconvert(&singleton, invalid, true, None).unwrap();
        }));
        assert!(rejected.is_err());
        assert_eq!(wide.nodes(), original);
        for minimize in [false, true] {
            wide.reconvert(&singleton, options, minimize, None).unwrap();
            assert_eq!(wide.nodes().as_ptr(), address);
            assert_eq!(wide.allocated_nodes(), capacity);
            assert_eq!(wide.nodes(), Mbvh::<4>::from_bvh(&singleton, 0).nodes());
        }
    }
}
