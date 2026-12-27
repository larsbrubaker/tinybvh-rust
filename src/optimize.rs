// Sparse insertion-based optimization, Meister & Bittner (2018).
use super::{Bvh, Float, Index, Node, VerboseBvh, VerboseNode};

#[path = "optimize_convert.rs"]
mod convert;
#[path = "optimize_context.rs"]
mod scheduled;
#[path = "optimize_storage.rs"]
mod storage;

const NONE: Index = Index::MAX;

impl VerboseNode {
    /// Run BVH_Verbose::Optimize directly on a parent-linked node pool.
    /// The optimizer needs only bounds and topology. It keeps leaf spans
    /// intact and never accesses the geometry or primitive permutation.
    /// The root is slot zero with parent Index::MAX. Unreachable slots
    /// are discarded on compaction. Zero threads selects native parallelism.
    ///
    /// Rejects malformed links before mutation. Bounds and leaf contents
    /// are supplied by the caller and are not checked against a mesh.
    pub fn optimize(
        nodes: &mut Vec<Self>,
        costs: crate::SahCosts,
        iterations: u32,
        mu: u32,
        epsilon: Float,
        threads: usize,
    ) -> std::io::Result<()> {
        let invalid =
            || std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid verbose topology");
        if nodes.len() > u32::MAX as usize || nodes.first().is_none_or(|n| n.parent != NONE) {
            return Err(invalid());
        }
        let mut seen = vec![false; nodes.len()];
        let mut pending = vec![0usize];
        let mut count = 0usize;
        while let Some(i) = pending.pop() {
            if std::mem::replace(&mut seen[i], true) {
                return Err(invalid());
            }
            count += 1;
            let n = &nodes[i];
            if !n.is_leaf() {
                for j in [n.left as usize, n.right as usize] {
                    if nodes.get(j).is_none_or(|child| child.parent != i as Index) {
                        return Err(invalid());
                    }
                    pending.push(j);
                }
            }
        }
        if count >= u32::MAX as usize {
            return Err(invalid());
        }
        if iterations != 0 && nodes.len() >= 6 && !nodes[0].is_leaf() {
            VerboseBvh::compact_nodes(nodes);
            VerboseBvh::optimize_compact(nodes, costs, iterations, mu, epsilon, threads, None);
        }
        Ok(())
    }

    fn other(&self, i: Index) -> Index {
        if self.left == i {
            self.right
        } else {
            self.left
        }
    }
    fn replace(&mut self, old: Index, new: Index) {
        if self.left == old {
            self.left = new;
        } else {
            debug_assert_eq!(self.right, old);
            self.right = new;
        }
    }
    fn merged_area(&self, min: super::Vec3, max: super::Vec3) -> Float {
        let mut n = Node {
            min: self.min,
            max: self.max,
            ..Node::default()
        };
        n.grow(min, max);
        n.surface_area()
    }
}

// Ascend via successive pivots and descend through each sibling subtree,
// accumulating the cost of growing the path to include the input.
fn search(nodes: &[VerboseNode], i: Index, min_gain: Float) -> (Float, Index) {
    let at = |j: Index| &nodes[j as usize];
    let input = at(i);
    let parent = input.parent;
    if i == 0 || parent == NONE || parent == 0 {
        return (0., 0);
    }
    let area = at(parent).surface_area();
    let bound = area - input.surface_area();
    let mut pivot_bounds = Node::empty();
    let mut pivot = parent;
    let mut out = at(parent).other(i);
    let mut best = min_gain;
    let mut target = 0;
    let mut down = true;
    let mut delta = 0.;
    loop {
        let o = at(out);
        let merged = input.merged_area(o.min, o.max);
        let change = o.surface_area() - merged;
        if down {
            let total = delta + (area - merged);
            if total > best {
                best = total;
                target = out;
            }
            delta += change;
            if delta + bound <= best || o.is_leaf() {
                down = false;
            } else {
                out = o.left;
                continue;
            }
        }
        delta -= change;
        if o.parent == pivot {
            pivot_bounds.grow(o.min, o.max);
            if pivot != parent {
                if pivot != 0 {
                    let total =
                        delta + (area - input.merged_area(pivot_bounds.min, pivot_bounds.max));
                    if total > best {
                        best = total;
                        target = pivot;
                    }
                }
                delta += at(pivot).surface_area() - pivot_bounds.surface_area();
            }
            if pivot == 0 {
                break;
            }
            let up = at(pivot).parent;
            if up == NONE {
                break;
            }
            out = at(up).other(pivot);
            pivot = up;
            down = true;
        } else {
            let p = at(o.parent);
            if p.left == out {
                out = p.right;
                down = true;
            } else {
                out = o.parent;
            }
        }
    }
    if target == 0 {
        (0., 0)
    } else {
        (best, target)
    }
}

fn touched(nodes: &[VerboseNode], i: Index, out: Index) -> Option<[Index; 6]> {
    let at = |j: Index| &nodes[j as usize];
    let parent = at(i).parent;
    if i == 0 || out == 0 || i == out || parent == NONE || parent == 0 {
        return None;
    }
    let grand = at(parent).parent;
    let sibling = at(parent).other(i);
    let dest = at(out).parent;
    if grand == NONE || dest == NONE || out == parent || out == sibling || dest == parent {
        return None;
    }
    let mut w = out;
    while w != NONE {
        if w == i {
            return None;
        }
        w = at(w).parent;
    }
    Some([i, sibling, parent, grand, out, dest])
}

fn reinsert(
    nodes: &mut [VerboseNode],
    base: usize,
    [i, sibling, parent, grand, out, dest]: [Index; 6],
) {
    nodes[grand as usize - base].replace(parent, sibling);
    nodes[sibling as usize - base].parent = grand;
    nodes[dest as usize - base].replace(out, parent);
    let p = &mut nodes[parent as usize - base];
    p.parent = dest;
    p.left = i;
    p.right = out;
    nodes[i as usize - base].parent = parent;
    nodes[out as usize - base].parent = parent;
}

// Follow moving ancestors of the destinations. Each cycle loses its
// lowest-gain move, then all jumps are recomputed on the reduced set.
fn remove_cycles(
    nodes: &[VerboseNode],
    moves: &[(Float, Index)],
    winners: &[usize],
    state: &mut [u8],
    jump: &mut [Index],
) {
    loop {
        for &i in winners {
            if state[i] == 0 {
                continue;
            }
            state[i] = 1;
            let mut w = nodes[moves[i].1 as usize].parent;
            while w != NONE && state[w as usize] == 0 {
                w = nodes[w as usize].parent;
            }
            jump[i] = w;
        }
        if !drop_cycles(|i| moves[i].0, winners, state, jump) {
            return;
        }
    }
}

fn drop_cycles(
    gain: impl Fn(usize) -> Float,
    winners: &[usize],
    state: &mut [u8],
    jump: &[Index],
) -> bool {
    let mut dropped = false;
    for &i in winners {
        if state[i] != 1 {
            continue;
        }
        let mut x = i as Index;
        while x != NONE && state[x as usize] == 1 {
            state[x as usize] = 2;
            x = jump[x as usize];
        }
        let mut loser = NONE;
        if x != NONE && state[x as usize] == 2 {
            loser = x;
            let mut y = jump[x as usize];
            while y != x {
                if gain(y as usize) < gain(loser as usize) {
                    loser = y;
                }
                y = jump[y as usize];
            }
        }
        let mut y = i as Index;
        while y != NONE && state[y as usize] == 2 {
            state[y as usize] = 3;
            y = jump[y as usize];
        }
        if loser != NONE {
            state[loser as usize] = 0;
            dropped = true;
        }
    }
    dropped
}

impl VerboseBvh<'_> {
    pub fn optimize(&mut self, iterations: u32, mu: u32, epsilon: Float) {
        self.optimize_with_threads(iterations, mu, epsilon, 0);
    }
    pub fn optimize_with_threads(
        &mut self,
        iterations: u32,
        mu: u32,
        epsilon: Float,
        threads: usize,
    ) {
        self.optimize_in(iterations, mu, epsilon, threads, None);
    }
    /// Optimize with the caller's synchronous parallel loop. A missing loop
    /// or disabled threading uses serial reductions.
    pub fn optimize_with_context(
        &mut self,
        iterations: u32,
        mu: u32,
        epsilon: Float,
        enabled: bool,
        ctx: &crate::BvhContext<'_>,
    ) {
        self.optimize_in(iterations, mu, epsilon, usize::from(!enabled), Some(ctx));
    }
    fn optimize_in(
        &mut self,
        iterations: u32,
        mu: u32,
        epsilon: Float,
        threads: usize,
        ctx: Option<&crate::BvhContext<'_>>,
    ) {
        let pool = &mut self.nodes;
        if iterations == 0 || pool.len() < 6 || pool[0].is_leaf() {
            return;
        }
        self.pool = pool.len();
        self.holes = false;
        // Most binary builders already allocate pairs in compact order.
        let mut next = 2;
        let mut pending = vec![0usize];
        while let Some(i) = pending.pop() {
            let a = &pool[i];
            if a.is_leaf() {
                continue;
            }
            if a.left as usize != next || a.right as usize != next + 1 {
                break;
            }
            pending.extend([next + 1, next]);
            next += 2;
        }
        if next != pool.len() {
            Self::compact_nodes(pool);
        }
        Self::optimize_compact(pool, self.costs, iterations, mu, epsilon, threads, ctx);
    }

    // Reinsertion works on topology and bounds alone. The AABB builder
    // never has triangle vertices, even during optimization.
    fn optimize_compact(
        pool: &mut Vec<VerboseNode>,
        costs: crate::SahCosts,
        iterations: u32,
        mut mu: u32,
        epsilon: Float,
        threads: usize,
        ctx: Option<&crate::BvhContext<'_>>,
    ) {
        let mut pending = Vec::new();
        pool[1] = VerboseNode {
            parent: NONE,
            ..Default::default()
        };
        let n = pool.len();
        assert!(n <= u32::MAX as usize);
        if let Some(ctx) = ctx.filter(|c| threads != 1 && c.parallel_for.is_some()) {
            return scheduled::run(pool, costs, iterations, mu, epsilon, ctx, None)
                .expect("optimizer storage");
        }
        let threads = if ctx.is_some() { 1 } else { threads };
        let available = crate::parallel::workers(threads);
        let (slices, workers) = crate::optimize_schedule::schedule(n, threads, available);
        let mut partial = vec![0f64; slices];
        let boundary = |k: usize| crate::task_slices::slice_start(n, k, slices);
        let root = pool[0].surface_area();
        let min_gain = 1e-6 * root;
        mu = mu.max(1);
        let mut prev = 0.;
        let mut moves = vec![(0., 0); n];
        let mut claims = vec![0u64; n];
        let mut state = vec![0u8; n];
        let mut jump = vec![NONE; n];
        let mut candidates = Vec::new();
        let mut proposals = vec![Vec::new(); workers];
        let mut winners = Vec::new();
        let mut dirty = vec![workers == 1; n];
        let mut local = vec![Vec::new(); workers];
        let mut order = Vec::with_capacity(n / 2);
        for iter in 0..iterations {
            let nodes = pool.as_slice();
            let step = mu as usize;
            let first = (iter % mu) as usize;
            // Match SliceStart for the convergence sum regardless of how
            // many native workers execute the fixed slices.
            let find = |begin: usize,
                        chunk: &mut [(Float, Index)],
                        parts: &mut [f64],
                        list: &mut Vec<[Index; 6]>| {
                list.clear();
                for (k, total) in parts.iter_mut().enumerate() {
                    let base = boundary(begin + k);
                    let end = boundary(begin + k + 1);
                    let mut sum = 0f64;
                    for a in &nodes[base..end] {
                        let weight = if a.is_leaf() {
                            costs.intersection as Float * a.tri_count as Float
                        } else {
                            costs.traversal as Float
                        };
                        sum += weight as f64 * a.surface_area() as f64;
                    }
                    *total = sum;
                }
                let base = boundary(begin);
                let start = if base % step <= first {
                    first - base % step
                } else {
                    step - (base % step - first)
                };
                for j in (start..chunk.len()).step_by(step) {
                    let input = (base + j) as Index;
                    let (gain, out) = search(nodes, input, min_gain);
                    chunk[j] = (gain, out);
                    if gain > 0. {
                        if let Some(ids) = touched(nodes, input, out) {
                            list.push(ids);
                        }
                    }
                }
            };
            if workers == 1 {
                find(0, &mut moves, &mut partial, &mut proposals[0]);
            } else {
                std::thread::scope(|scope| {
                    let mut rest = moves.as_mut_slice();
                    let mut start = 0;
                    let mut parts = partial.as_mut_slice();
                    let (last, others) = proposals.split_last_mut().unwrap();
                    for (k, list) in (1..workers).zip(others) {
                        let next = crate::task_slices::slice_start(slices, k, workers);
                        let (input, tail) = rest.split_at_mut(boundary(next) - boundary(start));
                        let (sums, more) = parts.split_at_mut(next - start);
                        scope.spawn(move || find(start, input, sums, list));
                        rest = tail;
                        parts = more;
                        start = next;
                    }
                    find(start, rest, parts, last);
                });
            }
            let sum = partial.iter().fold(0., |total, &v| total + v);
            // The upstream atomic max is order independent. Reduce the claims
            // after parallel search, including claims from eventual losers.
            claims.fill(0);
            state.fill(0);
            candidates.clear();
            winners.clear();
            for &ids in proposals.iter().flatten() {
                let i = ids[0] as usize;
                let gain = moves[i].0;
                #[allow(
                    clippy::unnecessary_cast,
                    reason = "The reference uses single-precision claims at both widths"
                )]
                let claim = crate::partition::move_claim((gain as f32).to_bits(), i as u32);
                for k in ids {
                    claims[k as usize] = claims[k as usize].max(claim);
                }
            }
            for &ids in proposals.iter().flatten() {
                let i = ids[0] as usize;
                if ids
                    .iter()
                    .all(|&j| crate::move_order::owns(claims[j as usize], i as u32))
                {
                    state[i] = 1;
                    winners.push(i);
                    candidates.push(ids);
                }
            }
            remove_cycles(nodes, &moves, &winners, &mut state, &mut jump);
            candidates.retain(|ids| state[ids[0] as usize] != 0);
            // Winners own disjoint sets of nodes. Apply cross-boundary moves
            // first, then fuse local moves with the full bottom-up refit.
            // A single move may edit two fields on the same node.
            if workers > 1 && (iter == 0 || candidates.len() > n / 128) {
                let size = n.div_ceil(workers);
                for group in &mut local {
                    group.clear();
                }
                for &ids in &candidates {
                    let part = ids[0] as usize / size;
                    let base = part * size;
                    if ids
                        .iter()
                        .all(|&id| (id as usize).wrapping_sub(base) < size)
                    {
                        local[part].push(ids);
                    } else {
                        reinsert(pool, 0, ids);
                    }
                }
                super::refit::parallel(
                    pool,
                    workers,
                    |part, base, nodes| {
                        for &ids in &local[part] {
                            reinsert(nodes, base, ids);
                        }
                    },
                    |_| {},
                );
            } else {
                for &ids in &candidates {
                    reinsert(pool, 0, ids);
                }
                // Every modified child list belongs to either the recycled
                // parent, its old parent, or its new parent. Mark both paths
                // after all moves. First pass also covers previously loose boxes.
                if iter != 0 {
                    for ids in &candidates {
                        for mut j in [ids[2], ids[3]] {
                            while j != NONE && !dirty[j as usize] {
                                dirty[j as usize] = true;
                                j = pool[j as usize].parent;
                            }
                        }
                    }
                }
                pending.clear();
                order.clear();
                if dirty[0] {
                    pending.push(0);
                }
                while let Some(i) = pending.pop() {
                    let a = &pool[i];
                    if a.is_leaf() {
                        continue;
                    }
                    order.push(i);
                    for j in [a.left as usize, a.right as usize] {
                        if dirty[j] && !pool[j].is_leaf() {
                            pending.push(j);
                        }
                    }
                }
                for &i in order.iter().rev() {
                    dirty[i] = false;
                    let a = &pool[i];
                    let l = &pool[a.left as usize];
                    let r = &pool[a.right as usize];
                    let mut b = Node {
                        min: l.min,
                        max: l.max,
                        ..Node::default()
                    };
                    b.grow(r.min, r.max);
                    pool[i].min = b.min;
                    pool[i].max = b.max;
                }
            }
            let cost = if root > 0. {
                (sum / root as f64) as Float
            } else {
                0.
            };
            if iter > 0 && prev - cost < epsilon {
                if mu == 1 {
                    break;
                }
                mu -= 1;
            }
            prev = cost;
        }
    }
}
impl Bvh<'_> {
    pub fn optimize(&mut self, iterations: u32, mu: u32, epsilon: Float) {
        self.optimize_with_threads(iterations, mu, epsilon, 0);
    }
    pub fn optimize_with_threads(
        &mut self,
        iterations: u32,
        mu: u32,
        epsilon: Float,
        threads: usize,
    ) {
        self.optimize_in(iterations, mu, epsilon, threads, None);
    }
    /// Pass the caller's loop through the temporary verbose tree, including
    /// the per-round search, verification, cycle checks, moves and refit.
    pub fn optimize_with_context(
        &mut self,
        iterations: u32,
        mu: u32,
        epsilon: Float,
        enabled: bool,
        ctx: &crate::BvhContext<'_>,
    ) {
        self.optimize_in(iterations, mu, epsilon, usize::from(!enabled), Some(ctx));
    }
    pub(crate) fn optimize_in(
        &mut self,
        iterations: u32,
        mu: u32,
        epsilon: Float,
        threads: usize,
        ctx: Option<&crate::BvhContext<'_>>,
    ) {
        self.try_optimize_in(iterations, mu, epsilon, threads, ctx, false)
            .expect("growable conversion stack");
    }
    pub(crate) fn try_optimize_in(
        &mut self,
        iterations: u32,
        mu: u32,
        epsilon: Float,
        threads: usize,
        ctx: Option<&crate::BvhContext<'_>>,
        bounded: bool,
    ) -> Result<(), crate::convert_tasks::TooDeep> {
        let pool = VerboseBvh::optimized_pool(
            &self.nodes,
            self.costs(),
            iterations,
            mu,
            epsilon,
            (threads, ctx),
            bounded,
        )?;
        let allocated = self.allocated_nodes();
        self.nodes =
            VerboseBvh::collapse_sorted(&pool, std::mem::take(&mut self.nodes), &mut self.indices);
        self.pool = Some(allocated.max(self.nodes.len()));
        self.ordered = true;
        self.leaf_limit = 0;
        Ok(())
    }
}

impl VerboseBvh<'_> {
    pub(in super::super) fn optimize_bounds_with_context(
        source: &[Node],
        indices: &mut [Index],
        costs: crate::SahCosts,
        iterations: u32,
        mu: u32,
        epsilon: Float,
        ctx: &crate::BvhContext<'_>,
    ) -> Vec<Node> {
        let pool = Self::optimized_pool(
            source,
            costs,
            iterations,
            mu,
            epsilon,
            (0, Some(ctx)),
            false,
        )
        .expect("growable conversion stack");
        Self::collapse_sorted(&pool, Vec::with_capacity(pool.len()), indices)
    }
    pub(in super::super) fn optimize_bounds(
        source: &[Node],
        indices: &mut [Index],
        costs: crate::SahCosts,
        iterations: u32,
        mu: u32,
        epsilon: Float,
        threads: usize,
    ) -> Vec<Node> {
        let pool = Self::optimized_pool(
            source,
            costs,
            iterations,
            mu,
            epsilon,
            (threads, None),
            false,
        )
        .expect("growable conversion stack");
        Self::collapse_sorted(&pool, Vec::with_capacity(pool.len()), indices)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standalone_optimizer_checks_links_before_mutating() {
        for broken in 0..4 {
            let mut nodes = tree();
            match broken {
                0 => nodes[2].parent = NONE,
                1 => nodes[0].left = nodes[0].right,
                2 => nodes[3].right = NONE,
                _ => nodes[0].parent = 0,
            }
            let before = nodes.clone();
            assert!(VerboseNode::optimize(&mut nodes, Default::default(), 2, 3, 0.1, 0).is_err());
            assert_eq!(nodes, before);
        }
    }

    // A complete binary tree with a reserved slot at 1.
    fn tree() -> Vec<VerboseNode> {
        let mut nodes = vec![VerboseNode::default(); 64];
        nodes[0].parent = NONE;
        for i in 1..32 {
            let parent = if i == 1 { 0 } else { i };
            nodes[parent].left = 2 * i as Index;
            nodes[parent].right = 2 * i as Index + 1;
            nodes[2 * i].parent = parent as Index;
            nodes[2 * i + 1].parent = parent as Index;
        }
        for node in &mut nodes[32..] {
            node.tri_count = 1;
        }
        nodes
    }

    #[test]
    fn local_reinsert_preserves_both_edits_to_a_shared_node() {
        // Output is the uncle, the sibling's child, or the grandparent.
        for out in [9, 34, 4] {
            let mut nodes = tree();
            let ids = touched(&nodes, 16, out).unwrap();
            let dest = ids[5] as usize;
            reinsert(&mut nodes[2..], 2, ids);
            assert_eq!(nodes[4].left, 17);
            assert_eq!(nodes[17].parent, 4);
            assert_eq!(nodes[8].parent, dest as Index);
            assert_eq!((nodes[8].left, nodes[8].right), (16, out));
            assert_eq!(nodes[out as usize].parent, 8);
            if out == 9 {
                assert_eq!(nodes[dest].right, 8);
            } else {
                assert_eq!(nodes[dest].left, 8);
            }
        }
    }

    #[test]
    fn disjoint_claims_can_still_form_a_cycle() {
        let nodes = tree();
        let a = touched(&nodes, 8, 48).unwrap();
        let b = touched(&nodes, 12, 32).unwrap();
        assert!(a.iter().all(|id| !b.contains(id)));
        // Both inputs target a grandchild of the other. A tie drops the
        // first cycle entry in ascending input order.
        for (gain, loser, survivor) in [(1., 8, 12), (2., 12, 8)] {
            let mut moves = [(0., 0); 64];
            moves[8] = (gain, 48);
            moves[12] = (1., 32);
            let mut state = [0; 64];
            state[8] = 1;
            state[12] = 1;
            let mut jump = [NONE; 64];
            remove_cycles(&nodes, &moves, &[8, 12], &mut state, &mut jump);
            assert_eq!(state[loser], 0);
            assert_eq!(state[survivor], 3);
            assert_eq!(jump[survivor], NONE);
        }
    }
}
