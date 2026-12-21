use super::{Bvh, Float, Index, Node};
#[path = "compact.rs"]
mod compact;
#[path = "fit.rs"]
mod fit;

impl Bvh<'_> {
    pub(super) fn split_at(&mut self, i: usize, count: Index) {
        let leaf = self.nodes[i];
        let child = self.nodes.len();
        debug_assert!(count > 0 && count < leaf.tri_count);
        self.nodes[i].left_first = Index::try_from(child).expect("node index overflow");
        self.nodes[i].tri_count = 0;
        // Children deliberately inherit both bounds until the next refit.
        let (start, remaining) = crate::partition::right_span(
            leaf.left_first as u64,
            leaf.tri_count as u64,
            count as u64,
        );
        self.nodes.extend([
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
    /// Divide oversized leaves into balanced groups of at most limit primitives.
    pub fn split_leaves(&mut self, limit: Index) {
        assert_ne!(limit, 0);
        if !self.ordered {
            self.compact();
        }
        if self.leaf_limit != 0 && self.leaf_limit <= limit {
            return;
        }
        self.leaf_limit = limit;
        let original = self.nodes.len();
        let mut reachable = vec![false; original];
        reachable[0] = true;
        let mut i = 0;
        while i < self.nodes.len() {
            if i >= original || reachable[i] {
                let n = self.nodes[i];
                if !n.is_leaf() {
                    let child = n.left_first as usize;
                    if child < original {
                        reachable[child..child + 2].fill(true);
                    }
                } else if n.tri_count > limit {
                    let groups = n.tri_count.div_ceil(limit);
                    self.split_at(i, groups / 2 * limit);
                }
            }
            i += 1;
        }
    }

    fn subtree_counts(&self) -> Vec<Index> {
        let mut counts = vec![0; self.nodes.len()];
        for (i, n) in self.nodes.iter().enumerate().rev() {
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

    // A presplit post-pass can leave gaps between adjacent leaves. Collapsing
    // their ranges by count is only valid after removing those gaps.
    fn prepare_collapse(&mut self, threads: usize) {
        if !self.ordered || (self.spatial && self.primitive_count() as usize != self.indices.len())
        {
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
        assert_ne!(limit, 0);
        self.prepare_collapse(threads);
        fit::run(&mut self.nodes, limit, threads);
        self.leaf_limit = limit;
    }
    /// Merge subtrees when the unsplit SAH cost is no greater, up to limit.
    pub fn merge_leaves(&mut self, limit: Index) {
        self.prepare_collapse(0);
        let counts = self.subtree_counts();
        let mut work = vec![0];
        while let Some(i) = work.pop() {
            let node = self.nodes[i];
            if node.is_leaf() {
                continue;
            }
            let child = node.left_first as usize;
            let weighted = |j: usize| self.nodes[j].surface_area() * counts[j] as Float;
            if counts[i] <= limit
                && super::sah::prefer_merge(
                    self.costs,
                    node.surface_area(),
                    counts[i],
                    weighted(child),
                    weighted(child + 1),
                )
            {
                let mut first = child;
                while !self.nodes[first].is_leaf() {
                    first = self.nodes[first].left_first as usize;
                }
                self.nodes[i].left_first = self.nodes[first].left_first;
                self.nodes[i].tri_count = counts[i];
            } else {
                work.extend([child + 1, child]);
            }
        }
        self.reorder(0);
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
        self.ordered = true;
        if !self.nodes[0].is_leaf() {
            self.reorder(threads);
        }
    }
    fn reorder(&mut self, threads: usize) {
        if self.nodes.len() >= 8192 && !self.nodes[0].is_leaf() {
            let workers = crate::parallel::workers(threads);
            if workers > 1 && compact::parallel(self, workers) {
                return;
            }
        }
        let mut nodes = Vec::with_capacity(self.nodes.len());
        nodes.extend_from_slice(&self.nodes[..2]);
        let mut ids = Vec::with_capacity(self.indices.len());
        let mut stack = vec![0usize];
        while let Some(i) = stack.pop() {
            let n = nodes[i];
            let first = n.left_first as usize;
            if n.is_leaf() {
                nodes[i].left_first = ids.len() as Index;
                ids.extend_from_slice(&self.indices[first..first + n.tri_count as usize]);
            } else {
                let dest = nodes.len();
                nodes[i].left_first = dest as Index;
                nodes.extend_from_slice(&self.nodes[first..first + 2]);
                stack.extend([dest + 1, dest]);
            }
        }
        self.nodes = nodes;
        self.indices = ids;
    }
}
