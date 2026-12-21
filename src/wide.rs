// TinyBVH MBVH::ConvertFrom, following Ylitie et al. section 4.2.
use super::{Bvh, Float, Index, Node, Vec3, FAR};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WideNode<const M: usize> {
    pub min: Vec3,
    pub first_tri: Index,
    pub max: Vec3,
    pub tri_count: Index,
    pub child: [Index; M],
    pub child_count: u32,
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

/// A breadth-first hierarchy. Leaf spans address the original BVH's primitive permutation.
#[derive(Debug)]
pub struct Mbvh<const M: usize> {
    nodes: Vec<WideNode<M>>,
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
        costs: [FAR; M],
        split: [0; M],
        first: 0,
        count: 0,
        contiguous: false,
        leaf: false,
    };
    #[inline(always)]
    fn collapse<const QUADS: bool>(node: Node, plans: &[Self], limit: Index, area: Float) -> Self {
        let leaf_cost =
            |n: Index| area * (0.8 + (if QUADS { n.div_ceil(4) * 4 } else { n }) as Float);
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
        let branch = area + p.costs[M - 1];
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
    pub fn nodes(&self) -> &[WideNode<M>] {
        &self.nodes
    }
    /// Zero disables leaf merging. This never splits existing leaves.
    pub fn from_bvh(tree: &Bvh<'_>, leaf_limit: Index) -> Self {
        Self::with_threads(tree, leaf_limit, 0)
    }
    /// Zero selects the host's available CPUs. One forces serial conversion.
    pub fn with_threads(tree: &Bvh<'_>, leaf_limit: Index, threads: usize) -> Self {
        Self::convert::<false>(tree, leaf_limit, threads, None)
    }
    /// Replace surface area weights with probabilities indexed by source node.
    pub fn with_probabilities(
        tree: &Bvh<'_>,
        leaf_limit: Index,
        probabilities: &[Float],
        threads: usize,
    ) -> Self {
        assert!(tree.ordered, "compact before assigning probabilities");
        assert_eq!(probabilities.len(), tree.nodes().len());
        Self::convert::<false>(tree, leaf_limit, threads, Some(probabilities))
    }
    /// Split oversized leaves in the input, then price each group of four
    /// primitives as one full quad, as BVH4_CPU and BVH8_CPU do.
    pub fn for_cpu_layout(tree: &mut Bvh<'_>, threads: usize) -> Self {
        tree.split_leaves(4);
        Self::convert::<true>(tree, 4, threads, None)
    }
    fn convert<const QUADS: bool>(
        tree: &Bvh<'_>,
        leaf_limit: Index,
        threads: usize,
        probabilities: Option<&[Float]>,
    ) -> Self {
        assert!(M == 4 || M == 8);
        let source = tree.nodes();
        let weight = |i: usize| {
            probabilities.map_or_else(|| super::tree::max(0., source[i].surface_area()), |p| p[i])
        };
        let mut plans = vec![Plan::<M>::EMPTY; source.len()];
        let mut order = Vec::with_capacity(source.len());
        if tree.ordered && (threads == 1 || source.len() < 100_000) {
            // Only reachable nodes have valid child links after merging.
            plans[0].contiguous = true;
            for (i, n) in source.iter().enumerate() {
                if plans[i].contiguous && !n.is_leaf() {
                    let j = n.left_first as usize;
                    plans[j].contiguous = true;
                    plans[j + 1].contiguous = true;
                }
            }
            for i in (0..source.len()).rev() {
                if plans[i].contiguous {
                    plans[i] = Plan::collapse::<QUADS>(source[i], &plans, leaf_limit, weight(i));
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
                        plans[i] =
                            Plan::collapse::<QUADS>(source[i], &plans, leaf_limit, weight(i));
                    }
                } else {
                    scratch.resize(ids.len(), Plan::EMPTY);
                    crate::parallel::chunks(ids, &mut scratch, threads, |src, dst| {
                        for (&i, out) in src.iter().zip(dst) {
                            *out =
                                Plan::collapse::<QUADS>(source[i], &plans, leaf_limit, weight(i));
                        }
                    });
                    for (&i, p) in ids.iter().zip(&scratch) {
                        plans[i] = *p;
                    }
                }
            }
            order.truncate(1);
        }
        let mut nodes = Vec::with_capacity(source.len());
        nodes.push(WideNode::branch(source[0]));
        let mut pos = 0;
        while pos < nodes.len() {
            if !nodes[pos].is_leaf() {
                let mut stack = [(0usize, 0usize); M];
                stack[0] = (order[pos], M);
                let mut len = 1;
                while len > 0 {
                    len -= 1;
                    let (i, slots) = stack[len];
                    let p = &plans[i];
                    let k = p.split[slots - 1] as usize;
                    if k != 0 {
                        let j = source[i].left_first as usize;
                        let (right, next) = crate::partition::wide_split(len, slots, k, M);
                        stack[len] = (j + 1, right);
                        stack[len + 1] = (j, k);
                        len = next;
                    } else {
                        let mut child = WideNode::branch(source[i]);
                        if p.leaf {
                            child.first_tri = p.first;
                            child.tri_count = p.count;
                        } else {
                            assert_ne!(i, order[pos], "non-progressing collapse");
                        }
                        let id = nodes.len() as Index;
                        let n = &mut nodes[pos];
                        n.child[n.child_count as usize] = id;
                        n.child_count += 1;
                        nodes.push(child);
                        order.push(i);
                    }
                }
            }
            pos += 1;
        }
        Self { nodes }
    }

    /// Refit from the same binary tree after updating its geometry.
    /// The primitive permutation must still match the original conversion.
    pub fn refit(&mut self, tree: &Bvh<'_>) {
        for i in (0..self.nodes.len()).rev() {
            let n = &self.nodes[i];
            let mut bounds = Node::empty();
            if n.is_leaf() {
                for &id in &tree.primitive_indices()
                    [n.first_tri as usize..(n.first_tri + n.tri_count) as usize]
                {
                    let f = tree.geometry.fragment(id);
                    bounds.grow(f.min, f.max);
                }
            } else {
                let first = &self.nodes[n.child[0] as usize];
                bounds.min = first.min;
                bounds.max = first.max;
                for &id in &n.child[1..n.child_count as usize] {
                    let c = &self.nodes[id as usize];
                    bounds.grow(c.min, c.max);
                }
            }
            self.nodes[i].min = bounds.min;
            self.nodes[i].max = bounds.max;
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
            cost += n.area() as f64 * n.tri_count.max(1) as f64
        });
        if root == 0 {
            cost /= self.nodes[0].area() as f64;
        }
        cost as Float
    }
}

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
        let mut blocks = vec![0u32; self.nodes.len()];
        let mut base = vec![0u32; self.nodes.len()];
        let mut order = Vec::new();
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
                size = size.checked_add(count).expect("block count exceeds u32");
            }
            blocks[i] = size;
        }
        let mut stack = vec![0];
        while let Some(id) = stack.pop() {
            order.push(id);
            let i = id as usize;
            let n = &self.nodes[i];
            // Subtract interior spans from the end to skip all leaf data.
            let mut end = base[i] + blocks[i];
            for &child in n.child[..n.child_count as usize].iter().rev() {
                let j = child as usize;
                if !self.nodes[j].is_leaf() {
                    end -= blocks[j];
                    base[j] = end;
                    stack.push(child);
                }
            }
        }
        BlockLayout {
            blocks,
            base,
            order,
        }
    }
}
