use super::{sah, Bvh, Float, Index, Node};

impl Node {
    /// TinyBVH's half surface area (xy + yz + zx).
    pub fn surface_area(&self) -> Float {
        sah::area(*self)
    }
}

impl Bvh<'_> {
    /// Number of active nodes, excluding the reserved second slot.
    pub fn node_count(&self) -> Index {
        (self.nodes.len() - 1) as Index
    }
    pub fn primitive_count(&self) -> Index {
        self.indices.len() as Index
    }
    pub fn leaf_count(&self) -> Index {
        self.nodes.iter().filter(|n| n.is_leaf()).count() as Index
    }
    fn preorder(&self, mut f: impl FnMut(&Node, u32)) {
        let mut stack = vec![(0usize, 0u32)];
        while let Some((i, d)) = stack.pop() {
            let n = &self.nodes[i];
            f(n, d);
            if !n.is_leaf() {
                let j = n.left_first as usize;
                stack.extend([(j + 1, d + 1), (j, d + 1)]);
            }
        }
    }
    /// Maximum depth with a root depth of zero.
    pub fn depth(&self) -> u32 {
        let mut deepest = 0;
        self.preorder(|_, d| deepest = deepest.max(d));
        deepest
    }
    /// Default traversal and intersection weights, accumulated in double
    /// precision in the same pre-order as BVH::SAHCost.
    pub fn sah_cost(&self) -> Float {
        let root = &self.nodes[0];
        let area = root.surface_area();
        if root.is_leaf() {
            return area * root.tri_count as Float;
        }
        if area <= 0. {
            return 0.;
        }
        let mut sum = 0.;
        self.preorder(|n, _| sum += n.tri_count.max(1) as f64 * n.surface_area() as f64);
        (sum / area as f64) as Float
    }
}
