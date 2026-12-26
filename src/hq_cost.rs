// SplitCostSAH and NoSplitCostSAH share BVHBase::LeafPrims. The rounding
// changes only the price, never the fragment count or slice boundaries.
use super::{area, Builder, Float, Node, FAR};
use crate::hq_tasks::priced_count;

#[derive(Clone, Copy)]
pub(super) struct SplitCost {
    traversal: Float,
    scale: Float,
    quads: bool,
}

impl SplitCost {
    #[inline]
    pub(super) fn score(self, l: Node, n: usize, r: Node, m: usize) -> Float {
        let a = if n == 0 { FAR } else { area(l) };
        let b = if m == 0 { FAR } else { area(r) };
        let left = priced_count(n as u64, self.quads) as Float;
        let right = priced_count(m as u64, self.quads) as Float;
        self.traversal + self.scale * (a * left + b * right)
    }
}

impl<const NEON: bool> Builder<'_, NEON> {
    #[inline]
    pub(super) fn split_cost(&self, n: Node) -> SplitCost {
        SplitCost {
            traversal: self.costs.traversal as Float,
            scale: self.costs.intersection as Float * (1. / area(n)),
            quads: self.leaf_quads,
        }
    }

    #[inline]
    pub(super) fn no_split_cost(&self, count: usize) -> Float {
        priced_count(count as u64, self.leaf_quads) as Float * self.costs.intersection as Float
    }
}
