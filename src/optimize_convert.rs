use super::{Float, Index, Node, VerboseBvh, VerboseNode, NONE};
use crate::convert_tasks::{defer_right, TooDeep};

impl VerboseBvh<'_> {
    // ConvertFrom followed by Compact numbers the root 0, reserves 1,
    // and appends each pair when visiting its parent in left-first order.
    // Carry the original and compact indices together so detached nodes
    // need no storage. Keep the original conversion's bounded stack check.
    pub(super) fn optimized_pool(
        source: &[Node],
        costs: crate::SahCosts,
        iterations: u32,
        mu: u32,
        epsilon: Float,
        (threads, ctx): (usize, Option<&crate::BvhContext<'_>>),
        bounded: bool,
    ) -> Result<Vec<VerboseNode>, TooDeep> {
        let expand = |n: Node, parent| VerboseNode {
            min: n.min,
            max: n.max,
            parent,
            tri_count: n.tri_count,
            first_tri: if n.is_leaf() { n.left_first } else { 0 },
            ..Default::default()
        };
        let mut pool = Vec::with_capacity(source.len());
        pool.push(expand(source[0], NONE));
        pool.push(VerboseNode::default());
        let mut work = Vec::new();
        let (mut i, mut dst) = (0usize, 0usize);
        loop {
            let n = &source[i];
            if n.is_leaf() {
                let Some(next) = work.pop() else { break };
                (i, dst) = next;
                continue;
            }
            let child = n.left_first as usize;
            let j = pool.len();
            if !defer_right(&mut work, (child + 1, j + 1), bounded) {
                return Err(TooDeep);
            }
            pool[dst].left = j as Index;
            pool[dst].right = (j + 1) as Index;
            pool.push(expand(source[child], dst as Index));
            pool.push(expand(source[child + 1], dst as Index));
            (i, dst) = (child, j);
        }
        if iterations != 0 && source.len() >= 6 && !source[0].is_leaf() {
            Self::optimize_compact(&mut pool, costs, iterations, mu, epsilon, threads, ctx);
        }
        Ok(pool)
    }

    // SortIndices and binary ConvertFrom visit leaves in the same order.
    // Gather into a separate prefix so moved leaves cannot overwrite a
    // later source span. Unused reference slots must survive unchanged.
    pub(super) fn collapse_sorted(
        pool: &[VerboseNode],
        nodes: Vec<Node>,
        indices: &mut [Index],
    ) -> Vec<Node> {
        let mut ids = Vec::with_capacity(indices.len());
        let nodes = Self::collapse_with(pool, nodes, |leaf| {
            let first = ids.len() as Index;
            if leaf.tri_count == 1 {
                ids.push(indices[leaf.first_tri as usize]);
            } else {
                ids.extend_from_slice(&indices[leaf.span()]);
            }
            first
        });
        crate::optimize_schedule::publish_sorted(indices, &ids);
        nodes
    }
}
