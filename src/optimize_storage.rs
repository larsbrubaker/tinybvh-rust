// BVH::Optimize uses a temporary parent-linked tree, then reorders the
// existing index array and collapses back into the original binary pool.
use super::{scheduled, Bvh, Index, VerboseBvh, VerboseNode, NONE};
use crate::{
    c_api::{
        allocation::{Header, Storage},
        Code, HandlePart,
    },
    BvhContext,
};

impl Bvh<'_> {
    pub(crate) fn optimize_handle(
        &mut self,
        iterations: u32,
        threads: usize,
        header: &mut Storage<Header>,
    ) -> Result<(), Code> {
        let Some(ctx) = header.context else {
            return self
                .try_optimize_in(iterations, 8, 0.1, threads, None, true)
                .map_err(|_| header.verbose_too_deep());
        };
        // A loaded cache may advertise references it does not actually
        // contain. Conversely a reused HQ pool can hold more than 3*N nodes.
        let mut count = self.tri_count as usize;
        if !self.has_build_pool() {
            count = count.min(self.indices.len());
        }
        let cap = crate::reload_policy::node_slots(count, self.refittable)
            .ok_or_else(|| header.allocation_failed())?
            .max(self.nodes.len());
        let mut pool: Storage<VerboseNode> = header
            .buffer(HandlePart::VerboseNodes(cap))
            .ok_or_else(|| header.allocation_failed())?;
        VerboseBvh::expand_into(&self.nodes, true, pool.vector())
            .map_err(|_| header.verbose_too_deep())?;
        if iterations != 0 && self.nodes.len() >= 6 && !self.nodes[0].is_leaf() {
            let mut compact: Storage<VerboseNode> = header
                .buffer(HandlePart::VerboseNodes(self.nodes.len()))
                .ok_or_else(|| header.allocation_failed())?;
            VerboseBvh::compact_into(pool.as_slice(), compact.vector());
            pool = compact;
            pool.vector()[1] = VerboseNode {
                parent: NONE,
                ..Default::default()
            };
            let ctx = if threads == 1 {
                BvhContext::serial()
            } else {
                ctx
            };
            scheduled::run(
                pool.vector(),
                self.costs(),
                iterations,
                8,
                0.1,
                &ctx,
                Some(header),
            )
            .ok_or_else(|| header.allocation_failed())?;
        }
        if !self.indices.is_empty() {
            let mut indices: Storage<Index> = header
                .buffer(HandlePart::SortIndices(self.indices.len()))
                .ok_or_else(|| header.allocation_failed())?;
            let mut stack: Storage<Index> = header
                .buffer(HandlePart::SortStack(pool.as_slice().len()))
                .ok_or_else(|| header.allocation_failed())?;
            VerboseBvh::sort_into(
                pool.vector(),
                &mut self.indices,
                indices.vector(),
                stack.vector(),
            );
        }
        let allocated = self.allocated_nodes();
        self.nodes = VerboseBvh::collapse_nodes(pool.as_slice(), std::mem::take(&mut self.nodes));
        self.pool = Some(allocated.max(self.nodes.len()));
        self.ordered = true;
        self.leaf_limit = 0;
        Ok(())
    }
}
