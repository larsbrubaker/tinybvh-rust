use super::geometry::Geometry;
use super::ray::{cross, dot, sub};
use super::{Bvh, Float, Index, Node, Triangle, Vec3};
use crate::{
    task_slices::{metric_slice, primitive_slice},
    BvhContext, EpoWeight,
};

#[path = "epo_kernel.rs"]
mod kernel;
pub(super) use kernel::area;

impl Bvh<'_> {
    /// TinyBVH's endpoint overlap metric blended with SAH for triangle trees.
    pub fn epo_cost(&self) -> Float {
        self.subtree_epo_cost(0, 0)
    }

    /// Score the root with a custom `W_EPO`. Zero threads selects native
    /// parallelism. Zero total triangle area always returns the SAH cost.
    pub fn epo_cost_with_weight(&self, weight: EpoWeight, threads: usize) -> Float {
        self.score_epo(0, threads, None, weight)
    }

    /// Score the root with a custom `W_EPO` and a borrowed scheduler.
    /// Use [BvhContext::serial] to suppress parallel dispatch. The hook
    /// must visit each slice exactly once before returning.
    pub fn epo_cost_with_weight_and_context(
        &self,
        weight: EpoWeight,
        context: &BvhContext<'_>,
    ) -> Float {
        self.score_epo(0, 1, Some(context), weight)
    }

    /// Non-root indices return the raw endpoint overlap sum. Thread limit zero
    /// uses native parallelism. Slice boundaries are independent of thread count.
    pub fn subtree_epo_cost(&self, root: Index, threads: usize) -> Float {
        self.score_epo(root, threads, None, EpoWeight::default())
    }

    /// Compute the same metric using a borrowed scheduler. As in TinyBVH,
    /// only a loop with at least two slices and threading enabled invokes
    /// the context's parallel hook. The reduction always follows slice order.
    ///
    /// # Panics
    /// A custom scheduler must visit every slice exactly once.
    pub fn subtree_epo_cost_with_context(
        &self,
        root: Index,
        enable_threading: bool,
        context: &BvhContext<'_>,
    ) -> Float {
        self.score_epo(
            root,
            1,
            enable_threading.then_some(context),
            EpoWeight::default(),
        )
    }

    fn score_epo(
        &self,
        root: Index,
        threads: usize,
        context: Option<&BvhContext<'_>>,
        weight: EpoWeight,
    ) -> Float {
        assert!(matches!(
            self.geometry.view(),
            Geometry::Soup(_)
                | Geometry::Triples(..)
                | Geometry::Indexed(..)
                | Geometry::Strided(..)
        ));
        let ids = self.collect_nodes(root);
        kernel::View {
            nodes: &self.nodes,
            indices: &self.indices,
            tri_count: self.tri_count,
            triangle: |p| self.geometry.view().triangle(p),
            node_weight: |count: Index| self.costs.weight(count),
        }
        .score(&ids, || crate::parallel::workers(threads), context, weight)
    }
}
