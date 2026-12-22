// Scheduled BuildSIMDSubtree. Fragments stay immutable after presplitting.
// Every job owns a disjoint span of the ID permutation.
use super::super::{scheduled, tree};
use super::{grow, split_scheduled, Node};
use crate::{context::dispatch, hq_tasks, task_slices::slice_start, BvhContext, SahCosts};
use std::{ops::Range, sync::Arc};

pub(super) fn prepare<const SIGNED: bool>(
    count: usize,
    fragment: impl Fn(usize) -> Node + Sync,
    ctx: &BvhContext<'_>,
) -> (Node, Vec<Node>) {
    let slices = hq_tasks::prep(count);
    let mut bounds = vec![Node::default(); count];
    let mut rest = bounds.as_mut_slice();
    let mut parts = Vec::with_capacity(slices);
    for k in 0..slices {
        let start = slice_start(count, k, slices);
        let (part, tail) = rest.split_at_mut(slice_start(count, k + 1, slices) - start);
        rest = tail;
        parts.push((start, part, Node::empty()));
    }
    dispatch(&mut parts, 1, Some(ctx), |parts| {
        for (start, part, root) in parts {
            for (j, f) in part.iter_mut().enumerate() {
                *f = fragment(*start + j);
                grow::<SIGNED>(root, f.min, f.max);
            }
        }
    });
    let mut root = Node::empty();
    for (_, _, b) in parts {
        grow::<SIGNED>(&mut root, b.min, b.max);
    }
    root.tri_count = count as u32;
    (root, bounds)
}

struct Task<const SIGNED: bool, const AVX: bool> {
    fragments: Arc<Vec<Node>>,
    root: Node,
    ids: Vec<u32>,
    force: bool,
    costs: SahCosts,
    ctx: BvhContext<'static>,
}

pub(super) fn build<const SIGNED: bool, const AVX: bool>(
    root: Node,
    fragments: Vec<Node>,
    force: bool,
    costs: SahCosts,
    ctx: BvhContext<'static>,
    buffers: (Vec<Node>, Vec<u32>),
) -> (Vec<Node>, Vec<u32>) {
    let work = Task::<SIGNED, AVX> {
        fragments: Arc::new(fragments),
        root,
        ids: (0..root.tri_count).collect(),
        force,
        costs,
        ctx,
    };
    scheduled::run_into(root, work, ctx, buffers)
}

impl<const SIGNED: bool, const AVX: bool> scheduled::Work for Task<SIGNED, AVX> {
    const LOCAL_DEPTH: bool = true;

    fn split(&mut self, node: &mut Node, range: Range<usize>, depth: u32) -> Option<[Node; 2]> {
        if node.tri_count < 2 {
            return None;
        }
        let ids = &mut self.ids[range];
        let (mut l, mut r, mid) = match split_scheduled::<SIGNED, AVX>(
            *node,
            self.root,
            &self.fragments,
            ids,
            self.force,
            self.costs,
            depth,
            &self.ctx,
        ) {
            Some(s) => s,
            None if self.force => tree::forced(&self.fragments, *node, ids),
            None => return None,
        };
        let first = node.left_first;
        let end = first + node.tri_count;
        let (a, b) = crate::partition::split_counts(first as u64, mid as u64, end as u64)?;
        l.left_first = first;
        l.tri_count = a as u32;
        r.left_first = mid;
        r.tri_count = b as u32;
        Some([l, r])
    }
    fn split_off(&mut self, cut: usize) -> Self {
        Self {
            fragments: Arc::clone(&self.fragments),
            ids: self.ids.split_off(cut),
            ..*self
        }
    }
    fn into_ids(self) -> Vec<u32> {
        self.ids
    }
}
