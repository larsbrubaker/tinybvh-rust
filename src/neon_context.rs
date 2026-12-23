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

struct Task<const SIGNED: bool, const AVX: bool, const SLICES: bool> {
    fragments: Arc<Vec<Node>>,
    root: Node,
    ids: Vec<u32>,
    force: bool,
    costs: SahCosts,
    ctx: BvhContext<'static>,
}

pub(in super::super) fn build<const SIGNED: bool, const AVX: bool>(
    root: Node,
    fragments: Vec<Node>,
    force: bool,
    costs: SahCosts,
    ctx: BvhContext<'static>,
    buffers: (Vec<Node>, Vec<u32>),
) -> (Vec<Node>, Vec<u32>) {
    let work = Task::<SIGNED, AVX, true> {
        fragments: Arc::new(fragments),
        root,
        ids: (0..root.tri_count).collect(),
        force,
        costs,
        ctx,
    };
    scheduled::run_into(root, work, ctx, buffers)
}

impl<const SIGNED: bool, const AVX: bool, const SLICES: bool> scheduled::Work
    for Task<SIGNED, AVX, SLICES>
{
    const LOCAL_DEPTH: bool = true;

    fn split(&mut self, node: &mut Node, range: Range<usize>, depth: u32) -> Option<[Node; 2]> {
        if node.tri_count < 2 {
            return None;
        }
        let ids = &mut self.ids[range];
        let plan = if SLICES {
            split_scheduled::<SIGNED, AVX>(
                *node,
                self.root,
                &self.fragments,
                ids,
                self.force,
                self.costs,
                depth,
                super::slices::Pool::Caller(&self.ctx),
            )
        } else {
            super::split::<SIGNED, AVX>(
                *node,
                self.root,
                &self.fragments,
                ids,
                self.force,
                self.costs,
            )
        };
        let (mut l, mut r, mid) = match plan {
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

// Large Bonsai cells may submit descendants. The remaining cells are
// already work items in a shared queue. Neither uses horizontal slices.
pub(in super::super) fn mini_trees<const SIGNED: bool, const AVX: bool>(
    root: Node,
    fragments: Vec<Node>,
    cells: Vec<Node>,
    (force, costs): (bool, SahCosts),
    ctx: BvhContext<'static>,
    (mut nodes, ids): (Vec<Node>, Vec<u32>),
) -> (Vec<Node>, Vec<u32>) {
    use super::super::bonsai::passes::for_each_cell;
    let count = cells.len();
    nodes.resize(ids.len() * 2, Node::default());
    nodes[0] = root;
    let fragments = Arc::new(fragments);
    // Stable order within each power-of-two bucket, largest bucket first.
    let mut order: Vec<_> = (0..count).collect();
    order.sort_by_key(|&i| cells[i].tri_count.leading_zeros());
    let mut jobs = Vec::with_capacity(count);
    let mut large = Vec::new();
    for i in order {
        let cell = cells[i];
        let start = cell.left_first as usize;
        let n = cell.tri_count as usize;
        let work = Task::<SIGNED, AVX, false> {
            fragments: Arc::clone(&fragments),
            root,
            ids: ids[start..start + n].to_vec(),
            force,
            costs,
            ctx,
        };
        let job = (2 + i, cell, work);
        if crate::spawn_rules::spawn_cell(ids.len(), n) {
            large.push(job)
        } else {
            jobs.push(Some(job))
        }
    }
    let group = scheduled::Group::new(ctx, nodes, ids, 2 * count, count);
    let bounds = |mut cell: Node, work: &Task<SIGNED, AVX, false>| {
        for &id in &work.ids {
            let f = work.fragments[id as usize];
            cell.grow(f.min, f.max);
        }
        cell
    };
    let wait = !large.is_empty();
    for (slot, cell, work) in large {
        let child = Arc::clone(&group);
        ctx.spawn(move || {
            let cell = bounds(cell, &work);
            child.task::<_, true>(work, slot, cell, 0)
        });
    }
    for_each_cell(&mut jobs, &ctx, |_, job| {
        let (slot, cell, work) = job.take().unwrap();
        let cell = bounds(cell, &work);
        group.task::<_, false>(work, slot, cell, 0)
    });
    if wait {
        ctx.barrier()
    }
    group.finish()
}
