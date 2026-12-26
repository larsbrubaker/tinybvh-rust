// Scheduled BuildSIMDSubtree. Fragments stay immutable after presplitting.
// Every job owns a disjoint span of the ID permutation.
use super::super::{scheduled, tree};
use super::{grow, slices::split_scheduled, Geometry, Node, SimdBuilder};
use crate::{context::dispatch, hq_tasks, task_slices::slice_start, BvhContext, SahCosts};
use std::{ops::Range, sync::Arc};

pub(in super::super) fn prepare_supplied(
    g: Geometry<'_>,
    builder: SimdBuilder,
    bounds: &mut Vec<Node>,
    ctx: Option<&crate::BvhContext<'_>>,
) -> Node {
    let slices = if ctx.is_some() {
        hq_tasks::prep(g.count())
    } else {
        1
    };
    if builder == SimdBuilder::Avx {
        prepare::<false>(g.count(), |i| g.fragment(i as u32), slices, 1, ctx, bounds)
    } else {
        prepare::<true>(
            g.count(),
            |i| {
                let mut f = Node::empty();
                for v in g.triangle(i as u32) {
                    grow::<true>(&mut f, v, v);
                }
                f
            },
            slices,
            1,
            ctx,
            bounds,
        )
    }
}

pub(super) fn prepare<const SIGNED: bool>(
    count: usize,
    fragment: impl Fn(usize) -> Node + Sync,
    slices: usize,
    workers: usize,
    ctx: Option<&BvhContext<'_>>,
    bounds: &mut Vec<Node>,
) -> Node {
    bounds.clear();
    bounds.resize(count, Node::default());
    let mut rest = bounds.as_mut_slice();
    let mut parts = Vec::with_capacity(slices);
    for k in 0..slices {
        let start = slice_start(count, k, slices);
        let (part, tail) = rest.split_at_mut(slice_start(count, k + 1, slices) - start);
        rest = tail;
        parts.push((start, part, Node::empty()));
    }
    dispatch(&mut parts, workers, ctx, |parts| {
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
    root
}

struct Task<const SIGNED: bool, const AVX: bool, const SLICES: bool> {
    fragments: Arc<Vec<Node>>,
    scratch: Option<Arc<crate::c_api::allocation::Storage<std::sync::atomic::AtomicU32>>>,
    root: Node,
    ids: Vec<u32>,
    force: bool,
    costs: SahCosts,
    ctx: BvhContext<'static>,
    slicing: crate::SimdSlicing,
}

pub(in super::super) fn build<const SIGNED: bool, const AVX: bool>(
    root: Node,
    fragments: Vec<Node>,
    force: bool,
    costs: SahCosts,
    (ctx, slicing): (BvhContext<'static>, crate::SimdSlicing),
    buffers: (Vec<Node>, Vec<u32>),
    mut supplied: Option<&mut super::super::protocol_binary::BinaryBuffers>,
) -> (Vec<Node>, Vec<u32>) {
    let fragments = Arc::new(fragments);
    let counter = supplied.as_deref_mut().and_then(|s| s.counter.take());
    let scratch = supplied
        .as_deref_mut()
        .and_then(|s| s.avx.take())
        .map(Arc::new);
    let work = Task::<SIGNED, AVX, true> {
        slicing,
        scratch: scratch.clone(),
        fragments: fragments.clone(),
        root,
        ids: (0..root.tri_count).collect(),
        force,
        costs,
        ctx,
    };
    let group = scheduled::start_counted(root, work, ctx, buffers, counter);
    // BuildBonsaiHQ frees idxTmp after the fallback subtree submission,
    // before BuildSIMDFinalize waits for the workers.
    drop(
        supplied
            .as_deref_mut()
            .and_then(|s| s.bonsai_temporary.take()),
    );
    ctx.barrier();
    let output = group.finish();
    drop(scratch);
    if let Some(s) = supplied {
        *s.fragments.vector() =
            Arc::into_inner(fragments).expect("barrier returned with active SIMD jobs");
    }
    output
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
                self.slicing.count(ids.len(), depth),
                if let Some(pad) = &self.scratch {
                    let range = crate::hq_tasks::scatter_span(
                        node.left_first as usize,
                        ids.len(),
                        pad.as_slice().len(),
                    );
                    super::slices::Pool::Avx(&self.ctx, &pad.as_slice()[range])
                } else {
                    super::slices::Pool::Caller(&self.ctx)
                },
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
            scratch: self.scratch.clone(),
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
    fragments: Arc<Vec<Node>>,
    cells: &[Node],
    (force, costs): (bool, SahCosts),
    ctx: BvhContext<'static>,
    (mut nodes, ids): (Vec<Node>, Vec<u32>),
    (order, counter): (&mut [usize], &mut Option<scheduled::Counter>),
) -> (Vec<Node>, Vec<u32>) {
    use super::super::bonsai::passes::for_each_cell;
    let count = cells.len();
    nodes.resize(ids.len() * 2, Node::default());
    nodes[0] = root;
    // Serial builds keep cell order. The threaded path uses stable
    // decreasing log2 buckets even when the scheduler executes inline.
    let threaded = ctx.spawn.is_some() && ctx.barrier.is_some();
    for (i, dst) in order.iter_mut().enumerate() {
        *dst = i;
    }
    if threaded {
        order.sort_by_key(|&i| cells[i].tri_count.leading_zeros());
    }
    let mut jobs = Vec::with_capacity(count);
    let mut large = Vec::new();
    for &i in order.iter() {
        let cell = cells[i];
        let start = cell.left_first as usize;
        let n = cell.tri_count as usize;
        let work = Task::<SIGNED, AVX, false> {
            slicing: Default::default(),
            scratch: None,
            fragments: Arc::clone(&fragments),
            root,
            ids: ids[start..start + n].to_vec(),
            force,
            costs,
            ctx,
        };
        let job = (2 + i, cell, work);
        if threaded && crate::spawn_rules::spawn_cell(ids.len(), n) {
            large.push(job)
        } else {
            jobs.push(Some(job))
        }
    }
    let mut group = scheduled::Group::new(ctx, nodes, ids, 2 * count, count);
    group.set_counter(counter.take(), 2 * count);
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
    group.finish_retaining(counter)
}
