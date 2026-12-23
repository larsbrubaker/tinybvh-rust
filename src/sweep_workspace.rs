// BuildFullSweep obtains its second group of buffers after sorting. This
// boundary is observable when either the scheduler or allocator is supplied.
use super::super::scheduled;
use super::{sort_into, Entry, Float, Index, Node, OwnedSweep, Scratch, Sweep};
use crate::{
    c_api::{
        allocation::{Header, Storage},
        HandlePart,
    },
    BvhContext, SahCosts,
};
use std::sync::{atomic::AtomicBool, Arc, Mutex};

pub(super) type Returned = Arc<Mutex<Option<OwnedSweep>>>;

// Fields drop in the order used by BuildFullSweep after StopNodeCounter.
pub(in super::super) struct Workspace {
    _sorted: [Storage<Index>; 3],
    bounds: [Storage<Entry>; 3],
    temporary: Storage<Entry>,
    costs: Storage<Float>,
    flags: Storage<AtomicBool>,
    ids: Vec<Index>,
    root: Node,
    ctx: Option<BvhContext<'static>>,
}

impl Workspace {
    pub(in super::super) fn prepare(
        header: &Storage<Header>,
        root: Node,
        fragments: &[Node],
        ctx: Option<BvhContext<'static>>,
    ) -> Option<Box<Self>> {
        let n = fragments.len();
        let mut flags: Storage<AtomicBool> = header.buffer(HandlePart::SweepFlags(n))?;
        flags.vector().resize_with(n, AtomicBool::default);
        let axis = |k| {
            let mut order: Storage<Index> = header.buffer(HandlePart::SweepIndices(n))?;
            order.vector().resize(n, 0);
            Some((k, (0..root.tri_count).collect::<Vec<_>>(), order))
        };
        let mut axes = [axis(0)?, axis(1)?, axis(2)?];
        crate::context::dispatch(&mut axes, 1, ctx.as_ref(), |batch| {
            for (k, ids, order) in batch {
                sort_into(fragments, root, *k, ids, order.vector());
            }
        });
        // The second radix pass leaves its permutation visible in primIdx
        // if the root remains a leaf.
        let ids = std::mem::take(&mut axes[0].1);
        let sorted = axes.map(|(_, _, order)| order);
        let mut costs: Storage<Float> = header.buffer(HandlePart::SweepCosts(n))?;
        costs.vector().resize(n, 0.);
        let bounds = || header.buffer(HandlePart::SweepBounds(n));
        let mut bounds: [Storage<Entry>; 3] = [bounds()?, bounds()?, bounds()?];
        let mut temporary: Storage<Entry> = header.buffer(HandlePart::SweepTemporary(n))?;
        temporary.vector().resize(n, Entry::default());
        let mut pairs = sorted
            .each_ref()
            .into_iter()
            .zip(bounds.iter_mut())
            .collect::<Vec<_>>();
        crate::context::dispatch(&mut pairs, 1, ctx.as_ref(), |batch| {
            for (order, entries) in batch {
                entries.vector().extend(order.as_slice().iter().map(|&id| {
                    let Node { min, max, .. } = fragments[id as usize];
                    Entry { min, max, id }
                }));
            }
        });
        Some(Box::new(Self {
            _sorted: sorted,
            bounds,
            temporary,
            costs,
            flags,
            ids,
            root,
            ctx,
        }))
    }

    pub(in super::super) fn finish(
        mut self: Box<Self>,
        force: bool,
        costs: SahCosts,
        (mut nodes, mut indices): (Vec<Node>, Vec<Index>),
        counter: Option<scheduled::Counter>,
    ) -> (Vec<Node>, Vec<Index>) {
        let ratio = if costs.intersection > 0. {
            (costs.traversal / costs.intersection) as Float
        } else {
            0.
        };
        if let Some(ctx) = self.ctx {
            // A split may send the original left-hand storage to a worker.
            // Recover its vectors on the caller after all descendants finish.
            let returned = Returned::default();
            let work = OwnedSweep {
                root: self.root,
                force,
                ratio,
                flags: Arc::new(std::mem::take(self.flags.vector())),
                ids: std::mem::take(&mut self.ids),
                orders: self.bounds.each_mut().map(|b| std::mem::take(b.vector())),
                costs: std::mem::take(self.costs.vector()),
                entries: std::mem::take(self.temporary.vector()),
                returned: Some(returned.clone()),
            };
            let result = scheduled::run_counted(self.root, work, ctx, (nodes, indices), counter);
            let work = returned
                .lock()
                .unwrap()
                .take()
                .expect("missing root sweep storage");
            *self.flags.vector() = Arc::into_inner(work.flags).expect("sweep jobs outstanding");
            for (dst, source) in self.bounds.iter_mut().zip(work.orders) {
                *dst.vector() = source;
            }
            *self.costs.vector() = work.costs;
            *self.temporary.vector() = work.entries;
            result
        } else {
            nodes.extend([self.root, Node::default()]);
            indices.extend_from_slice(&self.ids);
            Sweep {
                root: self.root,
                force,
                ratio,
                flags: self.flags.as_slice(),
            }
            .run(
                &mut nodes,
                0,
                &mut indices,
                self.bounds.each_mut().map(|b| b.vector().as_mut_slice()),
                Scratch {
                    costs: self.costs.vector(),
                    entries: self.temporary.vector(),
                },
                1,
            );
            (nodes, indices)
        }
    }
}
