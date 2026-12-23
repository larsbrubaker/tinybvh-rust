// The scalar builder shares immutable fragments between jobs. Only the ID
// permutation is split. Each job reuses its own non-default histogram.
use super::{sah, scheduled, tree, Index, Node};
use crate::{BvhContext, SahCosts};
use std::{ops::Range, sync::Arc};

struct Binned {
    fragments: Arc<Vec<Node>>,
    ids: Vec<Index>,
    root: Node,
    force: bool,
    costs: SahCosts,
    bins: u32,
    scratch: Vec<Node>,
}

pub(super) fn build(
    root: Node,
    fragments: Vec<Node>,
    force: bool,
    costs: SahCosts,
    bins: u32,
    ctx: BvhContext<'static>,
    mut pool: tree::BuildPool,
) -> (Vec<Node>, Vec<Index>) {
    let fragments = Arc::new(fragments);
    let work = Binned {
        fragments: fragments.clone(),
        ids: (0..root.tri_count).collect(),
        root,
        force,
        costs,
        bins,
        scratch: Vec::new(),
    };
    let mut supplied = pool.supplied.take();
    let counter = supplied.as_deref_mut().and_then(|s| s.counter.take());
    let result = scheduled::run_counted(
        root,
        work,
        ctx,
        pool.buffers(2 * root.tri_count as usize),
        counter,
    );
    if let Some(s) = supplied {
        *s.fragments.vector() =
            Arc::into_inner(fragments).expect("barrier returned with active fragments");
    }
    result
}

impl scheduled::Work for Binned {
    fn split(&mut self, node: &mut Node, range: Range<usize>, _: u32) -> Option<[Node; 2]> {
        if node.tri_count < 2 {
            return None;
        }
        let ids = &mut self.ids[range];
        let split = if self.bins == 8 {
            sah::split::<true>(
                *node,
                self.root,
                &self.fragments,
                ids,
                self.costs,
                self.bins,
                &mut self.scratch,
            )
        } else {
            sah::split::<false>(
                *node,
                self.root,
                &self.fragments,
                ids,
                self.costs,
                self.bins,
                &mut self.scratch,
            )
        };
        let first = node.left_first;
        let end = first + node.tri_count;
        let (mut left, mut right, mid) = match split {
            Some(plan) if plan.2 > first && plan.2 < end => plan,
            _ if self.force => tree::forced(&self.fragments, *node, ids),
            _ => return None,
        };
        let (l, r) = crate::partition::split_counts(first as u64, mid as u64, end as u64)?;
        left.left_first = first;
        left.tri_count = l as Index;
        right.left_first = mid;
        right.tri_count = r as Index;
        Some([left, right])
    }

    fn split_off(&mut self, cut: usize) -> Self {
        Self {
            fragments: Arc::clone(&self.fragments),
            ids: self.ids.split_off(cut),
            root: self.root,
            force: self.force,
            costs: self.costs,
            bins: self.bins,
            scratch: Vec::new(),
        }
    }

    fn into_ids(self) -> Vec<Index> {
        self.ids
    }
}
