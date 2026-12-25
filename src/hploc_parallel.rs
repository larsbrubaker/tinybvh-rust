// A Morton interval separated from its neighbors by larger deltas can
// finish its local reductions without observing either neighbor.
use super::{cluster_range, reduce, Arena, Index, Node};

pub(super) const MIN_PARALLEL: usize = 8192;

pub(super) struct Range<'a> {
    pub order: &'a mut [Index],
    pub delta: &'a [u64],
    pub parent: &'a mut [Index],
    pub sizes: &'a mut [Index],
    pub slots: &'a mut [Index],
    pub inner: &'a mut [Node],
    pub base: usize,
}

// Leaf IDs remain global. The worker owns the temporary interior slots
// in [base, base + len). One merge consumes one free slot, so there is
// exactly one slot left per surviving cluster when a worker finishes.
struct Local<'a> {
    leaves: &'a [Node],
    inner: &'a mut [Node],
    base: usize,
    slots: &'a [Index],
    free: usize,
}
impl Arena for Local<'_> {
    #[inline(always)]
    fn get_node(&self, id: Index) -> Node {
        let i = id as usize;
        if i < self.leaves.len() {
            self.leaves[i]
        } else {
            self.inner[i - self.base]
        }
    }
    #[inline(always)]
    fn add(&mut self, node: Node) -> Index {
        self.free -= 1;
        let id = self.slots[self.free];
        self.inner[id as usize - self.base] = node;
        id
    }
}

impl Range<'_> {
    fn split(&mut self, at: usize) -> (Range<'_>, Range<'_>) {
        let (a, b) = self.order.split_at_mut(at);
        let (da, db) = self.delta.split_at(at);
        let (pa, pb) = self.parent.split_at_mut(at);
        let (sa, sb) = self.sizes.split_at_mut(at);
        let (fa, fb) = self.slots.split_at_mut(at);
        let (ia, ib) = self.inner.split_at_mut(at);
        (
            Range {
                order: a,
                delta: da,
                parent: pa,
                sizes: sa,
                slots: fa,
                inner: ia,
                base: self.base,
            },
            Range {
                order: b,
                delta: db,
                parent: pb,
                sizes: sb,
                slots: fb,
                inner: ib,
                base: self.base + at,
            },
        )
    }
    pub(super) fn run(mut self, leaves: &[Node], workers: usize, limit: usize) -> usize {
        let n = self.order.len();
        let children = if workers > 1 && n >= MIN_PARALLEL {
            // The serial walk joins left on equality. Its last split
            // is therefore the rightmost occurrence of the largest delta.
            let cut = crate::hploc_order::boundary(self.delta);
            let left_workers = crate::hploc_order::left_workers(cut, n, workers);
            let (left, right) = self.split(cut);
            let (a, b) = std::thread::scope(|scope| {
                let handle = scope.spawn(move || left.run(leaves, left_workers, 16));
                let b = right.run(leaves, workers - left_workers, 16);
                (handle.join().unwrap(), b)
            });
            let (end, count) = crate::hploc_order::stitch(n, cut, a, b);
            self.order.copy_within(cut..end, a);
            self.slots.copy_within(cut..end, a);
            Some(count)
        } else {
            None
        };
        let mut arena = Local {
            leaves,
            inner: self.inner,
            base: self.base,
            slots: self.slots,
            free: children.unwrap_or(n),
        };
        let remaining = if let Some(count) = children {
            reduce(&mut arena, &mut self.order[..count], limit)
        } else {
            cluster_range(
                &mut arena,
                self.order,
                self.delta,
                self.parent,
                self.sizes,
                limit,
            )
        };
        debug_assert_eq!(remaining, arena.free);
        remaining
    }
}
