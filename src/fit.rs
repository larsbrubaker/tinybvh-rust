// FitLeafs uses two independent passes. A reverse sweep collapses subtrees
// no larger than the limit. Oversized original leaves get an appended chain
// of pairs, one full left leaf at a time.
use super::{Index, Node};
use crate::fit_count::{defer, marker};

// Deferred subtrees are rare in depth-first layouts. One bit per node
// keeps the fallback scan independent of the size of the pending list.
#[derive(Default)]
#[repr(align(128))]
struct Plan {
    base: usize,
    deferred: Vec<u64>,
    pending: Vec<usize>,
    count: usize,
    oversized: Vec<usize>,
    pairs: usize,
}

impl Plan {
    #[inline]
    fn marked(&self, i: usize) -> bool {
        let (word, bit) = marker(i);
        self.deferred[word] & (1 << bit) != 0
    }

    fn scan(&mut self, nodes: &mut [Node], n: usize, limit: Index, pending: usize) {
        self.deferred.resize(nodes.len().div_ceil(64), 0);
        for i in (0..nodes.len()).rev() {
            let id = self.base + i;
            if id == 1 {
                continue;
            }
            let count = nodes[i].tri_count;
            if count > limit {
                self.oversized.push(i);
                self.pairs += crate::partition::fit_pairs(count as u64, limit as u64) as usize;
            } else if count == 0 {
                let first = nodes[i].left_first as usize;
                if first <= id || first >= n - 1 {
                    continue;
                }
                let left = first - self.base;
                if left + 1 < nodes.len() && !self.marked(left) && !self.marked(left + 1) {
                    merge(nodes, i, left, limit);
                } else {
                    let (word, bit) = marker(i);
                    self.deferred[word] |= 1 << bit;
                    if self.count == 0 {
                        // Even a zero- or one-entry list needs both endpoints
                        // when scanning the overflow range.
                        self.pending.resize(pending.min(nodes.len()).max(2), 0);
                    }
                    self.count = defer(&mut self.pending, self.count, id);
                }
            }
        }
    }

    fn finish(&self, nodes: &mut [Node], limit: Index, pending: usize) {
        let mut resolve = |i: usize| {
            let first = nodes[i].left_first as usize;
            merge(nodes, i, first, limit);
        };
        if self.count <= pending {
            for &i in &self.pending[..self.count] {
                resolve(i);
            }
        } else {
            let low = self.pending[crate::fit_count::low_slot(self.count, self.pending.len())];
            for i in (low..=self.pending[0]).rev() {
                if self.marked(i - self.base) {
                    resolve(i);
                }
            }
        }
    }
}

#[inline]
fn merge(nodes: &mut [Node], i: usize, left: usize, limit: Index) {
    let l = nodes[left].tri_count;
    let r = nodes[left + 1].tri_count;
    let count = crate::fit_count::merged_count(l as u64, r as u64, limit as u64);
    if count != 0 {
        nodes[i].left_first = nodes[left].left_first.min(nodes[left + 1].left_first);
        nodes[i].tri_count = count as Index;
    }
}

fn split(node: &mut Node, children: &mut [Node], base: usize, limit: Index) -> usize {
    let len = children.len();
    let mut leaf = *node;
    let mut parent = node;
    let mut written = 0;
    while leaf.tri_count > limit {
        parent.tri_count = 0;
        parent.left_first = crate::partition::compact_child(base, written, len) as Index;
        let (start, count) = crate::partition::right_span(
            leaf.left_first as u64,
            leaf.tri_count as u64,
            limit as u64,
        );
        children[written] = Node {
            tri_count: limit,
            ..leaf
        };
        leaf.left_first = start as Index;
        leaf.tri_count = count as Index;
        children[written + 1] = leaf;
        parent = &mut children[written + 1];
        written += 2;
    }
    written
}

pub(super) fn run(
    nodes: &mut Vec<Node>,
    limit: Index,
    slicing: crate::MaintenanceSlicing,
    threads: usize,
    ctx: Option<&crate::BvhContext<'_>>,
) {
    let enabled = threads != 1 && ctx.is_none_or(|c| c.parallel_for.is_some());
    let tasks = slicing.count(nodes.len(), enabled);
    if tasks == 1 {
        return serial(nodes, limit);
    }
    let workers = if ctx.is_some() {
        1
    } else {
        crate::parallel::workers(threads).min(tasks)
    };
    if workers == 1 && ctx.is_none() {
        return serial(nodes, limit);
    }
    execute(nodes, limit, tasks, workers, ctx, slicing.pending);
}

// Both passes use BVHBase::SliceStart, including uneven slice boundaries.
fn slices<T>(mut data: &mut [T], tasks: usize) -> impl Iterator<Item = &mut [T]> {
    let n = data.len();
    (1..=tasks).map(move |s| {
        let end = crate::task_slices::slice_start(n, s, tasks);
        let start = n - data.len();
        let (slice, tail) = std::mem::take(&mut data).split_at_mut(end - start);
        data = tail;
        slice
    })
}

// With one slice every child is already final. Skip the deferred flags
// and task descriptors, but keep split order identical to the sliced path.
fn serial(nodes: &mut Vec<Node>, limit: Index) {
    let n = nodes.len();
    let mut oversized = Vec::new();
    let mut pairs = 0;
    for i in (0..n).rev() {
        if i == 1 {
            continue;
        }
        let count = nodes[i].tri_count;
        if count == 0 {
            let left = nodes[i].left_first as usize;
            if left > i && left < n - 1 {
                merge(nodes, i, left, limit);
            }
        } else if count > limit {
            oversized.push(i);
            pairs += crate::partition::fit_pairs(count as u64, limit as u64) as usize;
        }
    }
    if pairs != 0 {
        let (original, extra) = grow(nodes, pairs);
        split_slice(&oversized, original, extra, n, limit);
    }
}

fn grow(nodes: &mut Vec<Node>, pairs: usize) -> (&mut [Node], &mut [Node]) {
    let n = nodes.len();
    let end = n
        .checked_add(pairs.checked_mul(2).unwrap())
        .expect("node count overflow");
    assert!(Index::try_from(end).is_ok());
    nodes.resize(end, Node::default());
    nodes.split_at_mut(n)
}

fn split_slice(
    oversized: &[usize],
    part: &mut [Node],
    children: &mut [Node],
    base: usize,
    limit: Index,
) {
    let mut written = 0;
    for &k in oversized.iter().rev() {
        written += split(
            &mut part[k],
            &mut children[written..],
            base + written,
            limit,
        );
    }
    debug_assert_eq!(written, children.len());
}

fn execute(
    nodes: &mut Vec<Node>,
    limit: Index,
    tasks: usize,
    workers: usize,
    ctx: Option<&crate::BvhContext<'_>>,
    pending: usize,
) {
    let n = nodes.len();
    let mut plans: Vec<_> = (0..tasks)
        .map(|j| Plan {
            base: crate::task_slices::slice_start(n, j, tasks),
            ..Plan::default()
        })
        .collect();
    let mut jobs: Vec<_> = slices(nodes, tasks).zip(&mut plans).collect();
    // Group short scans to amortize scoped thread creation. The slice
    // boundaries, caller callbacks and split-pass worker limit stay intact.
    let scanners = crate::fit_count::scan_workers(n, workers);
    crate::context::dispatch(&mut jobs, scanners, ctx, |group| {
        for (part, plan) in group {
            plan.scan(part, n, limit, pending);
        }
    });
    let mut pairs = 0usize;
    for plan in plans.iter().rev() {
        pairs += plan.pairs;
        plan.finish(nodes, limit, pending);
    }
    if pairs == 0 {
        return;
    }
    let (original, mut extra) = grow(nodes, pairs);
    let mut base = n;
    let mut work = Vec::new();
    for (part, plan) in slices(original, tasks).zip(plans) {
        let count = plan.pairs;
        // FitLeafs dispatches every slice when any leaf needs splitting.
        if count == 0 && ctx.is_none() {
            continue;
        }
        let (children, rest) = extra.split_at_mut(count * 2);
        extra = rest;
        work.push((plan.oversized, part, children, base));
        base += 2 * count;
    }
    // Most fitted trees need only a handful of splits. Revisit only the
    // oversized leaves in ascending order and avoid a second worker launch
    // for short chains. Each job still owns its exact output range.
    let split_workers = workers.min(pairs.div_ceil(256));
    crate::context::dispatch(&mut work, split_workers, ctx, |group| {
        for (oversized, part, children, base) in group {
            split_slice(oversized, part, children, *base, limit);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_pending_slices_skip_resolved_leaves() {
        for pending in [0, 1, 2, 7, crate::fit_count::PENDING, 4096] {
            for count in [1usize, 2, 7, 8, 127, 128, 129, 257] {
                // Uneven slicing can put the first member of a pair in the
                // previous slice. Local bit positions must not use global IDs.
                let base = 3;
                let end = base + 3 * count + 1;
                let first = end.next_multiple_of(2);
                let n = first + 2 * count;
                let leaf = Node {
                    tri_count: 1,
                    ..Default::default()
                };
                let mut nodes = vec![leaf; n];
                for j in 0..count {
                    let child = first + 2 * j;
                    nodes[base + 3 * j] = Node {
                        left_first: child as Index,
                        ..Default::default()
                    };
                    nodes[child].left_first = (2 * j) as Index;
                    nodes[child + 1].left_first = (2 * j + 1) as Index;
                }
                let mut plan = Plan {
                    base,
                    ..Default::default()
                };
                plan.scan(&mut nodes[base..end], n, 2, pending);
                assert_eq!(plan.count, count);
                assert_eq!(plan.pending.len(), pending.min(end - base).max(2));
                plan.finish(&mut nodes, 2, pending);
                for (i, node) in nodes[base..end].iter().enumerate() {
                    if i < 3 * count && i % 3 == 0 {
                        assert_eq!(
                            (node.left_first, node.tri_count),
                            ((2 * (i / 3)) as Index, 2)
                        );
                    } else {
                        assert_eq!(*node, leaf);
                    }
                }
            }
        }
    }
}
