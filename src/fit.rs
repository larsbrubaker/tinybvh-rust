// FitLeafs uses two independent passes. A reverse sweep collapses subtrees
// no larger than the limit. Oversized original leaves get an appended chain
// of pairs, one full left leaf at a time.
use super::{Index, Node};

// In reverse order, a resolved child that remains interior is already
// too large to merge. Only unresolved ancestors need a separate marker.
fn collapse(
    nodes: &mut [Node],
    deferred: &mut [bool],
    base: usize,
    i: usize,
    limit: Index,
) -> bool {
    let first = nodes[i].left_first as usize;
    if first <= base + i {
        return true;
    }
    let left = first - base;
    if left + 1 >= nodes.len() || deferred[left] || deferred[left + 1] {
        deferred[i] = true;
        return false;
    }
    let l = nodes[left].tri_count;
    let r = nodes[left + 1].tri_count;
    let count = crate::fit_count::merged_count(l as u64, r as u64, limit as u64);
    if count != 0 {
        nodes[i].left_first = nodes[left].left_first.min(nodes[left + 1].left_first);
        nodes[i].tri_count = count as Index;
    }
    true
}

struct Slice<'a> {
    base: usize,
    nodes: &'a mut [Node],
    deferred: &'a mut [bool],
    pending: Vec<usize>,
    oversized: Vec<usize>,
    pairs: usize,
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

pub(super) fn run(nodes: &mut Vec<Node>, limit: Index, threads: usize) {
    let tasks = crate::convert_tasks::count(nodes.len(), threads != 1);
    let workers = if tasks == 1 {
        1
    } else {
        crate::parallel::workers(threads).min(tasks)
    };
    execute(
        nodes,
        limit,
        if workers == 1 { 1 } else { tasks },
        workers,
        None,
    );
}

pub(super) fn run_with_context(
    nodes: &mut Vec<Node>,
    limit: Index,
    enabled: bool,
    ctx: &crate::BvhContext<'_>,
) {
    let tasks = crate::convert_tasks::count(nodes.len(), enabled && ctx.parallel_for.is_some());
    execute(nodes, limit, tasks, 1, (tasks > 1).then_some(ctx));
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

fn execute(
    nodes: &mut Vec<Node>,
    limit: Index,
    tasks: usize,
    workers: usize,
    ctx: Option<&crate::BvhContext<'_>>,
) {
    let n = nodes.len();
    let mut deferred = vec![false; n];
    let mut jobs: Vec<_> = slices(nodes, tasks)
        .zip(slices(&mut deferred, tasks))
        .enumerate()
        .map(|(j, (part, deferred))| Slice {
            base: crate::task_slices::slice_start(n, j, tasks),
            nodes: part,
            deferred,
            pending: Vec::new(),
            oversized: Vec::new(),
            pairs: 0,
        })
        .collect();
    crate::context::dispatch(&mut jobs, workers, ctx, |group| {
        for s in group {
            for i in (0..s.nodes.len()).rev() {
                if s.base + i == 1 {
                    continue;
                }
                let count = s.nodes[i].tri_count;
                if count > limit {
                    s.oversized.push(i);
                    s.pairs += crate::partition::fit_pairs(count as u64, limit as u64) as usize;
                }
                if count == 0 && !collapse(s.nodes, s.deferred, s.base, i, limit) {
                    s.pending.push(s.base + i);
                }
            }
        }
    });
    // Only ancestors that depend on later slices need the global sweep.
    let plans: Vec<_> = jobs
        .into_iter()
        .map(|s| (s.pairs, s.pending, s.oversized))
        .collect();
    let mut pairs = 0usize;
    for (count, pending, _) in plans.iter().rev() {
        pairs += *count;
        for &i in pending.iter() {
            deferred[i] = false;
            let resolved = collapse(nodes, &mut deferred, 0, i, limit);
            debug_assert!(resolved);
        }
    }
    if pairs == 0 {
        return;
    }
    let end = n
        .checked_add(pairs.checked_mul(2).unwrap())
        .expect("node count overflow");
    assert!(Index::try_from(end).is_ok());
    nodes.resize(end, Node::default());
    let (original, mut extra) = nodes.split_at_mut(n);
    let mut base = n;
    let mut work = Vec::new();
    for (part, (count, _, oversized)) in slices(original, tasks).zip(plans) {
        // FitLeafs dispatches every slice when any leaf needs splitting.
        if count == 0 && ctx.is_none() {
            continue;
        }
        let (children, rest) = extra.split_at_mut(count * 2);
        extra = rest;
        work.push((oversized, part, children, base));
        base += 2 * count;
    }
    // Most fitted trees need only a handful of splits. Revisit only the
    // oversized leaves in ascending order and avoid a second worker launch
    // for short chains. Each job still owns its exact output range.
    let split_workers = workers.min(pairs.div_ceil(256));
    crate::context::dispatch(&mut work, split_workers, ctx, |group| {
        for (oversized, part, children, base) in group {
            let mut written = 0;
            for &k in oversized.iter().rev() {
                written += split(
                    &mut part[k],
                    &mut children[written..],
                    *base + written,
                    limit,
                );
            }
            debug_assert_eq!(written, children.len());
        }
    });
}
