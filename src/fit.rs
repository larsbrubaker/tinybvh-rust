// FitLeafs uses two independent passes. A reverse sweep collapses subtrees
// no larger than the limit. Oversized original leaves get an appended chain
// of pairs, one full left leaf at a time.
use super::{Index, Node};

fn collapse(nodes: &mut [Node], counts: &mut [Index], base: usize, i: usize, limit: Index) -> bool {
    let n = nodes[i];
    if n.is_leaf() {
        counts[i] = n.tri_count;
        return true;
    }
    let left = n.left_first as usize - base;
    if left + 1 >= nodes.len() || counts[left] == Index::MAX || counts[left + 1] == Index::MAX {
        counts[i] = Index::MAX;
        return false;
    }
    let total = counts[left] + counts[left + 1];
    counts[i] = total;
    if total <= limit {
        nodes[i].left_first = nodes[left].left_first.min(nodes[left + 1].left_first);
        nodes[i].tri_count = total;
    }
    true
}

struct Slice<'a> {
    base: usize,
    nodes: &'a mut [Node],
    counts: &'a mut [Index],
    pending: Vec<usize>,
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
    let n = nodes.len();
    let tasks = if n < 8192 || threads == 1 {
        1
    } else {
        (n / 4096).min(32)
    };
    let workers = if tasks == 1 {
        1
    } else {
        crate::parallel::workers(threads).min(tasks)
    };
    let width = n.div_ceil(if workers == 1 { 1 } else { tasks });
    let mut counts = vec![0; n];
    let mut jobs: Vec<_> = nodes
        .chunks_mut(width)
        .zip(counts.chunks_mut(width))
        .enumerate()
        .map(|(j, (part, counts))| Slice {
            base: j * width,
            nodes: part,
            counts,
            pending: Vec::new(),
            pairs: 0,
        })
        .collect();
    crate::parallel::batches(&mut jobs, workers, |group| {
        for s in group {
            for i in (0..s.nodes.len()).rev() {
                if s.base + i == 1 {
                    continue;
                }
                let count = s.nodes[i].tri_count;
                if count > limit {
                    s.pairs += crate::partition::fit_pairs(count as u64, limit as u64) as usize;
                }
                if !collapse(s.nodes, s.counts, s.base, i, limit) {
                    s.pending.push(s.base + i);
                }
            }
        }
    });
    // Only ancestors that depend on later slices need the global sweep.
    let plans: Vec<_> = jobs.into_iter().map(|s| (s.pairs, s.pending)).collect();
    let mut pairs = 0usize;
    for (count, pending) in plans.iter().rev() {
        pairs += *count;
        for &i in pending.iter() {
            let resolved = collapse(nodes, &mut counts, 0, i, limit);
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
    for (j, (part, (count, _))) in original.chunks_mut(width).zip(plans).enumerate() {
        if count == 0 {
            continue;
        }
        let (children, rest) = extra.split_at_mut(count * 2);
        extra = rest;
        work.push((j * width, part, children, base));
        base += 2 * count;
    }
    crate::parallel::batches(&mut work, workers, |group| {
        for (start, part, children, base) in group {
            let mut written = 0;
            for (k, node) in part.iter_mut().enumerate() {
                if *start + k != 1 && node.tri_count > limit {
                    written += split(node, &mut children[written..], *base + written, limit);
                }
            }
            debug_assert_eq!(written, children.len());
        }
    });
}
