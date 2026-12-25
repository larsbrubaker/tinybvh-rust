// MBVH::DecodeEmit appends children in parent order. At any cursor i
// in that queue, [i, next(i)) is the set of pending roots. Mapping each
// boundary to its first child partitions the next row in the same order.
use super::{reduce_children, WideNode};

type Row<'a, const M: usize> = (usize, &'a mut [WideNode<M>]);

fn plan<const M: usize>(nodes: &[WideNode<M>], groups: usize) -> Option<Vec<Vec<usize>>> {
    let n = nodes.len();
    let next = |start, end| {
        nodes[start..end]
            .iter()
            .find(|c| !c.is_leaf())
            .map(|c| c.child[0] as usize)
    };
    let first = groups * 6;
    let end = next(first, n)?;
    if end - first < groups {
        return None;
    }
    let mut cuts: Vec<_> = (0..=groups)
        .map(|i| first + crate::task_slices::slice_start(end - first, i, groups))
        .collect();
    let mut rows = Vec::with_capacity(12);
    while cuts[0] < n {
        // A very deep tree can have little work per row. Keep the
        // leaf-only strategy available without allocating per depth.
        if rows.len() == 32 {
            return None;
        }
        let mut below = vec![n; groups + 1];
        below[groups] = next(cuts[groups], n).unwrap_or(n);
        for i in (0..groups).rev() {
            // A group of leaves owns an empty interval in the next row.
            below[i] = next(cuts[i], cuts[i + 1]).unwrap_or(below[i + 1]);
        }
        debug_assert_eq!(below[0], cuts[groups]);
        rows.push(cuts);
        cuts = below;
    }
    Some(rows)
}

fn update<const M: usize>(mut rows: Vec<Row<'_, M>>, leaf: &impl Fn(&mut WideNode<M>)) {
    let mut children: &[WideNode<M>] = &[];
    let mut base = 0;
    while let Some((start, part)) = rows.pop() {
        for node in part.iter_mut().rev() {
            if node.is_leaf() {
                leaf(node);
            } else {
                reduce_children(node, children, base);
            }
        }
        children = part;
        base = start;
    }
}

// Return the number of nodes left for the serial reverse sweep. All
// slices are disjoint, including when two boundaries map to the same ID.
pub(super) fn run<const M: usize>(
    nodes: &mut [WideNode<M>],
    workers: usize,
    leaf: &(impl Fn(&mut WideNode<M>) + Sync),
) -> Option<usize> {
    let groups = workers.min(64) * 4;
    let rows = plan(nodes, groups)?;
    let first = rows[0][0];
    let mut bands: Vec<_> = (0..groups)
        .map(|_| (0usize, Vec::with_capacity(rows.len())))
        .collect();
    let mut tail = &mut nodes[first..];
    for row in rows {
        for ((cost, parts), pair) in bands.iter_mut().zip(row.windows(2)) {
            let len = pair[1] - pair[0];
            if len > 0 {
                let (part, rest) = tail.split_at_mut(len);
                tail = rest;
                *cost += len;
                parts.push((pair[0], part));
            }
        }
    }
    debug_assert!(tail.is_empty());
    // Assign larger subtrees first, using the exact number of nodes in
    // each band. A sparse branch need not occupy an entire worker.
    bands.sort_unstable_by_key(|b| std::cmp::Reverse(b.0));
    let mut jobs: Vec<_> = (0..workers.min(groups)).map(|_| (0, Vec::new())).collect();
    for (cost, parts) in bands {
        let job = jobs.iter_mut().min_by_key(|j| j.0).unwrap();
        job.0 += cost;
        job.1.push(parts);
    }
    crate::parallel::batches(&mut jobs, workers, |jobs| {
        for (_, bands) in jobs {
            for band in bands.drain(..) {
                update(band, leaf);
            }
        }
    });
    Some(first)
}

#[cfg(test)]
mod tests {
    use super::super::Node;
    use super::*;

    // Independently count all emitted children. Include empty projected
    // ranges and two shapes which must fall back to the leaf-only pass.
    #[test]
    fn projected_rows_cover_each_child_once() {
        let blank = WideNode::<4>::branch(Node::empty());
        let build = |arity: &dyn Fn(usize) -> usize| {
            let mut nodes = vec![blank];
            let mut edge = vec![1];
            let mut i = 0;
            while i < nodes.len() {
                let count = arity(i);
                if count == 0 {
                    nodes[i].tri_count = 1;
                }
                nodes[i].child_count = count as u32;
                for k in 0..count {
                    nodes[i].child[k] = nodes.len() as _;
                    nodes.push(blank);
                }
                edge.push(nodes.len());
                i += 1;
            }
            (nodes, edge)
        };
        let (chain, _) = build(&|i| if i < 1024 && i % 2 == 0 { 2 } else { 0 });
        assert!(plan(&chain, 8).is_none());
        let (deep, _) = build(&|i| {
            if i < 48 || (i < 6000 && i % 2 == 0) {
                2
            } else {
                0
            }
        });
        assert!(plan(&deep, 8).is_none());

        let (nodes, edge) = build(&|i| {
            if i < 2048 || (i < 10_000 && i % 11 == 0) {
                2 + i % 3
            } else {
                0
            }
        });
        for groups in [8, 12, 28, 64, 128, 256] {
            let rows = plan(&nodes, groups).unwrap();
            let mut cursor = groups * 6;
            for (i, row) in rows.iter().enumerate() {
                assert_eq!(row[0], cursor);
                assert!(row.is_sorted());
                cursor = row[groups];
                for (k, &cut) in row.iter().enumerate() {
                    let child = rows.get(i + 1).map_or(nodes.len(), |next| next[k]);
                    assert_eq!(edge[cut], child);
                }
            }
            assert_eq!(cursor, nodes.len());
        }
    }
}
