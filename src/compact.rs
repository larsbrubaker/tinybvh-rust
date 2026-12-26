// CompactWalk and CollectSubtreeRoots. At one depth, the interior nodes in
// breadth-first order occur in the same order as a stopped depth-first walk.
use super::{Index, Node};

pub(crate) struct Job {
    root: usize,
    node_start: usize,
    id_start: usize,
    descendants: usize,
    references: usize,
}

pub(in super::super) fn frontier(nodes: &[Node], target: usize) -> (usize, Vec<usize>) {
    if nodes[0].is_leaf() || target > 1 << 24 {
        return (1, Vec::new());
    }
    let mut level = vec![0usize];
    let mut next = Vec::with_capacity((target * 2).min(nodes.len()));
    let mut previous = 0;
    for depth in 1..=24 {
        next.clear();
        for &i in &level {
            let first = nodes[i].left_first as usize;
            for j in [first, first + 1] {
                if !nodes[j].is_leaf() {
                    next.push(j)
                }
            }
        }
        if next.len() >= target
            || next.is_empty()
            || (1 << depth >= target && next.len() <= previous)
            || depth == 24
        {
            return (depth, next);
        }
        if 1 << depth >= target {
            previous = next.len()
        }
        std::mem::swap(&mut level, &mut next);
    }
    unreachable!()
}

struct Output<'a> {
    nodes: &'a mut [Node],
    ids: &'a mut [Index],
    node_start: usize,
    id_start: usize,
}

#[derive(Default)]
pub(in super::super) struct Buffers {
    pub(in super::super) nodes: Vec<Node>,
    pub(in super::super) ids: Vec<Index>,
    pub(in super::super) jobs: Vec<Job>,
}
pub(super) fn parallel(
    source: &mut Vec<Node>,
    indices: &mut Vec<Index>,
    buffers: &mut Buffers,
    tasks: usize,
    workers: usize,
    ctx: Option<&crate::BvhContext<'_>>,
) -> bool {
    let (depth, roots) = frontier(source, crate::convert_tasks::target(tasks));
    if roots.len() < 2 {
        return false;
    }
    let mut jobs = std::mem::take(&mut buffers.jobs);
    jobs.extend(roots.into_iter().map(|root| Job {
        root,
        node_start: 0,
        id_start: 0,
        descendants: 0,
        references: 0,
    }));
    crate::context::dispatch(&mut jobs, workers, ctx, |part| {
        let mut stack = Vec::with_capacity(32);
        for job in part {
            stack.push(job.root);
            while let Some(i) = stack.pop() {
                let n = source[i];
                if n.is_leaf() {
                    job.references += n.tri_count as usize
                } else {
                    job.descendants += 2;
                    let left = n.left_first as usize;
                    stack.extend([left + 1, left]);
                }
            }
        }
    });

    // Assign exact output spans. Leaves above the frontier and both slots
    // of every sibling pair stay in their serial positions.
    let mut nodes = std::mem::take(&mut buffers.nodes);
    nodes.reserve_exact(source.len());
    nodes.extend_from_slice(&source[..2]);
    let mut ids = std::mem::take(&mut buffers.ids);
    ids.reserve_exact(indices.len());
    let mut todo = vec![(0usize, 0usize)];
    let mut stops = jobs.iter_mut();
    while let Some((i, d)) = todo.pop() {
        let n = nodes[i];
        let first = n.left_first as usize;
        if n.is_leaf() {
            nodes[i].left_first = ids.len() as Index;
            ids.extend_from_slice(&indices[first..first + n.tri_count as usize]);
        } else {
            let start = nodes.len();
            nodes[i].left_first = start as Index;
            if d == depth {
                let job = stops.next().unwrap();
                debug_assert_eq!(source[job.root].left_first, n.left_first);
                job.node_start = start;
                job.id_start = ids.len();
                nodes.resize(start + job.descendants, Node::default());
                ids.resize(ids.len() + job.references, 0);
            } else {
                nodes.extend_from_slice(&source[first..first + 2]);
                todo.extend([(start + 1, d + 1), (start, d + 1)]);
            }
        }
    }
    debug_assert!(stops.next().is_none());

    // Split the two output buffers into non-overlapping borrows before
    // launching any workers. No worker writes its parent or sibling root.
    let mut outputs = Vec::with_capacity(jobs.len());
    let (mut nr, mut ir) = (nodes.as_mut_slice(), ids.as_mut_slice());
    let (mut nb, mut ib) = (0, 0);
    for j in &jobs {
        let (part, rest) = nr[j.node_start - nb..].split_at_mut(j.descendants);
        let (span, tail) = ir[j.id_start - ib..].split_at_mut(j.references);
        nr = rest;
        ir = tail;
        nb = j.node_start + j.descendants;
        ib = j.id_start + j.references;
        let first = source[j.root].left_first as usize;
        part[..2].copy_from_slice(&source[first..first + 2]);
        outputs.push(Output {
            nodes: part,
            ids: span,
            node_start: j.node_start,
            id_start: j.id_start,
        });
    }
    crate::context::dispatch(&mut outputs, workers, ctx, |part| {
        let mut stack = Vec::with_capacity(32);
        for out in part {
            stack.extend([1usize, 0]);
            let (mut np, mut ip) = (2, 0);
            while let Some(i) = stack.pop() {
                let n = out.nodes[i];
                let first = n.left_first as usize;
                if n.is_leaf() {
                    let count = n.tri_count as usize;
                    out.nodes[i].left_first = (out.id_start + ip) as Index;
                    out.ids[ip..ip + count].copy_from_slice(&indices[first..first + count]);
                    ip += count;
                } else {
                    out.nodes[i].left_first =
                        crate::partition::compact_child(out.node_start, np, out.nodes.len())
                            as Index;
                    out.nodes[np..np + 2].copy_from_slice(&source[first..first + 2]);
                    stack.extend([np + 1, np]);
                    np += 2;
                }
            }
            debug_assert_eq!((np, ip), (out.nodes.len(), out.ids.len()));
        }
    });
    buffers.jobs = jobs;
    buffers.nodes = std::mem::replace(source, nodes);
    buffers.ids = std::mem::replace(indices, ids);
    true
}
