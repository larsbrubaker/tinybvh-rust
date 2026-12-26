// BuildBonsai and BuildBonsaiTrees, tiny_bvh_base.h. Each scatter task
// owns the part of every occupied cell belonging to its input slice.
use super::Node;
use crate::{context::dispatch, partition::cell_span, task_slices::slice_start, BvhContext};

struct Slice<'a> {
    start: usize,
    keys: Vec<u32>,
    hist: &'a mut [u32],
    runs: Vec<&'a mut [u32]>,
}

pub(super) fn scatter(
    root: Node,
    dim: [usize; 3],
    frags: &[Node],
    ids: &mut [u32],
    slices: usize,
    workers: usize,
    ctx: Option<&BvhContext<'_>>,
) -> Vec<Node> {
    let grid: usize = dim.iter().product();
    let mut hist = vec![0; slices.checked_mul(grid).expect("Bonsai histogram overflow")];
    let mut cells = Vec::new();
    scatter_into(root, dim, frags, ids, (workers, ctx), &mut hist, || {
        Some(&mut cells)
    })
    .unwrap();
    cells
}
pub(super) fn scatter_into<'a>(
    root: Node,
    dim: [usize; 3],
    frags: &[Node],
    ids: &mut [u32],
    (workers, ctx): (usize, Option<&BvhContext<'_>>),
    hist: &mut [u32],
    request: impl FnOnce() -> Option<&'a mut Vec<Node>>,
) -> Option<()> {
    let scale: [f32; 3] = std::array::from_fn(|k| {
        let d = root.max[k] - root.min[k];
        if d > 0. {
            dim[k] as f32 / (2. * d)
        } else {
            0.
        }
    });
    let grid: usize = dim.iter().product();
    let n = ids.len();
    let slices = hist.len() / grid;
    let cut = |s| slice_start(n, s, slices);
    let mut jobs: Vec<_> = hist
        .chunks_exact_mut(grid)
        .enumerate()
        .map(|(s, hist)| Slice {
            start: cut(s),
            keys: vec![0; cut(s + 1) - cut(s)],
            hist,
            runs: Vec::new(),
        })
        .collect();
    dispatch(&mut jobs, workers, ctx, |batch| {
        for job in batch {
            for (key, f) in job.keys.iter_mut().zip(&frags[job.start..]) {
                let coord = |k: usize| {
                    (((f.min[k] + f.max[k] - root.min[k] * 2.) * scale[k]) as usize).min(dim[k] - 1)
                };
                let g = coord(0) + dim[0] * (coord(1) + dim[1] * coord(2));
                *key = g as u32;
                job.hist[g] += 1;
            }
        }
    });
    // Rewrite each nonzero count as the index of its output run. Empty
    // (slice, cell) combinations need no borrow of the destination.
    let mut rest = ids;
    let cells = request()?;
    for g in 0..grid {
        let start = n - rest.len();
        for job in &mut jobs {
            let len = job.hist[g] as usize;
            if len != 0 {
                job.hist[g] = job.runs.len() as u32;
                job.runs.push(rest.split_off_mut(..len).unwrap());
            }
        }
        let count = n - rest.len() - start;
        if count > 0 {
            let (left_first, tri_count, _) = cell_span(start, count, n);
            cells.push(Node {
                left_first,
                tri_count,
                ..Node::empty()
            });
        }
    }
    debug_assert!(rest.is_empty());
    dispatch(&mut jobs, workers, ctx, |batch| {
        for job in batch {
            for (id, &key) in (job.start..).zip(&job.keys) {
                let run = &mut job.runs[job.hist[key as usize] as usize];
                *run.split_off_first_mut().unwrap() = id as u32;
            }
        }
    });
    Some(())
}

// BuildBonsaiTrees::forEachCell. A worker claims the next mutable job
// before visiting a cell. The queue guard never spans the traversal.
pub(in super::super) fn for_each_cell<T: Send>(
    jobs: &mut [T],
    ctx: &BvhContext<'_>,
    body: impl Fn(usize, &mut T) + Sync,
) {
    let mut tasks = vec![(); crate::spawn_rules::cell_tasks(jobs.len())];
    let queue = std::sync::Mutex::new(jobs.iter_mut().enumerate());
    dispatch(&mut tasks, 1, Some(ctx), |_| loop {
        let next = queue.lock().unwrap().next();
        let Some((c, job)) = next else { break };
        body(c, job);
    });
}

fn visit(
    nodes: &[Node],
    root: usize,
    threshold: f32,
    mut promote: impl FnMut(Node),
    mut vacate: impl FnMut(usize),
) {
    let mut stack = [0; 128];
    let mut depth = 0;
    let mut current = root;
    loop {
        let node = nodes[current];
        if node.is_leaf() || node.surface_area() < threshold || depth == stack.len() {
            promote(node);
            if depth == 0 {
                return;
            }
            depth -= 1;
            current = stack[depth];
        } else {
            current = node.left_first as usize;
            vacate(current);
            stack[depth] = current + 1;
            depth += 1;
        }
    }
}

pub(super) fn prune(
    nodes: &[Node],
    count: usize,
    threshold: f32,
    ctx: &BvhContext<'_>,
) -> (Vec<Node>, Vec<usize>) {
    let mut counts = vec![0usize; count];
    count_roots(nodes, threshold, ctx, &mut counts);
    let total = counts.iter().sum::<usize>();
    let mut promoted = vec![Node::default(); total];
    let mut pairs = Vec::with_capacity(total - 1);
    pairs.extend((2..2 * count).step_by(2));
    pairs.resize(total - 1, 0);
    write_roots(
        nodes,
        threshold,
        ctx,
        &counts,
        &mut promoted,
        &mut pairs[count - 1..],
    );
    (promoted, pairs)
}

pub(super) fn count_roots(
    nodes: &[Node],
    threshold: f32,
    ctx: &BvhContext<'_>,
    counts: &mut [usize],
) {
    for_each_cell(counts, ctx, |c, n| {
        visit(nodes, 2 + c, threshold, |_| *n += 1, |_| {});
    });
}

pub(super) fn write_roots(
    nodes: &[Node],
    threshold: f32,
    ctx: &BvhContext<'_>,
    counts: &[usize],
    mut roots: &mut [Node],
    mut freed: &mut [usize],
) {
    // Each cell contributing n roots vacates n - 1 child pairs. Scan
    // in cell order so that both sets of output slots are deterministic.
    let mut jobs: Vec<_> = counts
        .iter()
        .map(|&n| {
            (
                roots.split_off_mut(..n).unwrap(),
                freed.split_off_mut(..n - 1).unwrap(),
            )
        })
        .collect();
    for_each_cell(&mut jobs, ctx, |c, (roots, freed)| {
        visit(
            nodes,
            2 + c,
            threshold,
            |node| *roots.split_off_first_mut().unwrap() = node,
            |pair| *freed.split_off_first_mut().unwrap() = pair,
        );
        debug_assert!(roots.is_empty() && freed.is_empty());
    });
}

#[test]
fn scatter_preserves_input_order_across_sparse_slices() {
    let n = 50_003;
    let root = Node {
        max: [16., 0., 0.],
        tri_count: n,
        ..Node::default()
    };
    // The middle slice has no entries in cell 15. The last point of
    // each alternating pair lands on the upper bound, clamped to cell 15.
    let coords = |i| {
        if (16667..33335).contains(&i) || i & 1 == 0 {
            2.
        } else {
            16.
        }
    };
    let frags: Vec<_> = (0..n)
        .map(|i| {
            let p = [coords(i), 0., 0.];
            Node {
                min: p,
                max: p,
                ..Node::default()
            }
        })
        .collect();
    let mut ids = vec![u32::MAX; n as usize];
    let cells = scatter(
        root,
        [16, 1, 1],
        &frags,
        &mut ids,
        3,
        1,
        Some(&BvhContext::default()),
    );
    let mut expected: Vec<_> = (0..n).collect();
    expected.sort_by_key(|&i| coords(i) as u32);
    assert_eq!(ids, expected);
    assert_eq!(cells.len(), 2);
    assert_eq!(cells[0].tri_count, cells[1].left_first);
    assert_eq!(cells[0].tri_count + cells[1].tri_count, n);
}

#[test]
fn prune_preserves_stack_limit_and_vacated_pair_order() {
    // A left spine one level deeper than the fixed stack. The interior
    // node at depth 128 must be promoted intact, before all right siblings.
    let mut nodes = vec![
        Node {
            tri_count: 1,
            ..Node::default()
        };
        262
    ];
    for i in 0..=128 {
        nodes[2 + 2 * i].tri_count = 0;
        nodes[2 + 2 * i].left_first = (4 + 2 * i) as u32;
        nodes[3 + 2 * i].left_first = i as u32;
    }
    let (promoted, pairs) = prune(&nodes, 2, 0., &BvhContext::default());
    assert_eq!(promoted.len(), 130);
    assert_eq!(promoted[0], nodes[258]);
    assert!(promoted[1..]
        .iter()
        .map(|n| n.left_first)
        .eq((0..=128).rev()));
    assert!(pairs.into_iter().eq((2..=258).step_by(2)));
}
