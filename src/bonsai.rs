// Bonsai (Ganestam et al.). Build mini trees independently, then graft their
// promoted nodes into a binned top tree in the original cell traversal order.
#[path = "bonsai_passes.rs"]
pub(super) mod passes;
#[path = "bonsai_storage.rs"]
pub(super) mod storage;
use super::{
    neon::split,
    tree::{merge_subtree, Builder},
    Node,
};

/// Strategy for joining the promoted mini-tree roots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BonsaiTopTree {
    Binned,
    FullSweep,
    Hploc,
    /// Evaluate all three in order, keeping the smallest interior area.
    Cheapest,
}
#[derive(Clone, Copy, Debug)]
pub struct BonsaiOptions {
    pub grid_prims: u32,
    /// Nonpositive values disable pruning.
    pub prune_factor: f32,
    pub top_tree: BonsaiTopTree,
}
impl Default for BonsaiOptions {
    fn default() -> Self {
        Self {
            grid_prims: 256,
            prune_factor: 0.1,
            top_tree: BonsaiTopTree::Binned,
        }
    }
}

fn grid(root: Node, grid_prims: u32) -> [usize; 3] {
    let ext: [f32; 3] = std::array::from_fn(|k| root.max[k] - root.min[k]);
    let max = ext[0].max(ext[1]).max(ext[2]);
    let mut dim = [1; 3];
    if max > 0. {
        for res in 2..=1024 {
            if dim.iter().product::<usize>() >= root.tri_count as usize / grid_prims.max(1) as usize
            {
                break;
            }
            dim = ext.map(|x| ((x / max * res as f32 + 0.5) as usize).max(1));
        }
    }
    dim
}
fn scatter(root: Node, dim: [usize; 3], frags: &[Node], ids: &mut [u32]) -> Vec<Node> {
    let scale: [f32; 3] = std::array::from_fn(|k| {
        let d = root.max[k] - root.min[k];
        if d > 0. {
            dim[k] as f32 / (2. * d)
        } else {
            0.
        }
    });
    let mut hist = vec![0usize; dim.iter().product()];
    let keys: Vec<_> = frags
        .iter()
        .map(|f| {
            let coord = |k: usize| {
                (((f.min[k] + f.max[k] - root.min[k] * 2.) * scale[k]) as usize).min(dim[k] - 1)
            };
            let key = coord(0) + dim[0] * (coord(1) + dim[1] * coord(2));
            hist[key] += 1;
            key
        })
        .collect();
    let mut start = 0;
    let mut cells = vec![];
    for slot in &mut hist {
        let n = *slot;
        if n > 0 {
            let (left_first, tri_count, next) = crate::partition::cell_span(start, n, ids.len());
            cells.push(Node {
                left_first,
                tri_count,
                ..Node::empty()
            });
            *slot = start;
            start = next;
        }
    }
    for (id, k) in keys.into_iter().enumerate() {
        ids[hist[k]] = id as u32;
        hist[k] += 1;
    }
    cells
}

pub(super) fn build<const SIGNED: bool, const AVX: bool>(
    frags: &[Node],
    nodes: &mut Vec<Node>,
    ids: &mut [u32],
    (force, costs): (bool, crate::SahCosts),
    (workers, native_slices): (usize, Option<crate::SimdSlicing>),
    options: BonsaiOptions,
    partitions: Option<Vec<Node>>,
) -> bool {
    let root = nodes[0];
    let cells = if let Some(cells) = partitions {
        cells
    } else {
        let dim = grid(root, options.grid_prims);
        if dim == [1; 3] {
            return false;
        }
        let slices = native_slices.map_or(1, |s| s.preparation.count(ids.len()));
        if slices > 1 {
            passes::scatter(root, dim, frags, ids, slices, workers, None)
        } else {
            scatter(root, dim, frags, ids)
        }
    };
    let count = cells.len();
    if count < 2 {
        return false;
    }
    nodes.resize(count * 2, Node::default());
    let mut jobs = Vec::with_capacity(count);
    let mut rest = ids;
    for cell in cells {
        let (span, next) = rest.split_at_mut(cell.tri_count as usize);
        rest = next;
        let mut part = Vec::with_capacity(span.len() * 2);
        part.push(cell);
        jobs.push((span, part));
    }
    let builder = Builder {
        root,
        fragments: frags,
        force,
        sah: true,
        split: |n, r, f: &[Node], i: &mut [u32], _, _| {
            split::<SIGNED, AVX>(n, r, f, i, force, costs)
        },
    };
    let run = |(span, part): &mut (&mut [u32], Vec<Node>)| {
        for &id in span.iter() {
            let f = frags[id as usize];
            part[0].grow(f.min, f.max);
        }
        builder.run(part, 0, span, 1, 0, 0);
    };
    if workers == 1 {
        jobs.iter_mut().for_each(run);
    } else {
        // Start dense cells first. The queue only protects task assignment.
        // Reassembly below uses cell order regardless of completion order.
        let mut order: Vec<_> = jobs.iter_mut().collect();
        order.sort_unstable_by_key(|(span, _)| std::cmp::Reverse(span.len()));
        let queue = std::sync::Mutex::new(order.into_iter());
        let consume = || loop {
            let next = queue.lock().unwrap().next();
            let Some(job) = next else {
                break;
            };
            run(job);
        };
        std::thread::scope(|s| {
            for _ in 1..workers.min(count) {
                s.spawn(consume);
            }
            consume();
        });
    }
    let mut area = 0.;
    for (j, (_, part)) in jobs.into_iter().enumerate() {
        area += part[0].surface_area();
        merge_subtree(nodes, 2 + j, part);
    }
    let threshold = if options.prune_factor > 0. {
        options.prune_factor * area / count as f32
    } else {
        super::FAR
    };
    let mut promoted = Vec::new();
    let mut pairs: Vec<_> = (2..2 * count).step_by(2).collect();
    let mut stack = Vec::new();
    for i in 2..2 + count {
        stack.push(i);
        while let Some(j) = stack.pop() {
            let n = nodes[j];
            if n.is_leaf() || n.surface_area() < threshold || stack.len() == 128 {
                promoted.push(n);
            } else {
                let child = n.left_first as usize;
                pairs.push(child);
                stack.extend([child + 1, child]);
            }
        }
    }
    graft::<SIGNED, AVX>(
        nodes,
        promoted,
        pairs,
        options,
        (workers, native_slices),
        None,
    );
    true
}

pub(super) fn scheduled<const SIGNED: bool, const AVX: bool>(
    root: Node,
    fragments: Vec<Node>,
    pricing: (bool, crate::SahCosts),
    (ctx, slicing): (crate::BvhContext<'static>, crate::SimdSlicing),
    (nodes, mut ids): (Vec<Node>, Vec<u32>),
    options: BonsaiOptions,
    partitions: Option<Vec<Node>>,
) -> (Vec<Node>, Vec<u32>) {
    use super::neon::context;
    let cells = if let Some(cells) = partitions {
        ids.extend(0..root.tri_count);
        cells
    } else {
        let dim = grid(root, options.grid_prims);
        if dim == [1; 3] {
            Vec::new()
        } else {
            ids.resize(fragments.len(), 0);
            passes::scatter(
                root,
                dim,
                &fragments,
                &mut ids,
                slicing.preparation.count(fragments.len()),
                1,
                Some(&ctx),
            )
        }
    };
    if cells.len() < 2 {
        return context::build::<SIGNED, AVX>(
            root,
            fragments,
            pricing.0,
            pricing.1,
            (ctx, slicing),
            (nodes, ids),
            None,
        );
    }
    let count = cells.len();
    let (mut nodes, ids) = context::mini_trees::<SIGNED, AVX>(
        root,
        std::sync::Arc::new(fragments),
        &cells,
        pricing,
        ctx,
        (nodes, ids),
        (&mut vec![0; count], &mut None),
    );
    let threshold = if options.prune_factor > 0. {
        let area = nodes[2..2 + count]
            .iter()
            .map(Node::surface_area)
            .sum::<f32>();
        options.prune_factor * area / count as f32
    } else {
        super::FAR
    };
    let (promoted, pairs) = passes::prune(&nodes, count, threshold, &ctx);
    graft::<SIGNED, AVX>(
        &mut nodes,
        promoted,
        pairs,
        options,
        (1, None),
        Some((ctx, slicing)),
    );
    ctx.barrier();
    (nodes, ids)
}

fn graft<const SIGNED: bool, const AVX: bool>(
    nodes: &mut [Node],
    mut promoted: Vec<Node>,
    pairs: Vec<usize>,
    options: BonsaiOptions,
    (workers, native_slices): (usize, Option<crate::SimdSlicing>),
    scheduled: Option<(crate::BvhContext<'static>, crate::SimdSlicing)>,
) {
    let root = nodes[0];
    debug_assert_eq!(pairs.len() + 1, promoted.len());
    let top_root = Node {
        tri_count: promoted.len() as u32,
        ..root
    };
    let mut make_top = |method| {
        if let Some((ctx, slicing)) = scheduled {
            match method {
                BonsaiTopTree::Binned | BonsaiTopTree::Cheapest => {
                    return super::neon::context::build::<SIGNED, AVX>(
                        top_root,
                        promoted.clone(),
                        true,
                        Default::default(),
                        (ctx, slicing),
                        (Vec::new(), Vec::new()),
                        None,
                    )
                }
                BonsaiTopTree::FullSweep if promoted.len() >= 50_000 => {
                    return super::sweep::scheduled(
                        top_root,
                        promoted.clone(),
                        true,
                        Default::default(),
                        ctx,
                    )
                }
                _ => {}
            }
        }
        let mut top = vec![top_root, Node::default()];
        let mut order: Vec<_> = (0..top_root.tri_count).collect();

        match method {
            BonsaiTopTree::FullSweep => super::sweep::build(
                &mut promoted,
                top_root,
                &mut order,
                &mut top,
                true,
                workers,
                Default::default(),
            ),
            BonsaiTopTree::Hploc => {
                super::hploc::build(promoted.clone(), top_root, &mut order, &mut top, workers)
            }
            _ => {
                super::neon::slices::build::<SIGNED, AVX>(
                    top_root,
                    &promoted,
                    &mut top,
                    &mut order,
                    (true, Default::default()),
                    (workers, native_slices),
                );
            }
        }
        (top, order)
    };
    let (mut top, mut order) = make_top(options.top_tree);
    if options.top_tree == BonsaiTopTree::Cheapest {
        for method in [BonsaiTopTree::FullSweep, BonsaiTopTree::Hploc] {
            let candidate = make_top(method);
            if interior_area(&candidate.0) < interior_area(&top) {
                (top, order) = candidate;
            }
        }
    }
    install(nodes, &top, &order, &promoted, |pair| pairs[pair]);
}
fn install(
    nodes: &mut [Node],
    top: &[Node],
    order: &[u32],
    promoted: &[Node],
    pair_slot: impl Fn(usize) -> usize,
) {
    // Top-tree sibling pairs occupy the reserved slots first, then pairs
    // vacated by pruning. They can link backwards into the mini trees.
    let destination = |i: usize| {
        if i == 0 {
            0
        } else {
            let (pair, side) = crate::partition::pair_index(i);
            pair_slot(pair) + side
        }
    };
    for (i, mut n) in top.iter().copied().enumerate() {
        if i == 1 {
            continue;
        }
        if n.is_leaf() {
            assert_eq!(n.tri_count, 1);
            n = promoted[order[n.left_first as usize] as usize];
        } else {
            n.left_first = destination(n.left_first as usize) as u32;
        }
        nodes[destination(i)] = n;
    }
}

fn interior_area(nodes: &[Node]) -> f32 {
    nodes
        .iter()
        .enumerate()
        .filter(|(i, n)| *i != 1 && !n.is_leaf())
        .map(|(_, n)| n.surface_area())
        .sum()
}
