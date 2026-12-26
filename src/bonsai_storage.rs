// Fallible Bonsai stages for an explicit handle context. Reuse the same
// scatter, cell, prune and top builders as direct builds. Each allocation
// must happen at its own stage, since scheduler hooks are observable too.
use super::super::{hploc, neon, protocol_binary::BinaryBuffers, scheduled, sweep, tree};
use super::{grid, install, passes, BonsaiTopTree, Node};
use crate::{
    c_api::{
        allocation::{Header, Storage},
        HandlePart,
    },
    BuildSettings, BvhContext, SahCosts, SimdBuilder,
};
use std::sync::{atomic::AtomicUsize, Arc};

type Buffers = BinaryBuffers;
type Alloc = Storage<Header>;

pub(in super::super) fn build(
    header: &Alloc,
    main: &mut Buffers,
    geometry: super::super::geometry::Geometry<'_>,
    s: BuildSettings,
    scheduled: bool,
) -> Option<bool> {
    let ctx = header.context.filter(|_| scheduled);
    if s.use_spatial_splits {
        return super::super::bonsai_hq::context::storage::build(header, main, geometry, s, ctx);
    }
    let root = main.presplit?;
    let dim = grid(root, s.bonsai.grid_prims);
    if dim == [1; 3] {
        return Some(false);
    }
    let serial = BvhContext::serial();
    let n = root.tri_count as usize;
    let slices = if scheduled {
        crate::hq_tasks::prep(n)
    } else {
        1
    };
    let grid = dim.iter().product::<usize>();
    let size = grid.checked_mul(slices)?;
    let mut hist: Storage<u32> = header.buffer(HandlePart::BonsaiHistogram(size))?;
    hist.vector().resize(size, 0);
    let mut cell_store: Option<Storage<Node>> = None;
    let ids = main.indices.vector();
    ids.clear();
    ids.resize(n, 0);
    passes::scatter_into(
        root,
        dim,
        main.fragments.as_slice(),
        ids,
        (1, Some(ctx.as_ref().unwrap_or(&serial))),
        hist.vector(),
        || {
            cell_store = Some(header.buffer(HandlePart::BonsaiCells(grid.min(n)))?);
            Some(cell_store.as_mut()?.vector())
        },
    )?;
    drop(hist);
    // Cell records must survive freeing the grid's first/count arrays.
    let cells = cell_store.as_ref()?.as_slice().to_vec();
    drop(cell_store);
    if cells.len() < 2 {
        return Some(false);
    }
    graft(header, main, root, &cells, s, ctx)?;
    finalize(main, ctx);
    Some(true)
}

pub(in super::super) fn graft(
    header: &Alloc,
    main: &mut Buffers,
    root: Node,
    cells: &[Node],
    s: BuildSettings,
    ctx: Option<BvhContext<'static>>,
) -> Option<()> {
    if s.simd == Some(SimdBuilder::Avx) {
        trees::<false, true>(header, main, root, cells, s, ctx)?;
    } else {
        trees::<true, false>(header, main, root, cells, s, ctx)?;
    }
    Some(())
}

fn trees<const SIGNED: bool, const AVX: bool>(
    header: &Alloc,
    main: &mut Buffers,
    root: Node,
    cells: &[Node],
    s: BuildSettings,
    ctx: Option<BvhContext<'static>>,
) -> Option<()> {
    let tasks = ctx.unwrap_or_else(BvhContext::serial);
    let c = cells.len();
    let mut order: Storage<usize> = header.buffer(HandlePart::BonsaiOrder(c * 2))?;
    order.vector().resize(c * 2, 0);
    let (permutation, counts) = order.vector().split_at_mut(c);
    let fragments = Arc::new(std::mem::take(main.fragments.vector()));
    let buffers = (
        std::mem::take(main.nodes.vector()),
        std::mem::take(main.indices.vector()),
    );
    let (nodes, ids) = neon::context::mini_trees::<SIGNED, AVX>(
        root,
        fragments.clone(),
        cells,
        (s.keep_splitting, s.costs),
        tasks,
        buffers,
        (permutation, &mut main.counter),
    );
    *main.fragments.vector() = Arc::into_inner(fragments).expect("outstanding mini trees");
    *main.nodes.vector() = nodes;
    *main.indices.vector() = ids;
    let nodes = main.nodes.vector();
    let threshold = if s.bonsai.prune_factor > 0. {
        let area = nodes[2..2 + c].iter().map(Node::surface_area).sum::<f32>();
        s.bonsai.prune_factor * area / c as f32
    } else {
        super::super::FAR
    };
    passes::count_roots(nodes, threshold, &tasks, counts);
    let r = counts.iter().sum::<usize>();
    let mut promoted: Storage<Node> = header.buffer(HandlePart::BonsaiPromoted(r))?;
    let mut vacated: Storage<usize> = header.buffer(HandlePart::BonsaiVacated(r - c + 1))?;
    promoted.vector().resize(r, Node::default());
    vacated.vector().resize(r - c, 0);
    passes::write_roots(
        nodes,
        threshold,
        &tasks,
        counts,
        promoted.vector(),
        vacated.vector(),
    );
    drop(order);
    let make = |method| top::<SIGNED, AVX>(header, root, promoted.as_slice(), method, ctx);
    let mut best = make(s.bonsai.top_tree)?;
    if s.bonsai.top_tree == BonsaiTopTree::Cheapest {
        for method in [BonsaiTopTree::FullSweep, BonsaiTopTree::Hploc] {
            let next = make(method)?;
            if super::interior_area(next.nodes.as_slice())
                < super::interior_area(best.nodes.as_slice())
            {
                best = next;
            }
        }
    }
    install(
        nodes,
        best.nodes.as_slice(),
        best.indices.as_slice(),
        promoted.as_slice(),
        |q| crate::hq_tasks::bonsai_pair(c, r, q, vacated.as_slice()),
    );
    drop(promoted);
    drop(vacated);
    drop(best);
    Some(())
}

pub(in super::super) fn finalize(main: &mut Buffers, ctx: Option<BvhContext<'static>>) {
    if let Some(ctx) = ctx {
        ctx.barrier();
    }
    drop(main.counter.take());
    drop(main.avx.take());
}

fn counter(header: &Alloc) -> Option<scheduled::Counter> {
    let mut counter: scheduled::Counter = header.buffer(HandlePart::NodeCounter)?;
    counter.vector().push(AtomicUsize::new(2));
    Some(counter)
}

fn top<const SIGNED: bool, const AVX: bool>(
    header: &Alloc,
    root: Node,
    promoted: &[Node],
    method: BonsaiTopTree,
    ctx: Option<BvhContext<'static>>,
) -> Option<Box<Buffers>> {
    let n = promoted.len();
    let root = Node {
        tri_count: n as u32,
        left_first: 0,
        ..root
    };
    // prepareTop allocates in the reverse order of the BVH destructor.
    let mut fragments: Storage<Node> = header.buffer(HandlePart::Fragments(n))?;
    let ids = header.buffer(HandlePart::Indices(n))?;
    let nodes = header.buffer(HandlePart::Nodes(2 * n))?;
    fragments.vector().extend_from_slice(promoted);
    let mut top = Buffers::new(nodes, ids, fragments, 2 * n);
    let costs = SahCosts {
        traversal: 0.,
        intersection: 1.,
    };
    match method {
        BonsaiTopTree::Hploc => {
            top.nodes.vector().extend([root, Node::default()]);
            top.indices.vector().extend(0..root.tri_count);
            hploc::Workspace::reserve(header, n)?.build(
                top.fragments.as_slice(),
                root,
                top.indices.vector(),
                top.nodes.vector(),
                1,
            );
        }
        BonsaiTopTree::FullSweep => {
            // Full sweep picks its own threading threshold at the top.
            let threaded = ctx.filter(|c| tree::BuildPool::scheduled(c).use_threads(n, 0));
            let count = if threaded.is_some() {
                Some(counter(header)?)
            } else {
                None
            };
            let workspace =
                sweep::Workspace::prepare(header, root, top.fragments.as_slice(), threaded)?;
            let buffers = (
                std::mem::take(top.nodes.vector()),
                std::mem::take(top.indices.vector()),
            );
            let (nodes, ids) = workspace.finish(true, costs, buffers, count);
            *top.nodes.vector() = nodes;
            *top.indices.vector() = ids;
        }
        _ => {
            if let Some(ctx) = ctx {
                top.counter = Some(counter(header)?);
                let mut pad: Storage<std::sync::atomic::AtomicU32> =
                    header.buffer(HandlePart::AvxScratch(n))?;
                pad.vector().resize_with(n, Default::default);
                top.avx = Some(pad);
                let buffers = (
                    std::mem::take(top.nodes.vector()),
                    std::mem::take(top.indices.vector()),
                );
                let (nodes, ids) = neon::context::build::<SIGNED, AVX>(
                    root,
                    std::mem::take(top.fragments.vector()),
                    true,
                    costs,
                    (ctx, Default::default()),
                    buffers,
                    Some(&mut top),
                );
                *top.nodes.vector() = nodes;
                *top.indices.vector() = ids;
            } else {
                top.nodes.vector().extend([root, Node::default()]);
                top.indices.vector().extend(0..root.tri_count);
                neon::slices::build::<SIGNED, AVX>(
                    root,
                    top.fragments.as_slice(),
                    top.nodes.vector(),
                    top.indices.vector(),
                    (true, costs),
                    (1, None),
                );
            }
        }
    }
    Some(top)
}
