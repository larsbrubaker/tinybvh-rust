// BuildHQTask submits the larger child, continues down the other and
// waits only at the root. A submitted job owns its fragment span (including
// spare capacity for clips) and shares immutable triangle coordinates.
use super::{
    empty_bins, union, Bin, Bins, Builder, Fragment, Geometry, Grid, Index, Node, Row, Triangle,
    Work,
};
use crate::{context::dispatch, hq_tasks, task_slices::slice_start, BvhContext};
use std::sync::{Arc, OnceLock};

type Link = (usize, Arc<OnceLock<Part>>);
struct Part {
    nodes: Vec<Node>,
    ids: Vec<Index>,
    children: Vec<Link>,
}
pub(super) struct Jobs {
    pub(super) scratch: Option<super::storage::Bins>,
    pub(super) counters: Option<Arc<super::storage::Counters>>,
    triangles: Arc<Vec<Triangle>>,
    pub(super) depth: u32,
    children: Vec<Link>,
}

pub(super) fn prepare<T: Send>(
    g: Geometry<'_>,
    fragments: &mut [T],
    record: fn(Node, Index) -> T,
    ctx: &BvhContext<'_>,
) -> (Node, Jobs) {
    let n = g.count();
    let count = hq_tasks::prep(n);
    let mut triangles = vec![[[0.; 3]; 3]; n];

    let mut tris = triangles.as_mut_slice();
    let mut slots = &mut fragments[..n];
    let mut parts = Vec::with_capacity(count);
    for i in 0..count {
        let first = slice_start(n, i, count);
        let len = slice_start(n, i + 1, count) - first;
        let (mesh, rest) = tris.split_at_mut(len);
        tris = rest;
        let (out, rest) = slots.split_at_mut(len);
        slots = rest;
        parts.push((first, mesh, out, Node::empty()));
    }
    dispatch(&mut parts, 1, Some(ctx), |parts| {
        for (first, mesh, out, bounds) in parts {
            for (j, f) in out.iter_mut().enumerate() {
                let id = (*first + j) as Index;
                mesh[j] = g.triangle(id);
                let b = Geometry::Soup(mesh).fragment(j as Index);
                bounds.grow(b.min, b.max);
                *f = record(b, id);
            }
        }
    });
    let mut root = parts.into_iter().map(|p| p.3).reduce(union).unwrap();
    root.tri_count = n as Index;
    (
        root,
        Jobs {
            scratch: None,
            counters: None,
            triangles: Arc::new(triangles),
            depth: 0,
            children: Vec::new(),
        },
    )
}

impl Jobs {
    pub(super) fn submit<const EVEN: usize, const ODD: usize, const NEON: bool>(
        &mut self,
        builder: &Builder<'_, NEON>,
        slot: usize,
        node: Node,
        work: Work<'_>,
    ) {
        let result = Arc::new(OnceLock::new());
        self.children.push((slot, Arc::clone(&result)));
        let mut jobs = Jobs {
            scratch: None,
            counters: self.counters.clone(),
            triangles: Arc::clone(&self.triangles),
            depth: self.depth,
            children: Vec::new(),
        };
        // No borrowed geometry escapes into a job. Replace the view with
        // the shared snapshot when executing, including in nested jobs.
        let template = Builder {
            g: Geometry::Soup(&[]),
            ..*builder
        };
        let mut src = work.src.to_vec();
        let start = work.start;
        let bins = work.bins;
        builder.ctx.unwrap().spawn(move || {
            let triangles = Arc::clone(&jobs.triangles);
            let mut builder = Builder {
                g: Geometry::Soup(&triangles),
                ..template
            };
            if let Some(c) = &jobs.counters {
                let n = node.tri_count as usize;
                if n > builder.leaf_prims && hq_tasks::bins(n) > 1 {
                    jobs.scratch = c.bins();
                    if jobs.scratch.is_none() {
                        // Join outstanding owned work before invalidating the handle.
                        c.reject();
                        builder.leaf_prims = usize::MAX;
                    }
                }
            }
            let mut nodes = vec![node];
            let mut ids = Vec::with_capacity(node.tri_count as usize);
            let mut dst = vec![Fragment::default(); src.len()];
            builder.build::<EVEN, ODD>(
                &mut nodes,
                0,
                &mut ids,
                Work {
                    src: &mut src,
                    dst: &mut dst,
                    start,
                    bins,
                },
                1,
                Some(&mut jobs),
            );
            if let Some(c) = &jobs.counters {
                c.publish(nodes.len() - 1, ids.len());
            }
            assert!(result
                .set(Part {
                    nodes,
                    ids,
                    children: jobs.children
                })
                .is_ok());
        });
    }

    // Each task writes its own local sibling pairs. Stitch each pool once
    // before Compact rewrites the reachable nodes in depth-first order.
    pub(super) fn join(self, nodes: &mut Vec<Node>, ids: &mut Vec<Index>) {
        let mut pending = self.children;
        while let Some((slot, link)) = pending.pop() {
            let Part {
                nodes: mut part,
                ids: refs,
                children,
            } = Arc::into_inner(link)
                .expect("barrier returned with pending HQ job")
                .into_inner()
                .expect("scheduler dropped an HQ job");
            pending.extend(
                children
                    .into_iter()
                    .map(|(i, c)| (hq_tasks::joined_slot(nodes.len(), i, part.len()), c)),
            );
            for n in &mut part {
                if n.is_leaf() {
                    n.left_first += ids.len() as Index;
                }
            }
            ids.extend(refs);
            super::merge_subtree(nodes, slot, part);
        }
    }
}

fn span(f: &[Fragment], i: usize, count: usize) -> &[Fragment] {
    &f[slice_start(f.len(), i, count)..slice_start(f.len(), i + 1, count)]
}
fn combine<const NEON: bool>(dst: &mut [Bin<NEON>], src: &[Bin<NEON>]) {
    for (d, s) in dst.iter_mut().zip(src) {
        d.enter += s.enter;
        d.exit += s.exit;
        d.bounds = Bin::<NEON>::merge(d.bounds, s.bounds);
    }
}

pub(super) fn objects<const B: usize, const NEON: bool>(
    f: &[Fragment],
    ctx: &BvhContext<'_>,
    active: usize,
    scratch: Option<&mut super::storage::Bins>,
    fill: impl Fn(&[Fragment], &mut [Bins<B, NEON>; 3]) + Sync,
) -> [Bins<B, NEON>; 3] {
    let count = hq_tasks::bins(f.len());
    if let Some(s) = scratch {
        return s.reduce(count, active, 3, ctx, |i, out| fill(span(f, i, count), out));
    }
    let mut jobs: Vec<_> = (0..count).map(|i| (i, empty_bins(active))).collect();
    dispatch(&mut jobs, 1, Some(ctx), |batch| {
        for (i, out) in batch {
            fill(span(f, *i, count), out);
        }
    });
    let mut bins: [Bins<B, NEON>; 3] = empty_bins(active);
    for (_, out) in &jobs {
        for (dst, src) in bins.iter_mut().zip(out) {
            combine(dst, src);
        }
    }
    bins
}

pub(super) fn spatial<const B: usize, const NEON: bool>(
    f: &[Fragment],
    ctx: &BvhContext<'_>,
    g: Geometry<'_>,
    n: Node,
    active: usize,
    axes: u8,
    scratch: Option<&mut super::storage::Bins>,
) -> Vec<Bins<B, NEON>> {
    let count = hq_tasks::bins(f.len());
    if let Some(s) = scratch {
        return s
            .reduce::<B, NEON>(count, active, 1, ctx, |i, out| {
                let (slice, axis) = hq_tasks::axis_job(i);
                if axes & (1 << axis) != 0 {
                    let grid = Grid::new(n, axis, active);
                    for &item in span(f, slice, count) {
                        grid.insert(item, g, &mut out[axis]);
                    }
                }
            })
            .into();
    }
    let mut jobs: Vec<_> = (0..3 * count)
        .map(|i| (i, Row::<_, B>::new(Bin::empty(), active)))
        .collect();
    dispatch(&mut jobs, 1, Some(ctx), |batch| {
        for (i, out) in batch {
            let (slice, axis) = hq_tasks::axis_job(*i);
            if axes & (1 << axis) != 0 {
                let grid = Grid::new(n, axis, active);
                for &item in span(f, slice, count) {
                    grid.insert(item, g, out);
                }
            }
        }
    });
    let mut bins = Vec::from(empty_bins::<B, NEON, 3>(active));
    for (i, out) in &jobs {
        combine(&mut bins[*i % 3], out);
    }
    bins
}
