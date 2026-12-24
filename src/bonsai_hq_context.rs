// BonsaiHQPartition under an external scheduler. Each job owns the fragments
// in its span. The span start (including spare slots) orders the final cells,
// independent of the order in which the caller runs submitted jobs.
use super::super::Triangle;
use super::{threshold, Fragment, Geometry, Node, Partition, Plane};
use crate::{context::dispatch, hq_tasks::prep, task_slices::slice_start, BvhContext};
use std::sync::{Arc, Mutex};

#[path = "bonsai_hq_storage.rs"]
pub(in super::super) mod storage;
use crate::c_api::{
    allocation::{Header, Storage},
    HandlePart,
};
use std::sync::atomic::Ordering::Relaxed;

type Completed = (usize, usize, Vec<Vec<Fragment>>);

struct State {
    triangles: Vec<Triangle>,
    threshold: usize,
    ctx: BvhContext<'static>,
    completed: Mutex<Vec<Completed>>,
    workspace: Option<storage::Workspace>,
}
pub(crate) struct Job {
    first: usize,
    capacity: usize,
    source: Vec<Fragment>,
    predicted: Option<Plane>,
    summary: Option<storage::Part>,
    depth: u32,
}

fn ranges(n: usize, slices: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
    (0..slices).map(move |s| slice_start(n, s, slices)..slice_start(n, s + 1, slices))
}

fn bounds(source: &[Fragment]) -> Node {
    let mut b = Node::empty();
    for f in source {
        let c = std::array::from_fn(|i| f.bounds.min[i] + f.bounds.max[i]);
        b.grow(c, c);
    }
    b
}

impl State {
    fn failed(&self) -> bool {
        self.workspace
            .as_ref()
            .is_some_and(|w| w.failed.load(Relaxed))
    }

    fn run(self: &Arc<Self>, job: Job, root_bounds: Option<Node>) {
        if self.failed() {
            return;
        }
        let Job {
            first,
            capacity,
            source,
            predicted,
            summary,
            depth,
        } = job;
        let partition = Partition {
            geometry: Geometry::Soup(&self.triangles),
            threshold: self.threshold,
        };
        // No child can contain more references than its parent. Below this
        // limit there are no further slice loops or submissions.
        if (self.workspace.is_none() && source.len() <= 5000)
            || source.len() <= self.threshold
            || depth == 64
        {
            let groups = partition.divide(source, capacity, depth, predicted, 1);
            self.completed
                .lock()
                .unwrap()
                .push((first, capacity, groups));
            return;
        }
        let b = root_bounds.unwrap_or_else(|| bounds(&source));
        let predicted = predicted.filter(|p| b.min[p.axis] < p.twice && b.max[p.axis] >= p.twice);
        let Some(plane) = predicted.or_else(|| Plane::midpoint(b)) else {
            self.completed
                .lock()
                .unwrap()
                .push((first, capacity, vec![source]));
            return;
        };
        let plans = [plane.predicted(b, 0), plane.predicted(b, 1)];
        let mut next = [None, None];
        let [left, right] = if let Some(w) = &self.workspace {
            let step = storage::Step {
                first,
                capacity,
                depth,
                plane,
                plans,
                summary: summary.filter(|_| predicted.is_some()),
            };
            let Some(children) = w.divide(&partition, &source, step, &mut next, &self.ctx) else {
                w.failed.store(true, Relaxed);
                return;
            };
            children
        } else {
            divide(&partition, &source, plane, capacity, &self.ctx)
        };
        drop(source);
        let nl = left.len();
        let nr = right.len();
        let (lc, rc) = crate::partition::hq_capacity(capacity, nl, nr);
        let a = Job {
            first,
            capacity: lc,
            source: left,
            predicted: plans[0],
            summary: next[0],
            depth: depth + 1,
        };
        let b = Job {
            first: crate::spawn_rules::right_start(first, lc, rc),
            capacity: rc,
            source: right,
            predicted: plans[1],
            summary: next[1],
            depth: depth + 1,
        };
        if let Some(left) =
            crate::spawn_rules::spawn_left(nl, nr, depth).filter(|_| self.ctx.spawn.is_some())
        {
            let (submitted, local) = if left { (a, b) } else { (b, a) };
            let shared = Arc::clone(self);
            if let Some(w) = &self.workspace {
                let Some(mut task): Option<Storage<Job>> = w.masks.buffer(HandlePart::BonsaiTask)
                else {
                    w.failed.store(true, Relaxed);
                    return;
                };
                task.vector().push(submitted);
                self.ctx.spawn(move || {
                    shared.run(task.vector().pop().unwrap(), None);
                    drop(task);
                });
            } else {
                self.ctx.spawn(move || shared.run(submitted, None));
            }
            self.run(local, None);
        } else {
            self.run(a, None);
            self.run(b, None);
        }
    }
}

// Recompute the classification for predicted planes in the first pass.
// This avoids storing masks across jobs. Each pass still uses the C++
// slice boundaries and the reduction always proceeds in input order.
fn divide(
    p: &Partition<'_>,
    source: &[Fragment],
    plane: Plane,
    capacity: usize,
    ctx: &BvhContext<'_>,
) -> [Vec<Fragment>; 2] {
    let slices = prep(source.len());
    if slices == 1 {
        let (split, l, r) = Partition::choose(p.classify(source, plane), capacity);
        return p.distribute(source, plane, split, l, r);
    }
    let mut parts: Vec<_> = ranges(source.len(), slices)
        .map(|range| {
            (
                &source[range],
                [[Node::empty(); 2]; 2],
                [Vec::new(), Vec::new()],
            )
        })
        .collect();
    dispatch(&mut parts, 1, Some(ctx), |batch| {
        for (src, summary, _) in batch {
            *summary = p.classify(src, plane);
        }
    });
    let mut total = [[Node::empty(); 2]; 2];
    for (_, summary, _) in &parts {
        for (dst, n) in total.iter_mut().flatten().zip(summary.iter().flatten()) {
            if n.tri_count > 0 {
                dst.grow(n.min, n.max);
                dst.tri_count += n.tri_count;
            }
        }
    }
    let (split, l, r) = Partition::choose(total, capacity);
    dispatch(&mut parts, 1, Some(ctx), |batch| {
        for (src, summary, out) in batch {
            let [a, b] = summary[usize::from(split)];
            *out = p.distribute(
                src,
                plane,
                split,
                a.tri_count as usize,
                b.tri_count as usize,
            );
        }
    });
    let mut left = vec![Fragment::default(); l];
    let mut right = vec![Fragment::default(); r];
    let mut a = left.as_mut_slice();
    let mut b = right.as_mut_slice();
    let mut copies = Vec::with_capacity(slices);
    for (_, _, [x, y]) in parts {
        copies.push((
            a.split_off_mut(..x.len()).unwrap(),
            x,
            b.split_off_mut(..y.len()).unwrap(),
            y,
        ));
    }
    dispatch(&mut copies, 1, Some(ctx), |batch| {
        for (a, x, b, y) in batch {
            a.copy_from_slice(x);
            b.copy_from_slice(y);
        }
    });
    [left, right]
}

pub(in super::super) fn partition(
    geometry: Geometry<'_>,
    source: Vec<Fragment>,
    capacity: usize,
    ctx: BvhContext<'static>,
) -> (Vec<Fragment>, Vec<Node>) {
    let (pieces, cells, _) = partition_in(geometry, source, capacity, ctx, None).unwrap();
    (pieces, cells)
}

type Packed = (Vec<Fragment>, Vec<Node>, Option<Storage<u32>>);
fn partition_in(
    geometry: Geometry<'_>,
    source: Vec<Fragment>,
    capacity: usize,
    ctx: BvhContext<'static>,
    header: Option<&Storage<Header>>,
) -> Option<Packed> {
    let n = source.len();
    let scheduled = ctx.spawn.is_some();
    let slices = if scheduled { prep(n) } else { 1 };
    let mut triangles = vec![[[0.; 3]; 3]; n];
    let mut remaining = triangles.as_mut_slice();
    let mut tasks: Vec<_> = ranges(n, slices)
        .map(|r| {
            (
                remaining.split_off_mut(..r.len()).unwrap(),
                &source[r],
                Node::empty(),
            )
        })
        .collect();
    dispatch(&mut tasks, 1, Some(&ctx), |batch| {
        for (mesh, src, b) in batch {
            *b = bounds(src);
            for (tri, f) in mesh.iter_mut().zip(src.iter()) {
                *tri = geometry.triangle(f.id)
            }
        }
    });
    let mut root = Node::empty();
    for (_, _, b) in tasks {
        root.grow(b.min, b.max)
    }
    let (tmp, workspace) = if let Some(header) = header {
        let tmp: Storage<u32> = header.buffer(HandlePart::Indices(capacity))?;
        (
            Some(tmp),
            Some(storage::Workspace::new(header, capacity, n, scheduled)?),
        )
    } else {
        (None, None)
    };
    let state = Arc::new(State {
        workspace,
        triangles,
        threshold: threshold(n),
        ctx,
        completed: Mutex::new(Vec::new()),
    });
    state.run(
        Job {
            first: 0,
            capacity,
            source,
            predicted: None,
            summary: None,
            depth: 0,
        },
        Some(root),
    );
    // Inline refusals abort immediately. A caller with queued work must
    // drain it before its buffers can be returned.
    if !state.failed() || Arc::strong_count(&state) > 1 {
        ctx.barrier();
    }
    if state.failed() {
        return None;
    }
    let state = Arc::into_inner(state).expect("barrier returned with outstanding jobs");
    let expected = state
        .workspace
        .as_ref()
        .and_then(|w| w.counter.as_ref().map(|c| c.load(Relaxed)));
    drop(state.workspace);
    let mut parts = state.completed.into_inner().unwrap();
    parts.sort_unstable_by_key(|p| p.0);
    let mut cursor = 0;
    let mut groups = Vec::new();
    for (start, span, cells) in parts {
        assert_eq!(start, cursor, "missing Bonsai partition");
        cursor += span;
        groups.extend(cells);
    }
    assert_eq!(cursor, capacity, "missing Bonsai partition");
    let mut offsets: Option<Storage<u32>> = if let Some(h) = header.filter(|_| groups.len() > 1) {
        Some(h.buffer(HandlePart::BonsaiOffsets(groups.len()))?)
    } else {
        None
    };
    let mut cells = Vec::with_capacity(groups.len());
    let mut total = 0;
    for group in &groups {
        let (left_first, tri_count, end) =
            crate::partition::cell_span(total, group.len(), capacity);
        if let Some(offsets) = &mut offsets {
            offsets.vector().push(left_first);
        }
        cells.push(Node {
            left_first: if offsets.is_some() { 0 } else { left_first },
            tri_count,
            ..Node::empty()
        });
        total = end;
    }
    if let Some(n) = expected {
        assert_eq!(n, total);
    }
    if groups.len() == 1 {
        return Some((groups.pop().unwrap(), cells, tmp));
    }
    let mut ordered = vec![Fragment::default(); total];
    let mut rest = ordered.as_mut_slice();
    let mut copies = Vec::with_capacity(slices);
    for r in ranges(groups.len(), slices) {
        let len = groups[r.clone()].iter().map(Vec::len).sum();
        copies.push((rest.split_off_mut(..len).unwrap(), &groups[r]));
    }
    dispatch(&mut copies, 1, Some(&ctx), |batch| {
        for (dst, src) in batch {
            let mut start = 0;
            for g in *src {
                dst[start..start + g.len()].copy_from_slice(g);
                start += g.len();
            }
        }
    });
    if let Some(offsets) = offsets {
        for (cell, &first) in cells.iter_mut().zip(offsets.as_slice()) {
            cell.left_first = first;
        }
    }
    Some((ordered, cells, tmp))
}

pub(in super::super) fn finish(
    ids: &mut [u32],
    fragments: &[Fragment],
    n: usize,
    ctx: &BvhContext<'_>,
) {
    finish_with(ids, n, Some(ctx), |id| fragments[id].id)
}
pub(in super::super) fn finish_with(
    ids: &mut [u32],
    n: usize,
    ctx: Option<&BvhContext<'_>>,
    lookup: impl Fn(usize) -> u32 + Sync,
) {
    let mut rest = &mut *ids;
    let mut jobs: Vec<_> = ranges(rest.len(), if ctx.is_some() { prep(n) } else { 1 })
        .map(|r| rest.split_off_mut(..r.len()).unwrap())
        .collect();
    dispatch(&mut jobs, 1, ctx, |batch| {
        for chunk in batch {
            for id in chunk.iter_mut() {
                *id = lookup(*id as usize);
            }
        }
    });
}
