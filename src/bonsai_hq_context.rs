// BonsaiHQPartition under an external scheduler. Each job owns the fragments
// in its span. The span start (including spare slots) orders the final cells,
// independent of the order in which the caller runs submitted jobs.
use super::super::Triangle;
use super::{threshold, Fragment, Geometry, Node, Partition, Plane};
use crate::{context::dispatch, hq_tasks::prep, task_slices::slice_start, BvhContext};
use std::sync::{Arc, Mutex};

type Completed = (usize, usize, Vec<Vec<Fragment>>);

struct State {
    triangles: Vec<Triangle>,
    threshold: usize,
    ctx: BvhContext<'static>,
    completed: Mutex<Vec<Completed>>,
}
struct Job {
    first: usize,
    capacity: usize,
    source: Vec<Fragment>,
    predicted: Option<Plane>,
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
    fn run(self: &Arc<Self>, job: Job, root_bounds: Option<Node>) {
        let Job {
            first,
            capacity,
            source,
            predicted,
            depth,
        } = job;
        let partition = Partition {
            geometry: Geometry::Soup(&self.triangles),
            threshold: self.threshold,
        };
        // No child can contain more references than its parent. Below this
        // limit there are no further slice loops or submissions.
        if source.len() <= 5000 || source.len() <= self.threshold || depth == 64 {
            let groups = partition.divide(source, capacity, depth, predicted, 1);
            self.completed
                .lock()
                .unwrap()
                .push((first, capacity, groups));
            return;
        }
        let b = root_bounds.unwrap_or_else(|| bounds(&source));
        let Some(plane) = predicted
            .filter(|p| b.min[p.axis] < p.twice && b.max[p.axis] >= p.twice)
            .or_else(|| Plane::midpoint(b))
        else {
            self.completed
                .lock()
                .unwrap()
                .push((first, capacity, vec![source]));
            return;
        };
        let [left, right] = divide(&partition, &source, plane, capacity, &self.ctx);
        drop(source);
        let nl = left.len();
        let nr = right.len();
        let (lc, rc) = crate::partition::hq_capacity(capacity, nl, nr);
        let a = Job {
            first,
            capacity: lc,
            source: left,
            predicted: plane.predicted(b, 0),
            depth: depth + 1,
        };
        let b = Job {
            first: crate::spawn_rules::right_start(first, lc, rc),
            capacity: rc,
            source: right,
            predicted: plane.predicted(b, 1),
            depth: depth + 1,
        };
        if let Some(left) = crate::spawn_rules::spawn_left(nl, nr, depth) {
            let (submitted, local) = if left { (a, b) } else { (b, a) };
            let shared = Arc::clone(self);
            self.ctx.spawn(move || shared.run(submitted, None));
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
    let n = source.len();
    let slices = prep(n);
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
    let state = Arc::new(State {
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
            depth: 0,
        },
        Some(root),
    );
    ctx.barrier();
    let mut parts = Arc::into_inner(state)
        .expect("barrier returned with outstanding jobs")
        .completed
        .into_inner()
        .unwrap();
    parts.sort_unstable_by_key(|p| p.0);
    let mut cursor = 0;
    let mut groups = Vec::new();
    for (start, span, cells) in parts {
        assert_eq!(start, cursor, "missing Bonsai partition");
        cursor += span;
        groups.extend(cells);
    }
    assert_eq!(cursor, capacity, "missing Bonsai partition");
    let mut cells = Vec::with_capacity(groups.len());
    let mut total = 0;
    for group in &groups {
        let (left_first, tri_count, end) =
            crate::partition::cell_span(total, group.len(), capacity);
        cells.push(Node {
            left_first,
            tri_count,
            ..Node::empty()
        });
        total = end;
    }
    if groups.len() == 1 {
        return (groups.pop().unwrap(), cells);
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
    (ordered, cells)
}

pub(in super::super) fn finish(
    ids: &mut [u32],
    fragments: &[Fragment],
    n: usize,
    ctx: &BvhContext<'_>,
) {
    let mut rest = &mut *ids;
    let mut jobs: Vec<_> = ranges(rest.len(), prep(n))
        .map(|r| rest.split_off_mut(..r.len()).unwrap())
        .collect();
    dispatch(&mut jobs, 1, Some(ctx), |batch| {
        for chunk in batch {
            for id in chunk.iter_mut() {
                *id = fragments[*id as usize].id;
            }
        }
    });
}
