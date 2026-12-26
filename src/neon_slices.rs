// BuildSIMDSubtree's horizontal passes. The pool chooses execution order,
// while slice boundaries and the reduction order depend only on node depth.
use super::{Node, FAR};
use crate::{context::dispatch, task_slices::slice_start, BvhContext};

#[path = "neon_scatter.rs"]
mod supplied;

pub(super) type Bins = [[[f32; 8]; 8]; 3];
pub(super) type Counts = [[u32; 8]; 3];

// The ordinary root and the promoted Bonsai top tree allow horizontal
// slices. Mini trees are already independent and always use serial bins.
pub(in super::super) fn build<const SIGNED: bool, const AVX: bool>(
    root: Node,
    fragments: &[Node],
    nodes: &mut Vec<Node>,
    ids: &mut [u32],
    (force, costs): (bool, crate::SahCosts),
    (workers, slicing): (usize, Option<crate::SimdSlicing>),
) {
    super::super::tree::Builder {
        root,
        fragments,
        force,
        sah: true,
        split: |node, root, frags: &[Node], ids: &mut [u32], depth, budget| {
            let count = slicing.map_or(1, |policy| policy.count(ids.len(), depth));
            if count > 1 {
                split_scheduled::<SIGNED, AVX>(
                    node,
                    root,
                    frags,
                    ids,
                    force,
                    costs,
                    count,
                    Pool::Native(budget),
                )
            } else {
                super::split::<SIGNED, AVX>(node, root, frags, ids, force, costs)
            }
        },
    }
    .run(nodes, 0, ids, workers, 0, 0);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn split_scheduled<const SIGNED: bool, const AVX: bool>(
    node: Node,
    root: Node,
    frags: &[Node],
    ids: &mut [u32],
    force: bool,
    costs: crate::SahCosts,
    count: usize,
    pool: Pool<'_>,
) -> Option<(Node, Node, u32)> {
    if count == 1 {
        return super::split::<SIGNED, AVX>(node, root, frags, ids, force, costs);
    }
    let area = node.surface_area();
    if area == 0. && !force {
        return None;
    }
    let schedule = Schedule { count, pool };
    super::binned::<SIGNED, AVX, true>(node, root, frags, ids, force, costs, area, Some(schedule))
}

#[derive(Clone, Copy)]
pub(super) enum Pool<'a> {
    Caller(&'a BvhContext<'a>),
    Avx(&'a BvhContext<'a>, &'a [std::sync::atomic::AtomicU32]),
    Native(usize),
}

#[derive(Clone, Copy)]
pub(super) struct Schedule<'a> {
    pub count: usize,
    pub pool: Pool<'a>,
}

impl Schedule<'_> {
    fn run<T: Send>(self, jobs: &mut [T], f: impl Fn(&mut [T]) + Sync) {
        match self.pool {
            Pool::Caller(ctx) | Pool::Avx(ctx, _) => dispatch(jobs, 1, Some(ctx), f),
            Pool::Native(workers) => crate::parallel::batches(jobs, workers, f),
        }
    }

    pub(super) fn histogram(
        self,
        ids: &[u32],
        bins: &mut Bins,
        counts: &mut Counts,
        fill: impl Fn(&[u32], &mut Bins, &mut Counts) + Sync,
    ) {
        let cut = |s| slice_start(ids.len(), s, self.count);
        let mut jobs: Vec<_> = (0..self.count)
            .map(|s| (&ids[cut(s)..cut(s + 1)], [[[-FAR; 8]; 8]; 3], [[0; 8]; 3]))
            .collect();
        self.run(&mut jobs, |batch| {
            for (source, boxes, totals) in batch {
                fill(source, boxes, totals);
            }
        });
        *bins = jobs[0].1;
        *counts = jobs[0].2;
        for (_, boxes, totals) in &jobs[1..] {
            for k in 0..3 {
                for j in 0..8 {
                    counts[k][j] += totals[k][j];
                    for (v, x) in bins[k][j].iter_mut().zip(boxes[k][j]) {
                        *v = v.max(x);
                    }
                }
            }
        }
    }

    // AVX reverses the right-hand IDs within each slice, then packs the
    // left runs followed by the right runs, both in ascending slice order.
    pub(super) fn partition(
        self,
        ids: &mut [u32],
        frags: &[Node],
        left: impl Fn(Node) -> bool + Sync,
    ) -> (usize, Node, Node) {
        if let Pool::Avx(_, scratch) = self.pool {
            return supplied::partition(self, scratch, ids, frags, left);
        }
        let mut scratch = vec![0; ids.len()];
        let mut rest = scratch.as_mut_slice();
        let mut jobs = Vec::with_capacity(self.count);
        let mut start = 0;
        for s in 0..self.count {
            let end = slice_start(ids.len(), s + 1, self.count);
            let dst = rest.split_off_mut(..end - start).unwrap();
            jobs.push((start, dst, 0, Node::empty(), Node::empty()));
            start = end;
        }
        self.run(&mut jobs, |batch| {
            for (first, dst, l, a, b) in batch {
                let source = &ids[*first..*first + dst.len()];
                *l = crate::avx_scatter::scatter(source, dst, |id| {
                    let f = frags[id as usize];
                    let take_left = left(f);
                    let child = if take_left { &mut *a } else { &mut *b };
                    child.grow(f.min, f.max);
                    take_left
                });
            }
        });
        let (mut a, mut b) = (Node::empty(), Node::empty());
        let mut total = 0;
        for (_, _, n, l, r) in &jobs {
            total += n;
            a.grow(l.min, l.max);
            b.grow(r.min, r.max);
        }
        let (mut l, mut r) = ids.split_at_mut(total);
        let mut copies = Vec::with_capacity(self.count);
        for (_, src, n, _, _) in jobs {
            let left_dst = l.split_off_mut(..n).unwrap();
            let right_dst = r.split_off_mut(..src.len() - n).unwrap();
            copies.push((src, left_dst, right_dst));
        }
        self.run(&mut copies, |batch| {
            for (src, left_dst, right_dst) in batch {
                crate::avx_scatter::copy_runs(src, left_dst, right_dst);
            }
        });
        (total, a, b)
    }
}

#[test]
fn avx_scatter_keeps_slice_order_with_reverse_or_absent_hook() {
    use std::sync::Mutex;
    let loops = Mutex::new(Vec::new());
    let reverse = |n: u32, body: &(dyn Fn(u32) + Sync)| {
        loops.lock().unwrap().push(n);
        (0..n).rev().for_each(body);
    };
    let frags: Vec<_> = (0..11)
        .map(|i| {
            let mut node = Node::empty();
            node.grow([i as f32; 3], [i as f32 + 0.5; 3]);
            node
        })
        .collect();
    let scheduled = BvhContext {
        parallel_for: Some(&reverse),
        ..BvhContext::serial()
    };
    for ctx in [&scheduled, &BvhContext::serial()] {
        let mut ids = [0, 2, 4, 1, 3, 5, 7, 6, 8, 9, 10];
        let (n, a, b) = Schedule {
            count: 3,
            pool: Pool::Caller(ctx),
        }
        .partition(&mut ids, &frags, |f| (f.min[0] as u32).is_multiple_of(2));
        assert_eq!(n, 6);
        assert_eq!(ids, [0, 2, 4, 6, 8, 10, 7, 5, 3, 1, 9]);
        assert_eq!((a.min, a.max), ([0.; 3], [10.5; 3]));
        assert_eq!((b.min, b.max), ([1.; 3], [9.5; 3]));
    }
    assert_eq!(loops.into_inner().unwrap(), [3, 3]);
}

#[test]
fn avx_sliced_split_bins_then_packs_both_halves() {
    use std::sync::Mutex;
    let calls = Mutex::new(Vec::new());
    let reverse = |n: u32, body: &(dyn Fn(u32) + Sync)| {
        calls.lock().unwrap().push(n);
        (0..n).rev().for_each(body);
    };
    let ctx = BvhContext {
        parallel_for: Some(&reverse),
        ..BvhContext::serial()
    };
    const N: u32 = 50_003;
    let mut root = Node::empty();
    root.tri_count = N;
    let frags: Vec<_> = (0..N)
        .map(|i| {
            let mut f = Node::empty();
            let x = if i.is_multiple_of(2) { 0. } else { 10. };
            f.grow([x, 0., 0.], [x + 1., 1., 1.]);
            root.grow(f.min, f.max);
            f
        })
        .collect();
    for (depth, count) in [(0, 24), (11, 2)] {
        let mut ids: Vec<_> = (0..N).collect();
        let (a, b, cut) = split_scheduled::<false, true>(
            root,
            root,
            &frags,
            &mut ids,
            false,
            Default::default(),
            crate::SimdSlicing::default().count(N as usize, depth),
            Pool::Caller(&ctx),
        )
        .unwrap();
        assert_eq!(cut, N.div_ceil(2));
        assert_eq!(a.max, [1.; 3]);
        assert_eq!(b.min, [10., 0., 0.]);
        let right = (0..count).flat_map(|s| {
            (s * N / count..(s + 1) * N / count)
                .rev()
                .filter(|i| !i.is_multiple_of(2))
        });
        assert!(ids.into_iter().eq((0..N).step_by(2).chain(right)));
    }
    assert_eq!(calls.into_inner().unwrap(), [24, 24, 24, 2, 2, 2]);
}

#[test]
fn scheduled_scatter_matches_each_mask_with_empty_and_repeated_runs() {
    let reverse = |n: u32, body: &(dyn Fn(u32) + Sync)| (0..n).rev().for_each(body);
    let ctx = BvhContext {
        parallel_for: Some(&reverse),
        ..BvhContext::serial()
    };
    let frags: Vec<_> = (0..10)
        .map(|id| {
            let mut f = Node::empty();
            f.grow([id as f32; 3], [id as f32 + 0.5; 3]);
            f
        })
        .collect();
    for len in 0..=10 {
        for mask in 0u32..1 << len {
            let left = |id: u32| mask & (1 << id) != 0;
            for count in [1, 2, 3, 7, 24] {
                // A second occurrence tests multiplicities across slice boundaries.
                let input: Vec<_> = (0..len).chain((0..len).rev()).collect();
                let mut expected: Vec<_> = input.iter().copied().filter(|&id| left(id)).collect();
                let cut = expected.len();
                for s in 0..count {
                    let range = s * input.len() / count..(s + 1) * input.len() / count;
                    expected.extend(input[range].iter().rev().copied().filter(|&id| !left(id)));
                }
                let mut supplied_ids = input.clone();
                let pad: Vec<_> = (0..input.len())
                    .map(|_| std::sync::atomic::AtomicU32::new(u32::MAX))
                    .collect();
                let supplied = Schedule {
                    count,
                    pool: Pool::Avx(&ctx, &pad),
                }
                .partition(&mut supplied_ids, &frags, |f| left(f.min[0] as u32));
                let mut ids = input;
                let (n, a, b) = Schedule {
                    count,
                    pool: Pool::Caller(&ctx),
                }
                .partition(&mut ids, &frags, |f| left(f.min[0] as u32));
                assert_eq!(supplied, (n, a, b));
                assert_eq!(supplied_ids, expected);
                assert_eq!(n, cut);
                assert_eq!(ids, expected, "len {len}, mask {mask:b}, slices {count}");
                for (run, bounds) in [(&ids[..cut], a), (&ids[cut..], b)] {
                    let mut reference = Node::empty();
                    for &id in run {
                        let f = frags[id as usize];
                        reference.grow(f.min, f.max);
                    }
                    assert_eq!(
                        bounds.min.map(f32::to_bits),
                        reference.min.map(f32::to_bits)
                    );
                    assert_eq!(
                        bounds.max.map(f32::to_bits),
                        reference.max.map(f32::to_bits)
                    );
                }
            }
        }
    }
}
