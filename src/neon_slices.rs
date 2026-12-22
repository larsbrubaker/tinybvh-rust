// BuildSIMDSubtree's horizontal passes. The pool chooses execution order,
// while slice boundaries and the reduction order depend only on node depth.
use super::{Node, FAR};
use crate::{context::dispatch, task_slices::slice_start, BvhContext};

pub(super) type Bins = [[[f32; 8]; 8]; 3];
pub(super) type Counts = [[u32; 8]; 3];

#[derive(Clone, Copy)]
pub(super) struct Schedule<'a> {
    pub count: usize,
    pub ctx: &'a BvhContext<'a>,
}

impl Schedule<'_> {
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
        dispatch(&mut jobs, 1, Some(self.ctx), |batch| {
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
        dispatch(&mut jobs, 1, Some(self.ctx), |batch| {
            for (first, dst, l, a, b) in batch {
                let mut r = dst.len();
                for &id in &ids[*first..*first + dst.len()] {
                    let f = frags[id as usize];
                    if left(f) {
                        dst[*l] = id;
                        *l += 1;
                        a.grow(f.min, f.max);
                    } else {
                        r -= 1;
                        dst[r] = id;
                        b.grow(f.min, f.max);
                    }
                }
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
        dispatch(&mut copies, 1, Some(self.ctx), |batch| {
            for (src, left_dst, right_dst) in batch {
                let (a, b) = src.split_at(left_dst.len());
                left_dst.copy_from_slice(a);
                right_dst.copy_from_slice(b);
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
        let (n, a, b) = Schedule { count: 3, ctx }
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
        let (a, b, cut) = super::split_scheduled::<false, true>(
            root,
            root,
            &frags,
            &mut ids,
            false,
            Default::default(),
            depth,
            &ctx,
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
