// A submitted subtree owns the interval starting at its root's leftFirst.
// Jobs can outlive the caller's stack frame, so the shared AVX array uses
// atomic words. Each scatter writes a disjoint interval. The first synchronous
// parallel loop joins all writers before the second loop copies the two runs.
use super::{Node, Schedule};
use crate::task_slices::slice_start;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

pub(super) fn partition(
    schedule: Schedule<'_>,
    scratch: &[AtomicU32],
    ids: &mut [u32],
    frags: &[Node],
    left: impl Fn(Node) -> bool + Sync,
) -> (usize, Node, Node) {
    assert_eq!(scratch.len(), ids.len());
    let mut jobs: Vec<_> = (0..schedule.count)
        .map(|s| {
            let start = slice_start(ids.len(), s, schedule.count);
            let end = slice_start(ids.len(), s + 1, schedule.count);
            (
                &ids[start..end],
                &scratch[start..end],
                0,
                Node::empty(),
                Node::empty(),
            )
        })
        .collect();
    schedule.run(&mut jobs, |batch| {
        for (source, dst, cut, a, b) in batch {
            let (mut lo, mut hi) = (0, dst.len());
            for &id in *source {
                let f = frags[id as usize];
                let take = left(f);
                let child = if take { &mut *a } else { &mut *b };
                child.grow(f.min, f.max);
                let (slot, l, r) = crate::hq_tasks::avx_scatter(lo, hi, take);
                dst[slot].store(id, Relaxed);
                (lo, hi) = (l, r);
            }
            *cut = lo;
        }
    });
    let (mut a, mut b) = (Node::empty(), Node::empty());
    let mut total = 0;
    let mut runs = Vec::with_capacity(schedule.count);
    for (_, src, cut, l, r) in jobs {
        total += cut;
        a.grow(l.min, l.max);
        b.grow(r.min, r.max);
        runs.push((src, cut));
    }
    let (mut l, mut r) = ids.split_at_mut(total);
    let mut copies = Vec::with_capacity(schedule.count);
    for (src, cut) in runs {
        let first = l.split_off_mut(..cut).unwrap();
        let second = r.split_off_mut(..src.len() - cut).unwrap();
        copies.push((src, first, second));
    }
    schedule.run(&mut copies, |batch| {
        for (src, first, second) in batch {
            for (dst, value) in first.iter_mut().chain(second.iter_mut()).zip(*src) {
                *dst = value.load(Relaxed);
            }
        }
    });
    (total, a, b)
}
