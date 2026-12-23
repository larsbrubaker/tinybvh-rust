// tiny_bvh_x86_float.h swaps every incoming ID with the first non-left
// slot. Even a rejected ID changes the order of later closest-hit ties.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
verus! {
// Undo the last swap. The previous boundary was either the current cut
// (rejection) or one less (acceptance). No uniqueness assumption on IDs.
pub open spec fn reachable(src: Seq<u32>, dst: Seq<u32>, cut: int) -> bool
    decreases src.len(),
{
    src.len() == dst.len() && 0 <= cut <= src.len() && (src.len() == 0 ||
        exists|slot: int| 0 <= slot < dst.len() && (cut == slot || cut == slot + 1)
            && #[trigger] dst[slot] == src.last()
            && reachable(src.drop_last(), dst.update(slot, dst.last()).drop_last(), slot))
}
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(cut =>
    requires forall |p: F, x: u32| old(ids)@.contains(x) ==> p.requires((x,)),
    ensures cut <= final(ids)@.len(),
        final(ids)@.len() == old(ids)@.len(),
        final(ids)@.to_multiset() == old(ids)@.to_multiset(),
        reachable(old(ids)@, final(ids)@, cut as int),
))]
pub(crate) fn avx_partition_ids<F: FnMut(u32) -> bool>(ids: &mut [u32], mut left: F) -> usize {
    let (mut cut, mut k) = (0, 0);
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant cut <= k <= ids@.len(),
            ids@.len() == old(ids)@.len(),
            ids@.to_multiset() == old(ids)@.to_multiset(),
            forall |j: int| k <= j < ids@.len() ==> #[trigger] ids@[j] == old(ids)@[j],
            reachable(old(ids)@.take(k as int), ids@.take(k as int), cut as int),
            forall |p: F, x: u32| old(ids)@.contains(x) ==> p.requires((x,)),
        decreases ids@.len() - k,
    ))]
    while k < ids.len() {
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(ids@[k as int] == old(ids)@[k as int]);
            assert(old(ids)@.contains(ids@[k as int]));
        }
        let accept = left(ids[k]);
        #[cfg(verus_keep_ghost)]
        let before: Ghost<Seq<u32>> = verus_exec_expr!(Ghost(ids@));
        super::swap_ids(ids, cut, k);
        #[cfg(verus_keep_ghost)]
        proof! {
            let src = old(ids)@.take(k + 1);
            let dst = ids@.take(k + 1);
            assert(src.drop_last() =~= old(ids)@.take(k as int));
            assert(dst[cut as int] == src.last());
            assert(dst.update(cut as int, dst.last()).drop_last() =~= before@.take(k as int));
            assert(reachable(src, dst, cut + (accept as int)));
        }
        cut += accept as usize;
        k += 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(old(ids)@.take(k as int) =~= old(ids)@);
        assert(ids@.take(k as int) =~= ids@);
    }
    cut
}

#[test]
fn forward_order_matches_a_rotating_queue_for_every_small_mask() {
    use std::collections::VecDeque;
    for n in 0..=12 {
        for mask in 0u32..1 << n {
            // Classify by visit number so even equal IDs can take different sides.
            for period in [3, 13] {
                let original: Vec<u32> = (0..n).map(|i| i % period).collect();
                let mut expected = Vec::new();
                let mut rejected = VecDeque::new();
                for (k, &id) in original.iter().enumerate() {
                    if let Some(front) = rejected.pop_front() {
                        rejected.push_back(front);
                    }
                    if mask & (1 << k) != 0 {
                        expected.push(id);
                    } else {
                        rejected.push_front(id);
                    }
                }
                let mut ids = original.clone();
                let mut visits = 0;
                let cut = avx_partition_ids(&mut ids, |id| {
                    assert_eq!(id, original[visits]);
                    visits += 1;
                    mask & (1 << (visits - 1)) != 0
                });
                assert_eq!(visits, original.len());
                assert_eq!(cut, expected.len());
                expected.extend(rejected);
                assert_eq!(ids, expected, "length {n}, mask {mask:b}, period {period}");
            }
        }
    }
}
