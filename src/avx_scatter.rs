// BuildSIMDSubtree partitions scratch slices independently, then copies
// each slice's two runs into disjoint portions of the two child ranges.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
verus! {
use crate::sweep_partition::join;

// Remove the last input from either the back of the left run or the
// front of the right run. Identical IDs may be routed to different sides.
pub open spec fn ordered(input: Seq<u32>, a: Seq<u32>, b: Seq<u32>) -> bool
    decreases input.len(),
{
    if input.len() == 0 { a.len() == 0 && b.len() == 0 }
    else {
        (a.len() > 0 && a.last() == input.last() && ordered(input.drop_last(), a.drop_last(), b))
        || (b.len() > 0 && b[0] == input.last() && ordered(input.drop_last(), a, b.skip(1)))
    }
}

proof fn conserved(input: Seq<u32>, a: Seq<u32>, b: Seq<u32>)
    requires ordered(input, a, b),
    ensures input.len() == a.len() + b.len(),
        input.to_multiset() == (a+b).to_multiset(),
    decreases input.len(),
{
    broadcast use vstd::seq_lib::group_to_multiset_ensures;
    join(a,b);
    if input.len() == 0 {
        assert(input =~= a+b);
    } else {
        assert(input =~= input.drop_last().push(input.last()));
        if a.len() > 0 && a.last() == input.last() && ordered(input.drop_last(), a.drop_last(), b) {
            conserved(input.drop_last(), a.drop_last(), b);
            join(a.drop_last(), b);
            assert(a =~= a.drop_last().push(input.last()));
        } else {
            conserved(input.drop_last(), a, b.skip(1));
            join(a, b.skip(1));
            assert(b =~= Seq::empty().push(input.last()) + b.skip(1));
            join(Seq::empty().push(input.last()), b.skip(1));
        }
        assert(input.to_multiset() =~= (a+b).to_multiset());
    }
}

// Induction step for concatenating the two destination runs in slice
// order. The prefix lengths give C++ leftDst and rightDst - leftTotal.
proof fn append_runs(prefix: Seq<u32>, left: Seq<u32>, right: Seq<u32>,
                     input: Seq<u32>, a: Seq<u32>, b: Seq<u32>)
    requires prefix.len() == left.len() + right.len(),
        prefix.to_multiset() == (left+right).to_multiset(),
        ordered(input,a,b),
    ensures (prefix+input).len() == (left+a).len() + (right+b).len(),
        (prefix+input).to_multiset() == ((left+a)+(right+b)).to_multiset(),
        right.len() == prefix.len() - left.len(),
{
    conserved(input,a,b);
    join(prefix,input);
    join(left,right);
    join(a,b);
    join(left,a);
    join(right,b);
    join(left+a,right+b);
    assert((prefix+input).to_multiset() =~= ((left+a)+(right+b)).to_multiset());
}
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(cut =>
    requires src@.len() == old(dst)@.len(),
        forall |p: F, x: u32| src@.contains(x) ==> p.requires((x,)),
    ensures cut <= src@.len(), final(dst)@.len() == src@.len(),
        ordered(src@, final(dst)@.take(cut as int), final(dst)@.skip(cut as int)),
        final(dst)@.to_multiset() == src@.to_multiset(),
))]
pub(crate) fn scatter<F: FnMut(u32) -> bool>(src: &[u32], dst: &mut [u32], mut left: F) -> usize {
    let (mut i, mut l, mut r) = (0, 0, dst.len());
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant i <= src@.len(), l <= r <= dst@.len(), src@.len() == dst@.len(),
            r - l == src@.len() - i,
            ordered(src@.take(i as int), dst@.take(l as int), dst@.skip(r as int)),
            forall |p: F, x: u32| src@.contains(x) ==> p.requires((x,)),
        decreases src@.len() - i,
    ))]
    while i < src.len() {
        let id = src[i];
        #[cfg(verus_keep_ghost)]
        proof! { assert(src@.contains(id)); }
        let take_left = left(id);
        let (slot, next_l, next_r) = crate::hq_tasks::avx_scatter(l, r, take_left);
        #[cfg(verus_keep_ghost)]
        let before: Ghost<Seq<u32>> = verus_exec_expr!(Ghost(dst@));
        dst[slot] = id;
        #[cfg(verus_keep_ghost)]
        proof! {
            let input = src@.take(i + 1);
            let a = dst@.take(next_l as int);
            let b = dst@.skip(next_r as int);
            assert(input.drop_last() =~= src@.take(i as int));
            assert(input.last() == id);
            if take_left {
                assert(a.drop_last() =~= before@.take(l as int));
                assert(a.last() == id);
                assert(b =~= before@.skip(r as int));
            } else {
                assert(b.skip(1) =~= before@.skip(r as int));
                assert(b[0] == id);
                assert(a =~= before@.take(l as int));
            }
            assert(ordered(input,a,b));
        }
        l = next_l;
        r = next_r;
        i += 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(src@.take(i as int) =~= src@);
        assert(dst@ =~= dst@.take(l as int) + dst@.skip(l as int));
        conserved(src@, dst@.take(l as int), dst@.skip(l as int));
    }
    l
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires src@.len() == old(a)@.len() + old(b)@.len(),
    ensures final(a)@ == src@.take(old(a)@.len() as int),
        final(b)@ == src@.skip(old(a)@.len() as int),
        final(a)@ + final(b)@ == src@,
))]
pub(crate) fn copy_runs(src: &[u32], a: &mut [u32], b: &mut [u32]) {
    let n = a.len();
    a.copy_from_slice(&src[..n]);
    b.copy_from_slice(&src[n..]);
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(a@ =~= src@.take(n as int));
        assert(b@ =~= src@.skip(n as int));
        assert(a@ + b@ =~= src@);
    }
}
