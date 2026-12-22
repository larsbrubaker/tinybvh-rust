// Preserve the order of both sides of the full sweep. The input is read
// once in increasing order, so moving a left record never hides a later one.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
verus! {
proof fn join<T>(a: Seq<T>, b: Seq<T>)
    ensures (a+b).to_multiset() == a.to_multiset().add(b.to_multiset()),
    decreases b.len(),
{
    broadcast use vstd::seq_lib::group_to_multiset_ensures;
    if b.len() == 0 {
        assert(a+b =~= a);
    } else {
        join(a, b.drop_last());
        assert(b =~= b.drop_last().push(b.last()));
        assert(a+b =~= (a+b.drop_last()).push(b.last()));
    }
    assert((a+b).to_multiset() =~= a.to_multiset().add(b.to_multiset()));
}

// Undo one append at a time. Equal records need not be distinguishable,
// and the predicate need not be deterministic across invocations.
#[verifier::prophetic]
pub open spec fn stable<T, F: Fn(&T) -> bool>(
    s: Seq<T>, a: Seq<T>, b: Seq<T>, f: F,
) -> bool
    decreases s.len(),
{
    if s.len() == 0 { a.len() == 0 && b.len() == 0 }
    else {
        (a.len() > 0 && a.last() == s.last() && f.ensures((&s.last(),), false)
            && stable(s.drop_last(), a.drop_last(), b, f))
        || (b.len() > 0 && b.last() == s.last() && f.ensures((&s.last(),), true)
            && stable(s.drop_last(), a, b.drop_last(), f))
    }
}
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(cut =>
    requires old(temp)@.len() >= old(span)@.len(),
        forall|i:int| 0 <= i < old(span)@.len() ==> #[trigger] right.requires((&old(span)@[i],)),
    ensures cut <= final(span)@.len(),
        final(span)@.len() == old(span)@.len(),
        final(span)@.to_multiset() == old(span)@.to_multiset(),
        stable(old(span)@, final(span)@.take(cut as int), final(span)@.skip(cut as int), right),
))]
pub(crate) fn partition<T: Copy, F: Fn(&T) -> bool>(
    span: &mut [T],
    temp: &mut [T],
    right: F,
) -> usize {
    #[cfg(verus_keep_ghost)]
    proof! {
        broadcast use vstd::seq_lib::group_to_multiset_ensures;
        assert(span@.take(0).to_multiset() =~=
            span@.take(0).to_multiset().add(temp@.take(0).to_multiset()));
    }
    let (mut l, mut r, mut i) = (0, 0, 0);
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant l + r == i, i <= span@.len() <= temp@.len(),
            span@.len() == old(span)@.len(),
            old(span)@.take(i as int).to_multiset() ==
                span@.take(l as int).to_multiset().add(temp@.take(r as int).to_multiset()),
            stable(old(span)@.take(i as int), span@.take(l as int), temp@.take(r as int), right),
            forall|k:int| i <= k < span@.len() ==> span@[k] == old(span)@[k],
            forall|k:int| 0 <= k < old(span)@.len() ==> #[trigger] right.requires((&old(span)@[k],)),
        decreases span@.len() - i,
    ))]
    while i < span.len() {
        #[cfg(verus_keep_ghost)]
        let before: Ghost<(Seq<T>, Seq<T>)> = verus_exec_expr!(Ghost((span@, temp@)));
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(old(span)@.take(i + 1).drop_last() =~= old(span)@.take(i as int));
            assert(old(span)@.take(i + 1).last() == span@[i as int]);
        }
        #[cfg(verus_keep_ghost)]
        proof! {
            broadcast use vstd::seq_lib::group_to_multiset_ensures;
            assert(old(span)@.take(i + 1) =~= old(span)@.take(i as int).push(span@[i as int]));
        }
        let entry = span[i];
        if right(&entry) {
            temp[r] = entry;
            #[cfg(verus_keep_ghost)]
            proof! {
                broadcast use vstd::seq_lib::group_to_multiset_ensures;
                assert(temp@.take(r + 1) =~= before@.1.take(r as int).push(entry));
                assert(old(span)@.take(i + 1).to_multiset() =~=
                    span@.take(l as int).to_multiset().add(temp@.take(r + 1).to_multiset()));
                assert(temp@.take(r + 1).drop_last() =~= before@.1.take(r as int));
                assert(temp@.take(r + 1).last() == entry);
            }
            r += 1;
        } else {
            span[l] = entry;
            #[cfg(verus_keep_ghost)]
            proof! {
                broadcast use vstd::seq_lib::group_to_multiset_ensures;
                assert(span@.take(l + 1) =~= before@.0.take(l as int).push(entry));
                assert(old(span)@.take(i + 1).to_multiset() =~=
                    span@.take(l + 1).to_multiset().add(temp@.take(r as int).to_multiset()));
                assert(span@.take(l + 1).drop_last() =~= before@.0.take(l as int));
                assert(span@.take(l + 1).last() == entry);
            }
            l += 1;
        }
        i += 1;
    }
    #[cfg(verus_keep_ghost)]
    let prefix: Ghost<Seq<T>> = verus_exec_expr!(Ghost(span@));
    span[l..].copy_from_slice(&temp[..r]);
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(old(span)@.take(i as int) =~= old(span)@);
        assert(span@.take(l as int) =~= prefix@.take(l as int));
        assert(span@.skip(l as int) =~= temp@.take(r as int));
        broadcast use vstd::seq_lib::group_to_multiset_ensures;
        assert(span@ =~= span@.take(l as int) + span@.skip(l as int));
        join(span@.take(l as int), span@.skip(l as int));
        assert(span@.to_multiset() =~=
            span@.take(l as int).to_multiset().add(span@.skip(l as int).to_multiset()));
    }
    l
}

#[test]
fn stable_sweep_records() {
    for n in 0..=10 {
        for mask in 0..1_u32 << n {
            let mut records: Vec<_> = (0..n).map(|i| (i, i % 3)).collect();
            let right = |&(i, _): &(u32, u32)| mask & (1 << i) != 0;
            let (mut left, rest): (Vec<_>, Vec<_>) =
                records.iter().copied().partition(|v| !right(v));
            let mut scratch = [(u32::MAX, u32::MAX); 10];
            assert_eq!(partition(&mut records, &mut scratch, right), left.len());
            left.extend(rest);
            assert_eq!(records, left);
        }
    }
}
