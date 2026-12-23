// BuildFullSweep knows the left count from its chosen axis. Scatter each
// other axis to the corresponding two ranges in one forward pass.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
verus! {
pub(crate) proof fn join<T>(a: Seq<T>, b: Seq<T>)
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

// Count the observations permitted by the callback on this prefix. A
// rejected cut must have already overflowed one of its two ranges.
#[verifier::prophetic]
pub open spec fn counted<T, F: Fn(&T) -> bool>(s: Seq<T>, l: int, f: F) -> bool
    decreases s.len(),
{
    if s.len() == 0 { l == 0 } else {
        (f.ensures((&s.last(),), true) && counted(s.drop_last(), l, f))
        || (l > 0 && f.ensures((&s.last(),), false) && counted(s.drop_last(), l - 1, f))
    }
}

#[verifier::prophetic]
pub open spec fn overflow<T, F: Fn(&T) -> bool>(s: Seq<T>, cut: usize, f: F) -> bool {
    exists|i: int, l: int| 0 <= l <= i <= s.len()
        && #[trigger] counted(s.take(i), l, f)
        && (l > cut || i - l > s.len() - cut)
}
}

// A bad count can overlap the two outputs in scratch, but cannot change
// the input. Only a matching count commits the finished partition.
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(result =>
    requires old(temp)@.len() >= old(span)@.len(),
        forall|i: int| 0 <= i < old(span)@.len() ==> #[trigger] right.requires((&old(span)@[i],)),
    ensures final(span)@.len() == old(span)@.len(),
        final(span)@.to_multiset() == old(span)@.to_multiset(),
        result.is_none() ==> final(span)@ == old(span)@
            && (cut > old(span)@.len() || overflow(old(span)@, cut, right)),
        result.is_some() ==> result.unwrap() == cut && cut <= final(span)@.len()
            && stable(old(span)@, final(span)@.take(cut as int), final(span)@.skip(cut as int), right),
))]
pub(crate) fn partition<T: Copy, F: Fn(&T) -> bool>(
    span: &mut [T],
    temp: &mut [T],
    cut: usize,
    right: F,
) -> Option<usize> {
    let n = span.len();
    if cut > n {
        return None;
    }
    let temp = &mut temp[..n];
    #[cfg(verus_keep_ghost)]
    proof! {
        broadcast use vstd::seq_lib::group_to_multiset_ensures;
        assert(span@.take(0).to_multiset() =~=
            temp@.take(0).to_multiset().add(temp@.subrange(cut as int, cut as int).to_multiset()));
    }
    let (mut l, mut r, mut i) = (0, cut, 0);
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant l + r == i + cut, cut <= r <= n, i <= n,
            n == span@.len() == temp@.len(), span@ == old(span)@,
            counted(span@.take(i as int),l as int, right),
            l <= cut ==> span@.take(i as int).to_multiset() ==
                temp@.take(l as int).to_multiset().add(temp@.subrange(cut as int, r as int).to_multiset()),
            l <= cut ==> stable(span@.take(i as int), temp@.take(l as int), temp@.subrange(cut as int, r as int), right),
            forall|k: int| 0 <= k < old(span)@.len() ==> #[trigger] right.requires((&old(span)@[k],)),
        decreases span@.len() - i,
    ))]
    while i < n {
        let entry = span[i];
        let hi = right(&entry);
        let pos = if hi { r } else { l };
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(span@.take(i + 1).drop_last() =~= span@.take(i as int));
            assert(span@.take(i + 1).last() == entry);
            assert(counted(span@.take(i + 1), l + ((!hi) as int), right));
        }
        if pos >= n {
            #[cfg(verus_keep_ghost)]
            proof! {
                assert(overflow(span@, cut, right));
            }
            return None;
        }
        #[cfg(verus_keep_ghost)]
        let before: Ghost<Seq<T>> = verus_exec_expr!(Ghost(temp@));
        temp[pos] = entry;
        #[cfg(verus_keep_ghost)]
        proof! {
            broadcast use vstd::seq_lib::group_to_multiset_ensures;
            assert(span@.take(i + 1) =~= span@.take(i as int).push(entry));
            if hi && l <= cut {
                assert(temp@.take(l as int) =~= before@.take(l as int));
                let side = temp@.subrange(cut as int, r + 1);
                assert(side =~= before@.subrange(cut as int, r as int).push(entry));
                assert(side.drop_last() =~= before@.subrange(cut as int, r as int));
                assert(side.last() == entry);
                assert(span@.take(i + 1).to_multiset() =~=
                    temp@.take(l as int).to_multiset().add(side.to_multiset()));
            } else if !hi && l < cut {
                assert(temp@.subrange(cut as int, r as int) =~= before@.subrange(cut as int, r as int));
                assert(temp@.take(l + 1) =~= before@.take(l as int).push(entry));
                assert(temp@.take(l + 1).drop_last() =~= before@.take(l as int));
                assert(temp@.take(l + 1).last() == entry);
                assert(span@.take(i + 1).to_multiset() =~=
                    temp@.take(l + 1).to_multiset().add(temp@.subrange(cut as int, r as int).to_multiset()));
            }
        }
        l += (!hi) as usize;
        r += hi as usize;
        i += 1;
    }
    if l != cut {
        #[cfg(verus_keep_ghost)]
        proof! {
            assert(overflow(span@, cut, right));
        }
        return None;
    }
    span.copy_from_slice(temp);
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(old(span)@.take(i as int) =~= old(span)@);
        assert(span@.skip(l as int) =~= temp@.subrange(cut as int, r as int));
        assert(span@ =~= span@.take(l as int) + span@.skip(l as int));
        join(span@.take(l as int), span@.skip(l as int));
    }
    Some(l)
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
            for cut in (0..=n as usize + 1).chain([usize::MAX]) {
                if cut != left.len() {
                    let mut invalid = records.clone();
                    assert_eq!(partition(&mut invalid, &mut scratch, cut, right), None);
                    assert_eq!(invalid, records);
                }
            }
            let cut = left.len();
            assert_eq!(partition(&mut records, &mut scratch, cut, right), Some(cut));
            left.extend(rest);
            assert_eq!(records, left);
        }
    }
}
