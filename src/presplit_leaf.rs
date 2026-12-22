// PresplitPostPass shortens the active prefix without erasing trailing IDs.
// Advancing k even after replacement is observable for repeated IDs.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
verus! {
proof fn replace_tail<T>(s: Seq<T>, j: int, k: int)
    requires 0 <= j < k < s.len(), s[j] == s[k],
    ensures s.update(k, s.last()).drop_last().to_set() == s.to_set(),
{
    let t = s.update(k, s.last()).drop_last();
    assert forall|i:int| 0 <= i < s.len() implies t.contains(#[trigger] s[i]) by {
        if i == k {
            assert(t[j] == s[i]);
        } else if i == s.len() - 1 {
            assert(t[k] == s[i]);
        } else {
            assert(t[i] == s[i]);
        }
    }
    assert forall|i:int| 0 <= i < t.len() implies s.contains(#[trigger] t[i]) by {
        if i == k {
            assert(t[i] == s[s.len()-1]);
        } else {
            assert(t[i] == s[i]);
        }
    }
    assert(t.to_set() =~= s.to_set());
}
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(count =>
    requires
        forall|a:T,b:T| #[trigger] equal.requires((a,b)),
        forall|a:T,b:T| #[trigger] equal.ensures((a,b),true) ==> a == b,
    ensures
        final(ids)@.len() == old(ids)@.len(),
        count <= old(ids)@.len(),
        old(ids)@.len() > 0 ==> count > 0,
        final(ids)@.take(count as int).to_set() == old(ids)@.to_set(),
))]
fn shorten<T: Copy, F: Fn(T, T) -> bool>(ids: &mut [T], equal: F) -> usize {
    let mut count = ids.len();
    let mut j = 0;
    #[cfg(verus_keep_ghost)]
    proof! { assert(ids@.take(count as int) =~= ids@); }
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            ids@.len() == old(ids)@.len(),
            j <= count <= ids@.len(),
            old(ids)@.len() > 0 ==> count > 0,
            ids@.take(count as int).to_set() == old(ids)@.to_set(),
            forall|a:T,b:T| #[trigger] equal.requires((a,b)),
            forall|a:T,b:T| #[trigger] equal.ensures((a,b),true) ==> a == b,
        decreases ids@.len() - j,
    ))]
    while j < count {
        let mut k = j + 1;
        #[cfg_attr(verus_keep_ghost, verus_spec(
            invariant
                ids@.len() == old(ids)@.len(),
                j < k, j < count <= ids@.len(),
                ids@.take(count as int).to_set() == old(ids)@.to_set(),
                forall|a:T,b:T| #[trigger] equal.requires((a,b)),
                forall|a:T,b:T| #[trigger] equal.ensures((a,b),true) ==> a == b,
            decreases ids@.len() - k,
        ))]
        while k < count {
            if equal(ids[j], ids[k]) {
                #[cfg(verus_keep_ghost)]
                let before: Ghost<Seq<T>> = verus_exec_expr!(Ghost(ids@.take(count as int)));
                count -= 1;
                ids[k] = ids[count];
                #[cfg(verus_keep_ghost)]
                proof! {
                    replace_tail(before@, j as int, k as int);
                    assert(ids@.take(count as int) =~= before@.update(k as int,before@.last()).drop_last());
                }
            }
            k += 1;
        }
        j += 1;
    }
    count
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(count =>
            ensures
                final(ids)@.len() == old(ids)@.len(),
                count <= old(ids)@.len(),
                old(ids)@.len() > 0 ==> count > 0,
                final(ids)@.take(count as int).to_set() == old(ids)@.to_set(),
        ))]
pub(crate) fn shorten32(ids: &mut [u32]) -> usize {
    shorten(ids, equal32)
}
#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(count =>
            ensures
                final(ids)@.len() == old(ids)@.len(),
                count <= old(ids)@.len(),
                old(ids)@.len() > 0 ==> count > 0,
                final(ids)@.take(count as int).to_set() == old(ids)@.to_set(),
        ))]
pub(crate) fn shorten64(ids: &mut [u64]) -> usize {
    shorten(ids, equal64)
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r => ensures r == (a == b),))]
fn equal32(a: u32, b: u32) -> bool {
    a == b
}

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(r => ensures r == (a == b),))]
fn equal64(a: u64, b: u64) -> bool {
    a == b
}

#[test]
fn replacement_advances_even_when_it_copies_another_duplicate() {
    // At k=1 the last 7 is copied over the second 7. TinyBVH advances
    // past the replacement, leaving two 7s in the active span.
    let mut ids = [7, 7, 9, 7];
    assert_eq!(shorten32(&mut ids), 3);
    assert_eq!(ids, [7, 7, 9, 7]);
    let mut wide = [u64::MAX, u64::MAX, 9, 11];
    assert_eq!(shorten64(&mut wide), 3);
    assert_eq!(wide, [u64::MAX, 11, 9, 11]);
}
