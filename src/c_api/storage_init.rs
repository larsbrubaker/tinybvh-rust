// Only write into space supplied by the caller. A rejected allocation
// must be returned empty without a fallback growth allocation.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg_attr(verus_keep_ghost, verus_spec(ok =>
    ensures
        ok == (capacity >= 1),
        ok ==> final(storage)@ == seq![value],
        !ok ==> final(storage)@.len() == 0,
))]
pub(super) fn single<T>(storage: &mut Vec<T>, capacity: usize, value: T) -> bool {
    storage.clear();
    if capacity == 0 {
        return false;
    }
    storage.push(value);
    true
}

#[cfg_attr(verus_keep_ghost, verus_spec(ok =>
    ensures
        ok == (capacity >= source@.len()),
        ok ==> final(storage)@ == source@,
        !ok ==> final(storage)@.len() == 0,
))]
pub(super) fn list<T: Copy>(storage: &mut Vec<T>, capacity: usize, source: &[T]) -> bool {
    storage.clear();
    if capacity < source.len() {
        return false;
    }
    let mut i = 0;
    #[cfg_attr(verus_keep_ghost, verus_spec(
        invariant
            i <= source@.len() <= capacity,
            storage@ == source@.take(i as int),
        decreases source@.len() - i,
    ))]
    while i < source.len() {
        storage.push(source[i]);
        #[cfg(verus_keep_ghost)]
        proof! { assert(storage@ =~= source@.take(i as int + 1)); }
        i += 1;
    }
    #[cfg(verus_keep_ghost)]
    proof! { assert(storage@ =~= source@); }
    true
}

#[cfg_attr(verus_keep_ghost, verus_spec(ok =>
    ensures
        ok == (capacity >= required),
        final(storage)@.len() == 0,
))]
pub(super) fn empty<T>(storage: &mut Vec<T>, capacity: usize, required: usize) -> bool {
    storage.clear();
    capacity >= required
}
