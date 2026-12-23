// The first N deferred children stay local to a ray. A worker can reuse
// the spill vector across rays, clearing it even after early shadow hits.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(
    requires old(spill)@.len() == if top > N { top - N } else { 0int },
    ensures
        final(spill)@.len() == if top >= N { top + 1 - N } else { 0int },
        top < N ==> final(local)@ == old(local)@.update(top as int, item)
            && final(spill)@ == old(spill)@,
        top >= N ==> final(local)@ == old(local)@
            && final(spill)@ == old(spill)@.push(item),
))]
pub(crate) fn push<T: Copy, const N: usize>(
    local: &mut [T; N],
    spill: &mut Vec<T>,
    top: usize,
    item: T,
) {
    if top < N {
        local[top] = item;
    } else {
        spill.push(item);
    }
}

// The caller has already decremented top to the index being removed.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires old(spill)@.len() == if top >= N { top + 1 - N } else { 0int },
    ensures
        final(spill)@.len() == if top > N { top - N } else { 0int },
        top < N ==> r == local@[top as int] && final(spill)@ == old(spill)@,
        top >= N ==> r == old(spill)@.last()
            && final(spill)@ == old(spill)@.drop_last(),
))]
pub(crate) fn pop<T: Copy, const N: usize>(local: &[T; N], spill: &mut Vec<T>, top: usize) -> T {
    if top < N {
        local[top]
    } else {
        spill.pop().unwrap()
    }
}
