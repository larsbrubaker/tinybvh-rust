#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// Positive OBJ references start at one. Negative references count back
// from the end of the attribute stream at the current face.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures
        r.is_some() == (value != 0 && -(count as int) <= value <= count),
        r.is_some() ==> r.unwrap() < count,
        r.is_some() && value > 0 ==> r.unwrap() == value - 1,
        r.is_some() && value < 0 ==> r.unwrap() == count + value,
))]
pub(super) fn resolve(value: isize, count: usize) -> Option<usize> {
    if value < 0 {
        // Add one before negating to include isize::MIN.
        let offset = (-(value + 1)) as usize;
        if offset < count {
            return Some(count - 1 - offset);
        }
    } else if value != 0 && value as usize <= count {
        return Some(value as usize - 1);
    }
    None
}
