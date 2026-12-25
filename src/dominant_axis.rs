#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// Keep the ordered comparisons independent. Unordered inputs need not
// satisfy the usual ordering relations between the three magnitudes.
#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r < 3,
        (r == 0) == (xy && !zx),
        (r == 1) == (!xy && !zy),
        (r == 2) == (if xy { zx } else { zy }),
))]
pub(crate) fn select(xy: bool, zx: bool, zy: bool) -> usize {
    if xy {
        if zx {
            2
        } else {
            0
        }
    } else if zy {
        2
    } else {
        1
    }
}

#[inline(always)]
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires z < 3,
    ensures r.0 < 3, r.1 < 3, r.0 != z, r.1 != z, r.0 != r.1,
        r.0 == (z + (if negative {2int} else {1int})) % 3,
        r.1 == (z + (if negative {1int} else {2int})) % 3,
))]
pub(crate) fn projection(z: usize, negative: bool) -> (usize, usize) {
    let x = if z == 2 { 0 } else { z + 1 };
    let y = if z == 0 { 2 } else { z - 1 };
    if negative {
        (y, x)
    } else {
        (x, y)
    }
}
