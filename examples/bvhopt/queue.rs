#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// FindBestNewPosition drops both children when the heap has only one free slot.
#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    requires len<=128,
    ensures r <==> len as int + 2<=128,
))]
pub fn room(len: usize) -> bool {
    len <= 126
}

#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    requires 0<i<128,
    ensures r<i, 2*r+1==i || 2*r+2==i,
))]
pub fn parent(i: usize) -> usize {
    (i - 1) / 2
}

#[cfg_attr(verus_keep_ghost,verus_spec(r =>
    requires i<128,
    ensures r.0==2*i+1,r.1==2*i+2,r.0>i,r.1<=256,
))]
pub fn children(i: usize) -> (usize, usize) {
    (2 * i + 1, 2 * i + 2)
}
