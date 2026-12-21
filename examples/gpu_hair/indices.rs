#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// rocap_segment_dc clamps four consecutive control points at each end.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires n>=2, s<n-1,
    ensures r.0<n, r.1<n, r.2<n, r.3<n,
            r.0==if s==0 {0} else {s-1},
            r.1==s, r.2==s+1,
            r.3==if s+2==n {n-1} else {s+2},
))]
pub fn controls(s: usize, n: usize) -> (usize, usize, usize, usize) {
    let a = if s == 0 { 0 } else { s - 1 };
    let d = if s + 2 == n { n - 1 } else { s + 2 };
    (a, s, s + 1, d)
}
