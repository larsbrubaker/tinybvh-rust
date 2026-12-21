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

// Each of 1,024 reciprocal intervals spans 8,192 mantissa values.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r.0==((bits & 0x7fffffu32)>>13), r.1==(bits & 0x1fffu32),
))]
pub fn reciprocal_interval(bits: u32) -> (u32, u32) {
    ((bits & 0x7fffff) >> 13, bits & 0x1fff)
}

// The packed GPU array omits one segment per strand. Each preceding
// strand has at least one vertex, so subtracting the strand ID is safe.
#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    requires id<=first, n>=1, first+n<=u32::MAX,
    ensures r.0+id==first, r.1+1==n,
            r.0+r.1+id+1==first+n, r.0+r.1<=u32::MAX,
))]
pub fn segment_span(first: u32, n: u32, id: u32) -> (u32, u32) {
    (first - id, n - 1)
}
