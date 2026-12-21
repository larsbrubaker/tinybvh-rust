// BVH_Verbose::Optimize checks each touched slot after claim reduction.
// The gain bits decide priority but do not participate in this ownership test.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[cfg_attr(verus_keep_ghost, verus_spec(r =>
    ensures r == ((claim & 0xffff_ffffu64) == (input as u64)),
))]
#[inline]
pub(crate) fn owns(claim: u64, input: u32) -> bool {
    (claim & 0xffff_ffff) == u64::from(input)
}
