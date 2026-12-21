#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// TinyScene's 32x32 map samples u=(2*x+1)/256 and v=(2*y+1)/256.
// floor((1-u)*32) = 31 - x/4. The diagonal offset is row - x/4.
#[cfg_attr(verus_keep_ghost, verus_spec(bit =>
    requires x+y<127,
    ensures bit<1024, bit/32<32,
        bit==((x+y+1)/4)*((x+y+1)/4)+y/4+((x+y+1)/4-x/4),
))]
pub fn sample_bit(x: usize, y: usize) -> usize {
    let row = (x + y + 1) / 4;
    #[cfg(verus_keep_ghost)]
    proof! {
        assert(row<=31);
        assert(row*row<=961) by(nonlinear_arith) requires 0<=row<=31;
    }
    row * row + y / 4 + (row - x / 4)
}
