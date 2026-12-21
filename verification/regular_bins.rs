use crate::partition::regular_bin;
use vstd::prelude::*;

verus! {

// Equivalent to tinybvh_clamp(position, 0, BVHBINS - 1). This starts
// after the centroid conversion, assuming a representable signed int.
fn clamp(position:i32, bins:u32)
    requires 2 <= bins <= i32::MAX,
{
    let high = (bins - 1) as i32;
    let lower = if position < 0 { 0 } else { position };
    let clamped = if lower > high { high } else { lower };
    let slot = regular_bin(position,bins);
    assert(slot == clamped && slot < bins);
}

// Three independent histogram rows precede the reusable right sweep.
// The capacity here counts records. No allocation success is assumed.
fn scratch(position:i32, bins:u32, axis:usize, j:usize)
    requires 2 <= bins <= i32::MAX, 4 * bins - 1 <= usize::MAX,
             axis < 3, j < bins - 1,
{
    let b = bins as usize;
    let right = b * 3;
    let len = right + (b - 1);
    assert(len == 4 * bins - 1);
    if b <= usize::MAX / 4 {
        let flat = b * 4 - 1;
        assert(flat == len);
    }
    let base = axis * b;
    let end = base + b;
    assert(end <= right);
    let slot = base + regular_bin(position,bins);
    assert(base <= slot < end);
    let lhs = base + j;
    let rhs = base + (j + 1);
    assert(base <= lhs < rhs < end);
    let target = right + j;
    assert(end <= right <= target < len);
    // Right-to-left accumulation reads bin b-1-j into slot b-2-j.
    let rev = b - 2 - j;
    let input = base + (b - 1 - j);
    let output = right + rev;
    assert(base < input < end && input == base + rev + 1);
    assert(right <= output < len && rev < b - 1);
}
}
