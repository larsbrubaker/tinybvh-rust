// Each native worker owns a contiguous stripe. Reconstruct the coordinates
// from the offset within that stripe, including a short last stripe.
#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

#[inline]
#[cfg_attr(verus_keep_ghost, verus_spec(xy =>
    requires width > 0, start + pixel / width <= usize::MAX,
    ensures xy.0 < width, xy.1 >= start,
        xy.1 == start + pixel / width,
        (xy.1 - start) * width + xy.0 == pixel,
))]
pub fn position(width: usize, start: usize, pixel: usize) -> (usize, usize) {
    #[cfg(verus_keep_ghost)]
    proof! {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(pixel as int, width as int);
        assert((pixel as int / width as int) * width == width * (pixel as int / width as int))
            by(nonlinear_arith);
    }
    (pixel % width, start + pixel / width)
}
