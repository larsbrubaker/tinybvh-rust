#[cfg(verus_keep_ghost)]
use vstd::prelude::*;

// GetShadingData thresholds the sum of the three color bytes, ignoring alpha.
#[cfg_attr(verus_keep_ghost, verus_spec(hit =>
    ensures hit == (b + g + r > 5),
))]
pub(super) fn opaque(b: u8, g: u8, r: u8) -> bool {
    u16::from(b) + u16::from(g) + u16::from(r) > 5
}

// Upstream addresses pixels linearly across all allocated mip levels.
// A wrapped coordinate rounded to one can cross a row boundary.
#[cfg_attr(verus_keep_ghost, verus_spec(index =>
    ensures
        index.is_some() == (x + y * width < count),
        index.is_some() ==> index.unwrap() == x + y * width,
        index.is_some() ==> index.unwrap() < count,
))]
pub(super) fn offset(x: usize, y: usize, width: usize, count: usize) -> Option<usize> {
    let row = y.checked_mul(width)?;
    let i = row.checked_add(x)?;
    if i < count {
        Some(i)
    } else {
        None
    }
}

#[test]
fn flat_addresses_and_rgb_boundaries() {
    assert!(!opaque(1, 2, 2));
    assert!(opaque(1, 2, 3));
    assert!(opaque(255, 255, 255));
    assert_eq!(offset(16, 8, 16, 341), Some(144));
    assert_eq!(offset(0, 16, 16, 341), Some(256));
    assert_eq!(offset(0, 16, 16, 256), None);
    assert_eq!(offset(0, 2, usize::MAX, usize::MAX), None);
    assert_eq!(offset(1, 1, usize::MAX, usize::MAX), None);
}

// PixelsNeeded halves each dimension independently. In particular, a
// thin image can have empty trailing levels. Check the sum before slicing
// an LDR cache whose dimensions came from the file header.
#[cfg_attr(verus_keep_ghost, verus_spec(count =>
    ensures ({
        let n = w * h + (w / 2) * (h / 2) + (w / 4) * (h / 4)
            + (w / 8) * (h / 8) + (w / 16) * (h / 16);
        count.is_some() == (n <= usize::MAX) && (count.is_some() ==> count.unwrap() == n)
    }),
))]
pub(super) fn mip_pixels(w: usize, h: usize) -> Option<usize> {
    let n = w.checked_mul(h)?;
    let n = n.checked_add((w / 2).checked_mul(h / 2)?)?;
    let n = n.checked_add((w / 4).checked_mul(h / 4)?)?;
    let n = n.checked_add((w / 8).checked_mul(h / 8)?)?;
    n.checked_add((w / 16).checked_mul(h / 16)?)
}
