//! Fixed-point inverse DCT, chroma reconstruction and color conversion from
//! the pinned stb_image.h JPEG decoder (public domain option).
use std::num::Wrapping as W;

// STBI__IDCT_1D constants are truncated after adding 0.5, even when negative.
// Keep the same 32-bit arithmetic for extreme coefficient blocks.
#[inline]
fn pass(input: [i32; 8]) -> [i32; 8] {
    let [a, b, c, d, e, f, g, h] = input.map(W);
    let z = (c + g) * W(2217);
    let even_a = z + g * W(-7567);
    let even_b = z + c * W(3135);
    let sum = (a + e) * W(4096);
    let diff = (a - e) * W(4096);
    let x0 = sum + even_b;
    let x1 = diff + even_a;
    let x2 = diff - even_a;
    let x3 = sum - even_b;

    let p3 = h + d;
    let p4 = f + b;
    let z = (p3 + p4) * W(4816);
    let p1 = z + (h + b) * W(-3685);
    let p2 = z + (f + d) * W(-10497);
    let p3 = p3 * W(-8034);
    let p4 = p4 * W(-1597);
    let t3 = b * W(6149) + p1 + p4;
    let t2 = d * W(12586) + p2 + p3;
    let t1 = f * W(8410) + p2 + p4;
    let t0 = h * W(1223) + p1 + p3;
    [
        x0 + t3,
        x1 + t2,
        x2 + t1,
        x3 + t0,
        x3 - t0,
        x2 - t1,
        x1 - t2,
        x0 - t3,
    ]
    .map(|v| v.0)
}

pub(super) fn idct(coeffs: [i16; 64]) -> [u8; 64] {
    let mut rows = [[0; 8]; 8];
    for x in 0..8 {
        let col = std::array::from_fn(|y| i32::from(coeffs[8 * y + x]));
        let values = if col[1..] == [0; 7] {
            [col[0] * 4; 8]
        } else {
            pass(col).map(|v| v.wrapping_add(512) >> 10)
        };
        for (row, v) in rows.iter_mut().zip(values) {
            row[x] = v;
        }
    }
    let mut result = [0; 64];
    for (out, row) in result.as_chunks_mut::<8>().0.iter_mut().zip(rows) {
        *out = pass(row).map(|v| (v.wrapping_add(65536 + (128 << 17)) >> 17).clamp(0, 255) as u8);
    }
    result
}

// A plane is a raster of padded rows with a byte stride and two integer
// expansion factors. Clamp neighboring taps at the image edge before padding.
type Plane<'a> = (&'a [u8], usize, usize, usize);

fn resample((data, stride, hs, vs): Plane<'_>, y: usize, height: usize, out: &mut [u8]) {
    let w = out.len().div_ceil(hs);
    let row = y / vs;
    let near = &data[row * stride..row * stride + w];
    if hs == 1 && vs == 1 {
        out.copy_from_slice(near);
        return;
    }
    if hs > 2 || vs > 2 {
        for (x, dst) in out.iter_mut().enumerate() {
            *dst = near[x / hs];
        }
        return;
    }
    let next = if y & 1 == 0 {
        row.saturating_sub(1)
    } else {
        (row + 1).min(height.div_ceil(vs) - 1)
    };
    let far = &data[next * stride..next * stride + w];
    let tap = |i: usize| {
        if vs == 1 {
            4 * u16::from(near[i])
        } else {
            3 * u16::from(near[i]) + u16::from(far[i])
        }
    };
    for (x, dst) in out.iter_mut().enumerate() {
        let i = x / hs;
        let pair = if hs == 1 {
            4 * tap(i)
        } else if x & 1 == 1 {
            3 * tap(i) + tap((i + 1).min(w - 1))
        } else if vs == 1 && i + 1 == w && i != 0 {
            // The horizontal-only kernel reverses the weights here.
            3 * tap(i - 1) + tap(i)
        } else {
            3 * tap(i) + tap(i.saturating_sub(1))
        };
        *dst = ((pair + 8) >> 4) as u8;
    }
}

fn bgra(y: u8, cb: u8, cr: u8) -> [u8; 4] {
    let y = (i32::from(y) << 20) + (1 << 19);
    let cb = i32::from(cb) - 128;
    let cr = i32::from(cr) - 128;
    let channel = |value: i32| (value >> 20).clamp(0, 255) as u8;
    let red = y + cr * (5743 << 8);
    // The pinned scalar kernel masks off the low 16 bits to agree with SIMD.
    let green = y - cr * (2925 << 8) + ((cb * (-1410 << 8)) & !0xffff);
    let blue = y + cb * (7258 << 8);
    [channel(blue), channel(green), channel(red), 255]
}

pub(super) fn convert(width: usize, height: usize, planes: &[Plane<'_>]) -> Vec<[u8; 4]> {
    let mut pixels = Vec::with_capacity(width * height);
    let mut rows = vec![vec![0; width]; planes.len()];
    for y in 0..height {
        for (row, &plane) in rows.iter_mut().zip(planes) {
            resample(plane, y, height, row);
        }
        if let [luma, cb, cr] = rows.as_slice() {
            pixels.extend((0..width).map(|i| bgra(luma[i], cb[i], cr[i])));
        } else {
            pixels.extend(rows[0].iter().map(|&v| [v, v, v, 255]));
        }
    }
    pixels
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn horizontal_tail_uses_previous_sample_weight() {
        let mut out = [0; 6];
        resample((&[0, 40, 120, 255], 4, 2, 1), 0, 1, &mut out);
        assert_eq!(out, [0, 10, 30, 60, 60, 120]);
        // The two-axis path uses the usual weighting at the same position.
        resample((&[0, 40, 120, 255], 4, 2, 2), 0, 1, &mut out);
        assert_eq!(out, [0, 10, 30, 60, 100, 120]);
    }

    #[test]
    fn dc_only_rounding_and_clipping() {
        for (dc, sample) in [
            (i16::MIN, 0),
            (-5, 127),
            (-4, 128),
            (4, 129),
            (i16::MAX, 255),
        ] {
            let mut coeffs = [0; 64];
            coeffs[0] = dc;
            assert_eq!(idct(coeffs), [sample; 64]);
        }
    }
}
