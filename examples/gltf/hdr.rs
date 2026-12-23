//! Radiance RGBE skies in the orientation accepted by pinned stb_image.
use super::{invalid, math::V, rgbe};
use std::io;

fn line<'a>(src: &mut &'a [u8]) -> io::Result<&'a [u8]> {
    let n = src.iter().position(|&c| c == b'\n').ok_or_else(invalid)?;
    let (line, rest) = src.split_at(n);
    *src = &rest[1..];
    Ok(line)
}

fn pixel([r, g, b, e]: [u8; 4]) -> V {
    let f = f32::from_bits(rgbe::scale_bits(e));
    [r, g, b].map(|x| (f32::from(x) * f).sqrt())
}

fn flat(src: &[u8], count: usize) -> io::Result<Vec<V>> {
    let pixels = src.as_chunks::<4>().0.get(..count).ok_or_else(invalid)?;
    Ok(pixels.iter().copied().map(pixel).collect())
}

// Return the unscaled square roots written by SkyDome::Load.
pub(super) fn decode(mut src: &[u8]) -> io::Result<(usize, usize, Vec<V>)> {
    if !matches!(line(&mut src)?, b"#?RADIANCE" | b"#?RGBE") {
        return Err(invalid());
    }
    let mut format = false;
    loop {
        let field = line(&mut src)?;
        if field.is_empty() {
            break;
        }
        format |= field == b"FORMAT=32-bit_rle_rgbe";
    }
    if !format {
        return Err(invalid());
    }
    let layout = std::str::from_utf8(line(&mut src)?).map_err(|_| invalid())?;
    let mut fields = layout.split_ascii_whitespace();
    let mut dimension = |axis: &str| -> io::Result<usize> {
        if fields.next() != Some(axis) {
            return Err(invalid());
        }
        fields
            .next()
            .and_then(|s| s.parse().ok())
            .filter(|n| (1..=1 << 24).contains(n))
            .ok_or_else(invalid)
    };
    let height = dimension("-Y")?;
    let width = dimension("+X")?;
    let count = width
        .checked_mul(height)
        .filter(|&n| n <= i32::MAX as usize / 12)
        .ok_or_else(invalid)?;
    if !(8..32768).contains(&width) {
        return Ok((width, height, flat(src, count)?));
    }

    let mut pixels = Vec::new();
    let mut row = vec![[0; 4]; width];
    for _ in 0..height {
        let (header, rest) = src.split_at_checked(4).ok_or_else(invalid)?;
        if header[..2] != [2, 2] || header[2] >= 128 {
            // The four bytes already read are the first flat pixel.
            return Ok((width, height, flat(src, count)?));
        }
        if usize::from(u16::from_be_bytes([header[2], header[3]])) != width {
            return Err(invalid());
        }
        src = rest;
        for channel in 0..4 {
            let mut remaining = row.as_mut_slice();
            while !remaining.is_empty() {
                let (&code, rest) = src.split_first().ok_or_else(invalid)?;
                let (n, repeat) = rgbe::packet(code, remaining.len()).ok_or_else(invalid)?;
                let (values, tail) = rest
                    .split_at_checked(if repeat { 1 } else { n })
                    .ok_or_else(invalid)?;
                src = tail;
                let (dst, next) = remaining.split_at_mut(n);
                for (i, p) in dst.iter_mut().enumerate() {
                    p[channel] = values[if repeat { 0 } else { i }];
                }
                remaining = next;
            }
        }
        pixels.extend(row.iter().copied().map(pixel));
    }
    Ok((width, height, pixels))
}

#[test]
fn reject_incomplete_or_invalid_rgbe_data() {
    let header = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 8\n";
    for data in [
        &[2, 2, 0, 7][..],                           // mismatched scanline width
        &[2, 2, 0, 8, 0],                            // empty literal
        &[2, 2, 0, 8, 137, 4],                       // oversized repeat
        &[2, 2, 0, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9], // oversized literal
        &[2, 2, 0, 8, 136],                          // missing value
        &[2, 2, 0, 8, 8, 1, 2, 3],                   // truncated literal
        &[2, 2, 0, 8, 136, 255, 136, 255, 136, 255], // missing exponent channel
        &[128, 0, 0, 128],                           // incomplete flat data
    ] {
        assert!(decode(&[header.as_slice(), data].concat()).is_err());
    }
    for layout in ["+Y 1 +X 8", "-Y 1 -X 8", "-Y 0 +X 8", "-Y 50000 +X 50000"] {
        let src = format!("#?RGBE\nFORMAT=32-bit_rle_rgbe\n\n{layout}\n");
        assert!(decode(src.as_bytes()).is_err());
    }
}
