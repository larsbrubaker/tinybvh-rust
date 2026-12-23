//! PNG scanline and Adam7 decoding for TinyScene's eight-bit BGRA textures.
use super::{inflate, invalid};
use std::io;

const ADAM7: &[[usize; 4]] = &[
    [0, 0, 8, 8],
    [4, 0, 8, 8],
    [0, 4, 4, 8],
    [2, 0, 4, 4],
    [0, 2, 2, 4],
    [1, 0, 2, 2],
    [0, 1, 1, 2],
];

fn be32(data: &[u8]) -> usize {
    u32::from_be_bytes(data[..4].try_into().unwrap()) as usize
}

// Like the pin, skip each trailing CRC.
fn chunk<'a>(bytes: &mut &'a [u8]) -> io::Result<(&'a [u8], &'a [u8])> {
    let (head, rest) = bytes.split_at_checked(8).ok_or_else(invalid)?;
    let (data, rest) = rest.split_at_checked(be32(head)).ok_or_else(invalid)?;
    *bytes = rest.get(4..).ok_or_else(invalid)?;
    Ok((&head[4..], data))
}

struct Header {
    width: usize,
    height: usize,
    channels: usize,
    depth: usize,
    color: u8,
    passes: &'static [[usize; 4]],
    palette: Vec<[u8; 4]>,
    key: Option<[u16; 3]>,
}

impl Header {
    fn parse(data: &[u8]) -> io::Result<Self> {
        if data.len() != 13 || data[10..12] != [0, 0] || data[12] > 1 {
            return Err(invalid());
        }
        let width = be32(data);
        let height = be32(&data[4..]);
        let depth = usize::from(data[8]);
        let color = data[9];
        let channels = match (color, depth) {
            (0, 1 | 2 | 4 | 8 | 16) | (3, 1 | 2 | 4 | 8) => 1,
            (2, 8 | 16) => 3,
            (4, 8 | 16) => 2,
            (6, 8 | 16) => 4,
            _ => return Err(invalid()),
        };
        if width == 0
            || height == 0
            || width > 1 << 24
            || height > 1 << 24
            || width.checked_mul(height).ok_or_else(invalid)? > (1 << 30) / 4
        {
            return Err(invalid());
        }
        Ok(Self {
            width,
            height,
            depth,
            color,
            channels,
            passes: if data[12] == 1 {
                ADAM7
            } else {
                &[[0, 0, 1, 1]]
            },
            palette: Vec::new(),
            key: None,
        })
    }

    fn transparency(&mut self, data: &[u8]) -> io::Result<()> {
        match self.color {
            3 if !data.is_empty() && data.len() <= self.palette.len() => {
                for (pixel, &a) in self.palette.iter_mut().zip(data) {
                    pixel[3] = a;
                }
            }
            0 | 2 if data.len() == self.channels * 2 => {
                let mut key = [0; 3];
                for (sample, pair) in key.iter_mut().zip(data.as_chunks::<2>().0) {
                    *sample = u16::from_be_bytes([pair[0], pair[1]]);
                }
                self.key = Some(key);
            }
            _ => return Err(invalid()),
        }
        Ok(())
    }

    fn pixel(&self, row: &[u8], x: usize) -> io::Result<[u8; 4]> {
        let mut values = [0u16; 4];
        let samples = &mut values[..self.channels];
        match self.depth {
            16 => {
                let offset = x * self.channels * 2;
                for (s, pair) in samples.iter_mut().zip(row[offset..].as_chunks::<2>().0) {
                    *s = u16::from_be_bytes([pair[0], pair[1]]);
                }
            }
            8 => {
                for (s, &v) in samples.iter_mut().zip(&row[x * self.channels..]) {
                    *s = u16::from(v);
                }
            }
            bits => {
                let bit = x * bits;
                let shift = 8 - bits - bit % 8;
                values[0] = u16::from((row[bit / 8] >> shift) & ((1 << bits) - 1));
            }
        }
        if self.color == 3 {
            return self
                .palette
                .get(usize::from(values[0]))
                .copied()
                .ok_or_else(invalid);
        }
        // Match tRNS before discarding the low byte of 16-bit samples.
        let transparent = self.key.is_some_and(|key| values[..3] == key);
        let [r, g, b, a] = values.map(|s| match self.depth {
            16 => (s >> 8) as u8,
            8 => s as u8,
            bits => (s * (255 / ((1 << bits) - 1))) as u8,
        });
        let alpha = if transparent { 0 } else { 255 };
        Ok(match self.color {
            0 => [r, r, r, alpha],
            2 => [b, g, r, alpha],
            4 => [r, r, r, g],
            _ => [b, g, r, a],
        })
    }

    fn row_bytes(&self, x: usize, dx: usize) -> usize {
        let columns = self.width.saturating_sub(x).div_ceil(dx);
        (columns * self.channels * self.depth).div_ceil(8)
    }

    fn pixels(&self, data: &[u8]) -> io::Result<Vec<[u8; 4]>> {
        let mut expected = 0usize;
        for &[x, y, dx, dy] in self.passes {
            if x >= self.width || y >= self.height {
                continue;
            }
            let rows = (self.height - y).div_ceil(dy);
            let size = (1 + self.row_bytes(x, dx))
                .checked_mul(rows)
                .ok_or_else(invalid)?;
            expected = expected.checked_add(size).ok_or_else(invalid)?;
        }
        let mut raw = inflate::decompress(data, expected)?;
        if raw.len() != expected {
            return Err(invalid());
        }
        let mut output = vec![[0; 4]; self.width * self.height];
        let stride = (self.channels * self.depth).div_ceil(8);
        let mut remaining = raw.as_mut_slice();
        for &[x, y, dx, dy] in self.passes {
            if x >= self.width || y >= self.height {
                continue;
            }
            let bytes = self.row_bytes(x, dx);
            let mut previous: &[u8] = &[];
            for py in (y..self.height).step_by(dy) {
                let (scan, rest) = remaining.split_at_mut(bytes + 1);
                remaining = rest;
                let (&mut filter, row) = scan.split_first_mut().unwrap();
                unfilter(filter, row, previous, stride)?;
                for (col, px) in (x..self.width).step_by(dx).enumerate() {
                    output[py * self.width + px] = self.pixel(row, col)?;
                }
                previous = row;
            }
        }
        Ok(output)
    }
}

fn unfilter(filter: u8, row: &mut [u8], prev: &[u8], stride: usize) -> io::Result<()> {
    if filter == 0 {
        return Ok(());
    }
    for i in 0..row.len() {
        let a = if i >= stride { row[i - stride] } else { 0 };
        let b = prev.get(i).copied().unwrap_or(0);
        let predictor = match filter {
            1 => a,
            2 => b,
            3 => ((u16::from(a) + u16::from(b)) >> 1) as u8,
            4 => {
                let c = if i >= stride {
                    prev.get(i - stride).copied().unwrap_or(0)
                } else {
                    0
                };
                let threshold = 3 * i16::from(c) - i16::from(a) - i16::from(b);
                if threshold <= i16::from(a.min(b)) {
                    a.max(b)
                } else if threshold >= i16::from(a.max(b)) {
                    a.min(b)
                } else {
                    c
                }
            }
            _ => return Err(invalid()),
        };
        row[i] = row[i].wrapping_add(predictor);
    }
    Ok(())
}

pub(super) fn decode(bytes: &[u8]) -> io::Result<super::texture::Image> {
    let mut parts = bytes
        .strip_prefix(b"\x89PNG\r\n\x1a\n")
        .ok_or_else(invalid)?;
    let (kind, header) = chunk(&mut parts)?;
    if kind != b"IHDR" {
        return Err(invalid());
    }
    let mut image = Header::parse(header)?;
    let mut data = Vec::new();
    let mut channels = if image.color == 3 { 3 } else { image.channels };
    loop {
        let (kind, body) = chunk(&mut parts)?;
        match kind {
            b"PLTE"
                if data.is_empty()
                    && !body.is_empty()
                    && body.len() <= 768
                    && body.len().is_multiple_of(3) =>
            {
                image.palette = body
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|c| [c[2], c[1], c[0], 255])
                    .collect();
            }
            b"tRNS" if data.is_empty() => {
                image.transparency(body)?;
                channels = if image.color == 0 { 2 } else { 4 };
            }
            b"IDAT" => data.extend_from_slice(body),
            b"IEND" if body.is_empty() && !data.is_empty() => break,
            b"tRNS" => return Err(invalid()),
            _ if kind[0] & 32 != 0 => continue,
            _ => return Err(invalid()),
        }
    }
    Ok(super::texture::Image {
        width: image.width,
        height: image.height,
        channels,
        pixels: image.pixels(&data)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bad_chunks_filters_and_palette_indices() {
        for input in [b"".as_slice(), b"\x89PNG\r\n\x1a\n\xff\xff\xff\xffIHDR"] {
            assert!(decode(input).is_err());
        }
        assert!(unfilter(5, &mut [1], &[], 1).is_err());
        let mut image = Header::parse(&[0, 0, 0, 1, 0, 0, 0, 1, 2, 3, 0, 0, 1]).unwrap();
        image.palette.push([1, 2, 3, 255]);
        assert!(image.transparency(&[0, 0]).is_err());
        image.transparency(&[42]).unwrap();
        assert_eq!(image.pixel(&[0], 0).unwrap(), [1, 2, 3, 42]);
        assert!(image.pixel(&[0xc0], 0).is_err());
    }

    #[test]
    fn transparency_precedes_reduction_to_bytes() {
        let mut image = Header::parse(&[0, 0, 0, 2, 0, 0, 0, 1, 16, 0, 0, 0, 0]).unwrap();
        image.transparency(&[17, 4]).unwrap();
        let row = [17, 4, 17, 5];
        assert_eq!(image.pixel(&row, 0).unwrap(), [17, 17, 17, 0]);
        assert_eq!(image.pixel(&row, 1).unwrap(), [17, 17, 17, 255]);
    }
}
