//! TinyScene LDR textures. Fresh loads leave Texture::mods zero even when
//! the caller requested FLIPPED or LINEARIZED. The packed ARGB words expose
//! blue first to GetShadingData on little-endian hosts.
use super::{invalid, math::norm};
use std::{
    fs,
    io::{self, Write},
    path::Path,
};

const CACHE_VERSION: u32 = 0x10001001;

pub(super) struct Image {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub pixels: Vec<[u8; 4]>,
}

pub(super) fn decode_image(bytes: &[u8]) -> io::Result<Image> {
    if bytes.starts_with(&[0xff, 0xd8]) {
        super::jpeg::decode(bytes)
    } else {
        super::png::decode(bytes)
    }
}

pub struct Texture {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<[u8; 4]>,
}

fn area(w: usize, h: usize) -> io::Result<usize> {
    w.checked_mul(h)
        .filter(|&n| n > 0 && n <= i32::MAX as usize / 4)
        .ok_or_else(invalid)
}

fn word(bytes: &[u8], at: usize) -> usize {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize
}

fn short(bytes: &[u8], at: usize) -> usize {
    u16::from_le_bytes([bytes[at], bytes[at + 1]]) as usize
}

impl Texture {
    pub fn load(path: &Path, cache_textures: bool) -> io::Result<Self> {
        let eligible = (5..1000).contains(&path.as_os_str().len())
            && path.extension().is_some_and(|e| e.len() == 3);
        if eligible {
            if let Ok(bytes) = fs::read(path.with_extension("bin")) {
                if bytes.len() >= 28
                    && word(&bytes, 0) == CACHE_VERSION as usize
                    && word(&bytes, 12) == 1
                {
                    let width = word(&bytes, 4);
                    let height = word(&bytes, 8);
                    area(width, height)?;
                    let count = super::texel::mip_pixels(width, height).ok_or_else(invalid)?;
                    let pixels = bytes[28..]
                        .as_chunks::<4>()
                        .0
                        .get(..count)
                        .ok_or_else(invalid)?
                        .to_vec();
                    return Ok(Self {
                        width,
                        height,
                        pixels,
                    });
                }
            }
        }
        let image = Self::decode(&fs::read(path)?)?;
        if eligible && cache_textures {
            // Preserve unrelated .bin files, including glTF geometry.
            match fs::File::create_new(path.with_extension("bin")) {
                Ok(mut file) => image.write_cache(&mut file)?,
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {}
                Err(err) => return Err(err),
            }
        }
        Ok(image)
    }

    fn write_cache(&self, out: &mut impl Write) -> io::Result<()> {
        // Texture::Load writes the fresh LDR flags before normal mapping.
        // MIPlevels remains one even though five levels follow the header.
        for word in [
            CACHE_VERSION,
            self.width as u32,
            self.height as u32,
            1,
            0,
            4,
            1,
        ] {
            out.write_all(&word.to_le_bytes())?;
        }
        out.write_all(self.pixels.as_flattened())
    }

    pub fn decode(bytes: &[u8]) -> io::Result<Self> {
        let mut image = match bytes {
            [0xff, 0xd8, ..] | [0x89, b'P', b'N', b'G', ..] => {
                let Image {
                    width,
                    height,
                    pixels,
                    ..
                } = decode_image(bytes)?;
                Self {
                    width,
                    height,
                    pixels,
                }
            }
            [b'P', b'5' | b'6', ..] => Self::pnm(bytes)?,
            [b'B', b'M', ..] => Self::bmp(bytes)?,
            _ => Self::tga(bytes)?,
        };
        let (mut w, mut h, mut start) = (image.width, image.height, 0);
        for _ in 1..5 {
            let next = image.pixels.len();
            for y in 0..h / 2 {
                for x in 0..w / 2 {
                    let i = start + 2 * (x + y * w);
                    let block = [i, i + 1, i + w, i + w + 1].map(|j| image.pixels[j]);
                    let pixel = std::array::from_fn(|c| {
                        let channels = block.map(|p| p[c]);
                        if c == 3 {
                            channels.into_iter().min().unwrap()
                        } else {
                            (channels.into_iter().map(u16::from).sum::<u16>() >> 2) as u8
                        }
                    });
                    image.pixels.push(pixel);
                }
            }
            start = next;
            w >>= 1;
            h >>= 1;
        }
        Ok(image)
    }

    // TinyScene builds mips before converting the base level to normals.
    pub fn bump(&mut self, scale: f32) {
        let w = self.width;
        let base = &mut self.pixels[..w * self.height];
        let heights: Vec<_> = base.iter().map(|p| f32::from(p[0]) * (1. / 255.)).collect();
        for (i, pixel) in base.iter_mut().enumerate() {
            let left = if i % w > 0 { i - 1 } else { i };
            let right = if i % w + 1 < w { i + 1 } else { i };
            let below = if i + w < heights.len() { i + w } else { i };
            let above = if i >= w { i - w } else { i };
            let n = norm([
                (heights[left] - heights[right]) * scale,
                (heights[below] - heights[above]) * scale,
                1.,
            ]);
            // Unsuffixed constants in BumpToNormalMap promote to double.
            let [x, y, z] = n.map(|v| ((f64::from(v) * 0.5 + 0.5) * 255.).round() as u8);
            *pixel = [x, y, z, 255];
        }
    }

    fn pnm(bytes: &[u8]) -> io::Result<Self> {
        let mut data = &bytes[2..];
        let mut number = || -> io::Result<usize> {
            loop {
                data = data.trim_ascii_start();
                if !data.starts_with(b"#") {
                    break;
                }
                data = &data[data.iter().position(|c| *c == b'\n').ok_or_else(invalid)?..];
            }
            let end = data
                .iter()
                .position(u8::is_ascii_whitespace)
                .ok_or_else(invalid)?;
            let field = &data[..end];
            data = &data[end + 1..];
            std::str::from_utf8(field)
                .map_err(|_| invalid())?
                .parse()
                .map_err(|_| invalid())
        };
        let width = number()?;
        let height = number()?;
        let count = area(width, height)?;
        let step = match number()? {
            1..=255 => 1,
            256..=65535 => 2,
            _ => return Err(invalid()),
        };
        let stride = if bytes[1] == b'6' { 3 * step } else { step };
        let size = count.checked_mul(stride).ok_or_else(invalid)?;
        let pixels = data
            .get(..size)
            .ok_or_else(invalid)?
            .chunks_exact(stride)
            .map(|p| {
                // The pin takes the high byte of native u16 samples.
                let sample = |i: usize| p[(i + 1) * step - 1];
                if stride == step {
                    [sample(0), sample(0), sample(0), 255]
                } else {
                    [sample(2), sample(1), sample(0), 255]
                }
            })
            .collect();
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    fn bmp(bytes: &[u8]) -> io::Result<Self> {
        let h = bytes.get(..54).ok_or_else(invalid)?;
        if word(h, 14) != 40 || short(h, 26) != 1 || word(h, 30) != 0 || word(h, 10) < 54 {
            return Err(invalid());
        }
        let width = word(h, 18);
        let signed_height = word(h, 22) as i32;
        let height = signed_height.unsigned_abs() as usize;
        area(width, height)?;
        let stride = match short(h, 28) {
            24 => 3,
            32 => 4,
            _ => return Err(invalid()),
        };
        let row = (width * stride + 3) & !3;
        let size = row.checked_mul(height).ok_or_else(invalid)?;
        let data = bytes
            .get(word(h, 10)..)
            .and_then(|b| b.get(..size))
            .ok_or_else(invalid)?;
        let mut pixels: Vec<_> = data
            .chunks_exact(row)
            .flat_map(|r| r[..width * stride].chunks_exact(stride))
            .map(|p| [p[0], p[1], p[2], p.get(3).copied().unwrap_or(255)])
            .collect();
        if stride == 4 && pixels.iter().all(|p| p[3] == 0) {
            for p in &mut pixels {
                p[3] = 255;
            }
        }
        Ok(Self::orient(width, height, pixels, signed_height > 0))
    }

    fn orient(width: usize, height: usize, mut pixels: Vec<[u8; 4]>, bottom_up: bool) -> Self {
        if bottom_up {
            pixels.reverse();
            for row in pixels.chunks_exact_mut(width) {
                row.reverse();
            }
        }
        Self {
            width,
            height,
            pixels,
        }
    }

    fn tga(bytes: &[u8]) -> io::Result<Self> {
        let h = bytes.get(..18).ok_or_else(invalid)?;
        let width = short(h, 12);
        let height = short(h, 14);
        let count = area(width, height)?;
        let mut data = bytes.get(18 + h[0] as usize..).ok_or_else(invalid)?;
        if h[1] != 0
            || !matches!(
                (h[2], h[16]),
                (2 | 10, 15 | 16 | 24 | 32) | (3 | 11, 8 | 16)
            )
        {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "expected true-color or grayscale TGA, P5/P6 or uncompressed 24/32-bit BMP",
            ));
        }
        let stride = usize::from(h[16]).div_ceil(8);
        let mut pixels = Vec::new();
        while pixels.len() < count {
            let (repeat, n) = if h[2] >= 10 {
                let (&packet, rest) = data.split_first().ok_or_else(invalid)?;
                data = rest;
                (packet & 128 != 0, usize::from(packet & 127) + 1)
            } else {
                (false, count)
            };
            if n > count - pixels.len() {
                return Err(invalid());
            }
            let size = if repeat { stride } else { n * stride };
            let (packet, rest) = data.split_at_checked(size).ok_or_else(invalid)?;
            data = rest;
            for p in packet.chunks_exact(stride) {
                let pixel = match *p {
                    [y] => [y, y, y, 255],
                    [y, a] if h[2] == 3 || h[2] == 11 => [y, y, y, a],
                    [lo, hi] => {
                        let bits = u16::from_le_bytes([lo, hi]);
                        let channel = |shift: u32| (((bits >> shift) & 31) * 255 / 31) as u8;
                        [channel(0), channel(5), channel(10), 255]
                    }
                    [b, g, r] => [b, g, r, 255],
                    [b, g, r, a] => [b, g, r, a],
                    _ => return Err(invalid()),
                };
                if repeat {
                    pixels.resize(pixels.len() + n, pixel);
                } else {
                    pixels.push(pixel);
                }
            }
        }
        Ok(Self::orient(width, height, pixels, h[17] & 32 == 0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bottom_up_run_and_raw_packets_cross_rows() {
        let mut file = [0_u8; 18].to_vec();
        file[2] = 10;
        file[12] = 2;
        file[14] = 2;
        file[16] = 32;
        file.extend([0x82, 3, 6, 9, 12, 0, 7, 8, 9, 1]);
        let tex = Texture::decode(&file).unwrap();
        assert_eq!(
            tex.pixels,
            [
                [3, 6, 9, 12],
                [7, 8, 9, 1],
                [3, 6, 9, 12],
                [3, 6, 9, 12],
                [4, 6, 9, 1]
            ]
        );
        file.pop();
        assert!(Texture::decode(&file).is_err());
        file[18] = 0x84;
        assert!(Texture::decode(&file).is_err());
    }

    #[test]
    fn preserve_first_binary_pixel_and_ignore_odd_edge() {
        let mut tex = Texture::decode(b"P5\n# test\n3 2\n255\n\n\x20\xff\x03\x04\xff").unwrap();
        assert_eq!(tex.pixels[0], [10, 10, 10, 255]);
        assert_eq!(tex.pixels[6], [12, 12, 12, 255]);
        tex.bump(0.);
        assert_eq!(tex.pixels[0], [128, 128, 255, 255]);
        assert_eq!(tex.pixels[6], [12, 12, 12, 255]);
        let tex = Texture::decode(b"P6\n1 1\n255\n\x01\x02\x03").unwrap();
        assert_eq!(tex.pixels, [[3, 2, 1, 255]]);
    }

    #[test]
    fn bmp_bottom_up_padding() {
        let mut file = vec![0u8; 54];
        file[..2].copy_from_slice(b"BM");
        file[10] = 54;
        file[14] = 40;
        file[18] = 1;
        file[22] = 2;
        file[26] = 1;
        file[28] = 24;
        file.extend([1, 2, 3, 0, 4, 5, 6, 0]);
        assert_eq!(
            Texture::decode(&file).unwrap().pixels,
            [[4, 5, 6, 255], [1, 2, 3, 255]]
        );
    }
}
