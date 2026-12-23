//! Sequential Huffman JPEG for the TinyScene sky and material paths.
//! See stbi__jpeg_decode_block and stbi__parse_entropy_coded_data in the pin.
use super::{invalid, jpeg_math};
use std::io::{self, Result};

#[rustfmt::skip]
const ZIG: [usize;64] = [
    0,  1,  8, 16,  9,  2,  3, 10,
   17, 24, 32, 25, 18, 11,  4,  5,
   12, 19, 26, 33, 40, 48, 41, 34,
   27, 20, 13,  6,  7, 14, 21, 28,
   35, 42, 49, 56, 57, 50, 43, 36,
   29, 22, 15, 23, 30, 37, 44, 51,
   58, 59, 52, 45, 38, 31, 39, 46,
   53, 60, 61, 54, 47, 55, 62, 63,
];

fn take<'a>(input: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (slice, rest) = input.split_at_checked(n).ok_or_else(invalid)?;
    *input = rest;
    Ok(slice)
}
fn byte(input: &mut &[u8]) -> Result<u8> {
    Ok(take(input, 1)?[0])
}
fn word(input: &mut &[u8]) -> Result<u16> {
    let b = take(input, 2)?;
    Ok(u16::from_be_bytes([b[0], b[1]]))
}
fn marker(input: &mut &[u8]) -> Result<u8> {
    if byte(input)? != 255 {
        return Err(invalid());
    }
    loop {
        let b = byte(input)?;
        if b != 255 {
            return Ok(b);
        }
    }
}

struct Bits<'a> {
    data: &'a [u8],
    value: u32,
    count: u8,
}
impl Bits<'_> {
    // Stop before a marker. A short final code can still be valid.
    fn fill(&mut self) {
        while self.count <= 24 {
            let Some((&next, mut rest)) = self.data.split_first() else {
                break;
            };
            if next == 255 {
                let Some(after) = rest.strip_prefix(&[0]) else {
                    break;
                };
                rest = after;
            }
            self.data = rest;
            self.value = self.value << 8 | u32::from(next);
            self.count += 8;
        }
    }
    fn read(&mut self, n: u8) -> Result<u32> {
        if self.count < n {
            self.fill();
        }
        self.count = self.count.checked_sub(n).ok_or_else(invalid)?;
        Ok((self.value >> self.count) & ((1 << n) - 1))
    }
    fn signed(&mut self, n: u8) -> Result<i32> {
        if n == 0 {
            return Ok(0);
        }
        let v = self.read(n)? as i32;
        Ok(if v < 1 << (n - 1) {
            v + 1 - (1 << n)
        } else {
            v
        })
    }
}

struct Huffman {
    quick: [(u8, u8); 256],
    end: [u32; 16],
    base: [u32; 16],
    values: Vec<u8>,
}
impl Huffman {
    fn parse(input: &mut &[u8]) -> Result<Self> {
        let counts = take(input, 16)?;
        let n = counts.iter().map(|&c| usize::from(c)).sum();
        if n == 0 || n > 256 {
            return Err(invalid());
        }
        let mut table = Self {
            quick: [(0, 0); 256],
            end: [0; 16],
            base: [0; 16],
            values: take(input, n)?.to_vec(),
        };
        let mut code = 0;
        let mut index = 0;
        for (i, &count) in counts.iter().enumerate() {
            code *= 2;
            table.base[i] = code - index;
            let stop = code + u32::from(count);
            if stop >= 2 << i {
                return Err(invalid());
            }
            table.end[i] = stop;
            if i < 8 {
                for j in 0..u32::from(count) {
                    let start = ((code + j) as usize) << (7 - i);
                    table.quick[start..start + (1 << (7 - i))]
                        .fill((table.values[(index + j) as usize], (i + 1) as u8));
                }
            }
            index += u32::from(count);
            code = stop;
        }
        Ok(table)
    }
    fn symbol(&self, bits: &mut Bits<'_>) -> Result<u8> {
        if bits.count < 8 {
            bits.fill();
        }
        if bits.count >= 8 {
            let (value, len) = self.quick[(bits.value >> (bits.count - 8)) as u8 as usize];
            if len != 0 {
                bits.count -= len;
                return Ok(value);
            }
        }
        let mut code = 0;
        for i in 0..16 {
            code = (code << 1) | bits.read(1)?;
            if code < self.end[i] {
                return Ok(self.values[(code - self.base[i]) as usize]);
            }
        }
        Err(invalid())
    }
}

#[derive(Default)]
struct Tables {
    quant: [Option<[u16; 64]>; 4],
    huff: [[Option<Huffman>; 4]; 2],
    interval: usize,
}
struct Block<'a> {
    quant: &'a [u16; 64],
    dc: &'a Huffman,
    ac: &'a Huffman,
    prediction: i32,
}
impl Block<'_> {
    fn decode(&mut self, bits: &mut Bits<'_>) -> Result<[u8; 64]> {
        let mut data = [0i16; 64];
        let d = self.dc.symbol(bits)?;
        if d > 11 {
            return Err(invalid());
        }
        self.prediction += bits.signed(d)?;
        data[0] = i16::try_from(i64::from(self.prediction) * i64::from(self.quant[0]))
            .map_err(|_| invalid())?;
        let mut k = 1;
        while k < 64 {
            let symbol = self.ac.symbol(bits)?;
            if symbol == 0 {
                break;
            }
            if symbol == 0xf0 {
                k += 16;
                if k > 64 {
                    return Err(invalid());
                }
                continue;
            }
            let size = symbol & 15;
            if !(1..=10).contains(&size) {
                return Err(invalid());
            }
            k += usize::from(symbol >> 4);
            let i = *ZIG.get(k).ok_or_else(invalid)?;
            data[i] = (bits.signed(size)? * i32::from(self.quant[i])) as i16;
            k += 1;
        }
        Ok(jpeg_math::idct(data))
    }
}

struct Plane {
    id: u8,
    h: usize,
    v: usize,
    q: usize,
    stride: usize,
    samples: Vec<u8>,
    done: bool,
}
struct Frame {
    width: usize,
    height: usize,
    hmax: usize,
    vmax: usize,
    planes: Vec<Plane>,
}
impl Frame {
    fn parse(mut header: &[u8], remaining: usize) -> Result<Self> {
        if byte(&mut header)? != 8 {
            return Err(invalid());
        }
        let height = usize::from(word(&mut header)?);
        let width = usize::from(word(&mut header)?);
        let count = byte(&mut header)?;
        if !matches!(count, 1 | 3)
            || width == 0
            || height == 0
            || width * height > i32::MAX as usize / 4
        {
            return Err(invalid());
        }
        let mut planes = Vec::<Plane>::new();
        let (mut hmax, mut vmax) = (1, 1);
        for _ in 0..count {
            let id = byte(&mut header)?;
            let factors = byte(&mut header)?;
            let h = usize::from(factors >> 4);
            let v = usize::from(factors & 15);
            let q = usize::from(byte(&mut header)?);
            if !(1..=4).contains(&h)
                || !(1..=4).contains(&v)
                || q >= 4
                || planes.iter().any(|p| p.id == id)
            {
                return Err(invalid());
            }
            hmax = hmax.max(h);
            vmax = vmax.max(v);
            planes.push(Plane {
                id,
                h,
                v,
                q,
                stride: 0,
                samples: Vec::new(),
                done: false,
            });
        }
        if !header.is_empty() {
            return Err(invalid());
        }
        // Every sequential 8x8 block needs at least two entropy bits.
        let mut budget = remaining.saturating_mul(4);
        for p in &mut planes {
            if hmax % p.h != 0 || vmax % p.v != 0 {
                return Err(invalid());
            }
            let blocks = width.div_ceil(8 * hmax / p.h) * height.div_ceil(8 * vmax / p.v);
            budget = budget.checked_sub(blocks).ok_or_else(invalid)?;
            p.stride = width.div_ceil(8 * hmax) * 8 * p.h;
            let rows = height.div_ceil(8 * vmax) * 8 * p.v;
            p.samples = vec![0; rows * p.stride];
        }
        Ok(Self {
            width,
            height,
            hmax,
            vmax,
            planes,
        })
    }

    fn scan(&mut self, mut header: &[u8], input: &mut &[u8], tables: &Tables) -> Result<()> {
        let n = usize::from(byte(&mut header)?);
        if n == 0 || n > self.planes.len() {
            return Err(invalid());
        }
        let mut order = Vec::new();
        let mut cols = self.width.div_ceil(8 * self.hmax);
        let mut rows = self.height.div_ceil(8 * self.vmax);
        for _ in 0..n {
            let id = byte(&mut header)?;
            let i = self
                .planes
                .iter()
                .position(|p| p.id == id && !p.done)
                .ok_or_else(invalid)?;
            let p = &mut self.planes[i];
            p.done = true;
            let sel = byte(&mut header)?;
            let dc = tables.huff[0]
                .get(usize::from(sel >> 4))
                .and_then(Option::as_ref)
                .ok_or_else(invalid)?;
            let ac = tables.huff[1]
                .get(usize::from(sel & 15))
                .and_then(Option::as_ref)
                .ok_or_else(invalid)?;
            let quant = tables.quant[p.q].as_ref().ok_or_else(invalid)?;
            order.push((
                i,
                Block {
                    quant,
                    dc,
                    ac,
                    prediction: 0,
                },
            ));
            // A non-interleaved scan uses one block per MCU.
            if n == 1 {
                cols = self.width.div_ceil(8 * self.hmax / p.h);
                rows = self.height.div_ceil(8 * self.vmax / p.v);
            }
        }
        if header != [0, 63, 0] {
            return Err(invalid());
        }
        let mut bits = Bits {
            data: input,
            value: 0,
            count: 0,
        };
        let mut rst = 0;
        for my in 0..rows {
            for mx in 0..cols {
                let m = my * cols + mx;
                if tables.interval != 0 && m != 0 && m.is_multiple_of(tables.interval) {
                    if bits.count > 7 || marker(&mut bits.data)? != 0xd0 + rst {
                        return Err(invalid());
                    }
                    rst = (rst + 1) & 7;
                    bits.count = 0;
                    for (_, block) in &mut order {
                        block.prediction = 0;
                    }
                }
                for (i, block) in &mut order {
                    let p = &mut self.planes[*i];
                    let (w, h) = if n == 1 { (1, 1) } else { (p.h, p.v) };
                    for y in 0..h {
                        for x in 0..w {
                            let start = 8 * ((my * h + y) * p.stride + mx * w + x);
                            let values = block.decode(&mut bits)?;
                            for (j, row) in values.as_chunks::<8>().0.iter().enumerate() {
                                let a = start + j * p.stride;
                                p.samples[a..a + 8].copy_from_slice(row);
                            }
                        }
                    }
                }
            }
        }
        if bits.count > 7 {
            return Err(invalid());
        }
        *input = bits.data;
        Ok(())
    }
}

pub(super) fn decode(mut bytes: &[u8]) -> Result<super::texture::Image> {
    if marker(&mut bytes)? != 0xd8 {
        return Err(invalid());
    }
    let mut tables = Tables::default();
    let mut frame = None::<Frame>;
    let mut jfif = false;
    let mut adobe_rgb = false;
    loop {
        let tag = marker(&mut bytes)?;
        if tag == 0xd9 {
            break;
        }
        let n = usize::from(word(&mut bytes)?)
            .checked_sub(2)
            .ok_or_else(invalid)?;
        let mut data = take(&mut bytes, n)?;
        match tag {
            0xc0 | 0xc1 if frame.is_none() => frame = Some(Frame::parse(data, bytes.len())?),
            0xdd if n == 2 => tables.interval = usize::from(word(&mut data)?),
            0xc4 => {
                while !data.is_empty() {
                    let key = byte(&mut data)?;
                    let table = tables
                        .huff
                        .get_mut(usize::from(key >> 4))
                        .and_then(|t| t.get_mut(usize::from(key & 15)))
                        .ok_or_else(invalid)?;
                    *table = Some(Huffman::parse(&mut data)?);
                }
            }
            0xdb => {
                while !data.is_empty() {
                    let key = byte(&mut data)?;
                    if key >> 4 > 1 || key & 15 > 3 {
                        return Err(invalid());
                    }
                    let mut q = [0u16; 64];
                    for i in ZIG {
                        q[i] = if key < 16 {
                            u16::from(byte(&mut data)?)
                        } else {
                            word(&mut data)?
                        };
                        if q[i] == 0 {
                            return Err(invalid());
                        }
                    }
                    tables.quant[usize::from(key & 15)] = Some(q);
                }
            }
            0xda => frame
                .as_mut()
                .ok_or_else(invalid)?
                .scan(data, &mut bytes, &tables)?,
            0xe0 => jfif |= data.starts_with(b"JFIF\0"),
            0xee => adobe_rgb = data.starts_with(b"Adobe\0") && data.get(11) == Some(&0),
            0xe1..=0xed | 0xef | 0xfe => {}
            0xc2 => {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "progressive JPEG",
                ))
            }
            _ => return Err(invalid()),
        }
    }
    let f = frame.ok_or_else(invalid)?;
    if f.planes.iter().any(|p| !p.done) {
        return Err(invalid());
    }
    let planes: Vec<_> = f
        .planes
        .iter()
        .map(|p| (p.samples.as_slice(), p.stride, f.hmax / p.h, f.vmax / p.v))
        .collect();
    let pixels = if planes.len() == 3
        && (f.planes.iter().map(|p| p.id).eq(*b"RGB") || (adobe_rgb && !jfif))
    {
        if planes.iter().any(|p| p.2 != 1 || p.3 != 1) {
            return Err(invalid());
        }
        let mut result = Vec::with_capacity(f.width * f.height);
        for y in 0..f.height {
            for x in 0..f.width {
                let channel = |i: usize| planes[i].0[y * planes[i].1 + x];
                result.push([channel(2), channel(1), channel(0), 255]);
            }
        }
        result
    } else {
        jpeg_math::convert(f.width, f.height, &planes)
    };
    Ok(super::texture::Image {
        width: f.width,
        height: f.height,
        channels: planes.len(),
        pixels,
    })
}

#[test]
fn grayscale_restart_resets_dc_and_requires_complete_scan() {
    // Two single-block intervals. Each block has a DC difference of +8
    // and no AC coefficients. Both should produce the same brightness.
    let mut bytes = vec![0xff, 0xd8, 0xff, 0xdb, 0, 67, 0];
    bytes.extend([1; 64]);
    bytes.extend([0xff, 0xc0, 0, 11, 8, 0, 8, 0, 13, 1, 1, 0x11, 0]);
    bytes.extend([0xff, 0xc4, 0, 38]);
    for (table, symbol) in [(0, 4), (0x10, 0)] {
        bytes.extend([table, 1]);
        bytes.extend([0; 15]);
        bytes.push(symbol);
    }
    bytes.extend([0xff, 0xdd, 0, 4, 0, 1]);
    bytes.extend([0xff, 0xda, 0, 8, 1, 1, 0, 0, 63, 0]);
    bytes.extend([0x43, 0xff, 0xd0, 0x43, 0xff, 0xd9]);
    let super::texture::Image {
        width: w,
        height: h,
        pixels: p,
        ..
    } = decode(&bytes).unwrap();
    assert_eq!((w, h), (13, 8));
    assert_eq!(p, [[129, 129, 129, 255]; 13 * 8]);
    for n in 0..bytes.len() {
        assert!(decode(&bytes[..n]).is_err());
    }
    let rst = bytes.len() - 4;
    bytes[rst] = 0xd2;
    assert!(decode(&bytes).is_err());
}
