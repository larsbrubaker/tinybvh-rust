//! DEFLATE blocks inside the PNG zlib stream. PNG determines the exact
//! decompressed length, including one filter byte per scanline.
use super::{backref, invalid};
use std::io;

struct Bits<'a> {
    bytes: &'a [u8],
    shift: usize,
}
impl Bits<'_> {
    // The zlib trailer supplies the lookahead past the final code.
    fn peek(&self) -> io::Result<usize> {
        let b = self.bytes.get(..3).ok_or_else(invalid)?;
        Ok((u32::from_le_bytes([b[0], b[1], b[2], 0]) >> self.shift) as usize)
    }
    fn advance(&mut self, n: usize) {
        self.shift += n;
        self.bytes = &self.bytes[self.shift / 8..];
        self.shift %= 8;
    }
    fn read(&mut self, n: usize) -> io::Result<usize> {
        debug_assert!(n <= 16);
        let value = self.peek()? & ((1 << n) - 1);
        self.advance(n);
        Ok(value)
    }
}

// The wire encodes Huffman codes most-significant bit first within the
// little-endian bitstream. Reverse each canonical code once at construction.
struct Tree {
    mask: usize,
    entries: Vec<u16>,
}
impl Tree {
    fn build(lengths: &[u8]) -> io::Result<Self> {
        let max = lengths.iter().copied().max().unwrap_or(0);
        if max > 15 {
            return Err(invalid());
        }
        let mut entries = vec![0; 1 << max];
        let mut code = 0u16;
        for len in 1..=max {
            code <<= 1;
            for (symbol, &size) in lengths.iter().enumerate() {
                if size != len {
                    continue;
                }
                if code >= 1 << len {
                    return Err(invalid());
                }
                let first = (code.reverse_bits() >> (16 - len)) as usize;
                let value = ((symbol as u16) << 4) | u16::from(len);
                for i in (first..entries.len()).step_by(1 << len) {
                    entries[i] = value;
                }
                code += 1;
            }
        }
        Ok(Self {
            mask: entries.len() - 1,
            entries,
        })
    }
    fn decode(&self, bits: &mut Bits<'_>) -> io::Result<usize> {
        let e = self.entries[bits.peek()? & self.mask];
        if e == 0 {
            return Err(invalid());
        }
        bits.advance(usize::from(e & 15));
        Ok(usize::from(e >> 4))
    }
}

fn dynamic(bits: &mut Bits<'_>) -> io::Result<(Tree, Tree)> {
    let lit = 257 + bits.read(5)?;
    let dist = 1 + bits.read(5)?;
    let count = 4 + bits.read(4)?;
    let order = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];
    let mut lengths = [0; 19];
    for &i in &order[..count] {
        lengths[i] = bits.read(3)? as u8;
    }
    let codes = Tree::build(&lengths)?;
    let mut sizes = Vec::with_capacity(lit + dist);
    while sizes.len() < lit + dist {
        let (value, n) = match codes.decode(bits)? {
            16 => (*sizes.last().ok_or_else(invalid)?, 3 + bits.read(2)?),
            17 => (0, 3 + bits.read(3)?),
            18 => (0, 11 + bits.read(7)?),
            n => (n as u8, 1),
        };
        if sizes.len() + n > lit + dist {
            return Err(invalid());
        }
        sizes.resize(sizes.len() + n, value);
    }
    if sizes[256] == 0 {
        return Err(invalid());
    }
    Ok((Tree::build(&sizes[..lit])?, Tree::build(&sizes[lit..])?))
}

fn fixed() -> io::Result<(Tree, Tree)> {
    let mut lengths = [8; 288];
    lengths[144..256].fill(9);
    lengths[256..280].fill(7);
    Ok((Tree::build(&lengths)?, Tree::build(&[5; 32])?))
}

fn compressed(
    bits: &mut Bits<'_>,
    (lit, dist): &(Tree, Tree),
    out: &mut Vec<u8>,
    limit: usize,
) -> io::Result<()> {
    const LENGTH: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const DIST: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    loop {
        match lit.decode(bits)? {
            256 => return Ok(()),
            c @ 0..=255 if out.len() < limit => out.push(c as u8),
            c @ 257..=285 => {
                let i = c - 257;
                let extra = if i == 28 {
                    0
                } else {
                    (i / 4).saturating_sub(1)
                };
                let length = LENGTH[i] + bits.read(extra)?;
                let j = dist.decode(bits)?;
                let distance =
                    DIST.get(j).ok_or_else(invalid)? + bits.read((j / 2).saturating_sub(1))?;
                let first =
                    backref::start(out.len(), distance, length, limit).ok_or_else(invalid)?;
                for i in first..first + length {
                    out.push(out[i]);
                }
            }
            _ => return Err(invalid()),
        }
    }
}

pub(super) fn decompress(data: &[u8], expected: usize) -> io::Result<Vec<u8>> {
    let (header, bytes) = data.split_at_checked(2).ok_or_else(invalid)?;
    if header[0] & 15 != 8
        || header[0] >> 4 > 7
        || header[1] & 32 != 0
        || !u16::from_be_bytes([header[0], header[1]]).is_multiple_of(31)
    {
        return Err(invalid());
    }
    let mut bits = Bits { bytes, shift: 0 };
    let mut out = Vec::with_capacity(expected.min(65536));
    let mut defaults = None;
    loop {
        let last = bits.read(1)?;
        match bits.read(2)? {
            0 => {
                if bits.shift != 0 {
                    bits.advance(8 - bits.shift);
                }
                let n = bits.read(16)?;
                if n + bits.read(16)? != 65535 || n > expected - out.len() {
                    return Err(invalid());
                }
                let (block, rest) = bits.bytes.split_at_checked(n).ok_or_else(invalid)?;
                out.extend_from_slice(block);
                bits.bytes = rest;
            }
            1 => {
                if defaults.is_none() {
                    defaults = Some(fixed()?);
                }
                compressed(&mut bits, defaults.as_ref().unwrap(), &mut out, expected)?;
            }
            2 => {
                let trees = dynamic(&mut bits)?;
                compressed(&mut bits, &trees, &mut out, expected)?;
            }
            _ => return Err(invalid()),
        }
        if last != 0 {
            break;
        }
    }
    if bits.shift != 0 {
        bits.advance(8 - bits.shift);
    }
    if out.len() != expected || bits.bytes.len() < 4 {
        return Err(invalid());
    }
    Ok(out)
}

#[test]
fn stored_and_fixed_overlapping_copies() {
    let expected = b"abcabcabcabcabcabcabcabc!";
    for data in [
        &b"\x78\x01\x01\x19\0\xe6\xffabcabcabcabcabcabcabcabc!\x7c\x32\x09\x52"[..],
        &b"\x78\x01\x4b\x4c\x4a\x4e\xc4\x86\x14\x01\x7c\x32\x09\x52"[..],
    ] {
        assert_eq!(decompress(data, expected.len()).unwrap(), expected);
        assert!(decompress(data, expected.len() - 1).is_err());
        for i in 0..data.len() {
            assert!(decompress(&data[..i], expected.len()).is_err());
        }
    }
}
