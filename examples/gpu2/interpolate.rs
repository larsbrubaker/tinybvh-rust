// Evaluate a Q16 cubic and resolve near-boundary rounding terms.
pub fn interpolate<const SHIFT: u32>(
    table: &[u8],
    header_size: usize,
    (bin, t): (u32, u32),
) -> i32 {
    let mul = |c: i32, t: u32| ((i64::from(c) * i64::from(t)) >> SHIFT) as i32;
    let start = bin as usize * 32;
    let header = &table[start..start + 32];
    let word = |i: usize| i32::from_le_bytes(header[4 * i..4 * i + 4].try_into().unwrap());
    let q = word(3) + mul(word(4), t);
    let r = word(2) + mul(q, t);
    let y = word(1) + mul(r, t);
    let mut result = word(0) + (y >> 16);
    // Only values close to a rounding boundary can need a one-ulp term.
    let f = y & 65535;
    if f.min(65535 - f) < word(7) {
        let mut lo = word(5) as usize;
        let mut hi = word(6) as usize;
        while lo < hi {
            let mid = (lo + hi) / 2;
            let at = header_size + 2 * mid;
            let term = u16::from_le_bytes([table[at], table[at + 1]]);
            match u32::from(term >> 1).cmp(&t) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => {
                    result += if term & 1 == 0 { -1 } else { 1 };
                    break;
                }
            }
        }
    }
    result
}
