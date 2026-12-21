// Build a small software implementation of the Apple M5 native_rsqrt, native_recip and reduced sine primitives.
// Input is a device-wide sweep, independent of any mesh or ray corpus.
// rustc -O --edition 2021 tools/m5_rsqrt.rs -o target/m5-rsqrt
use std::io::{self, Read, Write};

const BINS: usize = 1 << 10;
const Q: f64 = 65536.0;

// Least squares cubic on t in [0,1). Fit deltas to keep the normal equations
// well scaled. All four coefficients are quantized to signed Q16.
fn cubic(words: &[u32]) -> [i32; 4] {
    let mut a = [[0.0; 5]; 4];
    for (i, &word) in words.iter().enumerate() {
        let t = i as f64 / words.len() as f64;
        let mut basis = [1., t, t * t, t * t * t, word as f64 - words[0] as f64];
        for row in &mut a {
            for (cell, v) in row.iter_mut().zip(&mut basis) {
                *cell += *v;
                *v *= t;
            }
        }
    }
    for k in 0..4 {
        let pivot = a[k][k];
        for v in &mut a[k] {
            *v /= pivot;
        }
        let normalized = a[k];
        for (i, row) in a.iter_mut().enumerate() {
            if i == k {
                continue;
            }
            let factor = row[k];
            for (v, b) in row.iter_mut().zip(normalized) {
                *v -= factor * b;
            }
        }
    }
    let mut c = a.map(|row| (Q * row[4]).round() as i32);
    c[0] += 32768;
    c
}

fn main() -> io::Result<()> {
    let mut input = Vec::new();
    io::stdin().read_to_end(&mut input)?;
    let mode = std::env::args().nth(1);
    let shift = if mode.as_deref() == Some("reciprocal") {
        13
    } else {
        14
    };
    let n = 1 << shift;
    let bins = if mode.as_deref() == Some("sine") {
        512
    } else {
        BINS
    };
    assert_eq!(input.len(), 4 * n * bins);
    let mut header = Vec::new();
    let mut residuals = Vec::<u16>::new();
    let mut searches = 0usize;
    for bytes in input.chunks_exact(n * 4) {
        let words: Vec<_> = bytes
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect();
        if bins == 512 {
            assert!(
                words.iter().all(|v| (8388608..=13176795).contains(v)),
                "ambiguous sine multiplier"
            );
        }
        let [a, b, c, d] = cubic(&words);
        let base = words[0];
        let mut threshold = 0;
        let offset = residuals.len();
        let eval = |t: i64| {
            let q = i64::from(c) + (i64::from(d) * t >> shift);
            let r = i64::from(b) + (q * t >> shift);
            let y = i64::from(a) + (r * t >> shift);
            for x in [q, r, y] {
                assert!(x.abs() < 1 << 31);
            }
            y
        };
        for (i, &v) in words.iter().enumerate() {
            let y = eval(i as i64);
            let prediction = i64::from(base) + (y >> 16);
            let delta = i64::from(v) - prediction;
            if delta != 0 {
                assert!(delta.abs() == 1);
                let frac = y & 65535;
                threshold = threshold.max(frac.min(65535 - frac) + 1);
                residuals.push((i as u16) << 1 | u16::from(delta > 0));
            }
        }
        for i in 0..n {
            let frac = eval(i as i64) & 65535;
            searches += usize::from(frac.min(65535 - frac) < threshold);
        }
        header.extend([
            base,
            a as u32,
            b as u32,
            c as u32,
            d as u32,
            offset as u32,
            residuals.len() as u32,
            threshold as u32,
        ]);
    }
    eprintln!(
        "{} one-ulp terms, {} table searches",
        residuals.len(),
        searches
    );
    if residuals.len() % 2 != 0 {
        residuals.push(0);
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    for x in header {
        out.write_all(&x.to_le_bytes())?;
    }
    for x in residuals {
        out.write_all(&x.to_le_bytes())?;
    }
    out.flush()
}
