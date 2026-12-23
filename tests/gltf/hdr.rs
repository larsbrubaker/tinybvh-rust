use super::scene::Sky;
use std::{fs, io::Read, path::Path, process::Command};

fn compare_sky(exe: &Path, dir: &Path, count: usize) {
    let source = dir.join("sky.hdr");
    let cpp = dir.join("sky.hdr.bin");
    let rust = dir.join("rust.bin");
    let scaled = dir.join("scaled.bin");
    assert!(!cpp.exists());
    assert!(Command::new(exe)
        .current_dir(dir)
        .args(["--sky", "sky.hdr"])
        .status()
        .unwrap()
        .success());
    let sky = Sky::load(&source, Some(&rust)).unwrap();
    assert_eq!(sky.pixels.len(), count);
    for path in [&cpp, &rust] {
        assert_eq!(fs::metadata(path).unwrap().len() as usize, 8 + count * 12);
    }
    // Compare without loading three extra copies of the 5000 x 2500 sky.
    let mut a = fs::File::open(&cpp).unwrap();
    let mut b = fs::File::open(&rust).unwrap();
    let mut left = vec![0; 65536];
    let mut right = vec![0; 65536];
    let size = 8 + count * 12;
    for base in (0..size).step_by(left.len()) {
        let n = left.len().min(size - base);
        a.read_exact(&mut left[..n]).unwrap();
        b.read_exact(&mut right[..n]).unwrap();
        if let Some(i) = left[..n].iter().zip(&right).position(|(x, y)| x != y) {
            let start = i / 4 * 4;
            let word = |buf: &[u8]| u32::from_ne_bytes(buf[start..start + 4].try_into().unwrap());
            panic!(
                "{count} pixels, cache byte {}: C++ word {:08x}, Rust word {:08x}",
                base + i,
                word(&left),
                word(&right)
            );
        }
    }
    drop((a, b));
    let mut file = fs::File::open(&scaled).unwrap();
    assert_eq!(file.metadata().unwrap().len() as usize, count * 12);
    for (i, chunk) in sky.pixels.as_flattened().chunks(16384).enumerate() {
        file.read_exact(&mut left[..chunk.len() * 4]).unwrap();
        for (j, (&channel, bytes)) in chunk.iter().zip(left.as_chunks::<4>().0).enumerate() {
            assert_eq!(
                channel.to_bits(),
                u32::from_ne_bytes(*bytes),
                "channel {}",
                i * 16384 + j
            );
        }
    }
    drop(file);
    for path in [source, cpp, rust, scaled] {
        fs::remove_file(path).unwrap();
    }
}

pub fn compare(exe: &Path, dir: &Path) {
    let source = dir.join("sky.hdr");
    // Flat RGBE, including the non-RLE fallback, and both width thresholds.
    for width in [7, 8, 256, 32768] {
        let mut bytes = format!("#?RGBE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X {width}\n").into_bytes();
        for i in 0..2 * width {
            bytes.extend([255, i as u8, 1, i as u8]);
        }
        fs::write(&source, bytes).unwrap();
        compare_sky(exe, dir, 2 * width);
    }
    // Maximum literal length, maximum repeat length and a single repeat.
    let mut bytes = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 256\n".to_vec();
    bytes.extend([2, 2, 1, 0]);
    for c in 0..4 {
        bytes.push(128);
        bytes.extend((0u8..128).map(|i| i.wrapping_add(45 * c)));
        bytes.extend([255, 127 + c, 129, 255 - c]);
    }
    fs::write(&source, bytes).unwrap();
    compare_sky(exe, dir, 256);
    for (name, count) in [("sky_15.hdr", 5000 * 2500), ("nightsky.hdr", 4096 * 2048)] {
        fs::copy(Path::new("cpp-reference/testdata").join(name), &source).unwrap();
        compare_sky(exe, dir, count);
    }
}
