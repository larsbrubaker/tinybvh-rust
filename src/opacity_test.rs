use super::{Float, Hit, Opacity};
use std::process::Command;

fn take<const N: usize>(input: &mut &[u8]) -> [u8; N] {
    let (head, rest) = input.split_first_chunk().unwrap();
    *input = rest;
    *head
}

#[test]
fn a_shared_edge_can_read_the_next_word() {
    let hit = Hit {
        u: 0.,
        v: 1.,
        prim: 0,
        inst: 0,
        t: 1.,
    };
    let data = [0, 0, 1 << 17];
    assert!(!Opacity::new(&data[..2], 8, 1).unwrap().opaque(hit));
    // At (0,1) the index is 8*8 + 8 + 8 + 1 = 81.
    assert!(Opacity::new(&data, 8, 1).unwrap().opaque(hit));
}

#[test]
fn all_map_resolutions_match_the_header() {
    if std::path::Path::new(".cargo_vcs_info.json").is_file()
        && !std::path::Path::new("tests/opacity.cpp").exists()
    {
        return;
    }
    let width = size_of::<Float>();
    let exe = format!("target/opacity-{}-{width}", std::process::id());
    let ty = if width == 4 {
        "-DCOORD=float"
    } else {
        "-DCOORD=double"
    };
    let mut compiler = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()));
    let native = match crate::CpuKernel::native() {
        crate::CpuKernel::Neon => true,
        crate::CpuKernel::Avx2 => {
            compiler.args(["-mavx2", "-mfma"]);
            true
        }
        crate::CpuKernel::Sse42 if width == 4 => {
            compiler.arg("-msse4.2");
            true
        }
        _ => false,
    };
    if native {
        compiler.args(["-DNATIVE_LANES", "-pthread"]);
        if width == 8 {
            compiler.arg("-DWIDE_LANES");
        }
    }
    assert!(compiler
        .args([
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            ty,
            "-Icpp-reference",
            "tests/opacity.cpp",
            "-o",
            &exe
        ])
        .status()
        .unwrap()
        .success());
    let result = Command::new(&exe).output().unwrap();
    std::fs::remove_file(&exe).unwrap();
    assert!(result.status.success());
    let input = &mut result.stdout.as_slice();
    if width == 4 {
        for n in 1..=46340 {
            assert_eq!(overflow_indices(n), [0x8000_0001 - n; 4]);
        }
    }
    if width == 4 && crate::CpuKernel::native() == crate::CpuKernel::Avx2 {
        for n in [1, 8, 46340] {
            let expected = std::array::from_fn(|_| u32::from_ne_bytes(take(input)));
            assert_eq!(overflow_indices(n), expected);
        }
    }
    for n in 1..=46340u32 {
        let mut words = Vec::new();
        let mut count = 8;
        if n <= 256 {
            let mut seed = 0x7ab7c041u32;
            words.resize_with(
                (3 * (n * n).div_ceil(32) + (2 * n + 1).div_ceil(32)) as usize,
                || {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    seed
                },
            );
            for row in 0..n {
                let samples = if n <= 32 { row + 1 } else { (row + 1).min(3) };
                count += samples * if row + 1 == n { 1 } else { 2 };
            }
        }
        let map = (!words.is_empty()).then(|| Opacity::new(&words, n, 3).unwrap());
        let mut us = [0.; 4];
        let mut vs = [0.; 4];
        for i in 0..count {
            let u = Float::from_ne_bytes(take(input));
            let v = Float::from_ne_bytes(take(input));
            let idx = u32::from_ne_bytes(take(input));
            assert_eq!(super::opmap_index(u, v, n), idx, "N={n} ({u},{v})");
            if let Some(m) = map {
                for prim in 0..3 {
                    let hit = Hit {
                        u,
                        v,
                        prim,
                        inst: 0,
                        t: 1.,
                    };
                    assert_eq!(
                        m.opaque(hit) as u8,
                        take::<1>(input)[0],
                        "N={n} ({u},{v}) primitive {prim} index {idx}"
                    );
                }
            }
            if native {
                let lane = i as usize % 4;
                us[lane] = u;
                vs[lane] = v;
                if lane == 3 || i + 1 == count {
                    // Repeat the first point to fill the final partial quad.
                    for k in lane + 1..4 {
                        us[k] = us[0];
                        vs[k] = vs[0];
                    }
                    let expected = std::array::from_fn(|_| u32::from_ne_bytes(take(input)));
                    if width == 4 {
                        assert_eq!(
                            super::opmap_indices::<true>(us, vs, n),
                            expected,
                            "BVH8 N={n} {us:?} {vs:?}"
                        );
                    }
                    assert_eq!(
                        super::opmap_indices::<false>(us, vs, n),
                        expected,
                        "N={n} {us:?} {vs:?}"
                    );
                }
            }
        }
    }
    assert!(input.is_empty());
}

fn overflow_indices(n: u32) -> [u32; 4] {
    let (inf, nan) = (Float::INFINITY, Float::NAN);
    super::opmap_indices::<true>([inf, nan, inf, nan], [inf, nan, nan, inf], n)
}
