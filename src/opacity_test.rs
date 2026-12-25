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
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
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
            .success()
    );
    let result = Command::new(&exe).output().unwrap();
    std::fs::remove_file(&exe).unwrap();
    assert!(result.status.success());
    let input = &mut result.stdout.as_slice();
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
        for _ in 0..count {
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
        }
    }
    assert!(input.is_empty());
}
