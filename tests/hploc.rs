use std::process::Command;
use tinybvh_rust::{self as single, double, BuildSettings};

fn read<const N: usize>(bytes: &mut &[u8]) -> [u8; N] {
    let (head, rest) = bytes.split_first_chunk().unwrap();
    *bytes = rest;
    *head
}

#[test]
fn hploc_matches_every_node_and_primitive_across_merge_thresholds() {
    let exe = format!("target/hploc-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/hploc.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let out = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(out.status.success());
    let bytes = &mut out.stdout.as_slice();
    macro_rules! compare {
        ($module:ident,$f:ty,$id:ty) => {{
            let large = [16385, 16385, 16385, 50001, 16385, 8192, 8193];
            for (pattern, last) in large.into_iter().enumerate() {
                let small = if pattern < 5 { 68 } else { 0 };
                for n in (1..=small).chain([last]) {
                    let mesh: Vec<$module::Triangle> = (0..n)
                        .map(|_| {
                            std::array::from_fn(|_| {
                                std::array::from_fn(|_| <$f>::from_ne_bytes(read(bytes)))
                            })
                        })
                        .collect();
                    let records = *bytes;
                    let workers: &[usize] = if n >= 50000 {
                        &[1, 2, 3, 4, 0]
                    } else if n > 68 {
                        &[1, 2, 3, 4]
                    } else {
                        &[1]
                    };
                    for &threads in workers {
                        *bytes = records;
                        let settings = BuildSettings {
                            threads,
                            simd: None,
                            use_hploc: true,
                            ..Default::default()
                        };
                        let tree = $module::Bvh::build_configured(&mesh, settings);
                        let case = format!(
                            "{} pattern {pattern} n={n} workers={threads}",
                            stringify!($f)
                        );
                        assert_eq!(
                            tree.nodes().len(),
                            <$id>::from_ne_bytes(read(bytes)) as usize,
                            "{case}"
                        );
                        assert_eq!(tree.nodes().len(), 2 * n, "{case}");
                        for (j, node) in tree.nodes().iter().enumerate() {
                            if j == 1 {
                                continue;
                            }
                            for x in node.min.into_iter().chain(node.max) {
                                assert_eq!(
                                    x.to_ne_bytes(),
                                    read(bytes),
                                    "{case} bounds of node {j}"
                                );
                            }
                            for x in [node.left_first, node.tri_count] {
                                assert_eq!(
                                    x.to_ne_bytes(),
                                    read(bytes),
                                    "{case} links of node {j}"
                                );
                            }
                        }
                        let mut seen = vec![false; n];
                        for &id in tree.primitive_indices() {
                            assert_eq!(id.to_ne_bytes(), read(bytes), "{case} permutation");
                            assert!(!std::mem::replace(&mut seen[id as usize], true), "{case}");
                        }
                        assert!(seen.iter().all(|&b| b), "{case}");
                    }
                }
            }
        }};
    }
    compare!(double, f64, u64);
    compare!(single, f32, u32);
    assert!(bytes.is_empty());
}
