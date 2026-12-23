use std::process::Command;
use tinybvh_rust::{BuildMethod, BuildOptions};

fn read<const N: usize>(bytes: &mut &[u8]) -> [u8; N] {
    let (word, rest) = bytes.split_first_chunk().unwrap();
    *bytes = rest;
    *word
}

macro_rules! cases {
    ($input:expr, $api:path, $f:ty, $i:ty) => {{
        use $api as b;
        for n in [1, 2, 3, 512, 4097, 16385, 2, 2, 2, 2] {
            let mesh: Vec<b::Triangle> = (0..n)
                .map(|_| {
                    std::array::from_fn(|_| {
                        std::array::from_fn(|_| <$f>::from_ne_bytes(read($input)))
                    })
                })
                .collect();
            for keep_splitting in [false, true] {
                let case = format!("{} n={n} forced={keep_splitting}", stringify!($f));
                let tree = b::Bvh::build_with_options(
                    &mesh,
                    BuildOptions {
                        method: BuildMethod::FullSweep,
                        threads: 1,
                        keep_splitting,
                    },
                );
                if n == 16385 {
                    for threads in [2, 3, 7] {
                        let parallel = b::Bvh::build_with_options(
                            &mesh,
                            BuildOptions { method: BuildMethod::FullSweep, threads, keep_splitting },
                        );
                        assert_eq!(parallel.primitive_indices(), tree.primitive_indices());
                        assert_eq!(parallel.nodes().len(), tree.nodes().len());
                        for (a, b) in parallel.nodes().iter().zip(tree.nodes()) {
                            assert_eq!(a.min.map(<$f>::to_bits), b.min.map(<$f>::to_bits));
                            assert_eq!(a.max.map(<$f>::to_bits), b.max.map(<$f>::to_bits));
                            assert_eq!((a.left_first, a.tri_count), (b.left_first, b.tri_count));
                        }
                    }
                }
                let mut word = || <$i>::from_ne_bytes(read($input));
                assert_eq!(tree.nodes().len(), word() as usize, "{case}");
                if keep_splitting {
                    assert_eq!(tree.nodes().len(), 2 * n, "{case}");
                }
                if n >= 512 {
                    assert!(tree.depth() >= 7, "{case}");
                }
                for (i, node) in tree.nodes().iter().enumerate() {
                    for (j, v) in node.min.into_iter().chain(node.max).enumerate() {
                        assert_eq!(v.to_bits(), word(), "{case} node {i} bound {j}");
                    }
                    assert_eq!(node.left_first, word(), "{case} node {i} offset");
                    assert_eq!(node.tri_count, word(), "{case} node {i} count");
                }
                let ids = tree.primitive_indices();
                assert_eq!(ids.len(), n);
                let mut seen = vec![false; n];
                for (slot, &id) in ids.iter().enumerate() {
                    assert_eq!(id, word(), "{case} primitive {slot}");
                    assert!(
                        !std::mem::replace(&mut seen[id as usize], true),
                        "{case} duplicate {id}"
                    );
                }
            }
        }
    }};
}

#[test]
fn tied_keys_keep_bounds_with_their_primitive() {
    let exe = format!("target/sweep-bounds-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/sweep_bounds.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let output = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(output.status.success());
    let mut input = output.stdout.as_slice();
    cases!(&mut input, tinybvh_rust, f32, u32);
    cases!(&mut input, tinybvh_rust::double, f64, u64);
    assert!(input.is_empty());
}
