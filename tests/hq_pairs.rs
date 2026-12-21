use std::{fs, process::Command};
use tinybvh_rust::{self as single, double};
macro_rules! check {
    ($api:ident,$f:ty,$i:ty,$input:ident) => {{
        let mut splits = [0usize; 2];
        for case in 0..4096 {
            let force = case & 8 != 0;
            let mesh: [$api::Triangle; 2] = std::array::from_fn(|_| {
                std::array::from_fn(|_| {
                    std::array::from_fn(|_| <$f>::from_ne_bytes($input.next().unwrap()))
                })
            });
            let tree = $api::Bvh::build_hq_with_threads(&mesh, 1, force);
            let mut read = || <$i>::from_ne_bytes($input.next().unwrap());
            let n = read() as usize;
            assert_eq!(tree.nodes().len(), n, "case {case} {mesh:?}");
            splits[force as usize] += usize::from(n > 2);
            for (i, node) in tree.nodes().iter().enumerate() {
                if i == 1 {
                    continue;
                }
                for x in node.min {
                    assert_eq!(x.to_bits(), read(), "case {case} min {mesh:?}");
                }
                assert_eq!(node.left_first, read(), "case {case}");
                for x in node.max {
                    assert_eq!(x.to_bits(), read(), "case {case} max {mesh:?}");
                }
                assert_eq!(node.tri_count, read(), "case {case}");
            }
            assert_eq!(tree.primitive_indices().len(), read() as usize);
            for &id in tree.primitive_indices() {
                assert_eq!(id, read(), "case {case} {mesh:?}");
            }
        }
        assert!((1..2048).contains(&splits[0]));
        assert_eq!(splits[1], 2048);
    }};
}
#[test]
fn exact_pair_split_order_bounds_and_ties() {
    let path = format!("target/hq-pairs-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/hq_pairs.cpp",
                "-o",
                &path
            ])
            .status()
            .unwrap()
            .success()
    );
    let result = Command::new(&path).output().unwrap();
    fs::remove_file(path).unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let mut data = result.stdout.as_chunks::<8>().0.iter().copied();
    check!(double, f64, u64, data);
    let used = (result.stdout.len() / 8 - data.len()) * 8;
    let (words, rest) = result.stdout[used..].as_chunks::<4>();
    assert!(rest.is_empty());
    let mut data = words.iter().copied();
    check!(single, f32, u32, data);
    assert_eq!(data.len(), 0);
}
