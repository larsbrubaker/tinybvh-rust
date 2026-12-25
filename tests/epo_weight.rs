use std::process::Command;
use tinybvh_rust::{BuildSettings, BvhContext, EpoWeight, SahCosts};

fn oracle(literal: &str) -> Vec<u8> {
    let exe = format!("target/epo-weight-{}", std::process::id());
    let status = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
        .arg(format!("-DW_EPO={literal}"))
        .args([
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-pthread",
            "-Icpp-reference",
            "tests/epo_weight.cpp",
            "-o",
            &exe,
        ])
        .status()
        .unwrap();
    assert!(status.success());
    let out = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

macro_rules! check {
    ($api:path, $f:ty, $i:ty, $literal:expr, $weight:expr, $input:expr) => {{
        use $api as b;
        for mode in 0..6 {
            for n in [1usize, 7, 129, 307] {
                let mesh: Vec<b::Triangle> = (0..n)
                    .map(|i| {
                        std::array::from_fn(|k| {
                            let x = (i % 17) as $f;
                            let y = (i / 17) as $f;
                            match mode {
                                4 => [x, y, 0.],
                                5 => [0.; 3],
                                _ => [
                                    x + if k == 1 { 2.375 } else { 0. },
                                    y + if k == 2 { 1.625 } else { 0. },
                                    (i % 5) as $f / 16. + k as $f / 4.,
                                ],
                            }
                        })
                    })
                    .collect();
                let faces: Vec<[$i; 3]> = (0..n)
                    .rev()
                    .map(|i| std::array::from_fn(|k| (3 * i + k) as $i))
                    .collect();
                let settings = BuildSettings {
                    threads: 1,
                    simd: None,
                    use_spatial_splits: mode == 3,
                    costs: SahCosts {
                        intersection: 1.375,
                        traversal: 0.875,
                    },
                    ..Default::default()
                };
                let bvh = match mode {
                    1 => b::Bvh::build_indexed_configured(mesh.as_flattened(), &faces, settings),
                    2 => b::Bvh::build_quick(&mesh),
                    _ => b::Bvh::build_configured(&mesh, settings),
                };
                let label = format!("{} W_EPO={} mode={mode} n={n}", stringify!($f), $literal);
                let mut read = || {
                    let (word, rest) = $input.split_at(size_of::<$i>());
                    $input = rest;
                    <$i>::from_ne_bytes(word.try_into().unwrap())
                };
                assert_eq!(bvh.node_count() as $i, read(), "{label} node count");
                let expected = read();
                for threads in [1, 4] {
                    assert_eq!(
                        bvh.epo_cost_with_weight($weight, threads).to_bits(),
                        expected,
                        "{label} root threads={threads}"
                    );
                }
                let reverse = |n: u32, body: &(dyn Fn(u32) + Sync)| (0..n).rev().for_each(body);
                let context = BvhContext {
                    parallel_for: Some(&reverse),
                    ..BvhContext::serial()
                };
                assert_eq!(
                    bvh.epo_cost_with_weight_and_context($weight, &context)
                        .to_bits(),
                    expected,
                    "{label} reverse"
                );
                if $weight == EpoWeight::default() || mode >= 4 {
                    assert_eq!(
                        bvh.epo_cost().to_bits(),
                        expected,
                        "{label} default or degenerate"
                    );
                }
                let root = bvh.nodes()[0];
                if !root.is_leaf() {
                    for child in [root.left_first, root.left_first + 1] {
                        assert_eq!(
                            bvh.subtree_epo_cost(child, 1).to_bits(),
                            read(),
                            "{label} child {child}"
                        );
                    }
                }
            }
        }
    }};
}

#[test]
fn weighted_endpoint_overlap() {
    let mut single_literal = None;
    for (literal, weight) in [
        ("0.71f", EpoWeight::default()),
        ("0.1f", EpoWeight::F32(0.1)),
        ("0.1", EpoWeight::F64(0.1)),
        ("0.0f", EpoWeight::F32(0.)),
        ("1.0f", EpoWeight::F32(1.)),
    ] {
        let bytes = oracle(literal);
        let mut input = bytes.as_slice();
        check!(tinybvh_rust, f32, u32, literal, weight, input);
        let split = bytes.len() - input.len();
        check!(tinybvh_rust::double, f64, u64, literal, weight, input);
        assert!(input.is_empty());
        if literal == "0.1f" {
            single_literal = Some(bytes);
        } else if literal == "0.1" {
            let prior = single_literal.take().unwrap();
            assert_ne!(&prior[..split], &bytes[..split]);
            assert_ne!(&prior[split..], &bytes[split..]);
        }
    }
}
