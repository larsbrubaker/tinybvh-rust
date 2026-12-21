use std::{io::Read, process::Command};
use tinybvh_rust::{self as single, double, BuildSettings, SahCosts};

fn take<const N: usize>(input: &mut &[u8]) -> [u8; N] {
    let mut bytes = [0; N];
    input.read_exact(&mut bytes).unwrap();
    bytes
}

macro_rules! check {
    ($input:expr, $b:ident, $float:ty, $m:literal) => {{
        use $b::{CpuBvh, DynamicCpuBvh, Triangle};
        let input = $input;
        for n in [1, 257, 513] {
            let mesh: Vec<Triangle> = (0..n)
                .map(|_| {
                    std::array::from_fn(|_| {
                        std::array::from_fn(|_| <$float>::from_ne_bytes(take(input)))
                    })
                })
                .collect();
            let mut dump = |cpu: &CpuBvh<'_, $m>| {
                let count = u32::from_ne_bytes(take(input)) as usize;
                assert_eq!(count, cpu.node_count());
                let mut bytes = Vec::new();
                cpu.save(&mut bytes).unwrap();
                let loaded = CpuBvh::<$m>::load(&bytes).unwrap();
                for i in 0..count {
                    let expected = <$float>::from_ne_bytes(take(input)).to_bits();
                    for tree in [cpu, &loaded] {
                        assert_eq!(
                            tree.subtree_sah_cost(i as _).to_bits(),
                            expected,
                            "{} BVH{} n={n} node {i}",
                            stringify!($float),
                            $m
                        );
                    }
                }
            };
            if n == 257 {
                dump(&CpuBvh::build_hq(&mesh, 1));
                continue;
            }
            let cfg = BuildSettings {
                costs: SahCosts {
                    traversal: 1.75,
                    intersection: 0.625,
                },
                threads: 1,
                simd: None,
                ..Default::default()
            };
            let mut tree = DynamicCpuBvh::build(&mesh, cfg);
            dump(tree.packed());
            let mut moved = mesh.clone();
            for p in moved.as_flattened_mut() {
                p[2] -= p[1] / 4.;
            }
            tree.refit(&moved);
            dump(tree.packed());
            if n > 1 {
                tree.optimize(3, 8);
                dump(tree.packed());
            }
        }
    }};
}

#[test]
fn all_packed_subtree_costs() {
    let exe = format!("target/packed-sah-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/packed_sah.cpp",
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
    let mut input = out.stdout.as_slice();
    check!(&mut input, double, f64, 4);
    check!(&mut input, double, f64, 8);
    check!(&mut input, single, f32, 4);
    check!(&mut input, single, f32, 8);
    assert!(input.is_empty());
}
