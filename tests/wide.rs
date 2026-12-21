#[path = "support/kernels.rs"]
mod kernels;
use std::process::Command;
use tinybvh_rust::CpuKernel;
macro_rules! check {
    ($module:ident,$f:ty,$idx:ty,$path:path) => {
        mod $module {
            use $path as b;
            type Float = $f;
            type Index = $idx;
            include!("support/wide.rs");
        }
    };
}
check!(single, f32, u32, tinybvh_rust);
check!(double, f64, u64, tinybvh_rust::double);
#[test]
fn wide_node_fields_and_costs() {
    compare_layout(CpuKernel::Scalar);
    if cfg!(target_arch = "aarch64") {
        compare_layout(CpuKernel::Neon);
    }
}
#[cfg(target_arch = "x86_64")]
#[test]
fn x86_packed_kernels() {
    kernels::x86(compare_layout);
}
fn compare_layout(kernel: tinybvh_rust::CpuKernel) {
    let exe = format!("target/mbvh-{}-{kernel:?}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args(kernels::flags(kernel))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/wide.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let result = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(result.status.success());
    let mut input = result.stdout.as_slice();
    single::compare::<4>(&mut input, kernel);
    single::compare::<8>(&mut input, kernel);
    double::compare::<4>(&mut input, kernel);
    double::compare::<8>(&mut input, kernel);
    assert!(input.is_empty());
}

#[test]
fn large_parallel_collapse_matches_serial() {
    use tinybvh_rust::{Bvh, Mbvh};
    let mesh: Vec<_> = (0..65536)
        .map(|i| {
            let x = (i % 256) as f32;
            let y = (i / 256) as f32;
            [[x, y, 0.], [x + 0.5, y, 0.], [x, y + 0.5, 0.]]
        })
        .collect();
    let tree = Bvh::build_quick(&mesh);
    assert!(tree.nodes().len() >= 100_000);
    let a = Mbvh::<8>::with_threads(&tree, 4, 1);
    let b = Mbvh::<8>::with_threads(&tree, 4, 0);
    assert!(a.nodes() == b.nodes());
    assert_eq!(a.sah_cost(0).to_bits(), b.sah_cost(0).to_bits());

    fn check<const M: usize>(tree: &Bvh<'_>) {
        use tinybvh_rust::{SahCosts, WideOptions};
        let options = WideOptions {
            costs: SahCosts {
                traversal: 2.35,
                intersection: 0.7,
            },
            quads: true,
            leaf_limit: 4,
            threads: 1,
            ..Default::default()
        };
        let a = Mbvh::<M>::from_bvh_configured(tree, options);
        let b = Mbvh::<M>::from_bvh_configured(
            tree,
            WideOptions {
                threads: 4,
                ..options
            },
        );
        assert!(a.nodes() == b.nodes());
        assert_eq!(a.sah_cost(0).to_bits(), b.sah_cost(0).to_bits());
    }
    check::<4>(&tree);
    check::<8>(&tree);
}

#[test]
fn direct_and_converted_cpu_trees_match_with_explicit_costs() {
    use tinybvh_rust::{BuildSettings, Bvh, CpuBvh, SahCosts, Triangle};
    fn check<const M: usize>(mesh: &[Triangle]) {
        let costs = SahCosts {
            traversal: 2.35,
            intersection: 0.7,
        };
        let settings = BuildSettings {
            costs,
            simd: None,
            threads: 1,
            ..Default::default()
        };
        let direct = CpuBvh::<M>::build_configured(mesh, settings);
        let mut source = Bvh::build_configured(
            mesh,
            BuildSettings {
                keep_splitting: true,
                ..settings
            },
        );
        let converted = CpuBvh::<M>::from_bvh_with_costs(&mut source, 1, costs);
        assert_eq!(converted.costs(), costs);
        assert_eq!(direct.sah_cost().to_bits(), converted.sah_cost().to_bits());
        assert!(direct.lines() == converted.lines());
    }
    let mesh: Vec<_> = (0..73)
        .map(|i| {
            let x = (i % 7) as f32;
            let y = (i / 7) as f32;
            [[x, y, 0.], [x + 0.25, y, 0.], [x, y + 0.25, 0.]]
        })
        .collect();
    check::<4>(&mesh);
    check::<8>(&mesh);
}
