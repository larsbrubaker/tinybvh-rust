use std::process::Command;
use tinybvh_rust::{BuildSettings, Bvh, GpuBvh, GpuInstanceBvh, Instance, SahCosts};
fn snapshot(input: &mut &[u8], gpu: &GpuInstanceBvh<'_>, n: usize, mode: usize, stage: usize) {
    let binary = gpu.binary();
    let mut check = |field: &str, data: &[u8]| {
        let (expected, tail) = input.split_at(data.len());
        assert_eq!(data, expected, "{field} n={n} mode={mode} stage={stage}");
        *input = tail;
    };
    // Both layouts represent bounds only. Neither has indexed triangles,
    // and GPU conversion emits no ordered vertex payload.
    macro_rules! flags {
        ($tree:ident) => {
            [
                $tree.is_refittable(),
                $tree.is_rebuildable(),
                $tree.may_have_holes(),
                $tree.has_ordered_nodes(),
                $tree.has_opacity_micro_maps(),
                $tree.is_over_aabbs(),
                $tree.is_over_indices(),
            ]
        };
    }
    for (i, flags) in [flags!(gpu), flags!(binary)].into_iter().enumerate() {
        check("flags", &flags.map(u8::from)[..5]);
        check("bounds", &u32::from(flags[5]).to_ne_bytes());
        check("indexed", &u32::from(flags[6]).to_ne_bytes());
        check("primitives", &binary.primitive_count().to_ne_bytes());
        check(
            "references",
            &(gpu.primitive_indices().len() as u32).to_ne_bytes(),
        );
        // ConvertFrom keeps the destination defaults. SAH uses the retained binary.
        let costs = if i == 0 { gpu.costs() } else { binary.costs() };
        check("traversal", &costs.traversal.to_ne_bytes());
        check("intersection", &costs.intersection.to_ne_bytes());
    }
    check(
        "type",
        &[
            binary.is_tlas(),
            binary.is_blas(),
            binary.is_indexed(),
            binary.has_custom_geometry(),
        ]
        .map(u8::from),
    );
    check("ordered vertices", &0u32.to_ne_bytes());
    check("binary size", &(binary.nodes().len() as u32).to_ne_bytes());
    assert_eq!(gpu.sah_cost().to_bits(), gpu.subtree_sah_cost(0).to_bits());
    for (i, b) in binary.nodes().iter().enumerate() {
        if i == 1 {
            continue;
        }
        for x in b.min {
            check("min", &x.to_ne_bytes());
        }
        check("left", &b.left_first.to_ne_bytes());
        for x in b.max {
            check("max", &x.to_ne_bytes());
        }
        check("count", &b.tri_count.to_ne_bytes());
        check("SAH", &gpu.subtree_sah_cost(i as u32).to_ne_bytes());
    }
    let mut seen = vec![false; n];
    for &id in gpu.primitive_indices() {
        check("permutation", &id.to_ne_bytes());
        assert!(!std::mem::replace(&mut seen[id as usize], true));
    }
    assert!(seen.into_iter().all(|x| x));
    check("allocated", &(gpu.allocated_nodes() as u32).to_ne_bytes());
    check("nodes", &(gpu.nodes().len() as u32).to_ne_bytes());
    for node in gpu.nodes() {
        check("GPU node", &node.to_ne_bytes());
    }
}

#[test]
fn gpu_instance_build_and_optimize() {
    let exe = format!("target/gpu-instances-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/gpu_instances.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let result = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let mut input = result.stdout.as_slice();
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
    let blas = Bvh::build(&mesh);
    for mode in 0..5 {
        for n in [1, 127, 128, 10007] {
            let items: Vec<_> = (0..n)
                .map(|i| {
                    let [x, y, z] =
                        [47, 31, 19].map(|m| if n <= 128 { 0. } else { (i % m) as f32 });
                    let mut transform = std::array::from_fn(|j| if j % 5 == 0 { 1. } else { 0. });
                    let mut inverse = transform;
                    for (j, t) in [(3, x), (7, y), (11, z)] {
                        transform[j] = t;
                        inverse[j] = -t;
                    }
                    let mut item = if mode & 1 == 0 {
                        Instance::new(&blas, transform)
                    } else {
                        Instance::from_precomputed(
                            &blas,
                            transform,
                            inverse,
                            ([x - 0.25, y, z - 0.5], [x + 2., y + 1., z + 0.5]),
                        )
                    };
                    item.mask = 1 << (i % 32);
                    item
                })
                .collect();
            let settings = BuildSettings {
                costs: SahCosts {
                    traversal: 2.75,
                    intersection: 0.625,
                },
                keep_splitting: mode == 3,
                threads: 3,
                ..Default::default()
            };
            let mut gpu = match mode {
                0 | 1 => GpuBvh::build_instances(&items),
                4 => GpuInstanceBvh::from_bvh(Bvh::build_instances_configured(&items, settings), 3),
                _ => GpuBvh::build_instances_configured(&items, settings),
            };
            snapshot(&mut input, &gpu, n, mode, 0);
            if n <= 128 && mode != 3 {
                assert_eq!(gpu.nodes().len(), 1);
                assert_eq!((gpu.nodes()[0].left >> 24) & 127, n.min(127) as u32);
            }
            gpu.set_opacity_micro_maps(&vec![1; n], 1);
            gpu.optimize(2, 4);
            snapshot(&mut input, &gpu, n, mode, 1);
        }
    }
    assert!(input.is_empty());
}
