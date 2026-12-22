use std::{fs, process::Command};
use tinybvh_rust::{BuildSettings, Bvh, DynamicGpuBvh, Ray, SahCosts, Triangle, VertexSlice};

fn snapshot(input: &mut &[u8], dynamic: &DynamicGpuBvh<'_>, mode: usize, stage: usize) {
    let mut check = |label: &str, data: &[u8]| {
        let (expected, tail) = input.split_at(data.len());
        if let Some(i) = data.iter().zip(expected).position(|(a, b)| a != b) {
            panic!(
                "mode {mode} stage {stage} {label} byte {i}, Rust {} C++ {}",
                data[i], expected[i]
            );
        }
        *input = tail;
    };
    let binary = dynamic.binary();
    check("binary count", &(binary.nodes().len() as u32).to_ne_bytes());
    assert_eq!(
        dynamic.sah_cost().to_bits(),
        dynamic.subtree_sah_cost(0).to_bits()
    );
    for (i, n) in binary.nodes().iter().enumerate() {
        if i == 1 {
            continue;
        }
        for v in n.min {
            check("min", &v.to_ne_bytes());
        }
        check("left first", &n.left_first.to_ne_bytes());
        for v in n.max {
            check("max", &v.to_ne_bytes());
        }
        check("tri count", &n.tri_count.to_ne_bytes());
        check(
            "subtree SAH",
            &dynamic.subtree_sah_cost(i as u32).to_ne_bytes(),
        );
    }
    check(
        "references",
        &(binary.primitive_indices().len() as u32).to_ne_bytes(),
    );
    for id in binary.primitive_indices() {
        check("permutation", &id.to_ne_bytes());
    }
    let gpu = dynamic.packed();
    check(
        "gpu capacity",
        &(gpu.allocated_nodes() as u32).to_ne_bytes(),
    );
    check("gpu count", &(gpu.nodes().len() as u32).to_ne_bytes());
    check("gpu nodes", &gpu.node_bytes());
    if mode == 0 {
        check("C++ single leaf", &0u32.to_ne_bytes());
        assert_eq!(gpu.vertices().len(), 3);
        return;
    }
    check("vertex count", &(gpu.vertices().len() as u32).to_ne_bytes());
    check("ordered vertices", &gpu.vertex_bytes());
    for i in 0..1024 {
        let mut ray = Ray::new(
            [(i % 32) as f32 / 32., (i / 32) as f32 / 32., 2.],
            [-0., 0., -1.],
            if i % 3 != 0 { 4. } else { 1. },
        );
        check("shadow", &[gpu.is_occluded(&ray) as u8]);
        check("cost", &gpu.intersect(&mut ray).to_ne_bytes());
        let h = ray.hit;
        for v in [h.t, h.u, h.v] {
            check("hit", &v.to_ne_bytes());
        }
        check("primitive", &h.prim.to_ne_bytes());
        check("instance", &h.inst.to_ne_bytes());
    }
}

#[test]
fn retained_gpu_optimization() {
    let exe = format!("target/gpu-dynamic-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/gpu_dynamic.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let out = Command::new(&exe).output().unwrap();
    fs::remove_file(exe).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    for threads in [1, 4] {
        let mut input = out.stdout.as_slice();
        for tri_count in [0, 1, 127, 0x80000000, u32::MAX] {
            let node = tinybvh_rust::GpuNode {
                tri_count,
                ..Default::default()
            };
            assert_eq!(u8::from(node.is_leaf()), input[0]);
            input = &input[1..];
        }
        for mode in 0..7 {
            let n = match mode {
                0 => 1,
                4 => 8193,
                5 => 32769,
                _ => 1025,
            };
            let mut seed = 47u32;
            let mut randf = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 16) as f32 / 65536.
            };
            let mesh: Vec<Triangle> = (0..n)
                .map(|_| {
                    let p = [randf(), randf(), randf()];
                    std::array::from_fn(|_| p.map(|v| v + randf() / 4.))
                })
                .collect();
            let faces: Vec<_> = (0..n as u32)
                .map(|i| std::array::from_fn(|j| n as u32 * 3 - 1 - i * 3 - j as u32))
                .collect();
            let mut bytes = Vec::new();
            for (j, v) in mesh.as_flattened().iter().enumerate() {
                for f in *v {
                    bytes.extend(f.to_ne_bytes());
                }
                bytes.extend((j as f32 / 2.).to_ne_bytes());
                bytes.extend([0x7b; 16]);
            }
            let slice = VertexSlice::new(&bytes, 3 * n, 32).unwrap();
            let cfg = BuildSettings {
                threads,
                simd: None,
                use_spatial_splits: matches!(mode, 3 | 4),
                costs: SahCosts {
                    traversal: 1.75,
                    intersection: 0.625,
                },
                ..Default::default()
            };
            let mut dynamic = match mode {
                0 | 1 => DynamicGpuBvh::build(&mesh, cfg),
                2 => DynamicGpuBvh::build_indexed(mesh.as_flattened(), &faces, cfg),
                3 => DynamicGpuBvh::build_strided(slice, Some(&faces), cfg),
                4 => DynamicGpuBvh::build_strided(slice, None, cfg),
                _ => {
                    let binary = Bvh::build_configured(
                        &mesh,
                        BuildSettings {
                            costs: SahCosts {
                                traversal: 1.5,
                                intersection: 1.25,
                            },
                            ..cfg
                        },
                    );
                    if mode == 5 {
                        DynamicGpuBvh::from_bvh_with_costs(binary, threads, cfg.costs)
                    } else {
                        DynamicGpuBvh::from_bvh(binary, threads)
                    }
                }
            };
            snapshot(&mut input, &dynamic, mode, 0);
            let vertices = dynamic.packed().vertices().as_ptr();
            if mode != 0 {
                for (stage, iterations, mu) in [(1, 3, 8), (2, 2, 4)] {
                    let nodes = dynamic.packed().nodes().as_ptr();
                    let capacity = dynamic.packed().allocated_nodes();
                    dynamic.optimize(iterations, mu);
                    snapshot(&mut input, &dynamic, mode, stage);
                    if capacity == dynamic.packed().allocated_nodes() {
                        assert_eq!(nodes, dynamic.packed().nodes().as_ptr());
                    }
                    assert_eq!(vertices, dynamic.packed().vertices().as_ptr());
                }
            }
            let nodes = dynamic.packed().nodes().as_ptr();
            assert_eq!(dynamic.into_packed().nodes().as_ptr(), nodes);
        }
        assert!(input.is_empty());
    }
}
