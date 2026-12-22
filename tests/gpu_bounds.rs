use std::{fs, process::Command};
use tinybvh_rust::{BuildSettings, GpuBoundsBvh, GpuBvh, SahCosts, Vec3};
type Bounds = [Vec3; 2];

fn corpus() -> Vec<Vec<Bounds>> {
    let mut seed = 17u32;
    let mut rnd = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 16) as f32 / 65536.
    };
    let mut random = Vec::new();
    for _ in 0..10241 {
        let lo = [rnd(), rnd(), rnd()];
        let hi = lo.map(|x| x + rnd() / 8.);
        random.push([lo, hi]);
    }
    let raw = fs::read("cpp-reference/testdata/bunny.bin").unwrap();
    let bunny = raw[4..]
        .as_chunks::<48>()
        .0
        .iter()
        .take(2048)
        .map(|tri| {
            let mut lo = [f32::MAX; 3];
            let mut hi = [f32::MIN; 3];
            for p in tri.as_chunks::<16>().0 {
                for k in 0..3 {
                    let x = f32::from_le_bytes(p.as_chunks::<4>().0[k]);
                    lo[k] = lo[k].min(x);
                    hi[k] = hi[k].max(x);
                }
            }
            [lo, hi]
        })
        .collect();
    vec![
        vec![[[-0., 0., -0.], [0., 0., 0.]]],
        vec![[[0.; 3], [1.; 3]]; 127],
        vec![[[0.; 3], [1.; 3]]; 128],
        random,
        bunny,
    ]
}

fn oracle(cases: &[Vec<Bounds>]) -> Vec<u8> {
    let exe = format!("target/gpu-bounds-{}", std::process::id());
    let file = format!("{exe}.bin");
    let mut input = Vec::new();
    for boxes in cases {
        input.extend((boxes.len() as u32).to_ne_bytes());
        for p in boxes.as_flattened() {
            for f in *p {
                input.extend(f.to_ne_bytes());
            }
            input.extend(0xdeadbeefu32.to_ne_bytes());
        }
    }
    fs::write(&file, input).unwrap();
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/gpu_bounds.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let out = Command::new(&exe).arg(&file).output().unwrap();
    fs::remove_file(exe).unwrap();
    fs::remove_file(file).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}
fn snapshot(input: &mut &[u8], gpu: &GpuBoundsBvh, n: usize, mode: usize, stage: usize) {
    let binary = gpu.binary();
    let mut check = |field: &str, data: &[u8]| {
        let (expected, tail) = input.split_at(data.len());
        assert_eq!(data, expected, "{field} n={n} mode={mode} stage={stage}");
        *input = tail;
    };
    // Both layouts represent bounds only. Neither has indexed triangles,
    // and GPU conversion emits no ordered vertex payload.
    for _ in 0..2 {
        check("bounds", &1u32.to_ne_bytes());
        check("indexed", &0u32.to_ne_bytes());
        check("primitives", &binary.primitive_count().to_ne_bytes());
        check(
            "references",
            &(gpu.primitive_indices().len() as u32).to_ne_bytes(),
        );
        check("traversal", &binary.costs().traversal.to_ne_bytes());
        check("intersection", &binary.costs().intersection.to_ne_bytes());
    }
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
fn double_source(input: &mut &[u8], boxes: &[Bounds], threads: usize) {
    let wide: Vec<_> = boxes.iter().map(|b| b.map(|v| v.map(f64::from))).collect();
    let mut source = tinybvh_rust::double::Bvh::build_aabb_with_threads(&wide, threads);
    source.optimize_with_threads(3, 8, 0.1, threads);
    let mut check = |data: [u8; 8]| {
        let (expected, tail) = input.split_at(8);
        assert_eq!(data, expected);
        *input = tail;
    };
    check((source.nodes().len() as u64).to_ne_bytes());
    for (i, n) in source.nodes().iter().enumerate() {
        if i == 1 {
            continue;
        }
        for x in n.min {
            check(x.to_ne_bytes());
        }
        check(n.left_first.to_ne_bytes());
        for x in n.max {
            check(x.to_ne_bytes());
        }
        check(n.tri_count.to_ne_bytes());
        check(source.subtree_sah_cost(i as u64).to_ne_bytes());
    }
    for &id in source.primitive_indices() {
        check(id.to_ne_bytes());
    }
}

#[test]
fn bounds_before_and_after_reinsertion() {
    let cases = corpus();
    let data = oracle(&cases);
    for threads in [1, 4] {
        let mut input = data.as_slice();
        for boxes in &cases {
            double_source(&mut input, boxes, threads);
            for mode in 0..3 {
                let cfg = if mode == 0 {
                    BuildSettings {
                        threads,
                        ..Default::default()
                    }
                } else {
                    BuildSettings {
                        threads,
                        costs: SahCosts {
                            traversal: 2.75,
                            intersection: 0.625,
                        },
                        keep_splitting: mode == 2,
                        use_hploc: true,
                        use_spatial_splits: true,
                        post_optimize: Some(25),
                        ..Default::default()
                    }
                };
                let mut gpu = GpuBvh::build_aabb_configured(boxes, cfg);
                assert_eq!(gpu.binary().costs(), cfg.costs);
                if mode == 0 && threads == 1 {
                    assert_eq!(GpuBvh::build_aabb(boxes).nodes(), gpu.nodes());
                }
                snapshot(&mut input, &gpu, boxes.len(), mode, 0);
                for (stage, iterations, mu) in [(1, 3, 8), (2, 2, 4)] {
                    let ptr = gpu.nodes().as_ptr();
                    let capacity = gpu.allocated_nodes();
                    gpu.optimize(iterations, mu);
                    if capacity == gpu.allocated_nodes() {
                        assert_eq!(gpu.nodes().as_ptr(), ptr);
                    }
                    snapshot(&mut input, &gpu, boxes.len(), mode, stage);
                }
            }
        }
        assert!(input.is_empty());
    }
}
