use std::process::Command;
use tinybvh_rust::{BuildSettings, Bvh, Ray, SimdBuilder, Triangle, FAR};

#[test]
fn native_threaded_simd_preserves_cpp_ties_and_primitive_order() {
    compare_native(None);
}

#[test]
fn native_custom_slice_budgets_preserve_ties() {
    for budget in [1, 7] {
        compare_native(Some(budget));
    }
}

fn compare_native(budget: Option<u32>) {
    let Some(builder) = SimdBuilder::native() else {
        return;
    };
    let mut cxx = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()));
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return;
        }
        cxx.args(["-mavx2", "-mfma"]);
    }
    let exe = format!("target/native-simd-{}-{budget:?}", std::process::id());
    if let Some(maximum) = budget {
        cxx.arg(format!("-DMT_SIMD_MAX_SLICES={maximum}"));
    }
    fn build(mesh: &[Triangle], settings: BuildSettings, budget: Option<u32>) -> Bvh<'_> {
        match budget {
            Some(maximum) => {
                tinybvh_rust::SimdSlicing::new(maximum, 50_000).build(mesh, settings, None)
            }
            None => Bvh::build_configured(mesh, settings),
        }
    }
    assert!(cxx
        .args([
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-pthread",
            "-Icpp-reference",
            "tests/native_simd.cpp",
            "-o",
            &exe
        ])
        .status()
        .unwrap()
        .success());
    let output = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let (words, tail) = output.stdout.as_chunks::<4>();
    assert!(tail.is_empty());
    let mut words = words.iter().copied().map(u32::from_ne_bytes);
    let mut next = || words.next().unwrap();
    // One leaf per site. Every hit has many equally close candidates,
    // so the within-leaf permutation is visible even in an ordinary query.
    let mesh: Vec<Triangle> = (0..110013)
        .map(|i| {
            let site = i * 157 % 256;
            let x = (2 * (site % 16)) as f32;
            let y = (2 * (site / 16)) as f32;
            [[x, y, 0.], [x + 1., y, 0.], [x, y + 1., 0.]]
        })
        .collect();
    for n in [50000, 50001, 110013] {
        let mut serial = Vec::new();
        for threaded in [false, true] {
            let hits: Vec<[u32; 5]> = (0..256).map(|_| std::array::from_fn(|_| next())).collect();
            assert_eq!(next() as usize, n);
            let ids: Vec<_> = (0..n).map(|_| next()).collect();
            assert_eq!(next(), 512);
            let nodes: Vec<[u32; 8]> = (0..511).map(|_| std::array::from_fn(|_| next())).collect();
            let reordered: Vec<_> = (0..n).map(|_| next()).collect();
            if !threaded {
                serial = hits.clone()
            } else {
                // AVX uses a different scatter strictly above the slicing threshold.
                let changed = hits.iter().zip(&serial).any(|(a, b)| a[4] != b[4]);
                assert_eq!(
                    changed,
                    builder == SimdBuilder::Avx && n > 50000 && budget != Some(1)
                );
            }
            for &threads in if threaded { &[0, 2, 4][..] } else { &[1][..] } {
                let settings = BuildSettings {
                    simd: Some(builder),
                    binned_bvh: true,
                    threads,
                    ..BuildSettings::default()
                };
                let mut bvh = build(&mesh[..n], settings, budget);
                let label = format!("{builder:?} n={n} threads={threads}");
                for (i, hit) in hits.iter().enumerate() {
                    let mut r = Ray::new(
                        [
                            (2 * (i % 16)) as f32 + 0.25,
                            (2 * (i / 16)) as f32 + 0.25,
                            -1.,
                        ],
                        [0., 0., 1.],
                        FAR,
                    );
                    let cost = bvh.intersect(&mut r);
                    assert!(r.hit.t == 1. && (r.hit.prim as usize) * 157 % 256 == i);
                    assert_eq!(
                        [
                            cost as u32,
                            r.hit.t.to_bits(),
                            r.hit.u.to_bits(),
                            r.hit.v.to_bits(),
                            r.hit.prim
                        ],
                        *hit,
                        "{label} ray {i}"
                    );
                }
                assert_eq!(bvh.primitive_indices().len(), n);
                for (i, &id) in ids.iter().enumerate() {
                    assert_eq!(bvh.primitive_indices()[i], id, "{label} raw id {i}");
                }
                bvh.compact_with_threads(1);
                assert_eq!(bvh.nodes().len(), nodes.len() + 1);
                let mut counts = vec![0; bvh.nodes().len()];
                for (i, node) in bvh.nodes().iter().enumerate().rev() {
                    if i == 1 {
                        continue;
                    }
                    counts[i] = if node.is_leaf() {
                        node.tri_count
                    } else {
                        let child = node.left_first as usize;
                        counts[child] + counts[child + 1]
                    };
                    let [x, y, z] = node.min.map(f32::to_bits);
                    let [a, b, c] = node.max.map(f32::to_bits);
                    assert_eq!(
                        [x, y, z, a, b, c, node.left_first, node.tri_count],
                        nodes[i.saturating_sub(1)],
                        "{label} compact node {i}"
                    );
                }
                assert_eq!(counts[0] as usize, n);
                if n == 110013 {
                    // Both depth-one subtrees exceed the slicing threshold.
                    assert!(counts[2] > 50000 && counts[3] > 50000);
                }
                for (i, &id) in reordered.iter().enumerate() {
                    assert_eq!(bvh.primitive_indices()[i], id, "{label} compact id {i}");
                }
            }
        }
    }
    for n in [49999, 50000, 38 * 38 * 38] {
        let grid = n > 50000;
        let mesh: Vec<Triangle> = (0..n)
            .map(|i| {
                if grid {
                    let x = (i % 38) as f32 * 2.;
                    let y = (i / 38 % 38) as f32 * 2.;
                    let z = (i / 38 / 38) as f32 * 2.;
                    [[x, y, z], [x + 1., y, z], [x, y + 1., z + 1.]]
                } else {
                    let x = (i % 125) as f32 * 2.;
                    let y = (i / 125 % 80) as f32 * 2.;
                    let w = if i % 200 == 0 { 128. } else { 1. };
                    [[x, y, 0.], [x + w, y, 0.], [x, y + 1., 0.]]
                }
            })
            .collect();
        let settings = BuildSettings {
            simd: Some(builder),
            binned_bvh: !grid,
            threads: 2,
            presplit_factor: (!grid).then_some(0.03),
            presplit_post_pass: false,
            bonsai: tinybvh_rust::BonsaiOptions {
                grid_prims: 1,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut tree = build(&mesh, settings, budget);
        assert!(tree.primitive_indices().len() > 50000);
        assert_eq!(tree.primitive_indices().len(), next() as usize);
        for (i, &id) in tree.primitive_indices().iter().enumerate() {
            assert_eq!(id, next(), "n={n} raw id {i}");
        }
        tree.compact_with_threads(1);
        assert_eq!(tree.nodes().len(), next() as usize);
        for (i, node) in tree.nodes().iter().enumerate() {
            if i == 1 {
                continue;
            }
            let [x, y, z] = node.min.map(f32::to_bits);
            let [a, b, c] = node.max.map(f32::to_bits);
            assert_eq!(
                [x, y, z, a, b, c, node.left_first, node.tri_count],
                std::array::from_fn(|_| next()),
                "n={n} compact node {i}"
            );
        }
        for (i, &id) in tree.primitive_indices().iter().enumerate() {
            assert_eq!(id, next(), "n={n} compact id {i}");
        }
    }
    assert!(words.next().is_none());
}
