use std::process::Command;
use tinybvh_rust::{
    BuildSettings, Bvh, CwBvh, CwFormat, CwKernel, DynamicCwBvh, Ray, SahCosts, Triangle,
    VertexSlice,
};

fn mesh(n: usize) -> Vec<Triangle> {
    let mut seed = 47u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 16) as f32 / 65536.
    };
    (0..n)
        .map(|_| {
            let base = [next(), next(), next()];
            std::array::from_fn(|_| base.map(|x| x + next() * 0.25))
        })
        .collect()
}

fn compare(format: CwFormat) {
    let exe = format!(
        "target/cw-dynamic-{}-{}-{}",
        std::process::id(),
        format.precomputed,
        format.avx2_order
    );
    let mut cxx = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()));
    if format.avx2_order {
        cxx.args(["-mavx2", "-mfma"]);
    } else {
        cxx.arg("-DTINYBVH_NO_SIMD");
    }
    assert!(cxx
        .args(format.precomputed.then_some("-DCWBVH_COMPRESSED_TRIS"))
        .args([
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-pthread",
            "-Icpp-reference",
            "tests/cwbvh_dynamic.cpp",
            "-o",
            &exe
        ])
        .status()
        .unwrap()
        .success());
    let result = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let mut records = result
        .stdout
        .as_chunks::<4>()
        .0
        .iter()
        .map(|x| u32::from_ne_bytes(*x));
    for n in [1, 37, 127, 257, 509, 1021, 4097, 8193] {
        let geometry = mesh(n);
        let vertices = geometry.as_flattened();
        let indices: Vec<_> = (0..3 * n as u32).rev().collect();
        let faces = indices.as_chunks::<3>().0;
        let mut raw = Vec::new();
        for (i, v) in vertices.iter().enumerate() {
            for x in v {
                raw.extend(x.to_ne_bytes());
            }
            raw.extend((i as f32).to_ne_bytes());
            raw.extend([0; 16]);
        }
        let slice = VertexSlice::new(&raw, 3 * n, 32).unwrap();
        let cfg = BuildSettings {
            simd: None,
            threads: if n == 8193 { 4 } else { 1 },
            use_spatial_splits: matches!(n, 257 | 509 | 1021 | 8193),
            costs: if n == 1 {
                SahCosts::default()
            } else {
                SahCosts {
                    traversal: 1.75,
                    intersection: 0.625,
                }
            },
            ..Default::default()
        };
        let mut tree = match n {
            37 | 509 => DynamicCwBvh::build_indexed(vertices, faces, cfg, format),
            1021 | 4097 => DynamicCwBvh::build_strided(slice, Some(faces), cfg, format),
            127 | 8193 => DynamicCwBvh::build_strided(slice, None, cfg, format),
            _ => DynamicCwBvh::build(&geometry, cfg, format),
        };
        tree.set_opacity_micro_maps(&vec![0; 2 * n], 7);
        for pass in 0..3 {
            if pass == 1 {
                tree.optimize(1, 8);
            }
            if pass == 2 {
                tree.set_opacity_micro_maps(&[], 0);
                tree.optimize(3, 2);
            }
            let mut check = |actual, label: &str| {
                assert_eq!(
                    actual,
                    records.next().unwrap(),
                    "{format:?} n={n} pass={pass} {label}"
                )
            };
            let binary = tree.binary();
            check(binary.nodes().len() as u32, "binary count");
            for (i, node) in binary.nodes().iter().enumerate() {
                if i == 1 {
                    continue;
                }
                for x in node.min {
                    check(x.to_bits(), "min");
                }
                check(node.left_first, "first");
                for x in node.max {
                    check(x.to_bits(), "max");
                }
                check(node.tri_count, "count");
                assert!(node.tri_count <= 3);
            }
            check(binary.primitive_indices().len() as u32, "index count");
            for &id in binary.primitive_indices() {
                check(id, "index");
            }
            check(tree.wide().nodes().len() as u32, "wide count");
            assert_eq!(
                tree.sah_cost().to_bits(),
                tree.subtree_sah_cost(0).to_bits()
            );
            for i in 0..tree.wide().nodes().len() {
                check(tree.subtree_sah_cost(i as u32).to_bits(), "SAH");
            }
            let packed = tree.packed();
            assert_eq!(packed.costs(), cfg.costs);

            let mut bytes = Vec::new();
            packed.save(&mut bytes).unwrap();
            check(
                u32::from_ne_bytes(bytes[188..192].try_into().unwrap()),
                "opacity resolution",
            );
            check(packed.allocated_blocks() as u32, "node capacity");
            check(
                u32::from_ne_bytes(bytes[848..852].try_into().unwrap()),
                "triangle capacity",
            );
            for blocks in [packed.node_blocks(), packed.triangle_blocks()] {
                check(blocks.len() as u32, "blocks");
                for &word in blocks.iter().flatten() {
                    check(word, "block data");
                }
            }
            for i in 0..256 {
                let mut r = Ray::new(
                    [(i % 16) as f32 / 16., (i / 16) as f32 / 16., 2.],
                    [if i % 2 == 0 { 0.015625 } else { -0. }, -0.03125, -1.],
                    if i % 3 == 0 { 1. } else { 4. },
                );
                check(packed.is_occluded(&r) as u32, "shadow");
                check(packed.intersect(&mut r) as u32, "cost");
                for word in [
                    r.hit.t.to_bits(),
                    r.hit.u.to_bits(),
                    r.hit.v.to_bits(),
                    r.hit.prim,
                ] {
                    check(word, "hit");
                }
            }
        }
    }
    assert_eq!(records.len(), 0);
}

#[test]
fn cwbvh_build_optimize_sah() {
    for precomputed in [false, true] {
        compare(CwFormat {
            precomputed,
            avx2_order: false,
        });
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            compare(CwFormat {
                precomputed,
                avx2_order: true,
            });
        }
    }
}

#[test]
fn repacking_keeps_settings_kernel_and_format() {
    let triangles = mesh(257);
    for avx2_order in [false, true] {
        let format = CwFormat {
            avx2_order,
            precomputed: true,
        };
        let settings = BuildSettings {
            simd: None,
            threads: 1,
            costs: SahCosts {
                traversal: 1.25,
                intersection: 0.75,
            },
            hq_bins: 19,
            ..Default::default()
        };
        let mut tree = DynamicCwBvh::build(&triangles, settings, format);
        let mut bytes = Vec::new();
        tree.packed().save(&mut bytes).unwrap();
        let mut expected = Vec::new();
        format
            .build(&triangles, settings)
            .save(&mut expected)
            .unwrap();
        assert_eq!(bytes, expected);
        tree.set_kernel(CwKernel::OpenClFused);
        tree.optimize(2, 8);
        let mut reference =
            DynamicCwBvh::from_bvh(Bvh::build_configured(&triangles, settings), 1, format);
        reference.optimize(2, 8);
        reference.set_kernel(CwKernel::OpenClFused);
        let packed = tree.into_packed();
        let mut bytes = Vec::new();
        packed.save(&mut bytes).unwrap();
        let loaded = CwBvh::load(&bytes).unwrap();
        assert_eq!(loaded.costs(), settings.costs);
        assert_eq!(
            loaded.triangle_blocks(),
            reference.packed().triangle_blocks()
        );
        assert_eq!(loaded.node_blocks(), reference.packed().node_blocks());
        for i in 0..256 {
            let mut a = Ray::new([0.5, 0.5, 2.], [i as f32 / 256. - 0.5, 0.125, -1.], 5.);
            let mut b = a;
            packed.intersect(&mut a);
            reference.packed().intersect(&mut b);
            assert_eq!(a, b);
        }
    }
}
