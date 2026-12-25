// Observe BVHBase metadata, including states which cannot be inferred by
// counting reachable nodes (e.g. MergeLeafs with a cap of one).
use std::{fs, process::Command};
use tinybvh_rust::BuildSettings;

macro_rules! snapshot {
    ($tree:expr, $stream:expr) => {{
        let t = &$tree;
        let actual = [
            t.cache_header(),
            t.is_refittable() as u32,
            t.is_rebuildable() as u32,
            t.may_have_holes() as u32,
            t.has_ordered_nodes() as u32,
            t.is_over_aabbs() as u32,
            t.is_over_indices() as u32,
            t.has_opacity_micro_maps() as u32,
        ];
        let expected: [u32; 8] = std::array::from_fn(|_| $stream.next().unwrap());
        assert_eq!(actual, expected, "{}", stringify!($tree));
    }};
}

macro_rules! compare {
    ($api:path, $f:ty, $idx:ty, $stream:ident) => {{
        use api::{Bvh, CpuBvh, DynamicCpuBvh, Triangle, VerboseBvh};
        use $api as api;
        let mut check = |n: usize| {
            let mut seed = 77u32;
            let mut mesh: Vec<Triangle> = (0..n)
                .map(|i| {
                    std::array::from_fn(|k| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        [
                            i as $f + (k == 1) as u8 as $f / 2.,
                            (k == 2) as u8 as $f,
                            (seed >> 24) as $f / 256.,
                        ]
                    })
                })
                .collect();
            if n == 127 {
                let data = fs::read("cpp-reference/testdata/bunny.bin").unwrap();
                for (v, raw) in mesh
                    .as_flattened_mut()
                    .iter_mut()
                    .zip(data[4..].as_chunks::<16>().0)
                {
                    *v = std::array::from_fn(|k| {
                        f32::from_le_bytes(raw[4 * k..4 * k + 4].try_into().unwrap()) as $f
                    });
                }
            }
            let vertices = mesh.as_flattened();
            let faces: Vec<[$idx; 3]> = (0..n as $idx)
                .map(|i| [3 * i, 3 * i + 1, 3 * i + 2])
                .collect();
            let maps = vec![1; n];
            let mut t = Bvh::build_indexed(vertices, &faces);
            snapshot!(t, $stream);
            t.set_opacity_micro_maps(&maps, 1);
            snapshot!(t, $stream);
            let mut file = Vec::new();
            t.save(&mut file, true).unwrap();
            snapshot!(Bvh::load(&file).unwrap(), $stream);
            let mut verbose = VerboseBvh::from_bvh(&t);
            snapshot!(verbose, $stream);
            verbose.merge_leaves(1);
            snapshot!(verbose, $stream);
            verbose.optimize(0, 8, 0.1);
            snapshot!(verbose, $stream);
            verbose.optimize(1, 8, 0.1);
            snapshot!(verbose, $stream);
            verbose.merge_leaves(1);
            verbose.compact();
            snapshot!(verbose, $stream);
            verbose.set_opacity_micro_maps(&[], 0);
            snapshot!(verbose, $stream);
            let mut copy = verbose.to_bvh();
            snapshot!(copy, $stream);
            copy.fit_leaves(8);
            snapshot!(copy, $stream);
            copy.compact();
            snapshot!(copy, $stream);
            let spatial = Bvh::build_hq(&mesh);
            snapshot!(spatial, $stream);
            snapshot!(VerboseBvh::from_bvh(&spatial), $stream);
            macro_rules! packed {
                ($m:literal) => {{
                    let settings = BuildSettings {
                        simd: None,
                        threads: 1,
                        ..Default::default()
                    };
                    let mut wide =
                        api::DynamicMbvh::<$m>::build_indexed(vertices, &faces, settings);
                    wide.set_opacity_micro_maps(&maps, 1);
                    let mut receiver = DynamicCpuBvh::from_mbvh(wide, settings);
                    let external = receiver.packed();
                    snapshot!(external, $stream);
                    file.clear();
                    external.save(&mut file).unwrap();
                    assert_eq!(file[4 + size_of::<$idx>() + 1], 0);
                    snapshot!(CpuBvh::<$m>::load(&file).unwrap(), $stream);
                    receiver.set_opacity_micro_maps(&[], 0);
                    snapshot!(receiver.packed(), $stream);
                    receiver.refit_indexed(vertices, &faces);
                    snapshot!(receiver.packed(), $stream);
                    snapshot!(receiver.intermediates().unwrap().wide(), $stream);
                    snapshot!(receiver.binary(), $stream);
                    let mut dynamic = DynamicCpuBvh::<$m>::build(
                        &mesh,
                        BuildSettings {
                            simd: None,
                            threads: 1,
                            ..Default::default()
                        },
                    );
                    snapshot!(dynamic.packed(), $stream);
                    macro_rules! layers {
                        () => {{
                            snapshot!(dynamic.packed(), $stream);
                            snapshot!(dynamic.intermediates().unwrap().wide(), $stream);
                            snapshot!(dynamic.binary(), $stream);
                        }};
                    }
                    dynamic.set_opacity_micro_maps(&maps, 1);
                    layers!();
                    dynamic.refit(&mesh);
                    layers!();
                    dynamic.optimize(1, 8);
                    layers!();
                    dynamic.set_opacity_micro_maps(&[], 0);
                    layers!();
                    let hq = CpuBvh::<$m>::build_hq_indexed(vertices, &faces, 1);
                    snapshot!(hq, $stream);
                    file.clear();
                    hq.save(&mut file).unwrap();
                    snapshot!(CpuBvh::<$m>::load(&file).unwrap(), $stream);
                }};
            }
            packed!(4);
            packed!(8);
        };
        for n in [1, 2, 37, 257, 127] {
            check(n);
        }
    }};
}

#[test]
fn base_flags_across_maintenance_conversion_and_cache() {
    let exe = format!("target/flags-{}", std::process::id());
    let file = format!("{exe}.bin");
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-pthread",
                "-ffp-contract=off",
                "-Icpp-reference",
                "tests/flags.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let out = Command::new(&exe).arg(&file).output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    fs::remove_file(exe).unwrap();
    fs::remove_file(file).unwrap();
    let (words, rest) = out.stdout.as_chunks::<4>();
    assert!(rest.is_empty());
    let mut stream = words.iter().copied().map(u32::from_ne_bytes);
    compare!(tinybvh_rust, f32, u32, stream);
    compare!(tinybvh_rust::double, f64, u64, stream);
    assert_eq!(stream.next(), None);
}
