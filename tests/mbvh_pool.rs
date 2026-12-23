use std::{fs, process::Command};
use tinybvh_rust::BuildSettings;

macro_rules! cases {
    ($api:path, $f:ty, $i:ty, $m:literal, $input:ident) => {{
        use b::{Bvh, DynamicMbvh, Mbvh, MbvhSlot, VerboseBvh, WideOptions};
        use $api as b;
        let data = fs::read("cpp-reference/testdata/bunny.bin").unwrap();
        let mesh: Vec<b::Triangle> = data[4..]
            .as_chunks::<48>()
            .0
            .iter()
            .take(257)
            .map(|tri| {
                std::array::from_fn(|v| {
                    std::array::from_fn(|k| {
                        let at = v * 16 + k * 4;
                        f32::from_ne_bytes(tri[at..at + 4].try_into().unwrap()) as $f
                    })
                })
            })
            .collect();
        let faces: Vec<[$i; 3]> = (0..7).map(|i| [i * 3, i * 3 + 1, i * 3 + 2]).collect();
        for minimize in [false, true] {
            let settings = BuildSettings {
                simd: None,
                threads: 1,
                minimize_mem_use: minimize,
                ..Default::default()
            };
            let mut stage = 0;
            let mut check = |slot: &MbvhSlot<'_, $m>| {
                let mut actual = [0usize; 7];
                if let Some(binary) = slot.binary() {
                    let wide = slot.wide().unwrap();
                    let extra = Mbvh::<$m>::from_bvh_with_pool(
                        binary,
                        WideOptions::default(),
                        false,
                        minimize,
                    );
                    let mut cache = Vec::new();
                    binary.save(&mut cache, true).unwrap();
                    let at = 4 + 2 * size_of::<$i>() + 120;
                    let capacity =
                        <$i>::from_ne_bytes(cache[at..at + size_of::<$i>()].try_into().unwrap())
                            as usize;
                    actual = [
                        wide.nodes().len(),
                        wide.allocated_nodes(),
                        binary.nodes().len(),
                        capacity,
                        extra.nodes().len(),
                        extra.allocated_nodes(),
                        binary.primitive_indices().len(),
                    ];
                }
                let w = slot.wide_state();
                let b = slot.binary_state();
                assert_eq!(
                    &actual[..4],
                    &[
                        w.used_nodes as usize,
                        w.allocated_nodes as usize,
                        b.used_nodes as usize,
                        b.allocated_nodes as usize
                    ]
                );
                let expected: [usize; 7] = std::array::from_fn(|_| {
                    let (bytes, rest) = $input.split_at(size_of::<$i>());
                    $input = rest;
                    <$i>::from_ne_bytes(bytes.try_into().unwrap()) as usize
                });
                assert_eq!(
                    actual,
                    expected,
                    "{} M={} stage={stage} minimize={minimize}",
                    stringify!($f),
                    $m
                );
                stage += 1;
            };
            let mut owned = MbvhSlot::default();
            owned.rebuild(&mesh[..127], settings);
            check(&owned);
            owned.rebuild_indexed(mesh[..7].as_flattened(), &faces, settings);
            check(&owned);
            owned.rebuild(&mesh, settings);
            check(&owned);
            owned.rebuild(
                &mesh[..17],
                BuildSettings {
                    use_spatial_splits: true,
                    ..settings
                },
            );
            check(&owned);
            let mut moved = owned.release_ownership().unwrap();
            check(&owned);
            owned.rebuild(&mesh[..1], settings);
            check(&owned);
            moved.rebuild(&mesh[..37], settings);
            check(&moved);
            let mut alias = MbvhSlot::reference_from(&moved);
            check(&alias);
            alias.drop_reference();
            check(&alias);
            alias.rebuild(&mesh[..3], settings);
            check(&alias);
            let binary = Bvh::build_configured(&mesh[..127], settings);
            let mut external =
                MbvhSlot::from_bvh_with_pool(&binary, WideOptions::default(), true, minimize);
            check(&external);
            external.rebuild(&mesh[..5], settings);
            check(&external);
            external.rebuild(&mesh[..1], settings);
            check(&external);
            let mut file = Vec::new();
            binary.save(&mut file, true).unwrap();
            let mut loaded = MbvhSlot::from(DynamicMbvh::load(&file).unwrap());
            check(&loaded);
            loaded.rebuild(&mesh[..11], settings);
            check(&loaded);
            loaded.rebuild(&mesh[..3], settings);
            check(&loaded);
            let verbose = VerboseBvh::from_bvh(&binary);
            let retained = MbvhSlot::from(DynamicMbvh::from_bvh(verbose.to_bvh(), 0, false, 1));
            check(&retained);
            let mut fresh = MbvhSlot::from(DynamicMbvh::from_bvh(
                Bvh::from_verbose(&verbose).unwrap(),
                0,
                false,
                1,
            ));
            check(&fresh);
            fresh.rebuild(&mesh[..7], settings);
            check(&fresh);
            let bytes: Vec<_> = mesh
                .as_flattened()
                .as_flattened()
                .iter()
                .flat_map(|f| f.to_ne_bytes())
                .collect();
            let mut seed = 175u32;
            for _ in 0..16 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let n = 1 + ((seed >> 16) % 257) as usize;
                let stride = size_of::<b::Vec3>();
                let slice = b::VertexSlice::new(&bytes, 3 * n, stride).unwrap();
                fresh.rebuild_strided(slice, None, settings);
                check(&fresh);
            }
        }
    }};
}

#[test]
fn mbvh_pool_across_rebuilds() {
    let exe = format!("target/mbvh-pool-{}", std::process::id());
    let path = format!("{exe}.cache");
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-pthread",
                "-ffp-contract=off",
                "-Icpp-reference",
                "tests/mbvh_pool.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let out = Command::new(&exe).arg(&path).output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    fs::remove_file(&exe).unwrap();
    fs::remove_file(path).unwrap();
    let mut input = out.stdout.as_slice();
    cases!(tinybvh_rust, f32, u32, 4, input);
    cases!(tinybvh_rust, f32, u32, 8, input);
    cases!(tinybvh_rust::double, f64, u64, 4, input);
    cases!(tinybvh_rust::double, f64, u64, 8, input);
    assert!(input.is_empty());
}

#[test]
fn exact_queue_matches_level_decoder() {
    macro_rules! compare {
        ($api:path, $float:ty) => {{
            use $api as b;
            let mesh: Vec<b::Triangle> = (0..4097)
                .map(|i| {
                    let x = ((i * 137) % 4097) as $float;
                    [[x, -0., 1.], [x + 0.5, 1., 1.], [x, 1., 0.]]
                })
                .collect();
            fn check<const M: usize>(tree: &b::Bvh<'_>) {
                let weights: Vec<_> = (0..tree.nodes().len())
                    .map(|i| (1 + i % 13) as $float)
                    .collect();
                for threads in [1, 4] {
                    for leaf_limit in [0, 8, 8192] {
                        let options = b::WideOptions {
                            threads,
                            leaf_limit,
                            quads: leaf_limit != 0,
                            probabilities: (leaf_limit == 8).then_some(&weights),
                            ..Default::default()
                        };
                        let exact = b::Mbvh::<M>::from_bvh_with_pool(tree, options, true, true);
                        let level = b::Mbvh::<M>::from_bvh_with_pool(tree, options, true, false);
                        assert_eq!(exact.allocated_nodes(), exact.nodes().len());
                        assert_eq!(exact.nodes().len(), level.nodes().len());
                        for (a, b) in exact.nodes().iter().zip(level.nodes()) {
                            assert_eq!(a.min.map(<$float>::to_bits), b.min.map(<$float>::to_bits));
                            assert_eq!(a.max.map(<$float>::to_bits), b.max.map(<$float>::to_bits));
                            assert_eq!(a, b);
                        }
                    }
                }
            }
            for n in [1, 4097] {
                let mut tree = b::Bvh::build_quick(&mesh[..n]);
                check::<4>(&tree);
                check::<8>(&tree);
                if n > 1 {
                    tree.merge_leaves(4);
                    check::<4>(&tree);
                    check::<8>(&tree);
                }
            }
        }};
    }
    compare!(tinybvh_rust, f32);
    compare!(tinybvh_rust::double, f64);
}
