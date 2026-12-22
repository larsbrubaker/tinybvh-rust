use std::{fs, process::Command};
use tinybvh_rust::BuildSettings;

fn flags(bytes: &[u8], width: usize) -> [u32; 2] {
    let at = 4 + width + 12 + width + 42;
    [bytes[at] as u32, bytes[at + 1] as u32]
}

macro_rules! compare {
    ($api:path,$f:ty,$idx:ty,$m:literal,$stream:ident) => {{
        use api::{Bvh, CpuBvh, DynamicCpuBvh, DynamicMbvh, Mbvh, Triangle};
        use $api as api;
        for n in [1usize, 37, 127] {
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

            for discard in [false, true] {
                for minimize in [false, true] {
                    let settings = BuildSettings {
                        discard_intermediates: discard,
                        minimize_mem_use: minimize,
                        simd: None,
                        threads: 1,
                        ..Default::default()
                    };
                    let binary = Bvh::build_configured(&mesh, settings);
                    let mut file = Vec::new();
                    binary.save(&mut file, true).unwrap();
                    let mut actual = flags(&file, size_of::<$idx>()).to_vec();
                    let loaded = Bvh::load(&file).unwrap();
                    let mut again = Vec::new();
                    loaded.save(&mut again, true).unwrap();
                    assert_eq!(flags(&again, size_of::<$idx>()), actual[..]);
                    let from_file = DynamicMbvh::<$m>::load(&file).unwrap();
                    actual.extend([
                        from_file.wide().nodes().len() as u32,
                        from_file.wide().allocated_nodes() as u32,
                    ]);
                    for compact in [false, true] {
                        let wide = Mbvh::<$m>::from_bvh_with_pool(
                            &binary,
                            Default::default(),
                            compact,
                            minimize,
                        );
                        actual.extend([wide.nodes().len() as u32, wide.allocated_nodes() as u32]);
                    }
                    let moved = if n == 37 {
                        vec![mesh[0]; n]
                    } else {
                        mesh.clone()
                    };
                    for external in 0..3 {
                        let mut dynamic = if external == 0 {
                            DynamicCpuBvh::<$m>::build(&mesh, settings)
                        } else {
                            let source = DynamicMbvh::build(
                                &mesh,
                                BuildSettings {
                                    discard_intermediates: discard ^ (external == 2),
                                    minimize_mem_use: minimize ^ (external == 2),
                                    ..settings
                                },
                            );
                            DynamicCpuBvh::<$m>::from_mbvh(source, settings)
                        };
                        for step in 0..if external == 0 && discard { 1 } else { 3 } {
                            if step == 1 {
                                dynamic.refit(&moved);
                            }
                            if step == 2 {
                                dynamic.optimize(1, 8);
                            }
                            let cpu = dynamic.packed();
                            file.clear();
                            cpu.save(&mut file).unwrap();
                            actual.extend(flags(&file, size_of::<$idx>()));
                            let cached = CpuBvh::<$m>::load(&file).unwrap();
                            again.clear();
                            cached.save(&mut again).unwrap();
                            assert_eq!(
                                flags(&again, size_of::<$idx>()),
                                flags(&file, size_of::<$idx>())
                            );
                            assert_eq!(cpu.lines(), cached.lines());
                            let source = dynamic.intermediates();
                            let ids = source.map_or(&[][..], |s| s.primitive_indices());
                            actual.extend([
                                cpu.is_rebuildable() as u32,
                                source.is_some_and(|s| !s.wide().nodes().is_empty()) as u32,
                                source.is_some_and(|s| !s.binary().nodes().is_empty()) as u32,
                                (!ids.is_empty()) as u32,
                                ids.len() as u32,
                                source.map_or(0, |s| s.wide().nodes().len()) as u32,
                                source.map_or(0, |s| s.wide().allocated_nodes()) as u32,
                                cpu.lines().len() as u32,
                            ]);
                            let allocation = 4
                                + size_of::<$idx>()
                                + if size_of::<$idx>() == 4 { 832 } else { 1000 }
                                - 12;
                            actual.push(u32::from_ne_bytes(
                                file[allocation..allocation + 4].try_into().unwrap(),
                            ));
                            if external == 0 && step == 0 {
                                assert_eq!(
                                    cpu.lines(),
                                    CpuBvh::<$m>::build_configured(&mesh, settings).lines()
                                );
                            }
                        }
                    }
                    let expected: Vec<_> = $stream.by_ref().take(actual.len()).collect();
                    assert_eq!(
                        actual,
                        expected,
                        "{} BVH{} n={n} discard={discard} minimize={minimize}",
                        stringify!($f),
                        $m
                    );
                }
            }
        }
    }};
}
#[test]
fn memory_settings() {
    let exe = format!("target/memory-{}", std::process::id());
    let file = format!("{exe}.bin");
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-pthread",
                "-ffp-contract=off",
                "-Icpp-reference",
                "tests/memory_settings.cpp",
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

    compare!(tinybvh_rust, f32, u32, 4, stream);
    compare!(tinybvh_rust, f32, u32, 8, stream);
    compare!(tinybvh_rust::double, f64, u64, 4, stream);
    compare!(tinybvh_rust::double, f64, u64, 8, stream);
    assert_eq!(stream.next(), None);
}

#[test]
fn refit_preserves_reserved_blocks_until_reload() {
    use tinybvh_rust::{CpuBvh, DynamicCpuBvh};
    let original = std::array::from_fn::<_, 8, _>(|i| {
        let x = i as f32 * 10.;
        [[x, 0., 0.], [x + 1., 0., 0.], [x, 1., 0.]]
    });
    let moved = [original[0]; 8];
    let mut tree = DynamicCpuBvh::<4>::build(
        &original,
        BuildSettings {
            simd: None,
            threads: 1,
            ..Default::default()
        },
    );
    let blocks = tree.packed().lines().len();
    tree.refit(&moved);
    let used = tree.packed().lines().len();
    assert!(used < blocks);
    let mut file = Vec::new();
    tree.packed().save(&mut file).unwrap();
    let allocated = |bytes: &[u8]| u32::from_ne_bytes(bytes[828..832].try_into().unwrap()) as usize;
    assert_eq!(allocated(&file), blocks);
    let mut again = Vec::new();
    CpuBvh::<4>::load(&file).unwrap().save(&mut again).unwrap();
    assert_eq!(allocated(&again), used);
}

#[test]
fn untrusted_cache_cannot_request_an_unbounded_wide_pool() {
    use tinybvh_rust::{Bvh, Mbvh};
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]; 8];
    let mut file = Vec::new();
    Bvh::build(&mesh).save(&mut file, true).unwrap();
    // Four-byte header, four-byte count, then allocatedNodes at BVH+124.
    file[132..136].copy_from_slice(&u32::MAX.to_ne_bytes());
    // A presplit cache can declare more source fragments than remaining
    // references. Only the actual slots in this file bound spare storage.
    file[4..8].copy_from_slice(&128u32.to_ne_bytes());
    file[140..144].copy_from_slice(&128u32.to_ne_bytes());
    let tree = Bvh::load(&file).unwrap();
    let wide = Mbvh::<8>::from_bvh_with_pool(&tree, Default::default(), false, false);
    assert_eq!(wide.allocated_nodes(), 3 * mesh.len() + 2);
}
