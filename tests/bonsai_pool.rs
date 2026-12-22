use std::{fs, process::Command};
use tinybvh_rust::{BuildSettings, Bvh, Mbvh, SimdBuildOptions, SimdBuilder, Triangle};

#[test]
fn bonsai_pool() {
    let Some(builder) = SimdBuilder::native() else {
        return;
    };
    let exe = format!("target/bonsai-pool-{}", std::process::id());
    let mut cmd = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()));
    if builder == SimdBuilder::Avx {
        cmd.arg("-mavx");
    }
    assert!(cmd
        .args([
            "-std=c++17",
            "-O2",
            "-pthread",
            "-ffp-contract=off",
            "-Icpp-reference",
            "tests/bonsai_pool.cpp",
            "-o",
            &exe
        ])
        .status()
        .unwrap()
        .success());
    let out = Command::new(&exe).output().unwrap();
    fs::remove_file(exe).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let (words, rest) = out.stdout.as_chunks::<4>();
    assert!(rest.is_empty());
    let mut stream = words.iter().copied().map(u32::from_ne_bytes);
    for n in [1, 2, 17, 128, 257, 4097] {
        let mut seed = 77u32;
        let mut mesh: Vec<Triangle> = (0..n)
            .map(|_| {
                std::array::from_fn(|_| {
                    std::array::from_fn(|_| {
                        seed = 1664525u32.wrapping_mul(seed).wrapping_add(1013904223);
                        (seed >> 16) as f32 / 65536.
                    })
                })
            })
            .collect();
        if n == 257 {
            let data = fs::read("cpp-reference/testdata/bunny.bin").unwrap();
            for (v, b) in mesh
                .as_flattened_mut()
                .iter_mut()
                .zip(data[4..].as_chunks::<16>().0)
            {
                *v = std::array::from_fn(|i| {
                    f32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap())
                });
            }
        }
        for mode in 0..6 {
            let settings = BuildSettings {
                threads: 1,
                use_spatial_splits: matches!(mode, 1 | 3 | 5),
                presplit_factor: (2..=4).contains(&mode).then_some(0.375),
                binned_bvh: mode >= 4,
                ..Default::default()
            };
            let expected: [u32; 4] = std::array::from_fn(|_| stream.next().unwrap());
            let check = |mut tree: Bvh<'_>| {
                if !tree.has_ordered_nodes() {
                    tree.compact();
                }
                let wide = Mbvh::<4>::from_bvh_with_pool(&tree, Default::default(), false, false);
                let mut cache = Vec::new();
                tree.save(&mut cache, true).unwrap();
                let allocated = u32::from_ne_bytes(cache[132..136].try_into().unwrap());
                assert_eq!(
                    [
                        allocated,
                        tree.nodes().len() as u32,
                        tree.primitive_indices().len() as u32,
                        wide.allocated_nodes() as u32
                    ],
                    expected,
                    "n={n} mode={mode}"
                );
            };
            check(Bvh::build_configured(&mesh, settings));
            if mode != 5 {
                let options = SimdBuildOptions {
                    threads: 1,
                    bonsai: (!settings.binned_bvh).then_some(settings.bonsai),
                    presplit_factor: settings.presplit_factor,
                    spatial_splits: settings.use_spatial_splits,
                    ..SimdBuildOptions::new(builder)
                };
                check(Bvh::build_simd(&mesh, options));
            }
        }
    }

    let data: Vec<Triangle> = (0..2048)
        .map(|i| {
            let side = if i % 2 == 0 { -1. } else { 1. };
            let (x, r) = if i % 5 < 3 {
                (side * 0.5, 10.5)
            } else {
                (side * 8., 1.)
            };
            [[x - r, 0., 0.], [x + r, 0., 0.], [x, 1., 0.]]
        })
        .collect();
    for reuse in [false, true] {
        let mut slot = tinybvh_rust::MbvhSlot::<4>::default();
        let settings = BuildSettings {
            threads: 1,
            ..Default::default()
        };
        if reuse {
            slot.rebuild(&data, settings);
        }
        slot.rebuild(
            &data[..1025],
            BuildSettings {
                use_spatial_splits: true,
                ..settings
            },
        );
        let binary = slot.binary().unwrap();
        let words: [u32; 4] = std::array::from_fn(|_| stream.next().unwrap());
        assert_eq!(
            [
                binary.allocated_nodes() as u32,
                binary.nodes().len() as u32,
                binary.primitive_indices().len() as u32,
                slot.wide().unwrap().nodes().len() as u32
            ],
            words,
            "reuse={reuse}"
        );
        let ids: Vec<_> = stream.by_ref().take(words[2] as usize).collect();
        assert_eq!(binary.primitive_indices(), ids);
    }
    assert_eq!(stream.next(), None);
}
