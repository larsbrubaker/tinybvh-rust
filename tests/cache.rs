#[path = "support/cache_convert.rs"]
mod cache_convert;
use std::{fs, process::Command};

// Compare every serialized payload byte. For the C++ host object, restrict
// comparisons to named fields, excluding address values and uninitialized padding.
fn compare(a: &[u8], b: &[u8], w: usize, mode: &str) {
    assert_eq!(a.len(), b.len());
    let base = 4 + w;
    let cpu = mode.starts_with("cpu");
    let size = match (w, cpu) {
        _ if mode == "cw" => 848,
        _ if matches!(mode, "gpu4" | "amd" | "amd8") => 832,
        (4, true) => 832,
        (_, true) => 1000,
        (4, false) => 400,
        _ => 464,
    };
    let verts = if w == 4 { 192 } else { 240 };
    let next = if w == 4 { 264 } else { 320 };
    let s = 12 + w;
    let flags = 120 + 5 * w;
    let mut ranges = vec![
        0..6,
        8..s - 3,
        s..s + 2,
        s + 4..s + 10,
        s + 12..s + 18,
        s + 20..s + 35,
        s + 36..s + 52,
        120..124,
        120 + w..flags + 1,
        flags + 4..flags + 9,
        flags + 12..flags + 16 + 6 * w + 4,
    ];
    if mode == "cw" {
        ranges.extend([208..216, 832..833, 836..844]);
    } else if matches!(mode, "gpu4" | "amd" | "amd8") {
        ranges.extend([200..208, 824..825]);
    } else if cpu {
        ranges.extend([size - 16..size - 15, size - 12..size - 4]);
    } else {
        ranges.extend([verts + 8..verts + 8 + 2 * w, next..next + 2 * w]);
    }
    for range in ranges {
        for i in range {
            assert_eq!(
                a[base + i],
                b[base + i],
                "width {w}, {mode}, object offset {i}"
            );
        }
    }
    assert_eq!(&a[..base], &b[..base]);
    if let Some(pos) = a[base + size..]
        .iter()
        .zip(&b[base + size..])
        .position(|(x, y)| x != y)
    {
        panic!(
            "width {w}, {mode}, payload offset {pos}, C++ {}, Rust {}",
            a[base + size + pos],
            b[base + size + pos]
        );
    }
}

macro_rules! cases {
    ($api:path,$f:ty,$i:ty,$exe:expr) => {{
        use api::{Bvh, Ray, Triangle};
        use $api as api;
        let w = size_of::<$f>();
        let path = format!("target/cache-{}-{w}.bin", std::process::id());
        let mesh: Vec<Triangle> = (0..19)
            .map(|i| {
                let x = (2 * i) as $f;
                [[x, 0., -0.], [x + 1., 0., 0.], [x, 1., 0.]]
            })
            .collect();
        let faces: Vec<[$i; 3]> = (0..19).map(|i| [3 * i + 1, 3 * i + 2, 3 * i]).collect();
        for mode in [
            "soup",
            "presplit",
            "presplit_sweep",
            "indexed",
            "external",
            "indexed_external",
            "hq",
            "hq_indexed",
            "hq_external",
            "hq_indexed_external",
            "fit",
            "fit_root",
            "fit_indexed",
            "fit_external",
            "fit_indexed_external",
            "fit_compact",
            "fit_optimize",
            "configured",
            "configured_indexed",
            "split",
        ] {
            let mut mesh = mesh.clone();
            if mode.starts_with("presplit") {
                for tri in &mut mesh {
                    tri[1][0] += 0.5;
                }
            }
            let oracle = |op: &str| {
                assert!(
                    Command::new(&$exe)
                        .args([&w.to_string(), mode, &path, op])
                        .status()
                        .unwrap()
                        .success(),
                    "{mode} {op}"
                )
            };
            oracle("save");
            let indexed = mode.contains("indexed");
            let embedded = !mode.contains("external");
            let bytes = fs::read(&path).unwrap();
            let mut tree = if mode.starts_with("presplit") {
                Bvh::build_presplit(
                    &mesh,
                    tinybvh_rust::PresplitOptions {
                        factor: 1.5,
                        threads: 1,
                        full_sweep: mode == "presplit_sweep",
                        ..Default::default()
                    },
                )
            } else if mode.starts_with("configured") {
                use tinybvh_rust::{BonsaiOptions, BonsaiTopTree, BuildSettings};
                let settings = BuildSettings {
                    costs: tinybvh_rust::SahCosts {
                        traversal: 0.75,
                        intersection: 2.25,
                    },
                    simd: None,
                    threads: 1,
                    use_spatial_splits: true,
                    binned_bvh: true,
                    min_spatial_overlap: 0.025,
                    spatial_skip_smallest_axis: false,
                    presplit_post_pass: false,
                    bonsai: BonsaiOptions {
                        grid_prims: 96,
                        prune_factor: 0.375,
                        top_tree: BonsaiTopTree::Cheapest,
                    },
                    keep_splitting: true,
                    hq_leaf_prims: 4,
                    hq_bins: 13,
                    hq_odd_even: true,
                    post_optimize: indexed.then_some(3),
                    ..Default::default()
                };
                if indexed {
                    Bvh::build_indexed_configured(mesh.as_flattened(), &faces, settings)
                } else {
                    Bvh::build_configured(&mesh, settings)
                }
            } else {
                match (mode.starts_with("hq"), indexed) {
                    (false, false) => Bvh::build(&mesh),
                    (false, true) => Bvh::build_indexed(mesh.as_flattened(), &faces),
                    (true, false) => Bvh::build_hq(&mesh),
                    (true, true) => Bvh::build_hq_indexed(mesh.as_flattened(), &faces, 1, false),
                }
            };
            if mode.starts_with("fit") {
                tree.fit_leaves(if mode == "fit_root" { 32 } else { 4 });
                assert!(tree.nodes().len() > tree.node_count() as usize + 1);
                if mode == "fit_optimize" {
                    tree.optimize_with_threads(4, 8, 0.1, 1);
                }
                if mode == "fit_compact" {
                    tree.compact()
                }
            }
            if mode == "split" {
                tree.split_leaves(3)
            }
            let mut rust = Vec::new();
            tree.save(&mut rust, embedded).unwrap();
            for file in [&bytes, &rust] {
                let loaded = if embedded {
                    Bvh::load(file).unwrap()
                } else {
                    assert!(Bvh::load(file).is_err());
                    if indexed {
                        Bvh::load_indexed(file, mesh.as_flattened(), &faces).unwrap()
                    } else {
                        Bvh::load_with_mesh(file, &mesh).unwrap()
                    }
                };
                assert_eq!(loaded.nodes(), tree.nodes());
                assert_eq!(loaded.primitive_indices(), tree.primitive_indices());
                assert_eq!(loaded.is_indexed(), indexed);
                if mode.starts_with("configured") {
                    assert_eq!(loaded.sah_cost().to_bits(), tree.sah_cost().to_bits());
                    let mut saved = Vec::new();
                    loaded.save(&mut saved, true).unwrap();
                    let start = 4 + w + 12 + w;
                    let hq = 4 + w + 120 + 5 * w + 4;
                    for range in [start..start + 52, hq..hq + 12] {
                        assert_eq!(saved[range.clone()], rust[range]);
                    }
                }
                for i in 0..20 {
                    let mut a = Ray::new([(2 * i) as $f + 0.25, 0.25, 2.], [0., 0., -1.], 100.);
                    let mut b = a;
                    assert_eq!(tree.intersect(&mut a), loaded.intersect(&mut b));
                    assert_eq!(a, b);
                    assert_eq!(a.hit.t.to_bits(), b.hit.t.to_bits());
                    assert_eq!(a.hit.u.to_bits(), b.hit.u.to_bits());
                    assert_eq!(a.hit.v.to_bits(), b.hit.v.to_bits());
                }
                assert!(Bvh::load_with_mesh(file, &mesh[1..]).is_err());
                assert_eq!(Bvh::load_with_mesh(file, &mesh).is_ok(), !indexed);
                assert_eq!(
                    Bvh::load_indexed(file, mesh.as_flattened(), &faces).is_ok(),
                    indexed
                );
            }
            compare(&bytes, &rust, w, mode);
            fs::write(&path, &rust).unwrap();
            oracle("load");
        }
        macro_rules! packed_cases {
            ($lanes:literal) => {{
                type Cpu = api::CpuBvh<'static, $lanes>;
                for suffix in ["", "_indexed", "_hq", "_hq_indexed", "_weighted_indexed"] {
                    let mode = format!("cpu{}{}", $lanes, suffix);
                    let oracle = |op: &str| {
                        assert!(
                            Command::new(&$exe)
                                .args([&w.to_string(), &mode, &path, op])
                                .status()
                                .unwrap()
                                .success(),
                            "{mode} {op}"
                        )
                    };
                    oracle("save");
                    let bytes = fs::read(&path).unwrap();
                    let cpu = match suffix {
                        "_weighted_indexed" => Cpu::build_indexed_configured(
                            mesh.as_flattened(),
                            &faces,
                            tinybvh_rust::BuildSettings {
                                simd: None,
                                threads: 1,
                                use_spatial_splits: true,
                                binned_bvh: true,
                                spatial_skip_smallest_axis: false,
                                costs: tinybvh_rust::SahCosts {
                                    traversal: 2.35,
                                    intersection: 0.7,
                                },
                                ..Default::default()
                            },
                        ),
                        "" => Cpu::build(&mesh, 1),
                        "_indexed" => Cpu::build_indexed(mesh.as_flattened(), &faces, 1),
                        "_hq" => Cpu::build_hq(&mesh, 1),
                        _ => Cpu::build_hq_indexed(mesh.as_flattened(), &faces, 1),
                    };
                    let mut rust = Vec::new();
                    cpu.save(&mut rust).unwrap();
                    compare(&bytes, &rust, w, &mode);
                    for file in [&bytes, &rust] {
                        let loaded = Cpu::load(file).unwrap();
                        assert_eq!(loaded.costs(), cpu.costs());
                        assert_eq!(loaded.lines(), cpu.lines());
                        assert_eq!(loaded.node_count(), cpu.node_count());
                        assert_eq!(loaded.sah_cost().to_bits(), cpu.sah_cost().to_bits());
                        for i in 0..20 {
                            let mut a =
                                Ray::new([(2 * i) as $f + 0.25, 0.25, 2.], [0., 0., -1.], 100.);
                            let mut b = a;
                            assert_eq!(cpu.is_occluded(&a), loaded.is_occluded(&b));
                            assert_eq!(cpu.intersect(&mut a), loaded.intersect(&mut b));
                            assert_eq!(a, b);
                        }
                    }
                    fs::write(&path, &rust).unwrap();
                    oracle("load");
                }
            }};
        }
        packed_cases!(4);
        packed_cases!(8);
        let raw = fs::read("cpp-reference/testdata/bunny.bin").unwrap();
        let mesh: Vec<Triangle> = raw[4..]
            .as_chunks::<48>()
            .0
            .iter()
            .map(|record| {
                std::array::from_fn(|v| {
                    std::array::from_fn(|k| {
                        let start = v * 16 + k * 4;
                        f32::from_le_bytes(record[start..start + 4].try_into().unwrap()) as $f
                    })
                })
            })
            .collect();
        let bunny = |op: &str| {
            assert!(Command::new(&$exe)
                .args([&w.to_string(), "bunny", &path, op])
                .status()
                .unwrap()
                .success())
        };
        bunny("save");
        let bytes = fs::read(&path).unwrap();
        let loaded = Bvh::load(&bytes).unwrap();
        assert_eq!(loaded.primitive_indices().len(), 69766);
        let tree = Bvh::build_hq(&mesh);
        let mut rust = Vec::new();
        tree.save(&mut rust, true).unwrap();
        compare(&bytes, &rust, w, "bunny");
        fs::write(&path, &rust).unwrap();
        bunny("load");
        fs::remove_file(path).unwrap();
    }};
}

#[test]
fn cpp_cache_both_directions() {
    fs::create_dir_all("target").unwrap();
    let exe = format!("target/cache-cpp-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-O2",
                "-std=c++17",
                "-pthread",
                "-ffp-contract=off",
                "-Icpp-reference",
                "tests/cache.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    cases!(tinybvh_rust::double, f64, u64, exe);
    cases!(tinybvh_rust, f32, u32, exe);
    gpu_caches(&exe, false, false);
    fs::remove_file(exe).unwrap();
}

#[test]
fn malformed_files_are_rejected_before_traversal() {
    use tinybvh_rust::Bvh;
    let mesh: Vec<_> = (0..4)
        .map(|i| {
            let x = 2. * i as f32;
            [[x, 0., 0.], [x + 1., 0., 0.], [x, 1., 0.]]
        })
        .collect();
    let tree = Bvh::build(&mesh);
    let mut bytes = Vec::new();
    tree.save(&mut bytes, true).unwrap();
    for cut in 0..bytes.len() {
        assert!(Bvh::load(&bytes[..cut]).is_err(), "accepted prefix {cut}");
    }
    assert!(tinybvh_rust::double::Bvh::load(&bytes).is_err());
    let root = 408;
    let ids = root + 32 * tree.nodes().len();
    let mut damage = |pos: usize, value: u32| {
        let old = bytes[pos..pos + 4].to_vec();
        bytes[pos..pos + 4].copy_from_slice(&value.to_ne_bytes());
        assert!(Bvh::load(&bytes).is_err(), "accepted {pos}={value}");
        bytes[pos..pos + 4].copy_from_slice(&old);
    };
    damage(0, 0);
    damage(4, u32::MAX);
    damage(8 + 128, u32::MAX);
    damage(8 + 136, u32::MAX);
    damage(8 + 232, 1);
    damage(root + 12, 1);
    damage(root + 12, u32::MAX);
    damage(root + 2 * 32 + 12, 2);
    damage(root + 3 * 32 + 12, tree.nodes()[2].left_first);
    damage(root + 4 * 32 + 28, u32::MAX);
    damage(ids, 4);
    damage(ids, tree.primitive_indices()[1]);
    damage(ids + 16, u32::MAX);
    let faces = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]];
    let mut bytes = Vec::new();
    Bvh::build_indexed(mesh.as_flattened(), &faces)
        .save(&mut bytes, true)
        .unwrap();
    *bytes.last_mut().unwrap() = 255;
    assert!(Bvh::load(&bytes).is_err());
}

#[test]
fn strided_vertices_preserve_fourth_component_and_padding_is_omitted() {
    use tinybvh_rust::{BuildOptions, Bvh, GpuBvh, VertexSlice};
    let mut raw = vec![];
    for record in [
        [0f32, 0., 0., -0., 91.],
        [1., 0., 0., 11., 92.],
        [0., 1., 0., 12., 93.],
    ] {
        for x in record {
            raw.extend(x.to_ne_bytes());
        }
    }
    let vertices = VertexSlice::new(&raw, 3, 20).unwrap();
    let faces = [[1, 2, 0]];
    let tree = Bvh::build_strided(vertices, Some(&faces), BuildOptions::default());
    let mut bytes = vec![];
    tree.save(&mut bytes, true).unwrap();
    let loaded = Bvh::load(&bytes).unwrap();
    let mut second = Vec::new();
    loaded.save(&mut second, true).unwrap();
    assert_eq!(&bytes[408..], &second[408..]);
    let mut expected: Vec<_> = raw
        .as_chunks::<20>()
        .0
        .iter()
        .flat_map(|record| record[..16].iter().copied())
        .collect();
    for i in faces[0] {
        expected.extend(i.to_ne_bytes());
    }
    assert!(bytes.ends_with(&expected));
    assert_eq!(
        GpuBvh::from_bvh(&tree).vertices(),
        GpuBvh::from_bvh(&loaded).vertices()
    );
    assert!(Bvh::load_strided(&bytes, vertices, Some(&faces)).is_ok());
    assert!(Bvh::load_strided(&bytes, vertices, None).is_err());
}

#[test]
fn packed_invalid_addresses_and_layouts() {
    use tinybvh_rust::CpuBvh;
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
    let mut four = Vec::new();
    CpuBvh::<4>::build(&mesh, 1).save(&mut four).unwrap();
    assert!(CpuBvh::<8>::load(&four).is_err());
    assert!(CpuBvh::<4>::load(&four[..four.len() - 1]).is_err());
    let start = 8 + 832;
    for (offset, value) in [
        (start + 96, 0),
        (start + 96, 0x5fffffff),
        (start + 128 + 144, 1),
    ] {
        let mut bad = four.clone();
        bad[offset..offset + 4].copy_from_slice(&u32::to_ne_bytes(value));
        assert!(CpuBvh::<4>::load(&bad).is_err());
    }
    // All four ranks selecting the same child is not an octant permutation.
    four[start + 112..start + 128].fill(0);
    assert!(CpuBvh::<4>::load(&four).is_err());
    let mut eight = Vec::new();
    CpuBvh::<8>::build(&mesh, 1).save(&mut eight).unwrap();
    let null = eight.len() - 192;
    eight[null] = 1;
    assert!(CpuBvh::<8>::load(&eight).is_err());
}

fn gpu_caches(exe: &str, transformed: bool, avx2: bool) {
    cache_convert::check(
        exe,
        tinybvh_rust::CwFormat {
            precomputed: transformed,
            avx2_order: avx2,
        },
    );
    use tinybvh_rust::{Amd4Bvh, Amd8Bvh, Bvh, CwBvh, Gpu4Bvh, Ray};
    let path = format!(
        "target/cache-{}-{transformed}-{avx2}.gpu",
        std::process::id()
    );
    let mesh: Vec<_> = (0..19)
        .map(|i| {
            let x = 2. * i as f32;
            [[x, 0., -0.], [x + 1., 0., 0.], [x, 1., 0.]]
        })
        .collect();
    for case in [
        "gpu4",
        "amd",
        "amd8",
        "cw",
        "gpu4_weighted",
        "amd_weighted",
        "amd8_weighted",
        "cw_weighted",
    ] {
        let mode = case.trim_end_matches("_weighted");
        let weighted = mode != case;
        let settings = tinybvh_rust::BuildSettings {
            simd: None,
            threads: 1,
            use_spatial_splits: true,
            binned_bvh: true,
            spatial_skip_smallest_axis: false,
            costs: tinybvh_rust::SahCosts {
                traversal: 2.35,
                intersection: 0.7,
            },
            ..Default::default()
        };
        if (transformed || avx2) && mode != "cw" {
            continue;
        }
        let oracle = |op: &str| {
            assert!(
                Command::new(exe)
                    .args(["4", case, &path, op])
                    .status()
                    .unwrap()
                    .success(),
                "{mode} {op}"
            )
        };
        oracle("save");
        let bytes = fs::read(&path).unwrap();
        let mut tree = Bvh::build(&mesh);
        let mut rust = Vec::new();
        match mode {
            "gpu4" => {
                let gpu = if weighted {
                    Gpu4Bvh::build_configured(&mesh, settings)
                } else {
                    Gpu4Bvh::from_bvh(&tree)
                };
                gpu.save(&mut rust).unwrap();
                let loaded = Gpu4Bvh::load(&bytes).unwrap();
                assert_eq!(gpu.costs(), loaded.costs());
                let mut r = Ray::new([0.25, 0.25, 2.], [0., 0., -1.], 10.);
                assert_eq!(gpu.intersect(&mut r.clone()), loaded.intersect(&mut r));
                assert_eq!(loaded.blocks(), gpu.blocks());
                let mut bad = bytes.clone();
                bad[840 + 48..840 + 52].copy_from_slice(&u32::MAX.to_ne_bytes());
                assert!(Gpu4Bvh::load(&bad).is_err());
            }
            "amd8" => {
                let gpu = if weighted {
                    Amd8Bvh::build_configured(&mesh, settings)
                } else {
                    Amd8Bvh::build(&mesh, 1)
                };
                gpu.save(&mut rust).unwrap();
                assert_eq!(gpu.blocks(), Amd8Bvh::load(&bytes).unwrap().blocks());
                for at in [840, 844, 848, 867, 883, bytes.len() - 1] {
                    let mut bad = bytes.clone();
                    bad[at] ^= 0xff;
                    assert!(Amd8Bvh::load(&bad).is_err(), "corrupt byte {at}");
                }
            }
            "amd" => {
                let gpu = if weighted {
                    Amd4Bvh::build_configured(&mesh, settings)
                } else {
                    Amd4Bvh::build(&mesh, 1)
                };
                gpu.save(&mut rust).unwrap();
                let loaded = Amd4Bvh::load(&bytes).unwrap();
                assert_eq!(loaded.blocks(), gpu.blocks());
                assert!(loaded.has_aligned_nodes());
                let mut bad = bytes.clone();
                bad[840..844].copy_from_slice(&5u32.to_ne_bytes());
                assert!(Amd4Bvh::load(&bad).is_err());
            }
            _ => {
                let gpu = if weighted {
                    tinybvh_rust::CwFormat {
                        precomputed: transformed,
                        avx2_order: avx2,
                    }
                    .build(&mesh, settings)
                } else if avx2 {
                    CwBvh::from_bvh_avx2_order(&mut tree, 1, transformed)
                } else if transformed {
                    CwBvh::from_bvh_precomputed(&mut tree, 1)
                } else {
                    CwBvh::from_bvh(&mut tree, 1)
                };
                gpu.save(&mut rust).unwrap();
                let loaded = CwBvh::load(&bytes).unwrap();
                assert_eq!(loaded.node_blocks(), gpu.node_blocks());
                assert_eq!(loaded.triangle_blocks(), gpu.triangle_blocks());
                assert_eq!(loaded.triangle_stride(), gpu.triangle_stride());
                for i in 0..19 {
                    let mut r = Ray::new([2. * i as f32 + 0.25, 0.25, 2.], [0., 0., -1.], 10.);
                    loaded.intersect(&mut r);
                    assert_eq!((r.hit.prim, r.hit.t), (i, 2.));
                }
                let mut bad = bytes.clone();
                bad[856 + 24..856 + 32].fill(255);
                assert!(CwBvh::load(&bad).is_err());
            }
        }
        compare(&bytes, &rust, 4, mode);
        fs::write(&path, &rust).unwrap();
        oracle("load");
    }
    fs::remove_file(path).unwrap();
}

#[test]
fn compressed_cache_both_directions() {
    fs::create_dir_all("target").unwrap();
    let exe = format!("target/cache-transformed-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-O2",
                "-std=c++17",
                "-pthread",
                "-ffp-contract=off",
                "-DCWBVH_COMPRESSED_TRIS",
                "-Icpp-reference",
                "tests/cache.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    gpu_caches(&exe, true, false);
    fs::remove_file(exe).unwrap();
}

// Distributed with the pinned source. These were produced with another
// object layout but the same 19200 cache version and the same block formats.
#[test]
fn upstream_cache_files() {
    use tinybvh_rust::{Amd4Bvh, Amd8Bvh, Bvh, CpuBvh, CwBvh, Ray, FAR};
    for name in [
        "conference",
        "conference_bvh",
        "conference_bvhgpu",
        "conference_opt",
        "cryteksponza",
        "cryteksponza_opt",
        "conference_bvh4cpu",
        "conference_bvh8cpu",
        "cryteksponza_bvh4cpu",
        "conference_bvh8cwbvh",
        "conference_bvh4amdhw",
        "conference_cwbvh8amdhw",
    ] {
        let bytes = fs::read(format!("cpp-reference/testdata/{name}.bvh")).unwrap();
        let mut saved = Vec::new();
        let mut rays: Vec<_> = (0..128)
            .map(|i| Ray::new([0., 0., 0.], [1., (i as f32 - 64.) / 128., -0.2], FAR))
            .collect();
        macro_rules! check {
            ($ty:ty,$($args:expr),*)=>{{
                let tree=<$ty>::load(&bytes).unwrap_or_else(|e|panic!("{name}: {e}"));
                tree.save(&mut saved,$($args),*).unwrap();
                let restored=<$ty>::load(&saved).unwrap();
                for ray in &mut rays {
                    let mut other=*ray;
                    assert_eq!(tree.is_occluded(ray),restored.is_occluded(ray));
                    assert_eq!(tree.intersect(ray),restored.intersect(&mut other));
                    assert_eq!(*ray,other);
                }
            }}
        }
        let (old, new) = match bytes[3] {
            1 => {
                check!(Bvh, true);
                (392, 400)
            }
            5 => {
                check!(CpuBvh<4>,);
                (808, 832)
            }
            8 => {
                check!(CpuBvh<8>,);
                (808, 832)
            }
            7 => {
                check!(CwBvh,);
                (824, 848)
            }
            11 => {
                let tree = Amd8Bvh::load(&bytes).unwrap();
                tree.save(&mut saved).unwrap();
                assert_eq!(tree.blocks(), Amd8Bvh::load(&saved).unwrap().blocks());
                (808, 832)
            }
            10 => {
                let tree = Amd4Bvh::load(&bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
                assert!(!tree.has_aligned_nodes());
                tree.save(&mut saved).unwrap();
                assert_eq!(tree.blocks(), Amd4Bvh::load(&saved).unwrap().blocks());
                (808, 832)
            }
            _ => unreachable!(),
        };
        assert!(
            bytes[8 + old..] == saved[8 + new..],
            "{name} changed payload"
        );
    }
}

// Symmetric children leave a zero-cost center lane. The pinned x86
// permutation prefers -0 over +0, while the scalar scan keeps the first tie.
#[test]
fn signed_zero_slot_order() {
    use tinybvh_rust::{Bvh, CwBvh};
    let mesh: Vec<_> = (0..19)
        .map(|i| {
            let x = 2. * i as f32;
            [[x, 0., -0.], [x + 1., 0., 0.], [x, 1., 0.]]
        })
        .collect();
    let mut tree = Bvh::build(&mesh);
    let scalar = CwBvh::from_bvh(&mut tree, 1);
    assert_eq!(scalar.node_blocks()[11][2..], [0x222120, 0x2423]);
    let avx = CwBvh::from_bvh_avx2_order(&mut tree, 1, false);
    assert_eq!(avx.node_blocks()[11][2..], [0x2120, 0x242322]);
    assert_eq!(
        avx.node_blocks()[12],
        [0xffff2000, 0xff406080, 0xffff0000, 0xff000000]
    );
}

#[cfg(target_arch = "x86_64")]
#[test]
fn avx2_cache_both_directions() {
    if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
        return;
    }
    fs::create_dir_all("target").unwrap();
    let exe = format!("target/cache-avx2-{}", std::process::id());
    for transformed in [false, true] {
        assert!(
            Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
                .args([
                    "-O2",
                    "-std=c++17",
                    "-pthread",
                    "-ffp-contract=off",
                    "-mavx2",
                    "-mfma",
                    "-DCACHE_AVX2"
                ])
                .args(transformed.then_some("-DCWBVH_COMPRESSED_TRIS"))
                .args(["-Icpp-reference", "tests/cache.cpp", "-o", &exe])
                .status()
                .unwrap()
                .success()
        );
        gpu_caches(&exe, transformed, true);
    }
    fs::remove_file(exe).unwrap();
}

#[test]
fn validate_detached_fit_children_and_reset_untrusted_hint() {
    use tinybvh_rust::Bvh;
    let mesh: Vec<_> = (0..32)
        .map(|i| {
            let x = i as f32;
            [[x, 0., 0.], [x + 0.5, 0., 0.], [x, 1., 0.]]
        })
        .collect();
    let mut b = Bvh::build(&mesh);
    b.fit_leaves(4);
    let mut file = Vec::new();
    b.save(&mut file, true).unwrap();
    let reachable = b.collect_nodes(0);
    let detached = (2..b.nodes().len())
        .find(|&i| !reachable.contains(&(i as u32)))
        .unwrap();
    let offset = 408 + 32 * detached;
    for (start, count) in [(u32::MAX, 2), (0, u32::MAX), (detached as u32, 0), (2, 0)] {
        let mut bad = file.clone();
        bad[offset + 12..offset + 16].copy_from_slice(&start.to_ne_bytes());
        bad[offset + 28..offset + 32].copy_from_slice(&count.to_ne_bytes());
        assert!(Bvh::load(&bad).is_err());
    }
    file[16..20].copy_from_slice(&1u32.to_ne_bytes());
    let mut restored = Bvh::load(&file).unwrap();
    restored.split_leaves(1);
    restored.compact();
    assert_eq!(restored.leaf_count(), mesh.len() as u32);
    assert_eq!(restored.nodes().len(), 2 * mesh.len());
}
