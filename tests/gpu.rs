#[path = "../demo/src/minimal.rs"]
mod minimal;
use std::process::Command;
use tinybvh_rust::{
    BuildMethod, BuildOptions, Bvh, Gpu4Bvh, GpuBvh, GpuNode, Ray, VertexSlice, FAR,
};
#[test]
fn gpu_layout_and_host_traversal() {
    compare(false);
    compare(true);
}

fn compare(precomputed: bool) {
    assert_eq!(size_of::<GpuNode>(), 64);
    let exe = format!("target/gpu-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args(precomputed.then_some("-DCWBVH_COMPRESSED_TRIS"))
            .args([
                "-std=c++17",
                "-O2",
                "-pthread",
                "-ffp-contract=off",
                "-Icpp-reference",
                "tests/gpu.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let reference = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(reference.status.success());
    let mut input = reference.stdout.as_slice();
    let batch_mesh = minimal::triangles();
    let batch = GpuBvh::from_bvh(&Bvh::build(&batch_mesh));
    let mut random = minimal::stream();
    for _ in 0..8192 * 12 {
        random();
    }
    let mut rays = vec![minimal::ray(); 1024];
    for r in &mut rays {
        r.direction[1] = random() - 0.5;
    }
    let mut serial = rays.clone();
    assert_eq!(
        batch.occluded_batch(&rays, 0),
        batch.occluded_batch(&rays, 1)
    );
    assert_eq!(
        batch.intersect_batch(&mut rays, 0),
        batch.intersect_batch(&mut serial, 1)
    );
    assert_eq!(serial, rays);
    for (i, r) in rays.iter().enumerate() {
        let words = [
            r.hit.t.to_bits(),
            r.hit.u.to_bits(),
            r.hit.v.to_bits(),
            r.hit.prim,
        ];
        for word in words {
            assert_eq!(&input[..4], word.to_ne_bytes(), "batch ray {i}");
            input = &input[4..];
        }
    }
    weighted(&batch_mesh, &mut input, precomputed);
    let hardware = tinybvh_rust::Amd4Bvh::build_hq(&batch_mesh, 1);
    let packed = hardware.blocks();
    assert_eq!(
        u32::from_ne_bytes(input[..4].try_into().unwrap()) as usize,
        packed.len()
    );
    input = &input[4..];
    for (i, &word) in packed.iter().flatten().enumerate() {
        assert_eq!(
            word.to_ne_bytes(),
            input[..4],
            "AMD minimal example word {i}"
        );
        input = &input[4..];
    }
    let mut raw = std::fs::read("cpp-reference/testdata/bunny.bin").unwrap();
    if !precomputed {
        use tinybvh_rust::{Amd8Bvh, Triangle};
        let mesh: Vec<Triangle> = raw[4..]
            .as_chunks::<48>()
            .0
            .iter()
            .map(|tri| {
                std::array::from_fn(|v| {
                    std::array::from_fn(|d| {
                        let pos = v * 16 + d * 4;
                        f32::from_le_bytes(tri[pos..pos + 4].try_into().unwrap())
                    })
                })
            })
            .collect();
        for hq in [false, true] {
            let gfx = if hq {
                Amd8Bvh::build_hq(&mesh, 4)
            } else {
                Amd8Bvh::build(&mesh, 4)
            };
            assert_eq!(
                gfx.blocks().len(),
                u32::from_ne_bytes(input[..4].try_into().unwrap()) as usize
            );
            input = &input[4..];
            for (i, word) in gfx.blocks().iter().flatten().enumerate() {
                assert_eq!(word.to_ne_bytes(), input[..4], "GFX12 HQ={hq} word {i}");
                input = &input[4..];
            }
            let mut bytes = Vec::new();
            gfx.save(&mut bytes).unwrap();
            assert_eq!(Amd8Bvh::load(&bytes).unwrap().blocks(), gfx.blocks());
        }
    }
    let vertices = &mut raw[4..];
    for (i, v) in vertices.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        v[12..].copy_from_slice(&((i % 17) as f32).to_ne_bytes());
    }
    let count = vertices.len() / 48;
    let faces: Vec<_> = (0..count)
        .map(|i| std::array::from_fn(|k| (3 * count - 1 - i * 3 - k) as u32))
        .collect();
    for mode in 0..4 {
        let slice = VertexSlice::new(vertices, if mode == 0 { 3 } else { count * 3 }, 16).unwrap();
        let mut tree = Bvh::build_strided(
            slice,
            (mode == 3).then_some(&faces),
            BuildOptions {
                method: if mode == 1 {
                    BuildMethod::Midpoint
                } else {
                    BuildMethod::Binned
                },
                ..Default::default()
            },
        );
        let gpu = GpuBvh::from_bvh(&tree);
        let check = |input: &mut &[u8], actual: &[u8], name: &str| {
            let (a, b) = input.split_at(actual.len());
            if let Some(i) = a.iter().zip(actual).position(|(x, y)| x != y) {
                panic!(
                    "mode {mode} {name} byte {i}: Rust {} C++ {}",
                    actual[i], a[i]
                );
            }
            *input = b;
        };
        check(
            &mut input,
            &(gpu.nodes().len() as u32).to_ne_bytes(),
            "nodes",
        );
        check(&mut input, &gpu.node_bytes(), "node layout");
        let n = if mode == 0 { 0 } else { count * 3 };
        check(
            &mut input,
            &(n as u32).to_ne_bytes(),
            "ordered vertex count",
        );
        if mode == 0 {
            assert_eq!(gpu.vertices().len(), 3);
        } else {
            check(&mut input, &gpu.vertex_bytes(), "ordered vertex layout");
        }
        let wide = Gpu4Bvh::from_bvh(&tree);
        let mut serialized = Vec::new();
        wide.save(&mut serialized).unwrap();
        let wide = Gpu4Bvh::load(&serialized).unwrap();
        for four in [false, true] {
            if four {
                check(
                    &mut input,
                    &(wide.blocks().len() as u32).to_ne_bytes(),
                    "wide block count",
                );
                let data: Vec<_> = wide
                    .blocks()
                    .iter()
                    .flatten()
                    .flat_map(|v| v.to_ne_bytes())
                    .collect();
                check(&mut input, &data, "wide packed blocks");
            } else if mode == 0 {
                continue;
            }
            let root = tree.nodes()[0];
            let mut out = Vec::new();
            for y in 0..64 {
                for x in 0..64 {
                    let f = [(x as f32 + 0.5) / 64., (y as f32 + 0.5) / 64., 1.25];
                    let p =
                        std::array::from_fn(|k| root.min[k] + (root.max[k] - root.min[k]) * f[k]);
                    let mut ray = Ray::new(p, [0., -0., -1.], if x % 3 != 0 { FAR } else { 1. });
                    if four {
                        out.extend(wide.intersect(&mut ray).to_ne_bytes());
                    } else {
                        out.extend((gpu.is_occluded(&ray) as u32).to_ne_bytes());
                        out.extend(gpu.intersect(&mut ray).to_ne_bytes());
                    }
                    for val in [ray.hit.t, ray.hit.u, ray.hit.v] {
                        out.extend(val.to_ne_bytes());
                    }
                    out.extend(ray.hit.prim.to_ne_bytes());
                }
            }
            check(&mut input, &out, "rays");
        }
        let cw = if precomputed {
            tinybvh_rust::CwBvh::from_bvh_precomputed(&mut tree, 4)
        } else {
            tinybvh_rust::CwBvh::from_bvh(&mut tree, 4)
        };
        serialized.clear();
        cw.save(&mut serialized).unwrap();
        let cw = tinybvh_rust::CwBvh::load(&serialized).unwrap();
        for (name, blocks) in [
            ("CWBVH nodes", cw.node_blocks()),
            ("CWBVH triangles", cw.triangle_blocks()),
        ] {
            check(&mut input, &(blocks.len() as u32).to_ne_bytes(), name);
            let bytes: Vec<_> = blocks
                .iter()
                .flatten()
                .flat_map(|w| w.to_ne_bytes())
                .collect();
            check(&mut input, &bytes, name);
        }
        let root = tree.nodes()[0];
        let mut rays: Vec<_> = (0..4096)
            .map(|i| {
                let (x, y) = (i % 64, i / 64);
                let f = [
                    (x as f32 + 0.5) / 64.,
                    (y as f32 + 0.5) / 64.,
                    if y & 1 != 0 { 1.25 } else { -0.25 },
                ];
                let p = std::array::from_fn(|k| root.min[k] + (root.max[k] - root.min[k]) * f[k]);
                Ray::new(
                    p,
                    [
                        if x & 1 != 0 { 0.125 } else { -0.125 },
                        if x & 2 != 0 { 0.0625 } else { -0.0625 },
                        if y & 1 != 0 { -1. } else { 1. },
                    ],
                    if x % 3 != 0 { FAR } else { 1. },
                )
            })
            .collect();
        let shadow = cw.occluded_batch(&rays, 4);
        let costs = cw.intersect_batch(&mut rays, 4);
        let mut out = Vec::new();
        for (i, r) in rays.iter().enumerate() {
            out.extend(costs[i].to_ne_bytes());
            for v in [r.hit.t, r.hit.u, r.hit.v] {
                out.extend(v.to_ne_bytes());
            }
            out.extend(r.hit.prim.to_ne_bytes());
            assert_eq!(
                shadow[i],
                r.hit.t < if (i % 64) % 3 != 0 { FAR } else { 1. }
            );
        }
        check(&mut input, &out, "CWBVH rays");
        if !precomputed {
            let gfx = tinybvh_rust::Amd8Bvh::from_bvh(&mut tree, 4);
            check(
                &mut input,
                &(gfx.blocks().len() as u32).to_ne_bytes(),
                "GFX12 count",
            );
            serialized.clear();
            gfx.save(&mut serialized).unwrap();
            let loaded = tinybvh_rust::Amd8Bvh::load(&serialized).unwrap();
            assert_eq!(gfx.blocks(), loaded.blocks());
            check(
                &mut input,
                &serialized[840..],
                "GFX12 boxes and triangle pairs",
            );
            let amd = tinybvh_rust::Amd4Bvh::from_bvh(&mut tree, 4);
            serialized.clear();
            amd.save(&mut serialized).unwrap();
            let amd = tinybvh_rust::Amd4Bvh::load(&serialized).unwrap();
            check(
                &mut input,
                &(amd.blocks().len() as u32).to_ne_bytes(),
                "AMD block count",
            );
            let bytes: Vec<_> = amd
                .blocks()
                .iter()
                .flatten()
                .flat_map(|w| w.to_ne_bytes())
                .collect();
            check(&mut input, &bytes, "AMD BOX32 and triangles");
        }
    }
    assert!(input.is_empty());
}

#[test]
fn single_leaf_is_traceable() {
    let gpu = GpuBvh::from_bvh(&Bvh::build(&[[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]]));
    let mut ray = Ray::new([0.25, 0.25, 2.], [0., 0., -1.], FAR);
    assert!(gpu.is_occluded(&ray));
    gpu.intersect(&mut ray);
    assert_eq!(
        (ray.hit.t, ray.hit.u, ray.hit.v, ray.hit.prim),
        (2., 0.25, 0.25, 0)
    );
}

#[test]
fn transformed_triangle_rejects_parallel_and_zero_distance_hits() {
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
    let cw = tinybvh_rust::CwBvh::from_bvh_precomputed(&mut Bvh::build(&mesh), 1);
    assert_eq!(cw.triangle_stride(), 4);
    assert_eq!(cw.triangle_blocks().len(), 4);
    let mut ray = Ray::new([0.25, 0.25, 1.], [0., 0., -1.], FAR);
    cw.intersect(&mut ray);
    assert_eq!((ray.hit.t, ray.hit.u, ray.hit.v), (1., 0.25, 0.25));
    assert!(!cw.is_occluded(&Ray::new([0.25, 0.25, 0.], [0., 0., -1.], FAR)));
    assert!(!cw.is_occluded(&Ray::new([0.25, 0.25, 0.], [1., 0., 0.], FAR)));
    let flat = [[[1., 2., 3.]; 3]];
    let degenerate = tinybvh_rust::CwBvh::from_bvh_precomputed(&mut Bvh::build(&flat), 1);
    assert_eq!(degenerate.triangle_blocks(), &[[0; 4]; 4]);
}

fn weighted(mesh: &[tinybvh_rust::Triangle], input: &mut &[u8], precomputed: bool) {
    use tinybvh_rust::{BuildSettings, SahCosts};
    let costs = SahCosts {
        traversal: 1.75,
        intersection: 0.625,
    };
    let v = mesh.as_flattened();
    let faces: Vec<[u32; 3]> = (0..mesh.len())
        .map(|i| std::array::from_fn(|k| (v.len() - 1 - 3 * i - k) as u32))
        .collect();
    let bytes: Vec<_> = v
        .iter()
        .flat_map(|p| [p[0], p[1], p[2], 0., 99.])
        .flat_map(f32::to_ne_bytes)
        .collect();
    for mode in 0..4 {
        let settings = BuildSettings {
            costs,
            simd: None,
            threads: 4,
            use_spatial_splits: mode == 2,
            ..Default::default()
        };
        let gpu = match mode {
            0 => GpuBvh::build_configured(mesh, settings),
            1 => GpuBvh::build_indexed_configured(v, &faces, settings),
            2 => GpuBvh::build_strided_configured(
                VertexSlice::new(&bytes, v.len(), 20).unwrap(),
                Some(&faces),
                settings,
            ),
            _ => GpuBvh::from_bvh_with_costs(&Bvh::build(mesh), costs),
        };
        let mut output = Vec::new();
        output.extend((gpu.nodes().len() as u32).to_ne_bytes());
        output.extend(gpu.node_bytes());
        output.extend((gpu.vertices().len() as u32).to_ne_bytes());
        output.extend(gpu.vertex_bytes());
        let mut rays: Vec<_> = (0..1024)
            .map(|i| {
                Ray::new(
                    [0.5, 0.5, -1.],
                    [0.1, i as f32 / 1024. - 0.5, 2.],
                    if i % 3 == 0 { 0.65 } else { FAR },
                )
            })
            .collect();
        let shadows = gpu.occluded_batch(&rays, 4);
        let steps = gpu.intersect_batch(&mut rays, 4);
        for ((ray, shadow), cost) in rays.iter().zip(shadows).zip(steps) {
            output.extend((shadow as u32).to_ne_bytes());
            output.extend(cost.to_ne_bytes());
            for v in [ray.hit.t, ray.hit.u, ray.hit.v] {
                output.extend(v.to_ne_bytes());
            }
            output.extend(ray.hit.prim.to_ne_bytes());
        }
        let (expected, remaining) = input.split_at(output.len());
        if let Some(i) = expected.iter().zip(&output).position(|(a, b)| a != b) {
            panic!(
                "weighted GPU mode {mode} byte {i}, C++ {} Rust {}",
                expected[i], output[i]
            );
        }
        *input = remaining;
    }

    fn blocks(input: &mut &[u8], name: &str, data: &[[u32; 4]]) {
        assert_eq!(
            input.split_off(..4).unwrap(),
            (data.len() as u32).to_ne_bytes(),
            "{name} block count"
        );
        for (i, w) in data.iter().flatten().enumerate() {
            assert_eq!(
                input.split_off(..4).unwrap(),
                w.to_ne_bytes(),
                "{name} word {i}"
            );
        }
    }
    for mode in 0..3 {
        let settings = BuildSettings {
            costs,
            simd: None,
            threads: 4,
            use_spatial_splits: mode == 2,
            ..Default::default()
        };
        macro_rules! build {
            ($ty:ident) => {{
                let gpu = match mode {
                    0 => $ty::build_configured(mesh, settings),
                    1 => $ty::build_indexed_configured(v, &faces, settings),
                    _ => $ty::build_strided_configured(
                        VertexSlice::new(&bytes, v.len(), 20).unwrap(),
                        Some(&faces),
                        settings,
                    ),
                };
                assert_eq!(gpu.costs(), costs);
                gpu
            }};
        }
        use tinybvh_rust::{Amd4Bvh, Amd8Bvh, CwFormat};
        let format = CwFormat {
            precomputed,
            avx2_order: false,
        };
        let cw = match mode {
            0 => format.build(mesh, settings),
            1 => format.build_indexed(v, &faces, settings),
            _ => format.build_strided(
                VertexSlice::new(&bytes, v.len(), 20).unwrap(),
                Some(&faces),
                settings,
            ),
        };
        let trace = |input: &mut &[u8], name: &str, query: &dyn Fn(&mut Ray) -> i32| {
            for i in 0..1024 {
                let mut ray = Ray::new(
                    [0.5, 0.5, -1.],
                    [0.1, i as f32 / 1024. - 0.5, 2.],
                    if i % 3 == 0 { 0.65 } else { FAR },
                );
                let cost = query(&mut ray);
                for value in [
                    cost as u32,
                    ray.hit.t.to_bits(),
                    ray.hit.u.to_bits(),
                    ray.hit.v.to_bits(),
                    ray.hit.prim,
                ] {
                    assert_eq!(
                        input.split_off(..4).unwrap(),
                        value.to_ne_bytes(),
                        "{name} mode {mode} ray {i}"
                    );
                }
            }
        };
        assert_eq!(cw.costs(), costs);
        blocks(input, "CW nodes", cw.node_blocks());
        blocks(input, "CW triangles", cw.triangle_blocks());
        trace(input, "CW", &|ray| cw.intersect(ray));
        if precomputed {
            continue;
        }
        let four = build!(Gpu4Bvh);
        blocks(input, "GPU4", four.blocks());
        trace(input, "GPU4", &|ray| four.intersect(ray));
        blocks(input, "AMD4", build!(Amd4Bvh).blocks());
        blocks(input, "GFX12", build!(Amd8Bvh).blocks());
    }
}
