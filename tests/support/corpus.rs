use super::*;
use tinybvh_rust::{BuildMethod, BuildOptions};
pub fn run(exe: &str, watertight: bool) {
    let mut seed = 0x19200u32;
    let mut number = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed as i32) as Float / 536870912.
    };
    let base = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let mut scenes = vec![
        vec![base],
        vec![base; 7],
        vec![base, base.map(|[x, y, _]| [x, y, -1.])],
        vec![[[-0., 0., 0.]; 3]],
        vec![base, base.map(|[x, y, _]| [x, y, 1.])],
    ];
    for n in [2, 3, 8, 31, 128, 513] {
        scenes.push(
            (0..n)
                .map(|_| std::array::from_fn(|_| std::array::from_fn(|_| number())))
                .collect::<Vec<Triangle>>(),
        );
    }
    scenes.push(
        minimal::triangles()
            .into_iter()
            .map(|tri| tri.map(|v| v.map(|x| x as Float)))
            .collect(),
    );
    // A real mesh from the submodule, in upstream bvhvec4 storage.
    let raw = std::fs::read("cpp-reference/testdata/bunny.bin").unwrap();
    let amount = u32::from_le_bytes(raw[..4].try_into().unwrap()) as usize;
    assert_eq!(raw.len(), 4 + 48 * amount);
    scenes.push(
        raw[4..]
            .as_chunks::<48>()
            .0
            .iter()
            .map(|bytes| {
                std::array::from_fn(|v| {
                    std::array::from_fn(|k| {
                        let i = 16 * v + 4 * k;
                        f32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as Float
                    })
                })
            })
            .collect(),
    );
    let mut rays = vec![
        Ray::new(
            minimal::ray().origin.map(|v| v as Float),
            minimal::ray().direction.map(|v| v as Float),
            FAR,
        ),
        Ray::new([0.25, 0.25, 2.], [0., -0., -1.], FAR),
        Ray::new([0., 0., 1.], [-0., 0., -1.], 1.),
        Ray::new([0., 0., 0.], [0., 1e-38, 1.], FAR),
        Ray::new([0.5, 0.5, 2.], [0., 0., -2.], FAR),
    ];
    if WIDTH == 8 {
        let x = 1e10 as Float;
        scenes.push(vec![[[x, 0., 1.], [x + 0.001, 0., 1.], [x, 0.001, 1.]]]);
        rays.push(Ray::new([x + 0.0001, 0.0001, 0.], [0., -0., 1.], FAR));
        rays.push(Ray::new([1., 0., 1.], [1e-310_f64 as Float, 1., -0.], FAR));
    }
    // A parallel ray on the outer slab and one on the diagonal edge.
    rays.push(Ray::new([1., 0., -0.5], [0., 0., -1.], FAR));
    rays.push(Ray::new([0.5, 0.5, -0.5], [0., 0., -1.], FAR));
    for _ in 0..1024 {
        rays.push(Ray::new(
            std::array::from_fn(|_| number()),
            std::array::from_fn(|_| number()),
            FAR,
        ));
    }
    // Reach the same point from every octant, including an exact hit cutoff.
    // Vary one component through signed zero and the reciprocal clamp.
    for octant in 0..8 {
        for x in [0., 1e-38, 0.125] {
            let d: [Float; 3] = std::array::from_fn(|k| {
                let magnitude = [x, 0.25, 1.][k];
                if octant & (1 << k) == 0 { -magnitude } else { magnitude }
            });
            let o = [0.25 - d[0], 0.25 - d[1], -d[2]];
            for limit in [1., 2.] {
                rays.push(Ray::new(o, d, limit));
            }
        }
    }
    let mut data = Vec::new();
    for scene in &scenes {
        data.extend((scene.len() as u32).to_ne_bytes());
        data.extend((rays.len() as u32).to_ne_bytes());
        for x in scene.iter().flatten().flatten() {
            data.extend(x.to_ne_bytes())
        }
        for r in &rays {
            for x in r.origin.into_iter().chain(r.direction).chain([r.hit.t]) {
                data.extend(x.to_ne_bytes())
            }
        }
    }
    for mode in [
        "presplit",
        "presplit_sweep",
        "presplit_sweep_refit",
        "presplit_sweep_indexed_refit",
        "presplit_raw",
        "presplit_indexed",
        "hq",
        "hq_force",
        "weighted",
        "weighted_free",
        "weighted_merge_force",
        "weighted_sweep",
        "weighted_zero_sweep",
        "weighted_hq",
        "weighted_hploc",
        "weighted_presplit",
        "weighted_post",
        "settings_axes",
        "settings_low",
        "settings_high",
        "settings_min_bins",
        "settings_max_bins",
        "settings_alternating",
        "settings_low_axes_indexed",
        "settings_low_axes_strided_indexed",
        "settings_ignore_presplit",
        "settings_hploc",
        "settings_sweep",
        "settings_post",
        "settings_post_axes",
        "hq32",
        "hq_odd",
        "hq_quad_force",
        "hq_indexed",
        "neon_indexed",
        "neon_strided",
        "neon_strided_indexed",
        "bonsai_indexed",
        "bonsai_strided",
        "bonsai_strided_indexed",
        "bonsai_sweep",
        "bonsai_hploc",
        "bonsai_grid",
        "bonsai_cheapest",
        "bonsai",
        "bonsai_refit",
        "bonsai_force",
        "neon",
        "neon_force",
        "hploc",
        "strided",
        "strided_indexed",
        "strided_hq",
        "strided_hq_indexed",
        "strided_quick",
        "strided_refit",
        "opacity",
        "indexed_opacity",
        "fit",
        "split",
        "merge",
        "compact",
        "presplit_compact",
        "instances",
        "instances_mixed",
        "instances_weighted",
        "instances_mixed_weighted_force",
        "quick",
        "sah",
        "indexed",
        "refit",
        "indexed_refit",
        "quick_force",
        "sah_force",
        "sweep",
        "sweep_force",
    ] {
        if (mode.starts_with("neon") || mode.starts_with("bonsai"))
            && (WIDTH != 4 || !cfg!(target_arch = "aarch64"))
        {
            continue;
        }
        if watertight
            && !matches!(
                mode,
                "quick" | "indexed" | "opacity" | "indexed_opacity" | "instances"
            )
        {
            continue;
        }
        let data = data.clone();
        let mut child = Command::new(exe)
            .arg(WIDTH.to_string())
            .arg(mode)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut stdin = child.stdin.take().unwrap();
        let writer = std::thread::spawn(move || stdin.write_all(&data));
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "{mode} {WIDTH} {} {:?}",
            out.status,
            String::from_utf8_lossy(&out.stdout[out.stdout.len().saturating_sub(160)..])
        );
        writer.join().unwrap().unwrap();
        let (bytes, remainder) = out.stdout.as_chunks::<WIDTH>();
        let mut words = bytes.iter();
        for (s, scene) in scenes.iter().enumerate() {
            let vertices = scene.as_flattened();
            let faces: Vec<_> = (0..scene.len())
                .map(|i| std::array::from_fn(|k| (vertices.len() - 1 - 3 * i - k) as Index))
                .collect();
            let moved: Vec<Triangle> = scene
                .iter()
                .map(|tri| tri.map(|[x, y, z]| [x, y, z + 0.375]))
                .collect();

            let stride = if WIDTH == 4 { 32 } else { 56 };
            let packed = |mesh: &[Triangle]| {
                let mut result = Vec::new();
                if mode.contains("strided") {
                    for p in mesh.as_flattened() {
                        for &v in p {
                            result.extend(v.to_ne_bytes());
                        }
                        result.resize(result.len() + stride - 3 * WIDTH, 0xa5);
                    }
                }
                result
            };
            let bytes = packed(scene);
            let moved_bytes = packed(&moved);
            let words_map: Vec<_> = (0..2 * scene.len() as u32)
                .map(|i| i.wrapping_mul(2654435761).wrapping_add(0x3918ca1))
                .collect();
            let mut blas;
            let (mut four, eight);
            let mut instances = Vec::new();
            let mut rays = rays.clone();
            if mode.starts_with("instances") {
                blas = if mode.contains("weighted") {
                    Bvh::build_configured(scene, tinybvh_rust::BuildSettings {
                        simd: None,
                        threads: 1,
                        costs: tinybvh_rust::SahCosts { traversal: 0.75, intersection: 1.125 },
                        ..Default::default()
                    })
                } else { Bvh::build_with_threads(scene, 1) };
                blas.set_watertight(watertight);
                let mixed = mode.starts_with("instances_mixed");
                four = mixed.then(|| CpuBvh::<4>::build(scene, 4));
                eight = mixed.then(|| CpuBvh::<8>::build(scene, 4));
                if let Some(cpu) = four.as_mut() {
                    cpu.set_arm_kernel(cfg!(target_arch = "aarch64"));
                }
                for j in 0..7 {
                    let x = j as Float;
                    let transform = [
                        1. + x * 0.15,
                        x * (-0.125),
                        0.,
                        (x - 3.) * 1.25,
                        -(x * (-0.125)),
                        1.,
                        0.,
                        0.75,
                        0.,
                        0.,
                        1. - x * 0.25,
                        x * (-0.375),
                        0.,
                        0.,
                        0.,
                        1.,
                    ];
                    let mut inst = match j % 3 {
                        1 if mixed => Instance::from_cpu4(four.as_ref().unwrap(), transform),
                        2 if mixed => Instance::from_cpu8(eight.as_ref().unwrap(), transform),
                        _ => Instance::new(&blas, transform),
                    };
                    inst.mask = if j == 4 { 0 } else { 1 << (j % 3) };
                    if mode.contains("weighted") && j >= 3 { inst.mask <<= 29; }
                    instances.push(inst);
                }
                for (i, r) in rays.iter_mut().enumerate() {
                    let low = (i % 8) as u32;
                    let bits = low | (low << 29) | 0x78000;
                    if !mode.contains("weighted") {
                        r.mask = low;
                    } else if i % 3 == 0 {
                        *r = Ray::with_mask(r.origin, r.direction, r.hit.t, bits);
                    } else {
                        r.mask = if i % 3 == 1 { bits } else { bits & 0xffff0000 };
                    }
                }
            }
            for (i, r) in rays.iter_mut().enumerate() {
                if i & 1 != 0 { r.inst_idx = !(i as Index); }
                if i & 2 != 0 { r.hit.inst = (i + 17) as Index; }
            }
            let build = |threads| {
                let mut tree = match mode {
                    name if name.starts_with("presplit") => {
                        let options = tinybvh_rust::PresplitOptions {
                            threads,
                            full_sweep: mode.starts_with("presplit_sweep"),
                            post_pass: mode != "presplit_raw",
                            ..Default::default()
                        };
                        if matches!(mode, "presplit_indexed" | "presplit_sweep_indexed_refit") {
                            Bvh::build_presplit_indexed(
                                vertices,
                                &faces,
                                tinybvh_rust::PresplitOptions {
                                    factor: 0.7,
                                    ..options
                                },
                            )
                        } else {
                            Bvh::build_presplit(scene, options)
                        }
                    }
                    name if name.starts_with("weighted") => {
                        Bvh::build_configured(scene,tinybvh_rust::BuildSettings {
                            threads, simd:None,
                            costs:tinybvh_rust::SahCosts {
                                traversal: if name=="weighted_free" {0.} else {1.7},
                                intersection: match name {"weighted_zero_sweep"=>0., "weighted_sweep"=>1.3, _=>0.85},
                            },
                            keep_splitting:name.ends_with("force"),
                            use_full_sweep:name.ends_with("sweep"),
                            use_spatial_splits:matches!(name,"weighted_hq"|"weighted_post"),
                            use_hploc:name=="weighted_hploc",
                            presplit_factor:(name=="weighted_presplit").then_some(0.3),
                            post_optimize:(name=="weighted_post").then_some(5),
                            ..Default::default()
                        })
                    }
                    name if name.starts_with("settings_") => {
                        let hploc = matches!(name, "settings_hploc" | "settings_sweep");
                        let settings = tinybvh_rust::BuildSettings {
                            threads,
                            simd: (name != "settings_post").then_some(tinybvh_rust::SimdBuilder::Neon),
                            binned_bvh: true,
                            hq_bins: match name {
                                "settings_min_bins" => 2,
                                "settings_max_bins" => 128,
                                "settings_alternating" | "settings_low_axes_strided_indexed" => 13,
                                _ => 8,
                            },
                            hq_odd_even: matches!(name,"settings_alternating"|"settings_low_axes_strided_indexed"),
                            use_spatial_splits: name != "settings_post",
                            min_spatial_overlap: if name.contains("low") {0.} else if name == "settings_high" {1.} else {0.001},
                            spatial_skip_smallest_axis: !name.contains("axes"),
                            use_hploc: hploc,
                            use_full_sweep: name == "settings_sweep",
                            presplit_factor: (hploc || name == "settings_ignore_presplit").then_some(0.3),
                            post_optimize: name.contains("post").then_some(4),
                            ..Default::default()
                        };
                        if name.contains("strided") {
                            let view=VertexSlice::new(&bytes,vertices.len(),stride).unwrap();
                            Bvh::build_strided_configured(view,Some(&faces),settings)
                        } else if name.ends_with("indexed") {
                            Bvh::build_indexed_configured(vertices,&faces,settings)
                        } else {
                            Bvh::build_configured(scene,settings)
                        }
                    }
                    "hq" | "hq_force" => {
                        Bvh::build_hq_with_threads(scene, threads, mode == "hq_force")
                    }
                    "hq_quad_force" => Bvh::build_hq_with_options(
                        scene,
                        tinybvh_rust::HqOptions {
                            threads,
                            keep_splitting: true,
                            leaf_prims: 4,
                        },
                    ),
                    "hq32" => Bvh::build_hq_binned::<32, 32>(
                        scene,
                        tinybvh_rust::HqOptions {
                            threads,
                            ..Default::default()
                        },
                    ),
                    "hq_odd" => Bvh::build_hq_binned::<8, 9>(
                        scene,
                        tinybvh_rust::HqOptions {
                            threads,
                            ..Default::default()
                        },
                    ),
                    "hq_indexed" => Bvh::build_hq_indexed(vertices, &faces, threads, false),
                    name if name.starts_with("neon") || name.starts_with("bonsai") => {
                        arm(scene, threads, mode, &faces,
                            VertexSlice::new(&bytes, vertices.len(), stride))
                    }
                    "hploc" => Bvh::build_with_options(
                        scene,
                        BuildOptions {
                            method: BuildMethod::Hploc,
                            threads,
                            keep_splitting: false,
                        },
                    ),
                    name if name.starts_with("strided") => {
                        let v = VertexSlice::new(&bytes, vertices.len(), stride).unwrap();
                        let method = if name.ends_with("quick") {
                            BuildMethod::Midpoint
                        } else {
                            BuildMethod::Binned
                        };
                        let faces = if name.ends_with("indexed") {
                            Some(faces.as_slice())
                        } else {
                            None
                        };
                        if name.starts_with("strided_hq") {
                            Bvh::build_hq_strided(v, faces, tinybvh_rust::HqOptions { threads, ..Default::default() })
                        } else {
                            let mut tree = Bvh::build_strided(
                                v,
                                faces,
                                BuildOptions {
                                    method,
                                    threads,
                                    keep_splitting: false,
                                },
                            );
                            if name.ends_with("refit") {
                                tree.refit_strided_with_threads(
                                    VertexSlice::new(&moved_bytes, vertices.len(), stride).unwrap(),
                                    None,
                                    threads,
                                );
                            }
                            tree
                        }
                    }
                    "instances_weighted" | "instances_mixed_weighted_force" => {
                        Bvh::build_instances_configured(&instances, tinybvh_rust::BuildSettings {
                            threads,
                            keep_splitting: mode.ends_with("force"),
                            costs: tinybvh_rust::SahCosts { traversal: 2.75, intersection: 0.625 },
                            use_full_sweep: true,
                            use_hploc: true,
                            use_spatial_splits: true,
                            post_optimize: Some(25),
                            ..Default::default()
                        })
                    }
                    "instances" | "instances_mixed" => {
                        Bvh::build_instances_with_threads(&instances, threads)
                    }
                    "quick" => Bvh::build_quick_with_threads(scene, threads),
                    "quick_force" | "sah_force" | "sweep" | "sweep_force" => {
                        Bvh::build_with_options(
                            scene,
                            BuildOptions {
                                threads,
                                keep_splitting: mode.contains("force"),
                                method: if mode.starts_with("sweep") {
                                    BuildMethod::FullSweep
                                } else if mode.starts_with("quick") {
                                    BuildMethod::Midpoint
                                } else {
                                    BuildMethod::Binned
                                },
                            },
                        )
                    }
                    "indexed" | "indexed_refit" | "indexed_opacity" => {
                        Bvh::build_indexed_with_threads(vertices, &faces, threads)
                    }
                    _ => Bvh::build_with_threads(scene, threads),
                };
                match mode {
                    "fit" => tree.fit_leaves_with_threads(2,threads),
                    "split" => tree.split_leaves(2),
                    "merge" | "weighted_merge_force" => tree.merge_leaves(8),
                    "presplit_compact"=>tree.compact_with_threads(threads),
                    "compact" => {
                        tree.fit_leaves_with_threads(3,threads);
                        tree.compact_with_threads(threads);
                    }
                    _ => {}
                }
                if matches!(mode, "refit" | "bonsai_refit" | "presplit_sweep_refit") {
                    tree.refit_with_threads(&moved, threads)
                }
                if matches!(mode, "indexed_refit" | "presplit_sweep_indexed_refit") {
                    tree.refit_indexed_with_threads(moved.as_flattened(), &faces, threads)
                }
                tree.set_watertight(watertight);
                if mode.ends_with("opacity") {
                    tree.set_opacity_micro_maps(&words_map, 6);
                }
                tree
            };
            let tree = build(1);
            if scene.len() == 69630 && mode == "hq" {
                // The bunny must exercise actual spatial duplication at both widths.
                assert_eq!(tree.primitive_count(), 69766);
            }
            if scene.len() == 69630 && mode == "presplit" {
                // Each width removes three duplicate references, preserving slots.
                assert_eq!(
                    tree.primitive_indices().len(),
                    tree.primitive_count() as usize + 3
                );
            }
            let parallel = build(4);
            assert_eq!(tree.primitive_indices(), parallel.primitive_indices());
            assert_eq!(tree.nodes(), parallel.nodes());
            if mode.ends_with("refit") || mode.ends_with("compact") || mode=="fit" || mode.starts_with("settings_") || mode.starts_with("weighted") {
                for (a, b) in tree.nodes().iter().zip(parallel.nodes()) {
                    assert_eq!(a.min.map(Float::to_bits), b.min.map(Float::to_bits));
                    assert_eq!(a.max.map(Float::to_bits), b.max.map(Float::to_bits));
                }
            }
            let mut batch = rays.clone();
            let costs = parallel.intersect_batch(&mut batch, 4);
            let blocked = parallel.occluded_batch(&rays, 4);
            let mut check = |got: Index, field: &str, i: usize| {
                let expected = Index::from_ne_bytes(*words.next().unwrap());
                assert_eq!(
                    got, expected,
                    "watertight={watertight}, mode={mode}, scene {s}, {field} {i}: Rust {got:08x}, C++ {expected:08x}"
                );
            };
            for (j, inst) in instances.iter().enumerate() {
                let id=if mode.starts_with("instances_mixed") { j%3 } else { 0 };
                let bytes=inst.to_ne_bytes(id as Index);
                for (k,word) in bytes.as_chunks::<{std::mem::size_of::<Index>()}>().0.iter().enumerate() {
                    let value=Index::from_ne_bytes(*word);
                    if k<40 { check(value,"instance record",40*j+k); }
                    else { assert_eq!(value,0); }
                }
            }
            if tree.is_tlas() { check_instance_gpu(&tree,&mut check); }
            if matches!(mode, "quick" | "indexed" | "strided_indexed") {
                let r: Float = 0.125;
                let mut probe = 0;
                for j in 0..16 {
                    let point = vertices[j * vertices.len() / 16];
                    check(tree.intersect_sphere(point, 0.) as Index, "point sphere", probe);
                    probe += 1;
                    for axis in 0..3 {
                        for side in [-r, r] {
                            let mut center = point;
                            center[axis] += side;
                            for radius in [r.next_down(), r, r.next_up()] {
                                check(tree.intersect_sphere(center, radius) as Index, "sphere boundary", probe);
                                probe += 1;
                            }
                        }
                    }
                }
            }
            let walk = tree.collect_nodes(0);
            let mut buffer = vec![Index::MAX; walk.len() + 1];
            assert_eq!(tree.collect_nodes_into(0, &mut buffer), walk.len());
            assert_eq!(&buffer[..walk.len()], walk.as_slice());
            assert_eq!(buffer[walk.len()], Index::MAX);
            check(walk.len() as Index, "walk length", 0);
            for (j, &i) in walk.iter().enumerate() {
                check(i, "walk", j);
            }
            for &i in walk.iter().take(4) {
                check(tree.subtree_primitive_count(i), "subtree size", i as usize);
                check(
                    tree.subtree_sah_cost(i).to_bits(),
                    "subtree SAH",
                    i as usize,
                );
            }
            if matches!(mode, "sah" | "indexed" | "weighted")
                && (scene.len() <= 513 || (10001..=70000).contains(&scene.len()))
            {
                check(tree.epo_cost().to_bits(), "EPO", 0);
                if walk.len() > 1 {
                    check(
                        tree.subtree_epo_cost(walk[1], 1).to_bits(),
                        "EPO subtree",
                        1,
                    );
                }
            }
            check(tree.is_refittable() as Index, "refittable", 0);
            check(tree.has_ordered_nodes() as Index, "ordered nodes", 0);
            check(tree.is_over_aabbs() as Index, "over AABBs", 0);
            check(tree.is_over_indices() as Index, "over indices", 0);
            check(tree.has_opacity_micro_maps() as Index, "opacity maps", 0);
            check(tree.is_indexed() as Index, "is indexed", 0);
            check(tree.is_tlas() as Index, "is TLAS", 0);
            check(tree.is_blas() as Index, "is BLAS", 0);
            check(tree.has_custom_geometry() as Index, "has custom geometry", 0);
            check(tree.nodes().len() as Index, "used nodes", 0);
            check(tree.node_count(), "node count", 0);
            check(tree.leaf_count(), "leaves", 0);
            check(tree.primitive_count(), "primitives", 0);
            check(tree.depth() as Index, "depth", 0);
            check(tree.sah_cost().to_bits(), "SAH cost", 0);
            for (i, node) in tree.nodes().iter().enumerate() {
                if i == 1 {
                    continue;
                }
                for x in node.min {
                    check(x.to_bits(), "min", i)
                }
                check(node.left_first, "left_first", i);
                for x in node.max {
                    check(x.to_bits(), "max", i)
                }
                check(node.tri_count, "tri_count", i);
            }
            for (i, &p) in tree.primitive_indices().iter().enumerate() {
                check(p, "primitive", i)
            }
            for (i, mut ray) in rays.iter().copied().enumerate() {
                if mode.starts_with("instances") { check(ray.mask as Index, "mask", i); }
                if !mode.starts_with("instances") && i < 64 {
                    check(
                        tree.intersect_sphere(ray.origin, (i % 7) as Float * 0.125) as Index,
                        "sphere",
                        i,
                    );
                }
                for x in ray.reciprocal() {
                    check(x.to_bits(), "reciprocal", i)
                }
                let root = tree.nodes()[0];
                check(ray.intersect_aabb(root.min, root.max).to_bits(), "aabb", i);
                let mut unit = ray;
                unit.normalize();
                for x in unit.direction {
                    check(x.to_bits(), "unit", i)
                }
                assert_eq!(tree.is_occluded(&ray), blocked[i]);
                check(blocked[i] as Index, "occluded", i);
                assert_eq!(tree.intersect(&mut ray), costs[i]);
                check(costs[i] as Index, "cost", i);
                assert_eq!(ray.hit.prim, batch[i].hit.prim);
                assert_eq!(ray.hit.t.to_bits(), batch[i].hit.t.to_bits());
                assert_eq!(ray.hit.u.to_bits(), batch[i].hit.u.to_bits());
                assert_eq!(ray.hit.v.to_bits(), batch[i].hit.v.to_bits());
                check(ray.hit.t.to_bits(), "t", i);
                check(ray.hit.u.to_bits(), "u", i);
                check(ray.hit.v.to_bits(), "v", i);
                check(ray.hit.prim, "prim", i);
                check(ray.hit.inst, "instance", i);
                check(ray.inst_idx, "active instance", i);
                assert_eq!(ray.inst_idx, rays[i].inst_idx);
                assert_eq!(batch[i].inst_idx, ray.inst_idx);
                assert_eq!(batch[i].hit.inst, ray.hit.inst);
            }
            if mode.starts_with("instances") {
                let mut bundle: [Ray; 64] = rays[..64].try_into().unwrap();
                let mut occluded = [false; 64];
                check(
                    tree.is_occluded_bundle(&bundle, &mut occluded) as Index,
                    "bundle shadow cost",
                    0,
                );
                for (i, x) in occluded.into_iter().enumerate() {
                    check(x as Index, "bundle shadow", i);
                }
                check(
                    tree.intersect_bundle(&mut bundle) as Index,
                    "bundle cost",
                    0,
                );
                for (i, r) in bundle.iter().enumerate() {
                    check(r.hit.t.to_bits(), "bundle t", i);
                    check(r.hit.u.to_bits(), "bundle u", i);
                    check(r.hit.v.to_bits(), "bundle v", i);
                    check(r.hit.prim, "bundle primitive", i);
                    check(r.hit.inst, "bundle instance", i);
                    check(r.inst_idx, "bundle active instance", i);
                }
            }
        }
        assert!(words.next().is_none() && remainder.is_empty());
    }
}
