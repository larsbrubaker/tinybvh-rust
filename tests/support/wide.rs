pub fn compare<const M: usize>(input: &mut &[u8], kernel: tinybvh_rust::CpuKernel) {
    for weighted in [false, true] {
        compare_weights::<M>(input, kernel, weighted);
    }
}
fn compare_weights<const M: usize>(
    input: &mut &[u8],
    kernel: tinybvh_rust::CpuKernel,
    weighted: bool,
) {
    use tinybvh_rust::{BuildSettings, SahCosts};
    let costs = if weighted {
        SahCosts {
            traversal: 2.35,
            intersection: 0.7,
        }
    } else {
        SahCosts::default()
    };
    let cfg = BuildSettings {
        costs,
        threads: 4,
        simd: None,
        ..Default::default()
    };
    let hq = BuildSettings {
        use_spatial_splits: true,
        ..cfg
    };
    for n in [1, 3, 4, 37, 32768] {
        let mut seed = 47u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) as Float / 65536.
        };
        let mut mesh: Vec<b::Triangle> = (0..n)
            .map(|_| {
                let p = [rnd(), rnd(), rnd()];
                std::array::from_fn(|_| p.map(|v| v + rnd() / 4.))
            })
            .collect();
        // Four coincident triangles expose the scalar vs SIMD
        // lane tie break and the strict upper distance limit.
        if n == 4 {
            mesh.fill([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]);
        }
        let mut moved = mesh.clone();
        for v in moved.as_flattened_mut() {
            v[1] = v[0] - v[1] * 2.;
        }
        let faces: Vec<[Index; 3]> = (0..n)
            .map(|i| std::array::from_fn(|k| (3 * n - 1 - 3 * i - k) as Index))
            .collect();
        let mut tree = if weighted {
            if n == 37 {
                b::Bvh::build_indexed_configured(mesh.as_flattened(), &faces, cfg)
            } else {
                b::Bvh::build_configured(&mesh, cfg)
            }
        } else if n == 37 {
            b::Bvh::build_indexed(mesh.as_flattened(), &faces)
        } else {
            b::Bvh::build(&mesh)
        };
        let mut cpu = if weighted {
            if n == 37 {
                b::CpuBvh::<M>::build_indexed_configured(mesh.as_flattened(), &faces, cfg)
            } else {
                b::CpuBvh::<M>::build_configured(&mesh, cfg)
            }
        } else if n == 37 {
            b::CpuBvh::<M>::build_indexed(mesh.as_flattened(), &faces, 4)
        } else {
            b::CpuBvh::<M>::build(&mesh, 4)
        };
        if n <= 37 {
            let stride = if size_of::<Float>() == 4 { 32 } else { 56 };
            let mut bytes = Vec::new();
            for v in mesh.as_flattened() {
                for x in v {
                    bytes.extend(x.to_ne_bytes());
                }
                bytes.resize(bytes.len() + stride - size_of::<b::Vec3>(), 0x91);
            }
            let v = b::VertexSlice::new(&bytes, n * 3, stride).unwrap();
            let variants = if weighted {
                [
                    b::CpuBvh::<M>::build_strided_configured(v, None, cfg),
                    b::CpuBvh::<M>::build_strided_configured(v, Some(&faces), cfg),
                    b::CpuBvh::<M>::build_strided_configured(v, None, hq),
                    b::CpuBvh::<M>::build_strided_configured(v, Some(&faces), hq),
                    b::CpuBvh::<M>::build_indexed_configured(mesh.as_flattened(), &faces, hq),
                    b::CpuBvh::<M>::build_configured(&mesh, hq),
                ]
            } else {
                [
                    b::CpuBvh::<M>::build_strided(v, None, 4),
                    b::CpuBvh::<M>::build_strided(v, Some(&faces), 4),
                    b::CpuBvh::<M>::build_hq_strided(v, None, 4),
                    b::CpuBvh::<M>::build_hq_strided(v, Some(&faces), 4),
                    b::CpuBvh::<M>::build_hq_indexed(mesh.as_flattened(), &faces, 4),
                    b::CpuBvh::<M>::build_hq(&mesh, 4),
                ]
            };
            type Cpu<'a, const W: usize> = b::CpuBvh<'a, W>;
            let exact = [
                Cpu::<M>::build_strided_with_leaf_quads(v, None, cfg, false),
                Cpu::<M>::build_strided_with_leaf_quads(v, Some(&faces), cfg, false),
                Cpu::<M>::build_strided_with_leaf_quads(v, None, hq, false),
                Cpu::<M>::build_strided_with_leaf_quads(v, Some(&faces), hq, false),
                Cpu::<M>::build_indexed_with_leaf_quads(mesh.as_flattened(), &faces, hq, false),
                Cpu::<M>::build_with_leaf_quads(&mesh, hq, false),
                Cpu::<M>::build_indexed_with_leaf_quads(mesh.as_flattened(), &faces, cfg, false),
                Cpu::<M>::build_with_leaf_quads(&mesh, cfg, false),
            ];
            for (k, alt) in variants.into_iter().chain(exact).enumerate() {
                assert_eq!(alt.leaf_quads(), k < 6);
                let (count, rest) = input.split_at(4);
                assert_eq!(
                    u32::from_ne_bytes(count.try_into().unwrap()) as usize,
                    alt.lines().len(),
                    "M={M} n={n} variant={k}"
                );
                *input = rest;
                for (i, line) in alt.lines().iter().enumerate() {
                    let (block, rest) = input.split_at(64);
                    assert_eq!(block, line.0, "M={M} n={n} variant={k} block={i}");
                    *input = rest;
                }
            }
        }
        if weighted
            && n == 32768
            && size_of::<Float>() == 4
            && matches!(
                kernel,
                tinybvh_rust::CpuKernel::Avx2 | tinybvh_rust::CpuKernel::Neon
            )
        {
            for variant in 0..4 {
                let settings = BuildSettings {
                    simd: tinybvh_rust::SimdBuilder::native(),
                    binned_bvh: variant & 1 != 0,
                    use_spatial_splits: variant >= 2,
                    ..cfg
                };
                let native = b::CpuBvh::<M>::build_configured(&mesh, settings);
                let (cost, rest) = input.split_at(4);
                let (count, rest) = rest.split_at(4);
                assert_eq!(
                    cost,
                    native.sah_cost().to_ne_bytes(),
                    "native M={M} variant={variant}"
                );
                assert_eq!(count, (native.lines().len() as u32).to_ne_bytes());
                *input = rest;
                for (i, line) in native.lines().iter().enumerate() {
                    let (block, rest) = input.split_at(64);
                    assert_eq!(block, line.0, "native M={M} variant={variant} line={i}");
                    *input = rest;
                }
            }
        }
        let mut cache = Vec::new();
        cpu.save(&mut cache).unwrap();
        let restored = b::CpuBvh::<M>::load(&cache).unwrap();
        assert_eq!(restored.costs(), costs);
        assert_eq!(restored.node_count(), cpu.node_count());
        assert_eq!(restored.sah_cost().to_bits(), cpu.sah_cost().to_bits());
        assert_eq!(restored.lines(), cpu.lines());
        cpu.set_kernel(kernel);
        if n == 32768 {
            let serial = if weighted {
                b::CpuBvh::<M>::build_configured(&mesh, BuildSettings { threads: 1, ..cfg })
            } else {
                b::CpuBvh::<M>::build(&mesh, 1)
            };
            assert_eq!(cpu.lines(), serial.lines());
        }
        let mut packed = Vec::new();
        packed.extend(cpu.sah_cost().to_ne_bytes());
        packed.extend((cpu.lines().len() as u32).to_ne_bytes());
        for line in cpu.lines() {
            packed.extend(line.0);
        }
        let boundary = packed.len();
        let mut rays: Vec<_> = (0..1024)
            .map(|_| {
                b::Ray::new(
                    [rnd(), rnd(), rnd()],
                    [rnd() - 0.5, rnd() - 0.5, rnd() - 0.5],
                    b::FAR,
                )
            })
            .collect();
        if n == 4 {
            for (j, r) in rays.iter_mut().enumerate() {
                *r = b::Ray::new(
                    [r.origin[0], r.origin[1], 1.],
                    [-0., 0., -1.],
                    if j % 3 == 0 { 1. } else { 2. },
                );
            }
        }
        let flags = cpu.occluded_batch(&rays, 4);
        let mut batch = rays.clone();
        let steps = cpu.intersect_batch(&mut batch, 4);
        for (i, mut ray) in rays.into_iter().enumerate() {
            assert_eq!(cpu.is_occluded(&ray), flags[i]);
            assert_eq!(cpu.intersect(&mut ray), steps[i]);
            assert_eq!(ray.hit, batch[i].hit);
            packed.push(flags[i] as u8);
            packed.extend(steps[i].to_ne_bytes());
            packed.extend(ray.hit.t.to_ne_bytes());
            if ray.hit.t < 1000. {
                packed.extend(ray.hit.u.to_ne_bytes());
                packed.extend(ray.hit.v.to_ne_bytes());
                packed.extend(ray.hit.prim.to_ne_bytes());
            }
        }
        let (expected, rest) = input.split_at(packed.len());
        if let Some(i) = expected.iter().zip(&packed).position(|(a, b)| a != b) {
            panic!(
                            "packed {} weighted={weighted} M={M} n={n} byte={i} rays start={boundary} cpp={} rust={}",
                            std::any::type_name::<Float>(),
                            expected[i],
                            packed[i]
                        );
        }
        *input = rest;
        for limit in [0, 2, 3, 4] {
            let mut w = if weighted {
                let weights: Vec<_> = (0..tree.nodes().len())
                    .map(|i| (1 + i % 16) as Float / 16.)
                    .collect();
                if limit == 3 {
                    tree.split_leaves(4);
                }
                let options = b::WideOptions {
                    costs: if limit == 2 {
                        SahCosts {
                            traversal: 0.375,
                            intersection: 1.25,
                        }
                    } else {
                        costs
                    },
                    leaf_limit: if limit == 3 { 4 } else { limit },
                    probabilities: (limit == 2).then_some(weights.as_slice()),
                    quads: limit == 3,
                    threads: 4,
                };
                b::Mbvh::<M>::from_bvh_configured(&tree, options)
            } else {
                match limit {
                    2 => {
                        let weights: Vec<_> = (0..tree.nodes().len())
                            .map(|i| (1 + i % 16) as Float / 16.)
                            .collect();
                        b::Mbvh::<M>::with_probabilities(&tree, 2, &weights, 0)
                    }
                    3 => b::Mbvh::<M>::for_cpu_layout(&mut tree, 0),
                    _ => {
                        let w = b::Mbvh::<M>::from_bvh(&tree, limit);
                        assert_eq!(
                            w.nodes(),
                            b::Mbvh::<M>::with_threads(&tree, limit, 1).nodes()
                        );
                        w
                    }
                }
            };
            if limit == 4 {
                if n == 37 {
                    tree.refit_indexed(moved.as_flattened(), &faces);
                } else {
                    tree.refit(&moved);
                }
                w.refit(&tree);
            }
            let mut out = Vec::new();
            let layout = w.block_layout_with_threads(M as u32 / 2, 3, 1);
            if n >= 32768 {
                for workers in [2, 7] {
                    let parallel = w.block_layout_with_threads(M as u32 / 2, 3, workers);
                    assert_eq!(parallel.blocks, layout.blocks);
                    assert_eq!(parallel.base, layout.base);
                    assert_eq!(parallel.order, layout.order);
                }
            }
            out.extend((layout.order.len() as Index).to_ne_bytes());
            for i in layout.order {
                out.extend(i.to_ne_bytes());
                out.extend(layout.blocks[i as usize].to_ne_bytes());
                out.extend(layout.base[i as usize].to_ne_bytes());
            }
            out.extend((w.nodes().len() as Index).to_ne_bytes());
            for root in [0, 1] {
                out.extend(w.leaf_count(root).to_ne_bytes());
                out.extend(w.sah_cost(root).to_ne_bytes());
            }
            let mut seen = vec![false; n];
            for a in w.nodes() {
                for x in a.min {
                    out.extend(x.to_ne_bytes());
                }
                out.extend(a.first_tri.to_ne_bytes());
                for x in a.max {
                    out.extend(x.to_ne_bytes());
                }
                out.extend(a.tri_count.to_ne_bytes());
                for j in a.child {
                    out.extend(j.to_ne_bytes());
                }
                out.extend(a.child_count.to_ne_bytes());
                for i in a.first_tri..a.first_tri + a.tri_count {
                    assert!(!std::mem::replace(&mut seen[i as usize], true));
                }
            }
            assert!(seen.into_iter().all(|x| x));
            let (expected, rest) = input.split_at(out.len());
            if let Some(i) = expected.iter().zip(&out).position(|(x, y)| x != y) {
                panic!(
                    "{} weighted={weighted} M={M} n={n} limit={limit} byte={i} cpp={} rust={}",
                    std::any::type_name::<Float>(),
                    expected[i],
                    out[i]
                );
            }
            *input = rest;
        }
    }
}
