use super::Records;
use tinybvh_rust::{
    BonsaiOptions, BonsaiTopTree, BuildSettings, Bvh, CpuKernel, SimdBuildOptions, SimdBuilder,
    Vec3, VertexSlice,
};

fn options(kernel: CpuKernel, mode: u8, force: bool, threads: usize) -> SimdBuildOptions {
    let mut b = BonsaiOptions::default();
    b.top_tree = match mode {
        2 | 11 => BonsaiTopTree::FullSweep,
        3 | 12 => BonsaiTopTree::Hploc,
        13 => {
            b.prune_factor = 0.;
            BonsaiTopTree::Cheapest
        }
        4 => BonsaiTopTree::Cheapest,
        5 => {
            b.grid_prims = 64;
            b.prune_factor = 0.;
            BonsaiTopTree::Binned
        }
        _ => BonsaiTopTree::Binned,
    };
    SimdBuildOptions {
        builder: if kernel == CpuKernel::Avx2 {
            SimdBuilder::Avx
        } else {
            SimdBuilder::Neon
        },
        bonsai: (!matches!(mode, 0 | 6 | 7)).then_some(b),
        spatial_splits: mode >= 10,
        presplit_factor: (6..10)
            .contains(&mode)
            .then_some(if mode == 8 { 1.75 } else { 0.3 }),
        presplit_post_pass: mode % 2 == 1,
        threads,
        keep_splitting: force,
    }
}

fn configured(mode: u8, opts: SimdBuildOptions) -> BuildSettings {
    let settings = BuildSettings {
        costs: if mode >= 18 {
            tinybvh_rust::SahCosts {
                traversal: 1.7,
                intersection: 0.85,
            }
        } else {
            Default::default()
        },
        use_spatial_splits: matches!(mode, 15..=17 | 20),
        binned_bvh: matches!(mode, 16 | 18),
        min_spatial_overlap: 0.,
        spatial_skip_smallest_axis: false,
        keep_splitting: opts.keep_splitting,
        presplit_post_pass: mode % 2 == 1,
        post_optimize: (mode == 17).then_some(3),
        threads: opts.threads,
        ..Default::default()
    };
    assert_eq!(settings.simd, Some(opts.builder));
    settings
}

pub(super) fn bunny(input: &mut Records<'_>, kernel: CpuKernel) {
    for axis in 0..3 {
        for plane in 1..8 {
            for signed_zero in [false, true] {
                let triangles: [tinybvh_rust::Triangle; 5] = std::array::from_fn(|_| {
                    std::array::from_fn(|_| std::array::from_fn(|_| input.component()))
                });
                let scaled = |i: usize| (triangles[i][0][axis] * 2. * 0.49999) as usize;
                assert!(scaled(2) < plane && scaled(4) >= plane);
                assert_eq!(
                    triangles[0][0][(axis + 2) % 3].is_sign_negative(),
                    signed_zero
                );
                for force in [false, true] {
                    let opts = options(kernel, 0, force, 1);
                    let tree = Bvh::build_simd(&triangles, opts);
                    check(input, &tree, opts, 0, false);
                }
            }
        }
    }
    let strips: Vec<_> = (0..4097)
        .map(|i| {
            let x = ((i * 2371) % 128) as f32;
            let y = (i / 128) as f32;
            let w = if i % 11 == 0 { 32. } else { 0.75 };
            [[x, y, 0.], [x + w, y + 0.5, 0.], [x + w, y + 0.51, 0.]]
        })
        .collect();
    for n in [1024, 1025, 4097] {
        let opts = options(kernel, 10, false, 1);
        let tree = Bvh::build_simd(&strips[..n], opts);
        check(input, &tree, opts, 10, false);
        if n == 4097 {
            assert!(tree.primitive_indices().len() > n)
        }
    }
    let raw = std::fs::read("cpp-reference/testdata/bunny.bin").unwrap();
    let triangles: Vec<_> = raw[4..]
        .as_chunks::<48>()
        .0
        .iter()
        .map(|tri| {
            std::array::from_fn(|v| {
                std::array::from_fn(|k| {
                    let p = 16 * v + 4 * k;
                    f32::from_le_bytes(tri[p..p + 4].try_into().unwrap())
                })
            })
        })
        .collect();
    // AVX uses a different partition order when threading is enabled.
    for threads in [1, 4] {
        for mode in [0, 1, 6, 7, 8, 9, 10, 13, 14, 15, 16, 17, 18, 19, 20] {
            let opts = options(kernel, mode, false, threads);
            let mut tree = if mode >= 14 {
                Bvh::build_configured(&triangles, configured(mode, opts))
            } else {
                Bvh::build_simd(&triangles, opts)
            };
            if threads > 1 {
                assert_eq!(tree.nodes().len(), input.count(), "mode {mode} node count");
                assert_eq!(
                    tree.primitive_indices().len(),
                    input.count(),
                    "mode {mode} slots"
                );
                for (i, &id) in tree.primitive_indices().iter().enumerate() {
                    assert_eq!(
                        id as usize,
                        input.count(),
                        "mode {mode} threaded primitive {i}"
                    );
                }
                tree.compact_with_threads(1);
            }
            check(input, &tree, opts, mode, false);
        }
    }
}

pub(super) fn compare(input: &mut Records<'_>, kernel: CpuKernel, verts: &[Vec3], indices: &[u32]) {
    let faces = (!indices.is_empty()).then_some(indices.as_chunks::<3>().0);
    let mut bytes = Vec::with_capacity(verts.len() * 32);
    for point in verts {
        for x in point {
            bytes.extend(x.to_ne_bytes())
        }
        bytes.extend([0xff; 20]);
    }
    for mode in 0..21 {
        for force in [false, true] {
            for strided in [false, true] {
                let opts = options(kernel, mode, force, if strided { 4 } else { 1 });
                let tree = if mode >= 14 {
                    let s = configured(mode, opts);
                    if strided {
                        let view = VertexSlice::new(&bytes, verts.len(), 32).unwrap();
                        Bvh::build_strided_configured(view, faces, s)
                    } else if let Some(f) = faces {
                        Bvh::build_indexed_configured(verts, f, s)
                    } else {
                        Bvh::build_configured(verts.as_chunks::<3>().0, s)
                    }
                } else if strided {
                    let view = VertexSlice::new(&bytes, verts.len(), 32).unwrap();
                    Bvh::build_simd_strided(view, faces, opts)
                } else if let Some(f) = faces {
                    Bvh::build_simd_indexed(verts, f, opts)
                } else {
                    Bvh::build_simd(verts.as_chunks::<3>().0, opts)
                };
                check(input, &tree, opts, mode, strided);
            }
        }
    }
}

fn check(input: &mut Records<'_>, tree: &Bvh<'_>, opts: SimdBuildOptions, mode: u8, strided: bool) {
    let opts = if mode >= 14 {
        format!("mode {mode} {:?}", configured(mode, opts))
    } else {
        format!("mode {mode} {opts:?}")
    };
    let count = input.count();
    assert_eq!(tree.nodes().len(), count, "{opts} strided {strided}");
    for (i, n) in tree.nodes().iter().enumerate() {
        if i == 1 {
            continue;
        }
        let [a, b, c] = n.min.map(f32::to_bits);
        let [x, y, z] = n.max.map(f32::to_bits);
        assert_eq!(
            [a, b, c, n.left_first, x, y, z, n.tri_count],
            std::array::from_fn(|_| u32::from_ne_bytes(input.take())),
            "node {i} {opts} strided {strided}"
        );
    }
    assert_eq!(tree.primitive_indices().len(), input.count(), "{opts}");
    for (i, &id) in tree.primitive_indices().iter().enumerate() {
        assert_eq!(
            id as usize,
            input.count(),
            "primitive {i} {opts} strided {strided}"
        );
    }
}
#[test]
fn avx_partition_keeps_worker_order() {
    let tris: Vec<_> = (0..8192)
        .map(|i| {
            let x = ((i * 2371) % 8192) as f32;
            [[x, 0., 0.], [x, 1., 0.], [x, 0., 1.]]
        })
        .collect();
    let a = Bvh::build_avx(&tris, 1, false);
    let b = Bvh::build_avx(&tris, 4, false);
    assert_eq!(a.nodes(), b.nodes());
    assert_eq!(a.primitive_indices(), b.primitive_indices());
    assert_eq!(a.primitive_indices().len(), 8192);
}

#[test]
fn bonsai_spatial_builders_retain_ids_and_worker_order() {
    let tris: Vec<_> = (0..17000)
        .map(|i| {
            let x = ((i * 2371) % 128) as f32;
            let y = (i / 128) as f32;
            let width = if i % 97 == 0 { 30. } else { 0.75 };
            [
                [x, y, 0.],
                [x + width, y + 0.5, 0.],
                [x + width, y + 0.51, 0.],
            ]
        })
        .collect();
    for kernel in [SimdBuilder::Neon, SimdBuilder::Avx] {
        for hq in [false, true] {
            let mut opts = SimdBuildOptions::new(kernel);
            opts.presplit_factor = Some(0.3);
            opts.spatial_splits = hq;
            opts.threads = 1;
            let a = Bvh::build_simd(&tris, opts);
            opts.threads = 4;
            let b = Bvh::build_simd(&tris, opts);
            assert_eq!(a.nodes(), b.nodes());
            assert_eq!(a.primitive_indices(), b.primitive_indices());
            assert!(a.primitive_indices().len() > tris.len());
            let mut seen = vec![false; tris.len()];
            for leaf in a.nodes().iter().filter(|node| node.is_leaf()) {
                let start = leaf.left_first as usize;
                for &id in &a.primitive_indices()[start..start + leaf.tri_count as usize] {
                    seen[id as usize] = true;
                }
            }
            assert!(seen.into_iter().all(|hit| hit));
            if hq {
                assert!(a.primitive_indices().len() <= tris.len() + tris.len() / 2);
                opts.presplit_factor = None;
                let plain = Bvh::build_simd(&tris, opts);
                assert_eq!(b.nodes(), plain.nodes());
                assert_eq!(b.primitive_indices(), plain.primitive_indices());
            }
        }
    }
}
