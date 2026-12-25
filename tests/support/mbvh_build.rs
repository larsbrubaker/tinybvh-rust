fn snapshot<const M: usize>(tree: &b::DynamicMbvh<'_, M>, input: &mut &[u8], case: &str) {
    let w = tree.wide();
    let mut out = Vec::new();
    // Only reachable binary nodes have defined contents. Slot one is reserved.
    let binary = tree.binary();
    let live = binary.collect_nodes(0);
    out.extend((binary.allocated_nodes() as I).to_ne_bytes());
    out.extend((binary.nodes().len() as I).to_ne_bytes());
    out.extend((live.len() as I).to_ne_bytes());
    out.extend(binary.leaf_count().to_ne_bytes());
    out.extend(binary.depth().to_ne_bytes());
    out.extend(binary.sah_cost().to_ne_bytes());
    let mut check = |out: &mut Vec<u8>, section: &str| {
        let (expected, rest) = input.split_at(out.len());
        if let Some(i) = expected.iter().zip(out.iter()).position(|(a, b)| a != b) {
            panic!(
                "{} MBVH{M} {case} {section} byte {i} C++ {} Rust {}",
                stringify!($f),
                expected[i],
                out[i]
            );
        }
        *input = rest;
        out.clear();
    };
    check(&mut out, "binary metadata");
    // SBVH reserves slack even when the root remains a leaf. Only live
    // slots must survive conversion, including repeated primitive IDs.
    let mut pending = vec![false; tree.primitive_indices().len()];
    for id in live {
        out.extend(id.to_ne_bytes());
        let node = &binary.nodes()[id as usize];
        if node.tri_count != 0 {
            let start = node.left_first as usize;
            for slot in &mut pending[start..start + node.tri_count as usize] {
                assert!(!*slot, "{case} overlapping binary spans at {id}");
                *slot = true;
            }
        }
        for x in node.min.into_iter().chain(node.max) {
            out.extend(x.to_ne_bytes());
        }
        out.extend(node.left_first.to_ne_bytes());
        out.extend(node.tri_count.to_ne_bytes());
    }
    check(&mut out, "binary nodes");
    out.extend((w.allocated_nodes() as I).to_ne_bytes());
    out.extend((w.nodes().len() as I).to_ne_bytes());
    out.extend(w.leaf_count(0).to_ne_bytes());
    out.extend(w.sah_cost(0).to_ne_bytes());
    // Check slots, not primitive IDs. Spatial splits can duplicate IDs.
    let mut reached = vec![false; w.nodes().len()];
    reached[0] = true;
    for (parent, n) in w.nodes().iter().enumerate() {
        assert!(reached[parent], "{case} unreachable node {parent}");
        if n.is_leaf() {
            assert_eq!(n.child_count, 0, "{case} leaf {parent}");
            let start = n.first_tri as usize;
            for slot in &mut pending[start..start + n.tri_count as usize] {
                assert!(*slot, "{case} unexpected slot at leaf {parent}");
                *slot = false;
            }
        } else if parent == 0 && binary.nodes()[0].tri_count != 0 {
            // Upstream inserts a unary root above a single leaf for CWBVH.
            assert_eq!(w.nodes().len(), 2, "{case}");
            assert_eq!(n.child_count, 1, "{case}");
        } else {
            assert!(
                (2..=M).contains(&(n.child_count as usize)),
                "{case} branch {parent}"
            );
        }
        for x in n.min.into_iter().chain(n.max) {
            out.extend(x.to_ne_bytes());
        }
        out.extend(n.first_tri.to_ne_bytes());
        out.extend(n.tri_count.to_ne_bytes());
        out.extend(n.child_count.to_ne_bytes());
        for id in &n.child[..n.child_count as usize] {
            let child = *id as usize;
            assert!(
                child > parent && !reached[child],
                "{case} invalid edge {parent}->{child}"
            );
            reached[child] = true;
            out.extend(id.to_ne_bytes());
        }
    }
    assert!(
        !pending.into_iter().any(|unused| unused),
        "{case} incomplete spans"
    );
    check(&mut out, "wide tree");
    let ids = tree.primitive_indices();
    out.extend((ids.len() as I).to_ne_bytes());
    for id in ids {
        out.extend(id.to_ne_bytes());
    }
    check(&mut out, "primitive order");
}

fn records(mesh: &[b::Triangle]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for v in mesh.as_flattened() {
        for x in v {
            bytes.extend(x.to_ne_bytes());
        }
        bytes.resize(bytes.len() + stride() - size_of::<b::Vec3>(), 0xa5);
    }
    bytes
}

fn stride() -> usize {
    if size_of::<F>() == 4 { 32 } else { 48 }
}

pub fn run<const M: usize>(input: &mut &[u8], threads: usize, profile: u32) {
    let raw = std::fs::read("cpp-reference/testdata/suzanne.bin").unwrap();
    for mode in 0..8 {
        for n in [1usize, 17, 257, 2048] {
            let mut seed = 1027u32;
            let mut rnd = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 16) as F / 65536.
            };
            let mesh: Vec<b::Triangle> = (0..n)
                .map(|i| {
                    std::array::from_fn(|k| {
                        let j = 3 * i + k;
                        match n {
                            17 => [
                                (k == 1) as u8 as F,
                                (k == 2) as u8 as F,
                                if j % 2 == 1 { -0. } else { 0. },
                            ],
                            257 => [rnd(), rnd(), rnd()],
                            _ => std::array::from_fn(|d| {
                                let pos = 4 + 16 * j + 4 * d;
                                f32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap()) as F
                            }),
                        }
                    })
                })
                .collect();
            let mut moved = mesh.clone();
            for v in moved.as_flattened_mut() {
                v[2] = v[0] - 2. * v[1];
            }
            let ids: Vec<[I; 3]> = (0..n)
                .map(|i| std::array::from_fn(|k| ((3 * i + k + 1) % (3 * n)) as I))
                .collect();
            let faces = (mode & 1 != 0).then_some(ids.as_slice());
            let bytes = records(&mesh);
            let next = records(&moved);
            let settings = BuildSettings {
                simd: if profile == 0 {
                    None
                } else {
                    SimdBuilder::native()
                },
                binned_bvh: profile == 2,
                minimize_mem_use: profile != 2,
                post_optimize: (profile >= 2 && n > 17).then_some(if profile == 2 { 0 } else { 3 }),
                bonsai: BonsaiOptions {
                    grid_prims: 32,
                    top_tree: if profile == 3 {
                        BonsaiTopTree::Cheapest
                    } else {
                        BonsaiTopTree::Binned
                    },
                    ..Default::default()
                },
                threads,
                use_spatial_splits: mode & 4 != 0,
                costs: SahCosts {
                    intersection: 0.875,
                    traversal: 1.25,
                },
                ..Default::default()
            };
            let mut tree = if n == 257 {
                let binary = if mode & 2 != 0 {
                    b::Bvh::build_strided_configured(
                        b::VertexSlice::new(&bytes, 3 * n, stride()).unwrap(),
                        faces,
                        settings,
                    )
                } else if let Some(f) = faces {
                    b::Bvh::build_indexed_configured(mesh.as_flattened(), f, settings)
                } else {
                    b::Bvh::build_configured(&mesh, settings)
                };
                b::DynamicMbvh::<M>::from_bvh(binary, 4, true, threads)
            } else if mode & 2 != 0 {
                b::DynamicMbvh::build_strided(
                    b::VertexSlice::new(&bytes, 3 * n, stride()).unwrap(),
                    faces,
                    settings,
                )
            } else if let Some(f) = faces {
                b::DynamicMbvh::build_indexed(mesh.as_flattened(), f, settings)
            } else {
                b::DynamicMbvh::build(&mesh, settings)
            };
            let case = format!("profile={profile} mode={mode} n={n} workers={threads}");
            snapshot(&tree, input, &format!("{case} build"));
            if n > 17 {
                if profile >= 2 {
                    tree.optimize(0, 1);
                } else {
                    tree.optimize(2, 3);
                }
                snapshot(&tree, input, &format!("{case} optimize"));
            }
            if mode & 2 != 0 {
                tree.refit_strided(b::VertexSlice::new(&next, 3 * n, stride()).unwrap(), faces)
            } else if let Some(f) = faces {
                tree.refit_indexed(moved.as_flattened(), f);
            } else {
                tree.refit(&moved);
            }
            snapshot(&tree, input, &format!("{case} refit"));
            if n > 17 {
                if profile >= 2 {
                    tree.optimize(3, 5);
                } else {
                    tree.optimize(1, 2);
                }
                snapshot(&tree, input, &format!("{case} optimize after refit"));
            }
        }
    }
}
