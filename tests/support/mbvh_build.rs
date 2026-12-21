fn snapshot<const M: usize>(tree: &b::DynamicMbvh<'_, M>, input: &mut &[u8], case: &str) {
    let w = tree.wide();
    let mut out = Vec::new();
    out.extend((w.nodes().len() as I).to_ne_bytes());
    out.extend(w.leaf_count(0).to_ne_bytes());
    out.extend(w.sah_cost(0).to_ne_bytes());
    for n in w.nodes() {
        for x in n.min.into_iter().chain(n.max) {
            out.extend(x.to_ne_bytes());
        }
        out.extend(n.first_tri.to_ne_bytes());
        out.extend(n.tri_count.to_ne_bytes());
        out.extend(n.child_count.to_ne_bytes());
        for id in &n.child[..n.child_count as usize] {
            out.extend(id.to_ne_bytes());
        }
    }
    let ids = tree.primitive_indices();
    out.extend((ids.len() as I).to_ne_bytes());
    for id in ids {
        out.extend(id.to_ne_bytes());
    }
    let (expected, rest) = input.split_at(out.len());
    if let Some(i) = expected.iter().zip(&out).position(|(a, b)| a != b) {
        panic!(
            "{} MBVH{M} {case} byte {i} C++ {} Rust {}",
            stringify!($f),
            expected[i],
            out[i]
        );
    }
    *input = rest;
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
    if size_of::<F>() == 4 {
        32
    } else {
        48
    }
}

pub fn run<const M: usize>(input: &mut &[u8], threads: usize) {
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
                simd: None,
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
            let case = format!("mode={mode} n={n} workers={threads}");
            snapshot(&tree, input, &format!("{case} build"));
            if n > 17 {
                tree.optimize(2, 3);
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
                tree.optimize(1, 2);
                snapshot(&tree, input, &format!("{case} optimize after refit"));
            }
        }
    }
}
