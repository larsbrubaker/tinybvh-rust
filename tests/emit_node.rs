use std::process::Command;

macro_rules! cases {
    ($path:path,$f:ty,$i:ty) => {
        use $path as b;
        fn controlled_leaf<const M: usize>(input: &mut &[u8]) {
            let hi = <$f>::MAX / 4.;
            let lo = <$f>::MIN_POSITIVE;
            let mesh: [b::Triangle; 17] = std::array::from_fn(|i| {
                let z = if i % 2 == 1 { -0. } else { 0. };
                [[-hi, z, lo], [hi, -z, -lo], [i as $f, z, (i + 1) as $f]]
            });
            let tree = b::Bvh::build_quick_with_threads(&mesh, 1);
            let mut nodes = [b::WideNode::<M> {
                min: [0.; 3],
                max: [0.; 3],
                first_tri: 0,
                tri_count: 0,
                child: [0; M],
                child_count: 0,
                reserved: [0; 3],
            }; 2];
            nodes[0].child[0] = 1;
            nodes[0].child_count = 1;
            let start = 2 + b::CpuBvh::<M>::NODE_LINES;
            let leaf = b::CpuBvh::<M>::LEAF_LINES;
            let null = start + leaf;
            let guard = b::CacheLine([0xa5; 64]);
            let mut out = vec![guard; null + leaf + 2];
            for size in 1..=4 {
                for first in 0..=mesh.len() - size {
                    nodes[1].first_tri = first as $i;
                    nodes[1].tri_count = size as $i;
                    out.fill(guard);
                    b::CpuBvh::<M>::emit_node(&mut out, &tree, &nodes, &[2, 0], null as u32, 0);
                    for (line, got) in out.iter().enumerate() {
                        let (expected, rest) = input.split_at(64);
                        *input = rest;
                        assert_eq!(
                            got.0,
                            expected,
                            "{} M={M} size={size} first={first} line={line}",
                            stringify!($f)
                        );
                    }
                    assert!(out[..2].iter().chain(&out[null..]).all(|x| *x == guard));
                    // All ten rows repeat the last occupied lane, including its primitive ID.
                    let word = |row: usize, lane: usize| {
                        let pos = (4 * row + lane) * size_of::<$i>();
                        &out[start + pos / 64].0[pos % 64..pos % 64 + size_of::<$i>()]
                    };
                    for lane in 0..4 {
                        let src = lane.min(size - 1);
                        assert_eq!(
                            word(9, lane),
                            tree.primitive_indices()[first + src].to_ne_bytes()
                        );
                        for row in 0..9 {
                            assert_eq!(word(row, lane), word(row, src));
                        }
                    }
                }
            }
        }
        pub fn run<const M: usize>(input: &mut &[u8]) {
            controlled_leaf::<M>(input);
            let node = b::CpuBvh::<M>::NODE_LINES as u32;
            let leaf = b::CpuBvh::<M>::LEAF_LINES as u32;
            for n in [1usize, 13, 37, 513] {
                let mesh: Vec<b::Triangle> = (0..n)
                    .map(|i| {
                        std::array::from_fn(|k| {
                            [
                                (if n == 13 { 0 } else { i % 19 }) as $f
                                    + if k == 1 { 0.5 } else { 0. },
                                (if n == 13 { 0 } else { i / 19 }) as $f
                                    + if k == 2 { 0.5 } else { 0. },
                                if (i + k) % 2 == 1 { -0. } else { 0. },
                            ]
                        })
                    })
                    .collect();
                let faces: Vec<[$i; 3]> = (0..n)
                    .map(|i| std::array::from_fn(|k| (3 * n - 1 - (3 * i + k)) as $i))
                    .collect();
                let mut tree = if n == 37 {
                    b::Bvh::build_indexed_with_threads(mesh.as_flattened(), &faces, 1)
                } else {
                    b::Bvh::build_with_threads(&mesh, 1)
                };
                let wide = b::Mbvh::<M>::for_cpu_layout(&mut tree, 1);
                let mut nodes = wide.nodes().to_vec();
                let mut layout = wide.block_layout(node, leaf);
                for (i, &id) in layout.order.iter().enumerate() {
                    layout.base[id as usize] += 3 + 2 * i as u32;
                }
                let null = layout.blocks[0] + 2 * layout.order.len() as u32 + 6;
                let sentinel = b::CacheLine([0xa5; 64]);
                let mut out = vec![sentinel; (null + leaf + 3) as usize];
                let mut check = |out: &[b::CacheLine], stage: &str| {
                    for (line, got) in out.iter().enumerate() {
                        let (expected, rest) = input.split_at(64);
                        *input = rest;
                        assert_eq!(
                            got.0,
                            expected,
                            "{} M={M} n={n} {stage} line={line}",
                            stringify!($f)
                        );
                    }
                    assert!(out[..3]
                        .iter()
                        .chain(&out[null as usize..])
                        .all(|&x| x == sentinel));
                };
                for (id, item) in nodes.iter().enumerate() {
                    if item.is_leaf() {
                        b::CpuBvh::<M>::emit_node(
                            &mut out,
                            &tree,
                            &nodes,
                            &layout.base,
                            null,
                            id as $i,
                        );
                    }
                }
                assert!(out.iter().all(|&x| x == sentinel));
                check(&out, "leaves");
                b::CpuBvh::<M>::emit_node(&mut out, &tree, &nodes, &layout.base, null, 0);
                check(&out, "root");
                for &id in layout.order.iter().rev() {
                    b::CpuBvh::<M>::emit_node(&mut out, &tree, &nodes, &layout.base, null, id);
                }
                check(&out, "reverse");
                // Every base is preceded by two guard lines. No write may
                // extend from one interior's leaf blocks into its neighbor.
                for &id in &layout.order {
                    let at = layout.base[id as usize] as usize;
                    assert_eq!(out[at - 2..at], [sentinel; 2]);
                }
                let root = &mut nodes[0];
                if root.child[M - 1] == 0 {
                    root.child[M - 1] = root.child[0];
                } else {
                    root.child_count -= 1;
                }
                root.child[0] = 0;
                out.fill(sentinel);
                b::CpuBvh::<M>::emit_node(&mut out, &tree, &nodes, &layout.base, null, 0);
                check(&out, "sparse");
            }
        }
    };
}
mod single {
    cases!(tinybvh_rust, f32, u32);
}
mod double {
    cases!(tinybvh_rust::double, f64, u64);
}

#[test]
fn direct_emission_matches_shifted_layout() {
    let exe = format!("target/emit-node-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/emit_node.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let result = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(result.status.success());
    let mut bytes = result.stdout.as_slice();
    single::run::<4>(&mut bytes);
    single::run::<8>(&mut bytes);
    double::run::<4>(&mut bytes);
    double::run::<8>(&mut bytes);
    assert!(bytes.is_empty());
}
