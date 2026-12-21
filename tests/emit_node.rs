use std::process::Command;

macro_rules! cases {
    ($path:path,$f:ty,$i:ty) => {
        use $path as b;
        pub fn run<const M: usize>(input: &mut &[u8]) {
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
