use std::process::Command;

macro_rules! compare {
    ($path:path,$float:ty,$index:ty,$input:ident) => {{
        use $path as b;
        for n in [1, 19, 83, 4096, 20003] {
            let boxes: Vec<[b::Vec3; 2]> = (0..n)
                .map(|_| {
                    std::array::from_fn(|_| {
                        std::array::from_fn(|_| {
                            let (data, rest) = $input.split_at(size_of::<$float>());
                            $input = rest;
                            <$float>::from_ne_bytes(data.try_into().unwrap())
                        })
                    })
                })
                .collect();
            let mut tree = if n == 4096 {
                b::Bvh::build_aabb_configured(
                    &boxes,
                    tinybvh_rust::BuildSettings {
                        costs: tinybvh_rust::SahCosts {
                            traversal: 2.75,
                            intersection: 0.625,
                        },
                        ..Default::default()
                    },
                )
            } else {
                b::Bvh::build_aabb(&boxes)
            };
            let mut check = |tree: &b::BoundsBvh, stage: &str| {
                let mut bytes = Vec::new();
                bytes.extend(tree.sah_cost().to_ne_bytes());
                bytes.extend((tree.depth() as $index).to_ne_bytes());
                bytes.extend(tree.leaf_count().to_ne_bytes());
                bytes.extend(tree.node_count().to_ne_bytes());
                bytes.extend(tree.primitive_count().to_ne_bytes());
                bytes.extend((tree.nodes().len() as $index).to_ne_bytes());
                for (i, node) in tree.nodes().iter().enumerate() {
                    if i == 1 {
                        continue;
                    }
                    for v in node.min {
                        bytes.extend(v.to_ne_bytes());
                    }
                    bytes.extend(node.left_first.to_ne_bytes());
                    for v in node.max {
                        bytes.extend(v.to_ne_bytes());
                    }
                    bytes.extend(node.tri_count.to_ne_bytes());
                }
                for id in tree.primitive_indices() {
                    bytes.extend(id.to_ne_bytes());
                }
                let (expected, rest) = $input.split_at(bytes.len());
                $input = rest;
                if let Some(at) = bytes.iter().zip(expected).position(|(a, b)| a != b) {
                    panic!(
                        "{} n={n} {stage} byte {at}, Rust {} C++ {}",
                        stringify!($float),
                        bytes[at],
                        expected[at]
                    );
                }
                // Every primitive must occur exactly once in reachable leaves,
                // even when merged children remain in the backing storage.
                let mut ids = Vec::new();
                let active = tree.collect_nodes(0);
                assert_eq!(active.len(), tree.node_count() as usize);
                for index in active {
                    let node = tree.nodes()[index as usize];
                    if node.is_leaf() {
                        let start = node.left_first as usize;
                        ids.extend_from_slice(
                            &tree.primitive_indices()[start..start + node.tri_count as usize],
                        );
                    }
                }
                ids.sort_unstable();
                assert!(ids.into_iter().eq(0..n as $index));
            };
            check(&tree, "build");
            tree.split_leaves(3);
            check(&tree, "split");
            tree.compact();
            check(&tree, "compact after split");
            tree.fit_leaves_with_threads(5, 3);
            check(&tree, "fit");
            tree.compact_with_threads(3);
            check(&tree, "compact after fit");
            tree.merge_leaves(13);
            check(&tree, "merge");
            tree.optimize(2, 4, 0.1);
            check(&tree, "optimize");
            tree.fit_leaves(n as $index);
            check(&tree, "collapse root");
            assert_eq!(tree.leaf_count(), 1);
            tree.compact();
            check(&tree, "compact root");
        }
    }};
}

#[test]
fn aabb_edit() {
    let exe = format!("target/boxes-edit-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/bounds_edit.cpp",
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
    let mut input = result.stdout.as_slice();
    compare!(tinybvh_rust, f32, u32, input);
    compare!(tinybvh_rust::double, f64, u64, input);
    assert!(input.is_empty());
}
