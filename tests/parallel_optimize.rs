use std::process::Command;

const TRIANGLES: usize = 65_537;

macro_rules! cases {
    ($module:path,$float:ty,$index:ty) => {
        use $module as b;
        fn verify(tree: &b::VerboseBvh<'_>) {
            let nodes = tree.nodes();
            let mut reached = vec![false; nodes.len()];
            let mut seen = vec![false; TRIANGLES];
            let mut stack = vec![0];
            reached[1] = true; // reserved slot
            assert_eq!(nodes[0].parent, <$index>::MAX);
            while let Some(i) = stack.pop() {
                assert!(!std::mem::replace(&mut reached[i], true));
                let n = &nodes[i];
                if n.is_leaf() {
                    let first = n.first_tri as usize;
                    for &id in &tree.primitive_indices()[first..first + n.tri_count as usize] {
                        assert!(!std::mem::replace(&mut seen[id as usize], true));
                    }
                } else {
                    let l = &nodes[n.left as usize];
                    let r = &nodes[n.right as usize];
                    assert_eq!(l.parent, i as $index);
                    assert_eq!(r.parent, i as $index);
                    for k in 0..3 {
                        assert_eq!(n.min[k], l.min[k].min(r.min[k]));
                        assert_eq!(n.max[k], l.max[k].max(r.max[k]));
                    }
                    stack.extend([n.left as usize, n.right as usize]);
                }
            }
            assert!(reached.into_iter().all(|v| v));
            assert!(seen.into_iter().all(|v| v));
        }

        pub fn run(exe: &str) {
            let mut seed = 289u32;
            let mut sample = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 16) as $float / 65536.
            };
            let mesh: Vec<b::Triangle> = (0..TRIANGLES)
                .map(|i| {
                    let x = (i % 257) as $float + sample();
                    let y = (i / 257) as $float + sample();
                    let z = (i % 13) as $float + sample();
                    std::array::from_fn(|_| [x + sample(), y + sample(), z + sample()])
                })
                .collect();
            let source = b::Bvh::build_quick_with_threads(&mesh, 1);
            for (mode, iterations, mu, epsilon) in [("0", 3, 1, 0.), ("1", 5, 4, 1_000_000.)] {
                let width = size_of::<$index>();
                let result = Command::new(exe)
                    .arg(width.to_string())
                    .arg(mode)
                    .output()
                    .unwrap();
                assert!(
                    result.status.success(),
                    "{}",
                    String::from_utf8_lossy(&result.stderr)
                );
                let (count, data) = result.stdout.split_at(width);
                let count = <$index>::from_ne_bytes(count.try_into().unwrap()) as usize;
                let (nodes, ids) = data.split_at(count * 11 * width);
                let (ids, binary) = ids.split_at(TRIANGLES * width);
                let (len, binary) = binary.split_at(width);
                let binary_count = <$index>::from_ne_bytes(len.try_into().unwrap()) as usize;
                let (blocks, sorted) = binary.split_at((binary_count - 1) * 8 * width);
                assert_eq!(sorted.len(), TRIANGLES * width);
                for workers in [2, 7] {
                    let mut tree = b::VerboseBvh::from_bvh(&source);
                    tree.optimize_with_threads(iterations, mu, epsilon, workers);
                    assert_eq!(tree.nodes().len(), count);
                    // A backward link confirms a topology edit after Compact.
                    assert!(tree
                        .nodes()
                        .iter()
                        .enumerate()
                        .skip(2)
                        .any(|(i, n)| n.parent as usize > i));
                    verify(&tree);
                    let mut optimized = b::Bvh::build_quick_with_threads(&mesh, 1);
                    optimized.optimize_with_threads(iterations, mu, epsilon, workers);
                    assert_eq!(optimized.nodes().len(), binary_count);
                    let mut expected = blocks.chunks_exact(width);
                    for (i, node) in optimized.nodes().iter().enumerate() {
                        if i == 1 {
                            continue;
                        }
                        for bytes in node
                            .min
                            .map(<$float>::to_ne_bytes)
                            .into_iter()
                            .chain([node.left_first.to_ne_bytes()])
                            .chain(node.max.map(<$float>::to_ne_bytes))
                            .chain([node.tri_count.to_ne_bytes()])
                        {
                            assert_eq!(bytes, expected.next().unwrap(), "binary node {i}");
                        }
                    }
                    assert!(expected.next().is_none());
                    assert_eq!(optimized.primitive_indices().len(), TRIANGLES);
                    for (id, cpp) in optimized
                        .primitive_indices()
                        .iter()
                        .zip(sorted.chunks_exact(width))
                    {
                        assert_eq!(id.to_ne_bytes(), cpp);
                    }
                    let mut row = Vec::with_capacity(11 * width);
                    for (i, (node, cpp)) in tree
                        .nodes()
                        .iter()
                        .zip(nodes.chunks_exact(11 * width))
                        .enumerate()
                    {
                        row.clear();
                        for coord in node.min.into_iter().chain(node.max) {
                            row.extend(coord.to_ne_bytes());
                        }
                        for value in [
                            node.left,
                            node.right,
                            node.tri_count,
                            node.first_tri,
                            node.parent,
                        ] {
                            row.extend(value.to_ne_bytes());
                        }
                        if let Some(j) = row.iter().zip(cpp).position(|(a, b)| a != b) {
                            panic!(
                                "{} workers={workers} mu={mu} node={i} byte={j} cpp={} rust={}",
                                stringify!($float),
                                cpp[j],
                                row[j]
                            );
                        }
                    }
                    assert_eq!(tree.primitive_indices().len(), TRIANGLES);
                    for (&id, cpp) in tree.primitive_indices().iter().zip(ids.chunks_exact(width)) {
                        assert_eq!(id.to_ne_bytes(), cpp);
                    }
                }
            }
        }
    };
}
mod single {
    use super::*;
    cases!(tinybvh_rust, f32, u32);
}
mod double {
    use super::*;
    cases!(tinybvh_rust::double, f64, u64);
}

#[test]
fn parallel_reinsertion_preserves_topology_and_matches_cpp() {
    let exe = format!("target/parallel-optimize-{}", std::process::id());
    let mut compiler = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()));
    if std::env::var_os("TINYBVH_OPTIMIZER_ASAN").is_some() {
        compiler.args(["-fsanitize=address", "-fno-omit-frame-pointer", "-g"]);
    }
    assert!(compiler
        .args([
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-pthread",
            "-Icpp-reference",
            "tests/parallel_optimize.cpp",
            "-o",
            &exe
        ])
        .status()
        .unwrap()
        .success());
    single::run(&exe);
    double::run(&exe);
    std::fs::remove_file(exe).unwrap();
}

// Exercise detached pairs, unordered subtrees, presplit gaps and spare
// root slots against the independent, unfused conversion sequence.
#[test]
fn binary_optimization_preserves_unused_slots() {
    use tinybvh_rust::{BonsaiOptions, Bvh, PresplitOptions, VerboseBvh};
    let mesh: Vec<_> = (0..257)
        .map(|i| {
            let x = (i * 13 % 23) as f32;
            let y = (i / 23) as f32;
            [[x, y, -0.], [x + 1.5, y, 0.], [x, y + 1., 0.]]
        })
        .collect();
    for rounds in [0, 1, 4] {
        let mut fitted = Bvh::build(&mesh);
        fitted.fit_leaves(8);
        let root = [mesh[0]; 9];
        let mut unordered = Bvh::build(&mesh);
        unordered.fit_leaves(6);
        let before = unordered.nodes().len();
        unordered.split_leaves(1);
        assert!(unordered.nodes().len() > before);
        for mut tree in [
            fitted,
            unordered,
            Bvh::build_hq_with_threads(&root, 1, false),
            Bvh::build_presplit(
                &mesh,
                PresplitOptions {
                    factor: 1.5,
                    ..Default::default()
                },
            ),
            Bvh::build_bonsai_with_options(
                &mesh,
                1,
                false,
                BonsaiOptions {
                    grid_prims: 16,
                    ..Default::default()
                },
            ),
        ] {
            let mut expected = VerboseBvh::from_bvh_with_costs(&tree, tree.costs());
            expected.optimize_with_threads(rounds, 8, 0.1, 1);
            expected.sort_indices();
            let mut reference = Vec::new();
            expected.to_bvh().save(&mut reference, true).unwrap();
            tree.optimize_with_threads(rounds, 8, 0.1, 1);
            let mut output = Vec::new();
            tree.save(&mut output, true).unwrap();
            assert_eq!(output.len(), reference.len());
            assert_eq!(
                output.iter().zip(&reference).position(|(a, b)| a != b),
                None,
                "rounds={rounds}"
            );
        }
    }
}
