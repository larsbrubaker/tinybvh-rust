use std::process::Command;

macro_rules! check {
    ($api:path, $float:ty, $index:ty, $n:ident, $data:ident) => {{
        use $api as api;
        let mut mesh: Vec<api::Triangle> = (0..$n)
            .map(|i| {
                let j = i / 2;
                std::array::from_fn(|k| {
                    [
                        ((j * 71) % 199) as $float + (k == 1) as u8 as $float,
                        ((j * 67) % 223) as $float + (k == 2) as u8 as $float,
                        (j % 17) as $float,
                    ]
                })
            })
            .collect();

        // Use external geometry to reproduce the C++ vertex edits without
        // changing a borrowed slice. All cached bounds are now stale.
        let mut bytes = Vec::new();
        api::Bvh::build_quick_with_threads(&mesh, 1)
            .save(&mut bytes, false)
            .unwrap();
        for v in mesh.as_flattened_mut() {
            v[2] += 32.;
        }
        let binary = api::Bvh::load_with_mesh(&bytes, &mesh).unwrap();
        let mut tree = api::VerboseBvh::from_bvh(&binary);
        let mut snapshot = |tree: &api::VerboseBvh<'_>| {
            let mut row = Vec::new();
            row.extend((tree.nodes().len() as $index).to_ne_bytes());
            for (i, node) in tree.nodes().iter().enumerate() {
                if i == 1 {
                    continue;
                }
                for x in node.min.into_iter().chain(node.max) {
                    row.extend(x.to_ne_bytes());
                }
                for x in [
                    node.left,
                    node.right,
                    node.tri_count,
                    node.first_tri,
                    node.parent,
                ] {
                    row.extend(x.to_ne_bytes());
                }
            }
            for id in tree.primitive_indices() {
                row.extend(id.to_ne_bytes());
            }
            let (expected, rest) = $data.split_at(row.len());
            if let Some(i) = row.iter().zip(expected).position(|(r, c)| r != c) {
                panic!(
                    "{} count={} byte {i} Rust={} C++={}",
                    stringify!($float),
                    $n,
                    row[i],
                    expected[i]
                );
            }
            $data = rest;
            row
        };
        let before = snapshot(&tree);
        let mut leaf = 0;
        while !tree.nodes()[leaf as usize].is_leaf() {
            leaf = tree.nodes()[leaf as usize].left;
        }
        let subtree = if leaf == 0 {
            0
        } else {
            tree.nodes()[leaf as usize].parent
        };
        for root in [leaf, subtree, 0] {
            for skip in [false, true] {
                tree.check_fit(root, skip);
                assert!(snapshot(&tree) == before);
            }
        }
        tree.refit_subtree(0, false);
        assert!(snapshot(&tree) != before);
        assert_eq!(tree.nodes()[0].min[2], 32.);
    }};
}

#[test]
fn check_fit_preserves_stale_bounds_in_both_precisions() {
    let exe = format!("target/check-fit-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/check_fit.cpp",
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
    let mut data = result.stdout.as_slice();
    for n in [1, 257] {
        check!(tinybvh_rust, f32, u32, n, data);
        check!(tinybvh_rust::double, f64, u64, n, data);
    }
    assert!(data.is_empty());
}
