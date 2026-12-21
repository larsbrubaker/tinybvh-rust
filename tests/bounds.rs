use std::process::Command;

macro_rules! compare {
    ($path:path,$float:ty,$index:ty,$input:ident,$gpu:expr) => {{
        use $path as b;
        for n in [1, 2, 7, 50001] {
            let boxes: Vec<_> = (0..n)
                .map(|i| {
                    let lo = [(i % 97) as $float, (i % 59) as $float, (i % 41) as $float];
                    let hi = [
                        lo[0] + (i % 3) as $float,
                        lo[1] + (i % 5) as $float,
                        lo[2] + (i % 7) as $float,
                    ];
                    [lo, hi]
                })
                .collect();
            let tree = b::Bvh::build_aabb(&boxes);
            let serial = b::Bvh::build_aabb_with_threads(&boxes, 1);
            assert!(tree.nodes() == serial.nodes());
            assert!(tree.primitive_indices() == serial.primitive_indices());
            let mut bytes = Vec::new();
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
            ($gpu)(&tree, &mut bytes);
            let (expected, rest) = $input.split_at(bytes.len());
            if let Some(i) = expected.iter().zip(&bytes).position(|(a, b)| a != b) {
                panic!(
                    "{} n={n} byte {i}: cpp={} rust={}",
                    stringify!($float),
                    expected[i],
                    bytes[i]
                );
            }
            $input = rest;
        }
    }};
}
#[test]
fn aabb_build() {
    let exe = format!("target/boxes-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/bounds.cpp",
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
    compare!(
        tinybvh_rust,
        f32,
        u32,
        input,
        |tree: &tinybvh_rust::BoundsBvh, out: &mut Vec<u8>| {
            let nodes = tree.gpu_nodes();
            out.extend((nodes.len() as u32).to_ne_bytes());
            for n in nodes {
                out.extend(n.to_ne_bytes());
            }
        }
    );
    compare!(tinybvh_rust::double, f64, u64, input, |_, _| {});
    assert!(input.is_empty());
}
