// Compare only named fields, never compiler padding. Run one reference
// layout at a time and reuse its bytes across all three Rust worker limits.
use std::process::Command;

macro_rules! cases {
    ($module:path,$float:ty,$index:ty) => {
        use $module as b;
        pub fn run(exe: &str) {
            let mesh: Vec<_> = (0..100_003)
                .map(|i| {
                    let x = (i % 317) as $float;
                    let y = (i / 317) as $float;
                    let z = (i % 11) as $float / 8.;
                    [[x, y, z], [x + 0.5, y, z], [x, y + 0.25, z]]
                })
                .collect();
            let mut moved = mesh.clone();
            for v in moved.iter_mut().flatten() {
                v[2] += 128.;
            }
            let mut binary = b::Bvh::build_quick_with_threads(&mesh, 1);
            compare::<4>(exe, &mut binary, &mesh, &moved);
            compare::<8>(exe, &mut binary, &mesh, &moved);
        }
        fn compare<'a, const M: usize>(
            exe: &str,
            binary: &mut b::Bvh<'a>,
            mesh: &'a [b::Triangle],
            moved: &'a [b::Triangle],
        ) {
            let width = size_of::<$index>();
            let output = Command::new(exe)
                .args([width.to_string(), M.to_string()])
                .output()
                .unwrap();
            assert!(output.status.success());
            let (header, records) = output.stdout.split_at(width);
            let count = <$index>::from_ne_bytes(header.try_into().unwrap()) as usize;
            let stride = width * (8 + M) + 4;
            assert_eq!(records.len(), count * stride);
            for workers in [1, 2, 7] {
                let mut wide = b::Mbvh::<M>::with_threads(binary, 0, workers);
                let nodes = wide.nodes();
                assert_eq!(nodes.len(), count);
                let mut start = 0;
                let mut next = 1;
                let mut largest_mixed = 0;
                let mut row = Vec::with_capacity(stride);
                while start < next {
                    let end = next;
                    let mut interiors = 0;
                    for (k, n) in nodes[start..end].iter().enumerate() {
                        let i = start + k;
                        row.clear();
                        for v in n.min {
                            row.extend(v.to_ne_bytes());
                        }
                        row.extend(n.first_tri.to_ne_bytes());
                        for v in n.max {
                            row.extend(v.to_ne_bytes());
                        }
                        row.extend(n.tri_count.to_ne_bytes());
                        for id in n.child {
                            row.extend(id.to_ne_bytes());
                        }
                        row.extend(n.child_count.to_ne_bytes());
                        let cpp = &records[i * stride..(i + 1) * stride];
                        if row != cpp {
                            let byte = row.iter().zip(cpp).position(|(x, y)| x != y).unwrap();
                            panic!(
                                "{} MBVH{M} workers={workers} node={i} byte={byte} cpp={} rust={}",
                                stringify!($float),
                                cpp[byte],
                                row[byte]
                            );
                        }

                        // Consecutive global child IDs prove no overlap or gaps
                        // even at the boundary between worker partitions.
                        let used = n.child_count as usize;
                        assert_eq!(used == 0, n.is_leaf());
                        if !n.is_leaf() {
                            interiors += 1;
                        }
                        for &child in &n.child[..used] {
                            assert_eq!(child as usize, next);
                            next += 1;
                        }
                        assert!(n.child[used..].iter().all(|&c| c == 0));
                    }
                    if end - start >= 16_384 && interiors < end - start {
                        largest_mixed = largest_mixed.max(interiors);
                    }
                    start = end;
                }
                assert_eq!(next, count);
                assert!(
                    largest_mixed >= 8192,
                    "mixed level had only {largest_mixed} interiors"
                );

                // Refit a parallel decode across worker boundaries. All z values
                // are small multiples of 1/8, so the translation is exact.
                let original = nodes.to_vec();
                for (pose, dz) in [(moved, 128.), (mesh, 0.)] {
                    binary.refit_with_threads(pose, 1);
                    wide.refit_with_threads(binary, workers);
                    assert_eq!(wide.nodes().len(), count);
                    for (&initial, node) in original.iter().zip(wide.nodes()) {
                        let mut expected = initial;
                        expected.min[2] += dz;
                        expected.max[2] += dz;
                        assert_eq!(
                            node.min.map(<$float>::to_bits),
                            expected.min.map(<$float>::to_bits)
                        );
                        assert_eq!(
                            node.max.map(<$float>::to_bits),
                            expected.max.map(<$float>::to_bits)
                        );
                        assert_eq!(*node, expected);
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
fn parallel_decode_matches_threaded_cpp() {
    let exe = format!("target/wide-decode-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/wide_decode.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    single::run(&exe);
    double::run(&exe);
    std::fs::remove_file(exe).unwrap();
}
