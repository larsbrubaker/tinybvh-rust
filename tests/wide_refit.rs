use std::process::Command;

macro_rules! precision {
    ($name:ident, $module:path, $f:ty, $i:ty) => {
        mod $name {
            use $module as b;

            fn pose(phase: usize, n: usize, skew: bool) -> Vec<b::Triangle> {
                (0..n).map(|i| std::array::from_fn(|k| {
                    let id = if skew && i < 4096 { 0 } else { i };
                    let offset = if skew && i % 97 == 0 { 4096. } else { 0. };
                    let x = (id % 239) as $f + (k == 1) as u8 as $f / 2. + offset;
                    let y = (id / 239) as $f + (k == 2) as u8 as $f / 2.;
                    let z = (id % 11) as $f / 8.;
                    match phase {
                        1 => [y - 2. * x, y, if (i+k)%2 == 1 { -0. } else { 0. }],
                        2 => [x, z - x, z],
                        _ => [x,y,z],
                    }
                })).collect()
            }

            pub(super) fn compare<const M: usize>(input: &mut &[u8], indexed: bool, skew: bool) {
                let n = if skew { 65_539 } else { 32_771 };
                let poses = [1, 2, 0].map(|phase| pose(phase, n, skew));
                let mesh = &poses[2];
                let faces: Vec<[$i;3]> = (0..n)
                    .map(|i| std::array::from_fn(|k| (3*n-1-3*i-k) as $i)).collect();
                let mut tree = if skew {
                    b::Bvh::build_quick_with_threads(mesh, 1)
                } else if indexed {
                    b::Bvh::build_indexed_with_threads(mesh.as_flattened(), &faces, 1)
                } else {
                    b::Bvh::build_with_threads(mesh, 1)
                };
                let mut wide = b::Mbvh::<M>::with_threads(&tree, 0, 1);
                let topology = wide.nodes().to_vec();
                let (count, rest) = input.split_at(4);
                let len = u32::from_ne_bytes(count.try_into().unwrap()) as usize;
                assert_eq!(len, topology.len());
                let stride = 6 * size_of::<$f>();
                let (states, tail) = rest.split_at(3 * len * stride);
                *input = tail;
                for threads in [1, 2, 3, 7, 0] {
                    for (step, mesh) in poses.iter().enumerate() {
                        if indexed {
                            tree.refit_indexed(mesh.as_flattened(), &faces);
                        } else {
                            tree.refit(mesh);
                        }
                        wide.refit_with_threads(&tree, threads);
                        assert_eq!(wide.nodes().len(), len);
                        for (i, node) in wide.nodes().iter().enumerate() {
                            // Refit must leave all child links and leaf spans untouched.
                            let mut expected = topology[i];
                            let offset = (step * len + i) * stride;
                            let mut words = states[offset..offset+stride].chunks_exact(size_of::<$f>());
                            for x in expected.min.iter_mut().chain(&mut expected.max) {
                                *x = <$f>::from_ne_bytes(words.next().unwrap().try_into().unwrap());
                            }
                            assert_eq!(node.min.map(<$f>::to_bits), expected.min.map(<$f>::to_bits),
                                "minimum M={M} indexed={indexed} step={step} threads={threads} node={i}");
                            assert_eq!(node.max.map(<$f>::to_bits), expected.max.map(<$f>::to_bits),
                                "maximum M={M} indexed={indexed} step={step} threads={threads} node={i}");
                            assert_eq!(*node, expected);
                        }
                    }
                }
            }
        }
    };
}

precision!(single, tinybvh_rust, f32, u32);
precision!(double, tinybvh_rust::double, f64, u64);

#[test]
fn repeated_wide_refits_match_cpp() {
    let exe = format!("target/wide-refit-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/wide_refit.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let output = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut input = output.stdout.as_slice();
    for indexed in [false, true] {
        single::compare::<4>(&mut input, indexed, false);
        single::compare::<8>(&mut input, indexed, false);
        double::compare::<4>(&mut input, indexed, false);
        double::compare::<8>(&mut input, indexed, false);
    }
    single::compare::<4>(&mut input, false, true);
    single::compare::<8>(&mut input, false, true);
    double::compare::<4>(&mut input, false, true);
    double::compare::<8>(&mut input, false, true);
    assert!(input.is_empty());
}
