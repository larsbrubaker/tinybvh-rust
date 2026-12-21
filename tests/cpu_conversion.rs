use std::{fs, process::Command};

macro_rules! cases {
    ($module:path,$float:ty,$index:ty) => {
        use $module as b;
        pub fn run<const M: usize>(input: &mut &[u8], unordered: &[u8]) {
            for shape in 0..4 {
                let n = match shape {
                    0 => 2,
                    1 => 13,
                    _ => 67,
                };
                let mesh: Vec<b::Triangle> = (0..n)
                    .map(|i| {
                        let x = match shape {
                            0 => i as $float / 2.,
                            1 => 0.,
                            _ => (i / 7) as $float,
                        };
                        [[x, 0., 0.], [x + 1., 0., 0.], [x, 1., 0.]]
                    })
                    .collect();
                let build = || {
                    if shape == 3 {
                        let bvh = b::Bvh::load(unordered).unwrap();
                        assert!(!bvh.has_ordered_nodes());
                        bvh
                    } else {
                        b::Bvh::build_quick_with_threads(&mesh, 1)
                    }
                };
                // Probabilities are indexed by the post-split binary tree.
                let mut split = build();
                split.split_leaves(4);
                let weights: Vec<_> = (0..split.nodes().len())
                    .map(|i| (1 + i % 13) as $float / 16.)
                    .collect();
                for quads in [false, true] {
                    for weighted in [false, true] {
                        for probabilities in [false, true] {
                            let mut binary = build();
                            let options = b::WideOptions {
                                costs: if weighted {
                                    tinybvh_rust::SahCosts {
                                        traversal: 2.25,
                                        intersection: 0.75,
                                    }
                                } else {
                                    Default::default()
                                },
                                leaf_limit: 19,
                                quads,
                                threads: 1,
                                probabilities: probabilities.then_some(weights.as_slice()),
                            };
                            let wide = b::Mbvh::<M>::for_cpu_layout_configured(&mut binary, options);
                            assert!(binary.has_ordered_nodes());
                            assert!(binary.nodes().iter().all(|p| p.tri_count <= 4));
                            assert!(wide.nodes().iter().all(|p| p.tri_count <= 4));
                            let mut out = Vec::new();
                            out.extend(wide.nodes()[0].child_count.to_ne_bytes());
                            out.extend((binary.nodes().len() as $index).to_ne_bytes());
                            for (i, p) in binary.nodes().iter().enumerate() {
                                if i == 1 {
                                    continue;
                                }
                                for x in p.min.into_iter().chain(p.max) {
                                    out.extend(x.to_ne_bytes());
                                }
                                out.extend(p.left_first.to_ne_bytes());
                                out.extend(p.tri_count.to_ne_bytes());
                            }
                            for id in binary.primitive_indices() {
                                out.extend(id.to_ne_bytes());
                            }
                            out.extend((wide.nodes().len() as $index).to_ne_bytes());
                            out.extend(wide.sah_cost(0).to_ne_bytes());
                            for p in wide.nodes() {
                                for x in p.min.into_iter().chain(p.max) {
                                    out.extend(x.to_ne_bytes());
                                }
                                out.extend(p.first_tri.to_ne_bytes());
                                out.extend(p.tri_count.to_ne_bytes());
                                for id in p.child {
                                    out.extend(id.to_ne_bytes());
                                }
                                out.extend(p.child_count.to_ne_bytes());
                            }
                            let (cpp, rest) = input.split_at(out.len());
                            if let Some(i) = out.iter().zip(cpp).position(|(a, b)| a != b) {
                                panic!("{} M={M} shape={shape} quads={quads} weighted={weighted} probabilities={probabilities} byte={i} cpp={} rust={}",stringify!($float),cpp[i],out[i]);
                            }
                            *input = rest;
                            if quads && !weighted && !probabilities {
                                let packed = b::Mbvh::<M>::for_cpu_layout(&mut build(), 1);
                                assert_eq!(packed.nodes(), wide.nodes());
                            }
                        }
                    }
                }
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
fn direct_cpu_conversion_preserves_pricing() {
    let exe = format!("target/cpu-conversion-{}", std::process::id());
    let f32 = format!("{exe}.32");
    let f64 = format!("{exe}.64");
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/cpu_conversion.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let result = Command::new(&exe).args([&f32, &f64]).output().unwrap();
    assert!(result.status.success());
    let single = fs::read(&f32).unwrap();
    let double = fs::read(&f64).unwrap();
    for file in [exe, f32, f64] {
        fs::remove_file(file).unwrap();
    }
    let mut bytes = result.stdout.as_slice();
    single::run::<4>(&mut bytes, &single);
    single::run::<8>(&mut bytes, &single);
    double::run::<4>(&mut bytes, &double);
    double::run::<8>(&mut bytes, &double);
    assert!(bytes.is_empty());
}

#[test]
#[should_panic(expected = "probabilities must match the binary node count")]
fn probabilities_must_cover_appended_binary_nodes() {
    use tinybvh_rust::{Bvh, Mbvh, WideOptions};
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]; 13];
    let mut tree = Bvh::build_quick_with_threads(&mesh, 1);
    let stale = vec![1.; tree.nodes().len()];
    Mbvh::<4>::for_cpu_layout_configured(
        &mut tree,
        WideOptions {
            probabilities: Some(&stale),
            ..Default::default()
        },
    );
}
