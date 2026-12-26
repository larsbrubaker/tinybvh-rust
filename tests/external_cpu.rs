use std::process::Command;

macro_rules! comparison {
    ($name:ident,$api:path,$ty:ty,$index:ty) => {
        mod $name {
            use std::io::Read;
            use tinybvh_rust::{BuildSettings, SahCosts};
            use $api as b;
            type Float = $ty;
            type Index = $index;
            include!("support/dynamic_snapshot.rs");

            pub fn compare<const M: usize>(input: &mut &[u8]) {
                let source_settings = BuildSettings {
                    threads: 1,
                    simd: None,
                    costs: SahCosts {
                        traversal: 1.75,
                        intersection: 0.625,
                    },
                    ..Default::default()
                };
                let destination = BuildSettings {
                    discard_intermediates: true,
                    costs: SahCosts {
                        traversal: 0.75,
                        intersection: 1.125,
                    },
                    ..source_settings
                };
                for (n, quads) in [(37, true), (257, true), (37, false), (257, false)] {
                    let original = mesh(n);
                    let mut moved = original.clone();
                    for (j, p) in moved.as_flattened_mut().iter_mut().enumerate() {
                        p[0] += ((j % 13) as i32 - 6) as Float / 256.;
                        p[2] -= p[1] / 4.;
                    }
                    let wide = b::DynamicMbvh::<M>::build(&original, source_settings);
                    let mut tree = if quads {
                        b::DynamicCpuBvh::from_mbvh(wide, destination)
                    } else {
                        b::DynamicCpuBvh::from_mbvh_with_leaf_quads(wide, destination, false)
                    };
                    for stage in ["convert", "refit", "optimize"] {
                        match stage {
                            "refit" => tree.refit(&moved),
                            "optimize" => tree.optimize(3, 8),
                            _ => {}
                        }
                        let source = tree.intermediates().unwrap();
                        assert_eq!(tree.packed().leaf_quads(), quads);
                        assert!(!source.binary().leaf_quads());
                        for costs in [source.wide().costs(), source.binary().costs()] {
                            for value in [costs.traversal, costs.intersection] {
                                let mut bytes = [0; 4];
                                input.read_exact(&mut bytes).unwrap();
                                assert_eq!(bytes, value.to_ne_bytes(), "{stage} costs");
                            }
                        }
                        for word in [
                            source.wide().nodes().len() as Index,
                            source.primitive_indices().len() as Index,
                        ]
                        .into_iter()
                        .chain(source.primitive_indices().iter().copied())
                        {
                            let mut bytes = [0; size_of::<Index>()];
                            input.read_exact(&mut bytes).unwrap();
                            assert_eq!(bytes, word.to_ne_bytes(), "{stage} source");
                        }
                        snapshot(input, tree.packed(), n, stage);
                    }
                    let (cpu, source) = tree.into_parts();
                    assert!(!cpu.is_rebuildable());
                    assert_eq!(source.unwrap().wide().nodes().len(), cpu.node_count());
                }
            }
        }
    };
}
comparison!(single, tinybvh_rust, f32, u32);
comparison!(double, tinybvh_rust::double, f64, u64);

#[test]
fn external_cpu_maintenance() {
    let exe = format!("target/external-cpu-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/external_cpu.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let out = Command::new(&exe).output().unwrap();
    std::fs::remove_file(&exe).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut input = out.stdout.as_slice();
    single::compare::<4>(&mut input);
    single::compare::<8>(&mut input);
    double::compare::<4>(&mut input);
    double::compare::<8>(&mut input);
    assert!(input.is_empty());
}
