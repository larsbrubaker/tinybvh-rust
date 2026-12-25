use std::{array::from_fn, process::Command};
use tinybvh_rust::{
    BuildSettings, DynamicAmd4Bvh, DynamicAmd8Bvh, DynamicGpu4Bvh, SahCosts, Triangle, VertexSlice,
};

fn word(input: &mut &[u8]) -> u32 {
    let (v, rest) = input.split_at(4);
    *input = rest;
    u32::from_ne_bytes(v.try_into().unwrap())
}
macro_rules! cases {
    ($layout:ident,$packed:ident,$input:expr,$threads:expr) => {{
        let input = $input;
        for mode in 0..8 {
            for n in [1usize, 257, 2048] {
                let settings = BuildSettings {
                    costs: SahCosts {
                        traversal: 1.25,
                        intersection: 0.875,
                    },
                    threads: $threads,
                    simd: None,
                    use_spatial_splits: mode & 4 != 0,
                    ..Default::default()
                };
                let mut bytes = Vec::new();
                let mesh: Vec<Triangle> = (0..n)
                    .map(|_| {
                        from_fn(|_| {
                            let v: [f32; 4] = from_fn(|_| f32::from_bits(word(input)));
                            for x in v {
                                bytes.extend(x.to_ne_bytes());
                            }
                            bytes.extend([0xa5; 16]);
                            [v[0], v[1], v[2]]
                        })
                    })
                    .collect();
                let ids: Vec<[u32; 3]> = (0..n)
                    .map(|i| from_fn(|k| ((3 * i + k + 1) % (3 * n)) as u32))
                    .collect();
                let mut tree = match mode & 3 {
                    0 => $layout::build(&mesh, settings),
                    1 => $layout::build_indexed(mesh.as_flattened(), &ids, settings),
                    _ => $layout::build_strided(
                        VertexSlice::new(&bytes, 3 * n, 32).unwrap(),
                        (mode & 1 != 0).then_some(ids.as_slice()),
                        settings,
                    ),
                };
                tree.set_opacity_micro_maps(&vec![0; 2 * n], 7);
                for stage in 0..if n == 1 { 1 } else { 3 } {
                    if stage == 2 {
                        tree.set_opacity_micro_maps(&[], 0);
                    }
                    if stage != 0 {
                        tree.optimize(3 - stage, 4 - stage);
                    }
                    let case = format!(
                        "{} n={n} mode={mode} stage={stage} threads={}",
                        stringify!($layout),
                        $threads
                    );
                    let resolution = word(input);
                    let count = word(input);
                    assert_eq!(tree.wide().nodes().len(), count as usize, "{case}");
                    for i in 0..count {
                        let expected = word(input);
                        assert_eq!(
                            tree.subtree_sah_cost(i).to_bits(),
                            expected,
                            "{case} cost at {i}"
                        );
                        if i == 0 {
                            assert_eq!(tree.sah_cost().to_bits(), expected);
                        }
                    }
                    let order = tree.binary().primitive_indices();
                    assert_eq!(order.len(), word(input) as usize, "{case}");
                    for &id in order {
                        assert_eq!(id, word(input), "{case} permutation");
                    }
                    let packed = tree.packed();
                    assert_eq!(packed.costs(), settings.costs);
                    let mut bytes = vec![];
                    packed.save(&mut bytes).unwrap();
                    assert_eq!(
                        u32::from_ne_bytes(bytes[188..192].try_into().unwrap()),
                        resolution
                    );
                    assert_eq!(packed.has_opacity_micro_maps(), resolution != 0);
                    let restored = tinybvh_rust::$packed::load(&bytes).unwrap();
                    assert_eq!(restored.costs(), settings.costs);
                    assert_eq!(restored.blocks(), packed.blocks(), "{case} reload");
                    let reserved = word(input);
                    assert_eq!(packed.allocated_blocks(), reserved as usize, "{case} pool");
                    assert_eq!(
                        restored.allocated_blocks(),
                        packed.blocks().len(),
                        "{case} trimmed"
                    );
                    assert_eq!(
                        u32::from_ne_bytes(bytes[208..212].try_into().unwrap()),
                        reserved,
                        "{case} allocation"
                    );
                    assert_eq!(packed.blocks().len(), word(input) as usize, "{case}");
                    for (i, &x) in packed.blocks().as_flattened().iter().enumerate() {
                        assert_eq!(x, word(input), "{case} block {} lane {}", i / 4, i % 4);
                    }
                }
            }
        }
    }};
}

#[test]
fn device_blocks_after_repeated_optimization() {
    let exe = format!("target/gpu-wide-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-fno-strict-aliasing",
                "-pthread",
                "-Icpp-reference",
                "tests/gpu_wide_dynamic.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let result = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    for threads in [1, 4] {
        let mut input = result.stdout.as_slice();
        cases!(DynamicGpu4Bvh, Gpu4Bvh, &mut input, threads);
        cases!(DynamicAmd4Bvh, Amd4Bvh, &mut input, threads);
        cases!(DynamicAmd8Bvh, Amd8Bvh, &mut input, threads);
        assert!(input.is_empty());
    }
}
