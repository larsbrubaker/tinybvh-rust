use std::process::Command;
use tinybvh_rust::{BuildSettings, SahCosts};

macro_rules! cases {
    ($path:path,$f:ty,$i:ty,$input:ident,$bins:ident) => {{
        use $path as b;
        for n in [17, 83, 257, 5201] {
            let mut word = || {
                let (data, rest) = $input.split_at(size_of::<$f>());
                $input = rest;
                <$f>::from_ne_bytes(data.try_into().unwrap())
            };
            let mesh: Vec<b::Triangle> = (0..n)
                .map(|_| std::array::from_fn(|_| std::array::from_fn(|_| word())))
                .collect();
            let boxes: Vec<_> = mesh
                .iter()
                .map(|[a, b, c]| [*a, [b[0], c[1], b[2]]])
                .collect();
            let settings = BuildSettings {
                bins: $bins,
                keep_splitting: n == 17,
                simd: None,
                threads: 3,
                presplit_factor: (n == 257).then_some(0.5),
                presplit_post_pass: false,
                costs: SahCosts {
                    traversal: 1.25,
                    intersection: 1.75,
                },
                ..Default::default()
            };
            let mut check = |label: &str, bytes: &[u8]| {
                let (expected, rest) = $input.split_at(bytes.len());
                $input = rest;
                assert_eq!(
                    bytes,
                    expected,
                    "{} bins={} n={n} {label}",
                    stringify!($f),
                    $bins
                );
            };
            let snapshot = |nodes: &[b::Node],
                            indices: &[$i],
                            cost: $f,
                            check: &mut dyn FnMut(&str, &[u8])| {
                check("nodes", &(nodes.len() as $i).to_ne_bytes());
                check("indices", &(indices.len() as $i).to_ne_bytes());
                check("SAH", &cost.to_ne_bytes());
                for (i, node) in nodes.iter().enumerate() {
                    if i == 1 {
                        continue;
                    }
                    for v in node.min {
                        check("min", &v.to_ne_bytes());
                    }
                    check("left", &node.left_first.to_ne_bytes());
                    for v in node.max {
                        check("max", &v.to_ne_bytes());
                    }
                    check("count", &node.tri_count.to_ne_bytes());
                }
                let mut covered = vec![false; n];
                for id in indices {
                    check("id", &id.to_ne_bytes());
                    covered[*id as usize] = true;
                }
                assert!(covered.into_iter().all(|seen| seen));
            };
            let tree = b::Bvh::build_configured(&mesh, settings);
            snapshot(
                tree.nodes(),
                tree.primitive_indices(),
                tree.sah_cost(),
                &mut check,
            );
            for j in 0..64 {
                let [x, y, _] = mesh[j % n][0];
                let mut ray = b::Ray::new(
                    [x + 0.25, y + 0.25, 20.],
                    [0., 0., -1.],
                    if j % 5 == 0 { 1. } else { 30. },
                );
                check("shadow", &[tree.is_occluded(&ray) as u8]);
                check("cost", &tree.intersect(&mut ray).to_ne_bytes());
                for v in [ray.hit.t, ray.hit.u, ray.hit.v] {
                    check("hit", &v.to_ne_bytes());
                }
                check("prim", &ray.hit.prim.to_ne_bytes());
                check("inst", &ray.hit.inst.to_ne_bytes());
            }
            let tree = b::Bvh::build_aabb_configured(&boxes, settings);
            snapshot(
                tree.nodes(),
                tree.primitive_indices(),
                tree.sah_cost(),
                &mut check,
            );
        }
    }};
}
#[test]
fn regular_bins() {
    for bins in [2, 7, 16, 32, 257] {
        let exe = format!("target/regular-bins-{}-{bins}", std::process::id());
        assert!(
            Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
                .arg(format!("-DBVHBINS={bins}"))
                .args([
                    "-std=c++17",
                    "-O2",
                    "-ffp-contract=off",
                    "-pthread",
                    "-Icpp-reference",
                    "tests/regular_bins.cpp",
                    "-o",
                    &exe
                ])
                .status()
                .unwrap()
                .success()
        );
        let output = Command::new(&exe).output().unwrap();
        std::fs::remove_file(exe).unwrap();
        assert!(output.status.success());
        let mut input = output.stdout.as_slice();
        cases!(tinybvh_rust, f32, u32, input, bins);
        cases!(tinybvh_rust::double, f64, u64, input, bins);
        assert!(input.is_empty());
    }
}

#[test]
fn invalid_scalar_counts_fail_before_allocating_bins() {
    let boxes = [[[0.; 3], [1.; 3]]; 4];
    for bins in [0, 1, i32::MAX as u32 + 1, u32::MAX] {
        assert!(std::panic::catch_unwind(|| {
            tinybvh_rust::double::Bvh::build_aabb_configured(
                &boxes,
                BuildSettings {
                    bins,
                    ..Default::default()
                },
            )
        })
        .is_err());
    }
}
