use std::{fs, path::Path, process::Command};
use tinybvh_rust::{BuildSettings, SahCosts};

macro_rules! cases {
    ($api:path, $f:ty, $index:ty) => {
        use $api as b;

        fn metrics(over: bool, costs: SahCosts, sah: $f) -> Vec<u8> {
            let mut row = vec![u8::from(over)];
            row.extend(costs.traversal.to_ne_bytes());
            row.extend(costs.intersection.to_ne_bytes());
            row.extend(sah.to_ne_bytes());
            row
        }

        fn snapshot(tree: &b::Bvh<'_>, n: usize) -> Vec<u8> {
            let mut row = metrics(tree.is_over_indices(), tree.costs(), tree.sah_cost());
            row.push(tree.is_indexed() as u8);
            row.extend((tree.nodes().len() as $index).to_ne_bytes());
            for (i, node) in tree.nodes().iter().enumerate() {
                if i == 1 {
                    continue;
                }
                for x in node.min.into_iter().chain(node.max) {
                    row.extend(x.to_ne_bytes());
                }
                row.extend(node.left_first.to_ne_bytes());
                row.extend(node.tri_count.to_ne_bytes());
            }
            assert_eq!(tree.primitive_indices().len(), n);
            for id in tree.primitive_indices() {
                row.extend(id.to_ne_bytes());
            }
            for i in 0..=n {
                let mut ray = b::Ray::new([(2 * i) as $f + 0.125, 0.25, 3.], [0., 0., -1.], 7.);
                row.push(tree.is_occluded(&ray) as u8);
                row.extend(tree.intersect(&mut ray).to_ne_bytes());
                for x in [ray.hit.t, ray.hit.u, ray.hit.v] {
                    row.extend(x.to_ne_bytes());
                }
                row.extend(ray.hit.prim.to_ne_bytes());
                row.extend(ray.hit.inst.to_ne_bytes());
            }
            row
        }

        fn records(vertices: &[b::Vec3]) -> (Vec<u8>, usize) {
            let stride = if size_of::<$f>() == 4 { 32 } else { 48 };
            let mut bytes = Vec::new();
            for (i, v) in vertices.iter().enumerate() {
                for x in v {
                    bytes.extend(x.to_ne_bytes());
                }
                bytes.resize((i + 1) * stride, 0);
            }
            (bytes, stride)
        }

        pub fn run(dir: &Path) {
            let output = Command::new(dir.join("oracle"))
                .current_dir(dir)
                .arg(size_of::<$f>().to_string())
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let mut input = output.stdout.as_slice();
            let settings = BuildSettings {
                threads: 1,
                simd: None,
                costs: SahCosts {
                    traversal: 0.75,
                    intersection: 2.5,
                },
                ..Default::default()
            };
            for n in [1, 37] {
                let mesh: Vec<b::Triangle> = (0..n)
                    .map(|i| {
                        let x = (2 * i) as $f;
                        [[x, 0., 0.], [x + 1., 0., 0.], [x, 1., 0.]]
                    })
                    .collect();
                let vertices = mesh.as_flattened();
                let faces: Vec<[$index; 3]> = (0..n as $index)
                    .map(|i| [3 * i, 3 * i + 2, 3 * i + 1])
                    .collect();
                let (bytes, stride) = records(vertices);
                for mode in 0..4 {
                    let indexed = mode & 1 != 0;
                    let mut source = if mode & 2 != 0 {
                        b::Bvh::build_strided_configured(
                            b::VertexSlice::new(&bytes, vertices.len(), stride).unwrap(),
                            indexed.then_some(faces.as_slice()),
                            settings,
                        )
                    } else if indexed {
                        b::Bvh::build_indexed_configured(vertices, &faces, settings)
                    } else {
                        b::Bvh::build_configured(&mesh, settings)
                    };
                    let mut compare = |stage: &str, row: Vec<u8>| {
                        let (cpp, rest) = input.split_at(row.len());
                        if let Some(i) = row.iter().zip(cpp).position(|(a, b)| a != b) {
                            panic!(
                                "{} n={n} mode={mode} {stage} byte {i} Rust={} C++={}",
                                stringify!($f),
                                row[i],
                                cpp[i]
                            );
                        }
                        input = rest;
                    };
                    compare("source", snapshot(&source, n));
                    let normal = b::VerboseBvh::from_bvh(&source);
                    let weighted = b::VerboseBvh::from_bvh_with_costs(
                        &source,
                        SahCosts {
                            traversal: 1.5,
                            intersection: 1.75,
                        },
                    );
                    for (stage, v) in [
                        ("default verbose", &normal),
                        ("weighted verbose", &weighted),
                    ] {
                        compare(
                            stage,
                            metrics(v.is_over_indices(), v.costs(), v.sah_cost(0)),
                        );
                    }
                    // The source-preserving Rust round trip still retains
                    // its face list. A fresh C++ destination has no such list.
                    assert_eq!(normal.to_bvh().is_indexed(), indexed);
                    let fresh = b::Bvh::from_verbose(&weighted).unwrap();
                    let configured = b::Bvh::from_verbose_with_costs(
                        &normal,
                        SahCosts {
                            traversal: 0.625,
                            intersection: 1.25,
                        },
                    )
                    .unwrap();
                    let fresh_row = snapshot(&fresh, n);
                    compare("fresh", fresh_row.clone());
                    compare("configured", snapshot(&configured, n));
                    let cpp = fs::read(dir.join(format!("fresh-{n}-{mode}"))).unwrap();
                    compare("C++ file", snapshot(&b::Bvh::load(&cpp).unwrap(), n));
                    let mut saved = Vec::new();
                    fresh.save(&mut saved, true).unwrap();
                    // Build provenance is independent of the index pointer.
                    let over = 4 + size_of::<$index>() + 5;
                    assert_eq!(saved[over], cpp[over]);
                    let loaded = b::Bvh::load(&saved).unwrap();
                    assert!(snapshot(&loaded, n) == fresh_row);
                    source.optimize(0, 8, 0.1);
                    compare("in-place", snapshot(&source, n));
                }
            }
            assert!(input.is_empty());

            // Two faces share a three-vertex buffer. C++ would need six
            // contiguous records to trace the resulting non-indexed copy.
            let v = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
            let faces = [[0, 1, 2], [0, 2, 1]];
            let (bytes, stride) = records(&v);
            for tree in [
                b::Bvh::build_indexed_configured(&v, &faces, settings),
                b::Bvh::build_strided_configured(
                    b::VertexSlice::new(&bytes, v.len(), stride).unwrap(),
                    Some(&faces),
                    settings,
                ),
            ] {
                let verbose = b::VerboseBvh::from_bvh(&tree);
                assert!(b::Bvh::from_verbose(&verbose).is_err());
                assert!(b::Bvh::from_verbose_with_costs(&verbose, settings.costs).is_err());
                assert!(verbose.to_bvh().is_indexed());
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
fn fresh_and_in_place_verbose_destinations() {
    let dir = std::env::current_dir()
        .unwrap()
        .join(format!("target/verbose-destination-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/verbose_destination.cpp",
                "-o"
            ])
            .arg(dir.join("oracle"))
            .status()
            .unwrap()
            .success()
    );
    single::run(&dir);
    double::run(&dir);
    fs::remove_dir_all(dir).unwrap();
}
