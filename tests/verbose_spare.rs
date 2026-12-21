use std::{fs, path::Path, process::Command};
use tinybvh_rust::BuildSettings;

const N: usize = 5;

// Skip the native object image and the topology to reach the geometry
// section. Compare the record count, face count and XYZ bits only.
fn geometry(bytes: &[u8], width: usize, nodes: usize, count: usize) -> Vec<u8> {
    let object = if width == 4 { 400 } else { 464 };
    let stride = if width == 4 { 16 } else { 24 };
    let offset = 4 + width + object + width * (8 * nodes + N);
    let data = &bytes[offset..];
    assert_eq!(
        u32::from_ne_bytes(data[..4].try_into().unwrap()) as usize,
        count
    );
    assert_eq!(&data[4..8], &[0; 4]);
    assert_eq!(data.len(), 8 + count * stride);
    let mut xyz = Vec::new();
    for vertex in data[8..].chunks_exact(stride) {
        xyz.extend_from_slice(&vertex[..3 * width]);
    }
    xyz
}

macro_rules! cases {
    ($api:path,$f:ty,$index:ty) => {
        use $api as b;
        fn snapshot(tree: &b::Bvh<'_>, input: &mut &[u8]) {
            let mut row = vec![tree.is_indexed() as u8, tree.is_over_indices() as u8];
            row.extend(tree.primitive_count().to_ne_bytes());
            row.extend(tree.sah_cost().to_ne_bytes());
            for i in 0..=N {
                let mut ray = b::Ray::new([(2 * i) as $f + 0.125, 0.25, 3.], [0., 0., -1.], 7.);
                row.push(tree.is_occluded(&ray) as u8);
                row.extend(tree.intersect(&mut ray).to_ne_bytes());
                for v in [ray.hit.t, ray.hit.u, ray.hit.v] {
                    row.extend(v.to_ne_bytes());
                }
                row.extend(ray.hit.prim.to_ne_bytes());
                row.extend(ray.hit.inst.to_ne_bytes());
            }
            let (cpp, rest) = input.split_at(row.len());
            assert_eq!(row, cpp);
            *input = rest;
        }
        pub fn run(dir: &Path) {
            let width = size_of::<$f>();
            let output = Command::new(dir.join("oracle"))
                .current_dir(dir)
                .arg(width.to_string())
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
                ..Default::default()
            };
            let faces: Vec<[$index; 3]> = (0..N as $index)
                .map(|i| [3 * i, 3 * i + 2, 3 * i + 1])
                .collect();
            for step in [1, 2] {
                for extra in [1, 2, 3, 8] {
                    let count = 3 * N + extra;
                    let vertices: Vec<b::Vec3> = (0..count)
                        .map(|j| {
                            if j < 3 * N {
                                [
                                    (2 * (j / 3) + usize::from(j % 3 == 1)) as $f,
                                    (j % 3 == 2) as u8 as $f,
                                    0.,
                                ]
                            } else {
                                [(100 + j) as $f, -(j as $f), -0.]
                            }
                        })
                        .collect();
                    let stride = if width == 4 { 32 } else { 48 };
                    let mut bytes = Vec::new();
                    let mut xyz = Vec::new();
                    for (i, p) in vertices.iter().enumerate() {
                        for v in p {
                            xyz.extend(v.to_ne_bytes());
                            bytes.extend(v.to_ne_bytes());
                        }
                        bytes.resize((i + 1) * stride, 0);
                    }
                    let tree = if step == 1 {
                        b::Bvh::build_indexed_configured(&vertices, &faces, settings)
                    } else {
                        b::Bvh::build_strided_configured(
                            b::VertexSlice::new(&bytes, count, stride).unwrap(),
                            Some(&faces),
                            settings,
                        )
                    };
                    let verbose = b::VerboseBvh::from_bvh(&tree);
                    let fresh = b::Bvh::from_verbose(&verbose).unwrap();
                    let nodes = fresh.nodes().len();
                    let read = |stage: &str| {
                        fs::read(dir.join(format!("{stage}-{step}-{extra}"))).unwrap()
                    };
                    let cpp = read("fresh");
                    let resaved = read("resaved");
                    let mut saved = Vec::new();
                    fresh.save(&mut saved, true).unwrap();
                    snapshot(&fresh, &mut input);
                    for file in [&cpp, &saved] {
                        assert_eq!(geometry(file, width, nodes, count), xyz);
                    }
                    assert_eq!(geometry(&resaved, width, nodes, count), xyz);
                    // Both directions must keep spare records after decoding.
                    let mut second = input;
                    snapshot(&b::Bvh::load(&resaved).unwrap(), &mut second);
                    for file in [&cpp, &saved] {
                        let loaded = b::Bvh::load(file).unwrap();
                        let mut repeat = input;
                        snapshot(&loaded, &mut repeat);
                        let mut bytes = Vec::new();
                        loaded.save(&mut bytes, true).unwrap();
                        assert_eq!(geometry(&bytes, width, nodes, count), xyz);
                    }
                    input = second;
                }
            }
            assert!(input.is_empty());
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
fn fresh_conversion_keeps_spare_vertex_records() {
    let dir = std::env::current_dir()
        .unwrap()
        .join(format!("target/verbose-spare-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/verbose_spare.cpp",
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
