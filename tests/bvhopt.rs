#[path = "../examples/bvhopt.rs"]
mod tool;
use std::{fs, process::Command};

#[test]
fn sampling_and_traversal() {
    let base = format!("target/bvhopt-{}", std::process::id());
    let (header, output) = (format!("{base}.inc"), format!("{base}.bin"));
    let src = fs::read_to_string("cpp-reference/tools/bvhopt.cpp").unwrap();
    let mut sections = String::new();
    for (start, end) in [
        ("static float SurfaceArea(", "// DensityField:"),
        ("struct SampleRNG", "static std::string StripExtension"),
        ("struct RaySet", "// per-layout plumbing"),
    ] {
        let part = &src[src.find(start).unwrap()..];
        sections.push_str(&part[..part.find(end).unwrap()]);
    }
    fs::write(&header, sections).unwrap();
    let include = format!(
        "-DBVHOPT=\"{}\"",
        fs::canonicalize(&header).unwrap().display()
    );
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                &include,
                "tests/bvhopt.cpp",
                "-o",
                &base
            ])
            .status()
            .unwrap()
            .success()
    );
    let generated = format!("{base}.mesh");
    let mut state = 0x2dd34513u32;
    for n in [0u32, 1, 257] {
        let input = if n == 0 {
            "cpp-reference/testdata/suzanne.bin"
        } else {
            let mut bytes = n.to_le_bytes().to_vec();
            for _ in 0..n {
                let [x, y, z] = std::array::from_fn(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    (state >> 24) as f32 / 32.
                });
                for v in [x, y, z, -0., x + 1., y, z, 0., x, y + 1., z, 0.] {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            fs::write(&generated, bytes).unwrap();
            &generated
        };
        assert!(Command::new(&base)
            .args([input, &output])
            .status()
            .unwrap()
            .success());
        compare(&fs::read(input).unwrap(), &fs::read(&output).unwrap());
    }
    for file in [base, header, output, generated] {
        fs::remove_file(file).unwrap();
    }
}

fn compare(input: &[u8], mut data: &[u8]) {
    let mesh = tool::load(input).unwrap();
    let tree = tool::build(&mesh);
    fn word(data: &mut &[u8]) -> u32 {
        let (head, tail) = data.split_first_chunk::<4>().unwrap();
        *data = tail;
        u32::from_ne_bytes(*head)
    }
    fn double(data: &mut &[u8]) -> u64 {
        let (head, tail) = data.split_first_chunk::<8>().unwrap();
        *data = tail;
        u64::from_ne_bytes(*head)
    }
    assert_eq!(word(&mut data) as usize, tree.nodes().len(), "nodes");
    assert_eq!(word(&mut data), tree.depth(), "depth");
    let reverse = word(&mut data) != 0;
    let fused = word(&mut data) != 0;
    for camera in [false, true] {
        for seed in [0, 0x12345678 ^ 0x9e3779b9, 0x12345678 ^ 0x85ebca6b] {
            let count = word(&mut data) as usize;
            let mut rays = Vec::new();
            let cost = tool::generate(&tree, 1024, seed, camera, reverse, fused, |(o, d), t, c| {
                for (k, v) in o.into_iter().chain(d).chain([t]).enumerate() {
                    assert_eq!(
                        word(&mut data),
                        v.to_bits(),
                        "camera {camera} seed {seed} ray {} field {k}",
                        rays.len()
                    );
                }
                assert_eq!(
                    word(&mut data),
                    c as u32,
                    "cost ray {} seed {seed} camera {camera} fused {fused}",
                    rays.len()
                );
                rays.push((o, d));
            });
            assert_eq!(rays.len(), count);
            assert_eq!(double(&mut data), cost.to_bits());
            for axis in 0..3 {
                let mut d = [0.; 3];
                d[axis] = 1.;
                rays.push((tree.nodes()[0].min, d));
                rays.push((tree.nodes()[0].max, d.map(|v| -v)));
            }
            for root in [false, true] {
                for x in tool::work::steps(&tree, &mesh, &rays, root) {
                    assert_eq!(double(&mut data), x.to_bits(), "steps root {root}");
                }
            }
            let visits = tool::work::visits(&tree, &mesh, &rays);
            for (i, &n) in visits.iter().enumerate() {
                assert_eq!(word(&mut data), n, "visits node {i}");
                assert!(n as usize <= rays.len());
            }
            for threshold in [0, 8, u32::MAX] {
                let field = tool::work::probabilities(&tree, &visits, threshold);
                for (i, p) in field.into_iter().enumerate() {
                    assert_eq!(
                        word(&mut data),
                        p.to_bits(),
                        "probability {threshold} node {i}"
                    );
                }
            }
        }
    }
    let sample = |salt| {
        let mut rays = Vec::new();
        tool::generate(
            &tree,
            1024,
            0x12345678u32 ^ salt,
            true,
            reverse,
            fused,
            |r, _, _| rays.push(r),
        );
        rays
    };
    let fit = sample(0x9e3779b9u32);
    let score = sample(0x85ebca6bu32);
    let mut tree = tree;
    tree.split_leaves(4);
    tree.compact();
    let counts = tool::work::visits(&tree, &mesh, &fit);
    let (hot, stats) = tool::work::hot_order(&tree, &mesh, &counts).unwrap();
    for n in stats {
        assert_eq!(word(&mut data), n);
    }
    assert_eq!(word(&mut data) as usize, hot.nodes().len());
    for (i, n) in hot.nodes().iter().enumerate() {
        if i == 1 {
            continue;
        }
        for v in n.min.into_iter().chain(n.max) {
            assert_eq!(word(&mut data), v.to_bits(), "hot node {i}");
        }
        assert_eq!(word(&mut data), n.left_first);
        assert_eq!(word(&mut data), n.tri_count);
    }
    for &id in hot.primitive_indices() {
        assert_eq!(word(&mut data), id);
    }
    let counts = tool::work::visits(&hot, &mesh, &fit);
    let field = tool::work::probabilities(&hot, &counts, 8);
    for weights in [None, Some(field.as_slice())] {
        for width in [4, 8] {
            for quads in [false, true] {
                let steps = if width == 4 {
                    tool::work::wide_steps::<4>(&hot, &mesh, &score, weights, quads)
                } else {
                    tool::work::wide_steps::<8>(&hot, &mesh, &score, weights, quads)
                };
                for (i, x) in steps.into_iter().enumerate() {
                    assert_eq!(
                        double(&mut data),
                        x.to_bits(),
                        "width {width} weighted {} quads {quads} field {i}",
                        weights.is_some()
                    );
                }
            }
        }
    }
    assert!(data.is_empty());
}
