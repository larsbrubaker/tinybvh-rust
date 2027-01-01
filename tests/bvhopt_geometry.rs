use std::{fs, process::Command};
use tinybvh_rust::Triangle;

fn compile(base: &str) {
    let src = fs::read_to_string("cpp-reference/tools/bvhopt.cpp").unwrap();
    let header = format!("{base}.inc");
    let mut code = String::new();
    for (a, b) in [
        ("static bool LoadMesh(", "static void GenerateRays("),
        ("enum WideTargetId", "// the measured round gate"),
        ("struct GeometryIssues", "static void ReportGeometry("),
        ("struct Baseline {", "// What the optimizer achieved"),
    ] {
        let part = &src[src.find(a).unwrap()..];
        code.push_str(&part[..part.find(b).unwrap()]);
    }
    fs::write(&header, code).unwrap();
    let include = format!(
        "-DGEOMETRY=\"{}\"",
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
                "tests/bvhopt_geometry.cpp",
                "-o",
                base
            ])
            .status()
            .unwrap()
            .success()
    );
    fs::remove_file(header).unwrap();
}
fn encode(tris: &[Triangle]) -> Vec<u8> {
    let mut bytes = (tris.len() as u32).to_le_bytes().to_vec();
    for (i, v) in tris.iter().flatten().enumerate() {
        for x in v {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        // Different packed colors must not hide duplicates.
        bytes.extend_from_slice(&(i as u32).to_le_bytes());
    }
    bytes
}
#[test]
fn audit_and_baseline() {
    let base = format!("target/geometry-{}", std::process::id());
    compile(&base);
    let input = format!("{base}.bin");
    let out = format!("{base}.out");
    let (a, b, c) = ([0., 0., 0.], [1., 0., 0.], [0., 1., 0.]);
    let bad = vec![
        [a, a, b],
        [[f32::NAN, 0., 0.], b, c],
        [[0., f32::INFINITY, 0.], b, c],
        [[0., 0., -3.1e38], b, c],
    ];
    let mut mixed = bad.clone();
    mixed.extend([
        [a, b, c],
        [b, c, a],
        [a, c, b],
        [c, a, b],
        [[-0., 0., 0.], b, c],
        [b, a, c],
        [c, b, a],
    ]);
    let mut state = 777u32;
    for i in 0..256 {
        let [x, y, z] = std::array::from_fn(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 24) as f32 / 16.
        });
        let t = [[x, y, z], [x + 2., y, z + 1.], [x, y + 2., z]];
        mixed.push(t);
        if i % 7 == 0 {
            mixed.push([t[2], t[0], t[1]]);
        }
    }
    for bytes in [
        encode(&bad),
        encode(&mixed),
        fs::read("cpp-reference/testdata/suzanne.bin").unwrap(),
    ] {
        fs::write(&input, &bytes).unwrap();
        assert!(Command::new(&base)
            .args([&input, &out])
            .status()
            .unwrap()
            .success());
        let expected = fs::read(&out).unwrap();
        compare(&bytes, &expected);
    }
    for f in [base, input, out] {
        fs::remove_file(f).unwrap();
    }
}

#[path = "../examples/bvhopt.rs"]
mod tool;
fn compare(bytes: &[u8], expected: &[u8]) {
    use tool::{calibration::Target::*, geometry::*};
    let mesh = tool::load(bytes).unwrap();
    let mut words = expected
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| u32::from_ne_bytes(*v));
    assert_eq!(expected.len() % 4, 0);
    for &tri in &mesh {
        let key = canonical(tri);
        for x in key {
            assert_eq!(words.next(), Some(x))
        }
        let h = hash(&key);
        assert_eq!(words.next(), Some(h as u32));
        assert_eq!(words.next(), Some((h >> 32) as u32));
    }
    for fix in [false, true] {
        let f = audit(&mesh, fix);
        for x in [f.non_finite, f.degenerate, f.redundant, f.worst_copies] {
            assert_eq!(words.next(), Some(x))
        }
        for x in f.worst_at {
            assert_eq!(words.next(), Some(x.to_bits()))
        }
        assert_eq!(words.next(), Some(f.keep.len() as u32));
        for &x in f.keep.iter().chain(f.faces.iter().flatten()) {
            assert_eq!(words.next(), Some(x))
        }
        if !fix || (f.keep.is_empty() && f.dropped() != 0) {
            continue;
        }
        if f.dropped() != 0 {
            assert_eq!(f.keep.len() + f.dropped() as usize, mesh.len());
        }
        for t in [Binary, Cpu4, Compressed, Amd4, Amd8] {
            for plain in [false, true] {
                let [sah, epo] = baseline(&mesh, &f, t, plain);
                for (name, x) in [("sah", sah), ("epo", epo)] {
                    let cpp = f32::from_bits(words.next().unwrap());
                    assert_eq!(
                        cpp.to_bits(),
                        x.to_bits(),
                        "{} triangles {t:?} plain {plain} {name}: {cpp} vs {x}",
                        mesh.len()
                    );
                }
            }
        }
    }
    assert!(words.next().is_none());
}
