use std::{fs, process::Command};
const SUZANNE: &str = "cpp-reference/testdata/suzanne.bin";
fn oracle() -> Vec<u8> {
    let src = fs::read_to_string("cpp-reference/tools/bvhopt.cpp").unwrap();
    let part = |a: &str, b: &str| {
        let tail = &src[src.find(a).unwrap()..];
        &tail[..tail.find(b).unwrap()]
    };
    let exe = format!("target/bvhopt-density-{}", std::process::id());
    let path = format!("{exe}.inc");
    fs::write(
        &path,
        [
            part("struct DensityField\n", "// RoundGate:"),
            part(
                "void DensityField::BeginBuild(",
                "float Optimizer::LeafOwnArea(",
            ),
            part("static bool LoadMesh(", "static void GenerateRays("),
        ]
        .concat(),
    )
    .unwrap();
    let out = format!("{exe}.out");
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .arg(format!(
                "-DFIELD=\"{}\"",
                fs::canonicalize(&path).unwrap().display()
            ))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/bvhopt_density.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    assert!(Command::new(&exe)
        .args([SUZANNE, &out])
        .status()
        .unwrap()
        .success());
    let result = fs::read(&out).unwrap();
    for file in [path, out, exe] {
        fs::remove_file(file).unwrap();
    }
    result
}
#[path = "../examples/bvhopt.rs"]
mod tool;
use tool::density::{bounds, Density};
#[test]
fn density() {
    let bytes = oracle();
    let mut data = &bytes[..];
    macro_rules! word {
        ($v:expr) => {{
            let x = $v.to_ne_bytes();
            let (expected, tail) = data.split_at(x.len());
            assert_eq!(
                x,
                expected,
                "{} at {}",
                stringify!($v),
                bytes.len() - data.len()
            );
            data = tail;
        }};
    }
    let flat = vec![[[-2., 0., 0.], [1., 1., 0.], [2., 0., 0.]], [[0.; 3]; 3]];
    let real = tool::load(&fs::read(SUZANNE).unwrap()).unwrap();
    let indexed = vec![
        real[4],
        real[2],
        [real[1][0], real[1][2], real[1][1]],
        real[0],
    ];
    for (mesh, n) in [
        (&flat, 1),
        (&flat, 7),
        (&indexed, 9),
        (&real, 32),
        (&real, 128),
    ] {
        let (lo, hi) = bounds(mesh.iter().copied());
        let field = Density::build(mesh.iter().copied(), lo, hi, n).unwrap();
        for v in [field.origin, field.scale, field.cell_size]
            .into_iter()
            .flatten()
        {
            word!(v);
        }
        word!(field.diagonal);
        for &v in &field.table {
            word!(v);
        }
        for i in -4..=4 * n as i32 + 4 {
            let i = i as f64;
            word!(field.sample(i * 0.25, i * 0.125, n as f64 - i * 0.125));
        }
        word!(field.inside(lo, hi));
        for &tri in mesh {
            let (a, b) = bounds(std::iter::once(tri));
            word!(field.inside(a, b));
        }
    }
    assert!(data.is_empty());
}
#[test]
fn grid_size() {
    for n in [0, u32::MAX] {
        assert!(Density::build(std::iter::empty(), [0.; 3], [1.; 3], n).is_err());
    }
}
