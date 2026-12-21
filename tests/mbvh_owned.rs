use std::process::Command;
use tinybvh_rust::{BuildSettings, SahCosts};

macro_rules! cases {
    ($module:path,$float:ty,$index:ty) => {
        use $module as b;
        const PRECISION: &str = stringify!($float);
        include!("support/mbvh_snapshot.rs");

        pub fn run<const M: usize>(input: &mut &[u8]) {
            let n = 257;
            let mut seed = 1027u32;
            let mut sample = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 16) as $float / 65536.
            };
            let mesh: Vec<b::Triangle> = (0..n)
                .map(|_| std::array::from_fn(|_| [sample(), sample(), sample()]))
                .collect();
            let faces: Vec<[$index; 3]> = (0..n)
                .map(|i| std::array::from_fn(|j| ((i * 3 + j + 1) % (n * 3)) as $index))
                .collect();
            let stride = if size_of::<$float>() == 4 { 32 } else { 48 };
            let mut bytes = Vec::new();
            for &[x, y, _] in mesh.as_flattened() {
                for value in [x, y, x - 2. * y] {
                    bytes.extend(value.to_ne_bytes());
                }
                bytes.resize(bytes.len() + stride - size_of::<b::Vec3>(), 0);
            }
            let records = b::VertexSlice::new(&bytes, 3 * n, stride).unwrap();
            let settings = BuildSettings {
                threads: 1,
                simd: None,
                costs: SahCosts {
                    traversal: 1.25,
                    intersection: 0.875,
                },
                ..Default::default()
            };
            let hq = BuildSettings {
                use_spatial_splits: true,
                ..settings
            };
            let mut binary = b::Bvh::build_configured(&mesh, settings);
            let probe = b::Ray::new([0.5, 0.5, 2.], [0., 0., -1.], 4.);
            assert!(binary.is_occluded(&probe));
            binary.set_opacity_micro_maps(&[0; 257], 4);
            let original = binary.nodes().as_ptr();
            let mut wide = b::MbvhSlot::from(b::DynamicMbvh::<M>::from_bvh(binary, 4, true, 1));
            check(&wide, 0, input);
            let moved = wide.release_ownership().unwrap();
            assert_eq!(original, moved.binary().unwrap().nodes().as_ptr());
            check(&moved, 1, input);
            check(&wide, 2, input);
            wide.rebuild_indexed(mesh.as_flattened(), &faces, settings);
            check(&wide, 3, input);
            wide.rebuild_strided(records, None, settings);
            check(&wide, 4, input);
            wide.rebuild_strided(records, Some(&faces), settings);
            check(&wide, 5, input);
            wide.rebuild_strided(records, None, hq);
            check(&wide, 6, input);
            wide.rebuild_strided(records, Some(&faces), hq);
            check(&wide, 7, input);
            wide.rebuild_indexed(mesh.as_flattened(), &faces, hq);
            check(&wide, 8, input);
            assert_eq!(original, moved.binary().unwrap().nodes().as_ptr());
            check(&moved, 9, input);
            assert!(!moved.binary().unwrap().is_occluded(&probe));
            assert!(!wide.binary().unwrap().is_occluded(&probe));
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
fn owned_binary_retains_opacity_across_moves_and_rebuilds() {
    let exe = format!("target/mbvh-owned-{}", std::process::id());
    let mut compiler = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()));
    if std::env::var_os("TINYBVH_OPTIMIZER_ASAN").is_some() {
        compiler.args(["-fsanitize=address", "-fno-omit-frame-pointer", "-g"]);
    }
    assert!(compiler
        .args([
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-pthread",
            "-Icpp-reference",
            "tests/mbvh_owned.cpp",
            "-o",
            &exe
        ])
        .status()
        .unwrap()
        .success());
    let result = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let mut bytes = result.stdout.as_slice();
    single::run::<4>(&mut bytes);
    single::run::<8>(&mut bytes);
    double::run::<4>(&mut bytes);
    double::run::<8>(&mut bytes);
    assert!(bytes.is_empty());
}
