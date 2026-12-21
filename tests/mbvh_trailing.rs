use std::process::Command;
use tinybvh_rust::BuildSettings;

macro_rules! cases {
    ($api:path, $f:ty, $index:ty) => {
        use $api as b;

        pub fn run<const M: usize>(input: &mut &[u8]) {
            const N: usize = 37;
            let stride = if size_of::<$f>() == 4 { 32 } else { 48 };
            for extra in 0..=2 {
                let count = 3 * N + extra;
                let records = |moved: bool| {
                    let mut bytes = Vec::new();
                    for i in 0..count {
                        let x = (2 * (i / 3) + usize::from(i % 3 == 1)) as $f;
                        let y = (i % 3 == 2) as u8 as $f;
                        let z = match (moved, i < 3 * N) {
                            (false, true) => (i % 7) as $f,
                            (true, true) => (16 + i % 11) as $f,
                            (false, false) => 999.,
                            (true, false) => -999.,
                        };
                        for v in [x, y, z] {
                            bytes.extend(v.to_ne_bytes());
                        }
                        bytes.resize((i + 1) * stride, 0);
                    }
                    bytes
                };
                let before = records(false);
                let after = records(true);
                let mut tree = b::DynamicMbvh::<M>::build_strided(
                    b::VertexSlice::new(&before, count, stride).unwrap(),
                    None,
                    BuildSettings {
                        threads: 1,
                        simd: None,
                        ..Default::default()
                    },
                );
                for moved in [false, true] {
                    if moved {
                        tree.refit_strided(
                            b::VertexSlice::new(&after, count, stride).unwrap(),
                            None,
                        );
                    }
                    let wide = tree.wide();
                    let root = &wide.nodes()[0];
                    assert_eq!(
                        [root.min[2], root.max[2]],
                        if moved { [16., 26.] } else { [0., 6.] }
                    );
                    assert_eq!(tree.primitive_indices().len(), N);
                    let mut row = Vec::new();
                    row.extend((wide.nodes().len() as $index).to_ne_bytes());
                    row.extend(wide.sah_cost(0).to_ne_bytes());
                    for a in wide.nodes() {
                        for x in a.min.into_iter().chain(a.max) {
                            row.extend(x.to_ne_bytes());
                        }
                        row.extend(a.first_tri.to_ne_bytes());
                        row.extend(a.tri_count.to_ne_bytes());
                        row.extend(a.child_count.to_ne_bytes());
                        for id in &a.child[..a.child_count as usize] {
                            row.extend(id.to_ne_bytes());
                        }
                    }
                    for id in tree.primitive_indices() {
                        row.extend(id.to_ne_bytes());
                    }
                    let (cpp, rest) = input.split_at(row.len());
                    if let Some(i) = row.iter().zip(cpp).position(|(a, b)| a != b) {
                        panic!(
                            "{} MBVH{M} extra={extra} moved={moved} byte {i} Rust={} C++={}",
                            stringify!($f),
                            row[i],
                            cpp[i]
                        );
                    }
                    *input = rest;
                }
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
fn strided_wide_refit_ignores_incomplete_final_triangle() {
    let exe = format!("target/mbvh-trailing-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/mbvh_trailing.cpp",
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
    single::run::<4>(&mut input);
    single::run::<8>(&mut input);
    double::run::<4>(&mut input);
    double::run::<8>(&mut input);
    assert!(input.is_empty());
}
