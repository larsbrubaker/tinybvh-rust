use std::process::Command;
use tinybvh_rust::{BonsaiOptions, BonsaiTopTree, BuildSettings, SahCosts, SimdBuilder};

macro_rules! cases {
    ($name:ident, $path:path, $f:ty, $i:ty) => {
        mod $name {
            use super::*;
            use $path as b;
            type F = $f;
            type I = $i;

            include!("support/mbvh_build.rs");
        }
    };
}
cases!(single, tinybvh_rust, f32, u32);
cases!(double, tinybvh_rust::double, f64, u64);

#[test]
fn wide_build_optimize_and_refit() {
    for (flags, profiles) in [
        (&["-DTINYBVH_NO_SIMD"][..], 0..1),
        (
            match SimdBuilder::native() {
                Some(SimdBuilder::Avx) => &["-mavx"][..],
                Some(SimdBuilder::Neon) => &[],
                None => &["-DTINYBVH_NO_SIMD"],
            },
            1..4,
        ),
    ] {
        let exe = format!("target/mbvh-build-{}", std::process::id());
        assert!(
            Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
                .args(flags)
                .args([
                    "-std=c++17",
                    "-O2",
                    "-ffp-contract=off",
                    "-pthread",
                    "-Icpp-reference",
                    "tests/mbvh_build.cpp",
                    "-o",
                    &exe
                ])
                .status()
                .unwrap()
                .success()
        );
        for profile in profiles {
            let output = Command::new(&exe)
                .arg(profile.to_string())
                .output()
                .unwrap();

            assert!(
                output.status.success(),
                "profile={profile} {} {}",
                output.status,
                String::from_utf8_lossy(&output.stderr)
            );
            for workers in [1, 4] {
                let mut input = output.stdout.as_slice();
                double::run::<4>(&mut input, workers, profile);
                double::run::<8>(&mut input, workers, profile);
                single::run::<4>(&mut input, workers, profile);
                single::run::<8>(&mut input, workers, profile);
                assert!(input.is_empty());
            }
        }
        std::fs::remove_file(exe).unwrap();
    }
}
