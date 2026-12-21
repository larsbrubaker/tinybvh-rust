use std::process::Command;
use tinybvh_rust::{BuildSettings, SahCosts};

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
    let exe = format!("target/mbvh-build-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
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
    let output = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(output.status.success());
    for workers in [1, 4] {
        let mut input = output.stdout.as_slice();
        double::run::<4>(&mut input, workers);
        double::run::<8>(&mut input, workers);
        single::run::<4>(&mut input, workers);
        single::run::<8>(&mut input, workers);
        assert!(input.is_empty());
    }
}
