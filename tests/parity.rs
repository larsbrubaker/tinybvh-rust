#[path = "../demo/src/minimal.rs"]
mod minimal;
use std::{
    io::Write,
    process::{Command, Stdio},
};

#[test]
fn scalar_reference() {
    let exe = format!("target/reference-{}", std::process::id());
    std::fs::create_dir_all("target").unwrap();
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-pthread",
                "-ffp-contract=off",
                "-Icpp-reference",
                "tests/reference.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success(),
        "initialize cpp-reference with git submodule update --init"
    );
    single::run(&exe);
    double::run(&exe);
    std::fs::remove_file(exe).unwrap();
}

mod single {
    use tinybvh_rust::{Bvh, Instance, Ray, Triangle, FAR};
    type Float = f32;
    type Index = u32;
    const WIDTH: usize = 4;
    include!("support/corpus.rs");
}
mod double {
    use tinybvh_rust::double::{Bvh, Instance, Ray, Triangle, FAR};
    type Float = f64;
    type Index = u64;
    const WIDTH: usize = 8;
    include!("support/corpus.rs");
}
