#[path = "../demo/src/renderer.rs"]
mod renderer;
use std::process::Command;

#[test]
fn ascii_renderer() {
    std::fs::create_dir_all("target").unwrap();
    let exe = format!("target/renderer-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-pthread",
                "-ffp-contract=off",
                "-Icpp-reference",
                "cpp-reference/examples/tiny_bvh_renderer.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let reference = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(reference.status.success());
    let (frame, nodes) = renderer::render();
    assert!(nodes > 1);
    assert_eq!(frame.len(), 6089);
    assert_eq!(frame, String::from_utf8(reference.stdout).unwrap());
}
