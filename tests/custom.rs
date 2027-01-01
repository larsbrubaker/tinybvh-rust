use std::process::Command;
#[path = "../demo/src/spheres.rs"]
mod spheres;
#[test]
fn custom_example_frames() {
    let path = std::env::current_dir().unwrap().join("target");
    std::fs::create_dir_all(&path).unwrap();
    let program = path.join(format!("custom-{}", std::process::id()));
    let frame = program.with_extension("raw");
    let bytes = std::fs::read("cpp-reference/testdata/cryteksponza.bin").unwrap();
    let bunny = std::fs::read("cpp-reference/testdata/bunny.bin").unwrap();
    for case in [
        "pt",
        "raybundle",
        "viewer",
        "collide",
        "instancing",
        "instancing_double",
        "custom",
        "custom_double",
    ] {
        let bundle = case == "raybundle";
        let viewer = case == "viewer";
        let collide = case == "collide";
        let instancing = case.starts_with("instancing");
        let wide = case.ends_with("_double");
        assert!(
            Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
                .args([
                    "-std=c++17",
                    "-O2",
                    "-pthread",
                    "-ffp-contract=off",
                    "-Icpp-reference"
                ])
                .args((case == "pt").then_some("-DPATH_TRACER"))
                .args(bundle.then_some("-DBUNDLE"))
                .args(viewer.then_some("-DVIEWER"))
                .args(collide.then_some("-DCOLLIDE"))
                .args(instancing.then_some("-DINSTANCING"))
                .args(wide.then_some("-DWIDE"))
                .args(["tests/custom.cpp", "-o"])
                .arg(&program)
                .status()
                .unwrap()
                .success()
        );
        let run = Command::new(&program)
            .current_dir("cpp-reference")
            .arg(&frame)
            .args(collide.then_some("1024"))
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        let cpp = std::fs::read(&frame).unwrap();
        let (rust, _) = if case == "pt" {
            let mut probes = run.stdout.split(|&x| x == b'\n');
            let reverse = match probes.next().unwrap() {
                b"reversed=0" => false,
                b"reversed=1" => true,
                _ => panic!("missing RNG order probe"),
            };
            let fused = match probes.next() {
                Some(b"fused=1") => true,
                Some(b"fused=0") => false,
                _ => panic!("missing FMA probe"),
            };
            (spheres::pt::reference_frames(reverse, fused), 0)
        } else if bundle {
            spheres::Bundle::load(&bytes).draw()
        } else if viewer {
            let fused = match run.stdout.split(|&c| c == b'\n').next().unwrap() {
                b"fused=1" => true,
                b"fused=0" => false,
                _ => panic!("unexpected FMA probe"),
            };
            spheres::viewer(&bytes, fused)
        } else if collide {
            let wide_fabs = match run.stdout.split(|&c| c == b'\n').next().unwrap() {
                b"fabs-width=4" => false,
                b"fabs-width=8" => true,
                _ => panic!("unexpected fabs result type"),
            };
            let heights: Vec<u32> = String::from_utf8_lossy(&run.stdout)
                .lines()
                .filter_map(|line| line.strip_prefix("height="))
                .map(|v| v.parse().unwrap())
                .collect();
            assert_eq!(heights.len(), 1024);
            (spheres::collision(&bytes, wide_fabs, &heights), 0)
        } else {
            let mut frames = Vec::new();
            spheres::sequence(
                &bytes,
                wide,
                if instancing { &bunny } else { &[] },
                &spheres::STEPS,
                |_, pixels, _| {
                    frames.extend_from_slice(&pixels);
                    Ok(())
                },
            )
            .unwrap();
            (frames, 0)
        };
        let (width, frame_height, frames) = if case == "pt" {
            (800, 600, 2)
        } else if collide || instancing || case.starts_with("custom") {
            (800, 600, 4)
        } else if bundle {
            (800, 800, 1)
        } else if viewer {
            (1600, 900, 1)
        } else {
            unreachable!("unknown example {case}")
        };
        assert_eq!(cpp.len(), width * frame_height * frames * 4);
        assert_eq!(rust.len(), cpp.len());
        for (i, (a, b)) in cpp
            .as_chunks::<4>()
            .0
            .iter()
            .zip(rust.as_chunks::<4>().0)
            .enumerate()
        {
            assert_eq!(
                u32::from_ne_bytes(*a),
                u32::from_ne_bytes(*b),
                "case={case} frame={} pixel ({},{})",
                i / width / frame_height,
                i % width,
                i / width % frame_height
            );
        }
    }
    std::fs::remove_file(program).unwrap();
    std::fs::remove_file(frame).unwrap();
}

#[path = "support/voxel.rs"]
mod voxel;

#[cfg(feature = "diagnostics")]
#[test]
fn dobb_leaf_xray() {
    use spheres::dobb_view::{build, mesh, render};
    let program = std::env::current_dir()
        .unwrap()
        .join("target")
        .join(format!("dobb-view-{}", std::process::id()));
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++20",
                "-O2",
                "-pthread",
                "-ffp-contract=off",
                "-Icpp-reference",
                "tests/dobb_view.cpp",
                "-o"
            ])
            .arg(&program)
            .status()
            .unwrap()
            .success()
    );
    let reference = Command::new(&program)
        .current_dir("cpp-reference")
        .output()
        .unwrap();
    std::fs::remove_file(program).unwrap();
    assert!(reference.status.success());
    let triangles = mesh(&std::fs::read("cpp-reference/testdata/cryteksponza.bin").unwrap());
    let pixels = render(&build(&triangles), &triangles);
    assert_eq!(pixels.len(), reference.stdout.len());
    for (i, (a, b)) in pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(reference.stdout.as_chunks::<4>().0.iter())
        .enumerate()
    {
        assert_eq!(a, b, "Sponza X-ray pixel {i}");
    }
}
