#[path = "../examples/gpu2/scene.rs"]
mod scene;
use std::{
    io::{BufReader, Read},
    process::{Command, Stdio},
};
use tinybvh_rust::{BuildSettings, Bvh, GpuBvh};
#[test]
fn compressed_dragon_instances() {
    let exe = std::env::current_dir()
        .unwrap()
        .join(format!("target/dragon-{}", std::process::id()));
    assert!(Command::new("python3")
        .arg("tests/dragon.py")
        .arg(&exe)
        .status()
        .unwrap()
        .success());
    let mut child = Command::new(&exe)
        .current_dir("cpp-reference")
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = BufReader::new(child.stdout.take().unwrap());
    let mut compare = |name: &str, i: usize, expected: &[u8]| {
        let mut buf = [0; 192];
        let data = &mut buf[..expected.len()];
        input.read_exact(data).unwrap();
        assert_eq!(data, expected, "{name} {i}");
    };
    let dragon = scene::dragon(
        &std::fs::read("cpp-reference/testdata/dragon.bin").unwrap(),
        4,
        false,
    );
    for (name, blocks) in [
        ("nodes", dragon.node_blocks()),
        ("triangles", dragon.triangle_blocks()),
    ] {
        compare(name, 0, &(blocks.len() as u32).to_ne_bytes());
        for (i, w) in blocks.iter().enumerate() {
            compare(name, i, w.map(u32::to_ne_bytes).as_flattened());
        }
    }
    let grid = scene::instances(&dragon);
    let gpu = GpuBvh::build_instances_configured(
        &grid,
        BuildSettings {
            threads: 4,
            ..Default::default()
        },
    );
    let tree = gpu.binary();
    let nodes = gpu.nodes();
    compare("TLAS size", 0, &(nodes.len() as u32).to_ne_bytes());
    for (i, n) in nodes.iter().enumerate() {
        compare("TLAS", i, &n.to_ne_bytes());
    }
    for (i, id) in tree.primitive_indices().iter().enumerate() {
        compare("instance order", i, &id.to_ne_bytes());
    }
    for (i, item) in grid.iter().enumerate() {
        compare("instance", i, &item.to_ne_bytes(1)[..160]);
    }
    let records = scene::records(tree, 4);
    assert_eq!(records, scene::records(tree, 1));
    for (i, r) in records.iter().enumerate() {
        compare("hit and shadow", i, r.map(u32::to_ne_bytes).as_flattened());
    }
    assert_eq!(input.read(&mut [0]).unwrap(), 0);
    assert!(child.wait().unwrap().success());
    std::fs::remove_file(exe).unwrap();
}

fn capture(precomputed: bool) -> &'static [u8] {
    if precomputed {
        include_bytes!("data/gpu2-m5-transforms.bin")
    } else {
        include_bytes!("data/gpu2-m5-edges.bin")
    }
}

#[test]
fn replay_m5_opencl() {
    for precomputed in [false, true] {
        let mut dragon = scene::dragon(
            &std::fs::read("cpp-reference/testdata/dragon.bin").unwrap(),
            4,
            precomputed,
        );
        dragon.set_kernel(tinybvh_rust::CwKernel::OpenClFused);
        let grid = scene::instances(&dragon);
        let tree = Bvh::build_instances_with_threads(&grid, 4);
        if !precomputed {
            if let Some(file) = std::env::var_os("GPU2_LIGHTING_720P") {
                check_lighting(&tree, 0, 1280, 720, &std::fs::read(file).unwrap());
            }
            check_primary(&tree, GENERATED, EXTENDED, 1);
            check_primary(&tree, GENERATED, EXTENDED, 4);
            for threads in [1, 4] {
                check_lighting(
                    &tree,
                    threads,
                    64,
                    36,
                    include_bytes!("data/gpu2-m5-lighting.bin"),
                );
            }
        }
        let records = scene::records(&tree, 4);
        check_records(
            precomputed,
            &records
                .iter()
                .flat_map(|r| r.iter().flat_map(|w| w.to_le_bytes()))
                .collect::<Vec<_>>(),
        );
    }
}

fn check_records(precomputed: bool, bytes: &[u8]) {
    let expected = capture(precomputed);
    assert_eq!(
        bytes.len(),
        scene::COUNT * 20 + scene::WIDTH * scene::HEIGHT * 20
    );
    assert_eq!(bytes.len(), expected.len());
    for (i, (actual, original)) in bytes
        .as_chunks::<20>()
        .0
        .iter()
        .zip(expected.as_chunks::<20>().0.iter())
        .enumerate()
    {
        assert_eq!(actual, original, "precomputed={precomputed} ray {i}");
    }
}

#[test]
#[ignore = "Requires a local OpenCL device matching the fused Apple vector builtins"]
fn opencl_dragon_instances() {
    for precomputed in [false, true] {
        let exe = std::env::current_dir()
            .unwrap()
            .join(format!("target/dragon-opencl-{}", std::process::id()));
        assert!(Command::new("python3")
            .arg("tests/dragon.py")
            .arg(&exe)
            .arg("--opencl")
            .args(precomputed.then_some("--precomputed"))
            .status()
            .unwrap()
            .success());
        if !precomputed {
            let result = Command::new(&exe)
                .arg("finalize")
                .current_dir("cpp-reference")
                .output()
                .unwrap();
            assert!(result.status.success());
            assert_eq!(result.stdout.len(), PIXELS.len());
            assert!(result.stdout == PIXELS);
            if std::env::var_os("FULL_CAMERA").is_some() {
                let run = |arg: &str| {
                    let output = Command::new(&exe)
                        .arg(arg)
                        .current_dir("cpp-reference")
                        .output()
                        .unwrap();
                    assert!(output.status.success());
                    assert_eq!(output.stdout.len(), 2 * 1280 * 720 * 64);
                    output.stdout
                };
                let input = run("full");
                let extended = run("extend-full");
                let mut expected = input.as_chunks::<64>().0.iter();
                for (cam, spp) in cameras() {
                    for (i, state) in cam.generate(1280, 720, spp).iter().enumerate() {
                        assert_eq!(
                            state.map(u32::to_le_bytes).as_flattened(),
                            expected.next().unwrap(),
                            "spp={spp} path={i}"
                        );
                    }
                }
                assert!(expected.next().is_none());
                let mut hits = Vec::with_capacity(input.len() / 4);
                for (a, b) in input
                    .as_chunks::<64>()
                    .0
                    .iter()
                    .zip(extended.as_chunks::<64>().0)
                {
                    assert_eq!(a[..48], b[..48]);
                    hits.extend_from_slice(&b[48..]);
                }
                let mut dragon = scene::dragon(
                    &std::fs::read("cpp-reference/testdata/dragon.bin").unwrap(),
                    0,
                    false,
                );
                dragon.set_kernel(tinybvh_rust::CwKernel::OpenClFused);
                let grid = scene::instances(&dragon);
                let tree = Bvh::build_instances_with_threads(&grid, 0);
                let frames = Command::new(&exe)
                    .arg("extend-render-full")
                    .current_dir("cpp-reference")
                    .output()
                    .unwrap();
                assert!(frames.status.success());
                check_lighting(&tree, 0, 1280, 720, &frames.stdout);
                check_primary(&tree, &input, &hits, 0);
                eprintln!(
                    "{} full camera records matched Rust Extend",
                    input.len() / 64
                );
            }
            let image = Command::new(&exe)
                .arg("extend-render")
                .current_dir("cpp-reference")
                .output()
                .unwrap();
            assert!(image.status.success());
            let frames = include_bytes!("data/gpu2-m5-lighting.bin");
            assert_eq!(frames.len(), 5 * 64 * 36 * 4);
            assert_eq!(image.stdout.len(), frames.len());
            assert_eq!(
                image.stdout.iter().zip(frames).position(|(a, b)| a != b),
                None
            );
            for arg in ["plane", "generate", "extend"] {
                let result = Command::new(&exe)
                    .arg(arg)
                    .current_dir("cpp-reference")
                    .output()
                    .unwrap();
                assert!(result.status.success());
                if arg == "plane" {
                    assert_eq!(result.stdout.len(), PLANE.len());
                    assert!(result.stdout == PLANE);
                    continue;
                }
                assert_eq!(result.stdout.len(), GENERATED.len());
                for (i, state) in result.stdout.as_chunks::<64>().0.iter().enumerate() {
                    let base = &GENERATED[i * 64..i * 64 + 64];
                    assert_eq!(&state[..48], &base[..48]);
                    let hit = if arg == "extend" {
                        &EXTENDED[16 * i..16 * i + 16]
                    } else {
                        &base[48..]
                    };
                    assert_eq!(&state[48..], hit, "{arg} {i}");
                }
            }
        }
        let output = Command::new(&exe)
            .current_dir("cpp-reference")
            .stderr(Stdio::inherit())
            .output()
            .unwrap();
        std::fs::remove_file(exe).unwrap();
        assert!(output.status.success());
        check_records(precomputed, &output.stdout);
    }
}

#[path = "../examples/gpu2/finalize.rs"]
mod finalize;

const PIXELS: &[u8] = include_bytes!("data/gpu2-m5-finalize.bin");

#[test]
fn replay_m5_finalize() {
    assert_eq!(PIXELS.len(), 2048 * 4);
    let mut words = PIXELS.as_chunks::<4>().0.iter();
    for samples in [1, 2, 3, 5, 7, 31, 257, 4095] {
        let mut sum = Vec::new();
        for i in 0..256 {
            let v = i as f32 / 255.;
            let x = v * v * samples as f32;
            sum.extend([x.next_down().max(0.), x, x.next_up(), 0.]);
        }
        for (i, p) in finalize::rgba(&sum, samples)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
        {
            let bytes = words.next().unwrap();
            assert_eq!(
                *p,
                [bytes[2], bytes[1], bytes[0], 255],
                "sample {samples}, intensity {i}"
            );
        }
    }
    assert!(words.next().is_none());
    assert!(finalize::rgba(&[0., 0., 0., -1.], 1).is_err());
}

#[path = "../examples/gpu2/path.rs"]
mod path;
#[path = "../examples/gpu2/wavefront.rs"]
mod wavefront;
const GENERATED: &[u8] = include_bytes!("data/gpu2-m5-generate.bin");
const EXTENDED: &[u8] = include_bytes!("data/gpu2-m5-extend.bin");

fn check_primary(tree: &Bvh<'_>, input: &[u8], expected: &[u8], threads: usize) {
    assert_eq!(input.len() % 64, 0);
    assert_eq!(input.len() / 4, expected.len());
    let mut paths: Vec<_> = input
        .as_chunks::<64>()
        .0
        .iter()
        .map(|p| {
            std::array::from_fn(|k| u32::from_le_bytes(p[k * 4..k * 4 + 4].try_into().unwrap()))
        })
        .collect();
    path::extend(tree, &mut paths, threads);
    for (i, p) in paths.iter().enumerate() {
        let bytes = p.map(u32::to_le_bytes);
        assert_eq!(&bytes.as_flattened()[..48], &input[64 * i..64 * i + 48]);
        assert_eq!(
            &bytes.as_flattened()[48..],
            &expected[16 * i..16 * i + 16],
            "primary ray {i}"
        );
    }
}

const PLANE: &[u8] = include_bytes!("data/gpu2-m5-plane.bin");
fn cameras() -> [(path::Camera, u32); 2] {
    [
        (
            path::Camera {
                eye: [0., 30., 0.],
                dir: [-1., 0., 0.],
                right: [0., 0., 1.],
                up: [0., 0.8, 0.],
            },
            1,
        ),
        (
            path::Camera {
                eye: [7., 7., -8.],
                dir: [0., 0., 1.],
                right: [1., 0., 0.],
                up: [0., 0.8, 0.],
            },
            5,
        ),
    ]
}

#[test]
fn camera_plane_and_path_initialization() {
    let mut planes = PLANE.as_chunks::<16>().0.iter();
    let mut states = GENERATED.as_chunks::<64>().0.iter();
    assert_eq!(PLANE.len(), 2 * 64 * 36 * 16);
    assert_eq!(GENERATED.len(), 2 * 64 * 36 * 64);
    for (cam, spp) in cameras() {
        let paths = cam.generate_observed(64, 36, spp, |[x, y, z], norm| {
            let words = [x, y, z, norm].map(f32::to_le_bytes);
            assert_eq!(words.as_flattened(), planes.next().unwrap());
        });
        for p in paths {
            let orig = states.next().unwrap();
            let words = p.map(u32::to_le_bytes);
            assert_eq!(&words.as_flattened()[..32], &orig[..32]);
            assert_eq!(&words.as_flattened()[44..], &orig[44..]);
        }
    }
    assert!(planes.next().is_none() && states.next().is_none());
}

#[test]
fn cpu_generate_matches_m5() {
    let mut states = GENERATED.as_chunks::<64>().0.iter();
    let mut mismatches = 0;
    for (cam, spp) in cameras() {
        for p in cam.generate(64, 36, spp) {
            if p.map(u32::to_le_bytes).as_flattened() != states.next().unwrap() {
                mismatches += 1;
            }
        }
    }
    assert_eq!(mismatches, 0, "differing primary ray records");
}

#[test]
fn m5_inverse_length_all_mantissas() {
    check_sweep(
        (0x3f800000..0x40800000).map(|word| path::normalize::inverse_length(f32::from_bits(word))),
        "8efe56273aa38e6ec8e21084c3ddf23dcd378095cc9b61192ca6f59e443736fe",
    );
}

#[test]
fn m5_sine_half_period() {
    check_sweep(
        (0..1 << 24).map(|i| path::normalize::reduced_sine(i as f32 * (1. / 33554432.))),
        "7df3b2a7ad322c4ff4886eb3dd9ceb38398e1ee21a8d467700d8bfdfd5d2f44c",
    );
    for (i, pair) in include_bytes!("data/gpu2-m5-angles.bin")
        .as_chunks::<8>()
        .0
        .iter()
        .enumerate()
    {
        let angle = 2. * std::f32::consts::TAU * (i as f32 * 0.00392);
        assert_eq!(
            path::normalize::angle(angle)
                .map(f32::to_le_bytes)
                .as_flattened(),
            pair,
            "angle {i}"
        );
    }
}

#[test]
fn m5_angle_sweep() {
    // 2^-18 steps over [0,16), including all diffuse quadrants.
    check_sweep(
        (0..1 << 22).flat_map(|i| path::normalize::angle(i as f32 * (1. / 262144.))),
        "a8dc36d26a0e071d8f9facee4421ee03beafe8dd065c94cf8e32b31060b96b36",
    );
}

fn check_sweep(values: impl Iterator<Item = f32>, digest: &str) {
    use std::io::{BufWriter, Write};
    // Pin each independent device sweep without shipping it.
    let mut check = Command::new("python3")
        .args([
            "-c",
            "import hashlib,sys;print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut dst = BufWriter::new(check.stdin.take().unwrap());
    for result in values {
        dst.write_all(&result.to_le_bytes()).unwrap();
    }
    dst.flush().unwrap();
    drop(dst);
    let output = check.wait_with_output().unwrap();
    assert!(output.status.success());
    assert_eq!(String::from_utf8(output.stdout).unwrap().trim(), digest);
}

#[test]
#[ignore = "Requires an Apple M5 OpenCL device"]
fn m5_inverse_length_device() {
    let exe = format!("target/rsqrt-{}", std::process::id());
    let mut cmd = Command::new("c++");
    cmd.args(["-std=c++17", "-O2", "tests/rsqrt.cpp", "-o", &exe]);
    if cfg!(target_os = "macos") {
        cmd.args(["-framework", "OpenCL"]);
    } else {
        cmd.arg("-lOpenCL");
    }
    assert!(cmd.status().unwrap().success());
    let angles = Command::new(&exe).arg("angles").output().unwrap();
    assert!(angles.status.success());
    assert_eq!(
        angles.stdout,
        include_bytes!("data/gpu2-m5-angles.bin").as_slice()
    );
    let sweep = Command::new(&exe).arg("sweep").output().unwrap();
    assert!(sweep.status.success());
    assert_eq!(sweep.stdout.len(), 8 << 22);
    for (i, pair) in sweep.stdout.as_chunks::<8>().0.iter().enumerate() {
        let v = path::normalize::angle(i as f32 * (1. / 262144.));
        assert_eq!(v.map(f32::to_le_bytes).as_flattened(), pair, "angle {i}");
    }
    let sine = Command::new(&exe).arg("sine").output().unwrap();
    assert!(sine.status.success());
    assert_eq!(sine.stdout.len(), 4 << 24);
    for (i, &bytes) in sine.stdout.as_chunks::<4>().0.iter().enumerate() {
        let x = i as f32 * (1. / 33554432.);
        assert_eq!(
            path::normalize::reduced_sine(x).to_le_bytes(),
            bytes,
            "sinpi({x})"
        );
    }
    for scaled in [false, true] {
        let result = Command::new(&exe)
            .args(scaled.then_some("scaled"))
            .stderr(Stdio::inherit())
            .output()
            .unwrap();
        assert!(result.status.success());
        let count = if scaled { 254 * 4096 } else { 1 << 24 };
        assert_eq!(result.stdout.len(), count * 4);
        for (i, &bytes) in result.stdout.as_chunks::<4>().0.iter().enumerate() {
            let i = i as u32;
            let m = i & 4095;
            let bits = if scaled {
                (((i >> 12) + 1) << 23) | (m << 11) | ((m & 1) * 2047)
            } else {
                0x3f800000 + i
            };
            let actual = path::normalize::inverse_length(f32::from_bits(bits));
            assert_eq!(actual.to_bits(), u32::from_ne_bytes(bytes), "x={bits:08x}");
        }
    }
    std::fs::remove_file(exe).unwrap();
}

fn check_lighting(tree: &Bvh<'_>, threads: usize, width: u32, height: u32, expected: &[u8]) {
    let render = wavefront::Render {
        mesh: &std::fs::read("cpp-reference/testdata/dragon.bin").unwrap(),
        noise: &std::fs::read("cpp-reference/testdata/blue_noise_128x128x8_2d.raw").unwrap(),
        width,
        height,
    };
    let mut sum = vec![[0.; 4]; (width * height) as usize];
    let mut diffs = [0; 5];
    assert_eq!(expected.len(), sum.len() * 4 * 5);
    for (idx, frame) in expected.chunks_exact(sum.len() * 4).enumerate() {
        let spp = idx as u32 + 1;
        render.accumulate(tree, &cameras()[1].0, spp, &mut sum, threads);
        let rgba = finalize::rgba(sum.as_flattened(), spp).unwrap();
        for (p, original) in rgba.as_chunks::<4>().0.iter().zip(frame.as_chunks::<4>().0) {
            if [p[2], p[1], p[0], 0] != *original {
                diffs[idx] += 1;
            }
        }
    }
    assert_eq!(
        diffs, [0; 5],
        "different pixels per frame, {threads} workers"
    );
}
