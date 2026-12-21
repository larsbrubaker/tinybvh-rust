#[path = "../examples/gpu2/scene.rs"]
mod scene;
use std::{
    io::{BufReader, Read},
    process::{Command, Stdio},
};
use tinybvh_rust::Bvh;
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
    let tree = Bvh::build_instances_with_threads(&grid, 4);
    let nodes = tree.gpu_instance_nodes();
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
    let records = scene::records(&tree, 4);
    assert_eq!(records, scene::records(&tree, 1));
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
