#[path = "../examples/gpu_hair/scene.rs"]
mod scene;
use std::process::Command;

#[test]
fn hair_buffers() {
    let exe = format!("target/hair-{}", std::process::id());
    assert!(Command::new("python3")
        .args(["tests/hair.py", &exe])
        .status()
        .unwrap()
        .success());
    for style in ["straight", "curly"] {
        let file = format!("cpp-reference/testdata/strands_S_{style}.data");
        let cpp = Command::new(&exe).arg(&file).output().unwrap();
        assert!(cpp.status.success());
        let hair = scene::Hair::load(&std::fs::read(file).unwrap()).unwrap();
        let mut bytes: Vec<u8> = [hair.strands.len(), hair.vertices.len(), hair.nodes.len()]
            .into_iter()
            .flat_map(|n| (n as u32).to_ne_bytes())
            .collect();
        bytes.extend(
            scene::camera()
                .into_iter()
                .flatten()
                .flat_map(f32::to_ne_bytes),
        );
        bytes.extend(
            hair.strands
                .iter()
                .copied()
                .flatten()
                .flat_map(u32::to_ne_bytes),
        );
        bytes.extend(
            hair.vertices
                .iter()
                .copied()
                .flatten()
                .flat_map(f32::to_ne_bytes),
        );
        bytes.extend(
            hair.bounds
                .iter()
                .copied()
                .flatten()
                .flatten()
                .flat_map(f32::to_ne_bytes),
        );
        bytes.extend(hair.indices.iter().copied().flat_map(u32::to_ne_bytes));
        bytes.extend(hair.nodes.iter().flat_map(|n| n.to_ne_bytes()));
        for i in 0..hair.strands.len() {
            bytes.extend(
                hair.segments(i)
                    .flatten()
                    .flatten()
                    .flat_map(f32::to_ne_bytes),
            );
        }
        assert_eq!(bytes.len(), cpp.stdout.len());
        if let Some(i) = bytes.iter().zip(&cpp.stdout).position(|(a, b)| a != b) {
            panic!("{style} byte {i}: Rust {}, C++ {}", bytes[i], cpp.stdout[i]);
        }
    }
    std::fs::remove_file(exe).unwrap();
}

#[test]
fn invalid_strands() {
    for file in [
        &[][..],
        &[0; 4],
        &[1, 0, 0, 0, 0, 0, 0, 0],
        &[1, 0, 0, 0, 255, 255, 255, 255],
    ] {
        assert!(scene::Hair::load(file).is_err());
    }
}

#[path = "../examples/gpu_hair/render.rs"]
mod render;
fn check_render(style: &str, width: usize, height: usize, threads: usize, expected: &[u8]) {
    let file = format!("cpp-reference/testdata/strands_S_{style}.data");
    let hair = scene::Hair::load(&std::fs::read(file).unwrap()).unwrap();
    let now = std::time::Instant::now();
    let records = render::render(&hair, width, height, threads);
    eprintln!("{style} {width}x{height}: {:?}", now.elapsed());
    assert_eq!(expected.len(), records.len() * 48);
    let mut diffs = [0; 12];
    for (i, (r, b)) in records.iter().zip(expected.as_chunks::<48>().0).enumerate() {
        let words: [u32; 12] =
            std::array::from_fn(|k| u32::from_le_bytes(b[4 * k..4 * k + 4].try_into().unwrap()));
        if *r != words && diffs.iter().sum::<usize>() < 15 {
            eprintln!("{i}: {r:x?} vs {words:x?}");
        }
        for k in 0..12 {
            diffs[k] += usize::from(r[k] != words[k]);
        }
    }
    assert_eq!(diffs, [0; 12], "{style} per-field differences");
}

const STYLES: [(&str, &[u8]); 2] = [
    ("curly", include_bytes!("data/hair-m5-curly.bin")),
    ("straight", include_bytes!("data/hair-m5-straight.bin")),
];

#[test]
fn hair_opencl_replay() {
    for (style, expected) in STYLES {
        for threads in [1, 4] {
            check_render(style, 64, 36, threads, expected);
        }
    }
}

fn digest(words: impl Iterator<Item = u32>) -> String {
    use std::io::{BufWriter, Write};
    use std::process::Stdio;
    let mut child = Command::new("python3")
        .args([
            "-c",
            "import sys,hashlib;print(hashlib.sha256(sys.stdin.buffer.read()).hexdigest())",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut dst = BufWriter::new(child.stdin.take().unwrap());
    for word in words {
        dst.write_all(&word.to_le_bytes()).unwrap();
    }
    dst.flush().unwrap();
    drop(dst);
    let result = child.wait_with_output().unwrap();
    assert!(result.status.success());
    String::from_utf8(result.stdout).unwrap().trim().to_owned()
}

#[test]
fn reciprocal_mantissas() {
    let words =
        (0x3f800000..0x40000000).map(|bits| render::reciprocal(f32::from_bits(bits)).to_bits());
    assert_eq!(
        digest(words),
        "51c8d5b5aae7af4834b83def7a6f93e9ff7317d6c14c6b597a6211b7c2dc0f2b"
    );
}

#[test]
#[cfg_attr(debug_assertions, ignore = "full 720p frames run in release")]
fn hair_full_frames() {
    for (style, expected) in [
        (
            "curly",
            "7dd6ea06d7a05800b82d4819a3f8ae33c9b9aebc3e3e6c261760f0a1e00175a7",
        ),
        (
            "straight",
            "f4fe719d2e914d8de16d26ada7a8e899fbc95ae91ae73b850d7bcfee4a5daab0",
        ),
    ] {
        let file = format!("cpp-reference/testdata/strands_S_{style}.data");
        let hair = scene::Hair::load(&std::fs::read(file).unwrap()).unwrap();
        assert_eq!(
            digest(render::render(&hair, 1280, 720, 0).into_iter().flatten()),
            expected,
            "{style}"
        );
    }
}

#[test]
#[ignore = "Requires an Apple M5 OpenCL device"]
fn live_hair_opencl() {
    let exe = format!("target/hair-cl-{}", std::process::id());
    assert!(Command::new("python3")
        .args(["tests/hair.py", &exe, "--opencl"])
        .status()
        .unwrap()
        .success());
    for (style, expected) in STYLES {
        let file = format!("cpp-reference/testdata/strands_S_{style}.data");
        for mode in ["small", "full"] {
            let out = Command::new(&exe).args([&file, mode]).output().unwrap();
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            if mode == "small" {
                assert!(out.stdout == expected);
            } else {
                check_render(style, 1280, 720, 0, &out.stdout);
            }
        }
    }
    std::fs::remove_file(exe).unwrap();
}
