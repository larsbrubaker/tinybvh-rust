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
    for style in ["curly", "straight"] {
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
