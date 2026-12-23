#[path = "support/mixed_expected.rs"]
mod mixed_expected;
#[path = "support/mixed_scene.rs"]
mod mixed_scene;
use std::{
    io::Write,
    process::{Command, Stdio},
};

#[test]
fn mixed_scene_coverage() {
    let scene = mixed_scene::scene();
    let records = mixed_expected::expected(&scene);
    assert_eq!(records.len(), 1980);
    let mut hits = [0; 12];
    let mut shadows = 0;
    let mut steps = [0; 17];
    for (record, ray) in records.iter().zip(scene[10].as_chunks::<48>().0) {
        let limit = f32::from_le_bytes(ray[12..16].try_into().unwrap());
        if f32::from_bits(record[0]) < limit {
            hits[(record[3] >> 24) as usize] += 1;
        }
        shadows += record[4];
        steps[record[5] as usize] += 1;
    }
    assert_eq!(
        hits,
        [120, 160, 120, 70, 50, 100, 120, 100, 100, 55, 100, 150]
    );
    assert_eq!(shadows, 915);
    for (i, record) in records[1920..].iter().enumerate() {
        let binary = (20..40).contains(&i);
        assert_eq!(record[0], if binary { 4f32 } else { 9f32 }.to_bits());
        assert_eq!(record[4], u32::from(binary));
    }
    assert_eq!(
        steps,
        [0, 160, 0, 0, 920, 0, 0, 0, 0, 180, 210, 60, 0, 0, 178, 180, 92]
    );
}

#[test]
#[ignore = "Requires OpenCL headers and a local device"]
fn opencl_mixed_instances() {
    let scene = mixed_scene::scene();
    let expected = mixed_expected::expected(&scene);
    let exe = std::env::temp_dir().join(format!("tinybvh-mixed-opencl-{}", std::process::id()));
    let mut cmd = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()));
    cmd.args(["-std=c++17", "-O2", "tests/mixed_opencl.cpp", "-o"])
        .arg(&exe);
    if cfg!(target_os = "macos") {
        cmd.args(["-framework", "OpenCL"]);
    } else {
        cmd.arg("-lOpenCL");
    }
    assert!(cmd.status().unwrap().success());
    let mut child = Command::new(&exe)
        .current_dir("cpp-reference")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    for buffer in &scene {
        stdin
            .write_all(&u32::try_from(buffer.len()).unwrap().to_le_bytes())
            .unwrap();
        stdin.write_all(buffer).unwrap();
    }
    drop(stdin);
    let result = child.wait_with_output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(result.status.success());
    assert_eq!(result.stdout.len(), expected.len() * 24);
    for (i, (bytes, row)) in result
        .stdout
        .as_chunks::<24>()
        .0
        .iter()
        .zip(expected)
        .enumerate()
    {
        let actual =
            std::array::from_fn(|j| u32::from_le_bytes(bytes[j * 4..][..4].try_into().unwrap()));
        assert_eq!(actual, row, "mixed ray {i}");
    }
}
