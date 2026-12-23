#[path = "../demo/scene/src/host.rs"]
mod host;
use mixed_scene::Layout;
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
    for layout in Layout::ALL {
        for affine in [false, true] {
            coverage(layout, affine);
        }
    }
}

fn coverage(layout: Layout, affine: bool) {
    let scene = mixed_scene::scene(layout, affine);
    let records = mixed_expected::expected(&scene, layout, affine);
    assert_eq!(records.len(), 1980);
    let mut hits = [0u32; 12];
    let mut shadows = 0;
    let mut steps = [0; 19];
    for (record, ray) in records.iter().zip(scene[10].as_chunks::<48>().0) {
        let limit = f32::from_le_bytes(ray[12..16].try_into().unwrap());
        if f32::from_bits(record[0]) < limit {
            hits[(record[3] >> 24) as usize] += 1;
        }
        shadows += record[4];
        steps[record[5] as usize] += 1;
    }
    let (hits5, hits7, blocked) = match layout {
        Layout::Edges => (120, 120, 955),
        Layout::Precomputed => (100, 100, 915),
        Layout::Host => (120, 100, 935),
    };
    assert_eq!(
        hits,
        [120, 160, 120, 70, 50, hits5, 120, hits7, 100, 55, 100, 150]
    );
    assert_eq!(shadows, blocked);
    for (i, record) in records[1920..].iter().enumerate() {
        let accepted =
            layout == Layout::Edges || (20..40).contains(&i) || (layout == Layout::Host && i < 20);
        assert_eq!(record[0], if accepted { 4f32 } else { 9f32 }.to_bits());
        assert_eq!(record[4], u32::from(accepted));
    }
    let histogram = match (layout, affine) {
        (Layout::Host, false) => [
            0, 160, 0, 0, 160, 220, 0, 0, 0, 504, 426, 60, 0, 0, 178, 180, 92, 0, 0,
        ],
        (Layout::Host, true) => [
            0, 160, 0, 0, 160, 217, 0, 0, 94, 472, 347, 62, 7, 11, 171, 176, 99, 0, 4,
        ],
        (_, false) => [
            0, 160, 0, 0, 920, 0, 0, 0, 0, 180, 210, 60, 0, 0, 178, 180, 92, 0, 0,
        ],
        (_, true) => [
            0, 160, 0, 0, 904, 0, 2, 8, 184, 120, 87, 65, 0, 0, 171, 183, 92, 4, 0,
        ],
    };
    assert_eq!(steps, histogram);
}

#[test]
#[ignore = "Requires OpenCL headers and a local device"]
fn opencl_mixed_instances() {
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
    for layout in Layout::ALL {
        for affine in [false, true] {
            compare(&exe, layout, affine);
        }
    }
    std::fs::remove_file(exe).unwrap();
}
fn compare(exe: &std::path::Path, layout: Layout, affine: bool) {
    let scene = mixed_scene::scene(layout, affine);
    let expected = mixed_expected::expected(&scene, layout, affine);
    let mut cmd = Command::new(exe);
    if layout == Layout::Edges {
        cmd.arg("--edges");
    }
    let mut child = cmd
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
        assert_eq!(
            actual, row,
            "mixed ray {i}, affine={affine} layout={layout:?}"
        );
    }
}
