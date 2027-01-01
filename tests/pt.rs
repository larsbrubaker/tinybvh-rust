#[path = "../examples/common/scene_cli.rs"]
pub mod cli;
use std::{fs, io::Read, process::Command};

#[test]
fn path_tracer_camera_and_accumulation() {
    let root = std::env::current_dir().unwrap();
    let dir = root
        .join("target")
        .join(format!("pt-sequence-{}", std::process::id()));
    let data = root.join("cpp-reference/testdata");
    fs::create_dir_all(dir.join("testdata")).unwrap();
    for asset in cli::PT_PARTS {
        fs::copy(data.join(asset), dir.join("testdata").join(asset)).unwrap();
    }
    let initial: Vec<_> = [-15.24_f32, 21.5, -0., 0.826, -0.438, -0.356]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect();
    fs::write(dir.join("camera.bin"), &initial).unwrap();
    let exe = dir
        .join("pt")
        .with_extension(std::env::consts::EXE_EXTENSION);
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-pthread",
                "-ffp-contract=off",
                "-Icpp-reference",
                "tests/pt.cpp",
                "-o"
            ])
            .arg(&exe)
            .status()
            .unwrap()
            .success()
    );
    assert!(Command::new(exe)
        .current_dir(&dir)
        .status()
        .unwrap()
        .success());
    let mut oracle = fs::File::open(dir.join("frames.bin")).unwrap();
    let mut order = [0];
    oracle.read_exact(&mut order).unwrap();
    assert!(order[0] <= 1);
    let mut fused = [0];
    oracle.read_exact(&mut fused).unwrap();
    assert!(fused[0] <= 1);
    eprintln!("C++ slab test: fused {}", fused[0] == 1);
    let observed = if order[0] == 1 { "reverse" } else { "forward" };
    eprintln!("C++ random argument order: {observed}");
    if let Ok(expected) = std::env::var("TINYBVH_PT_ORDER") {
        assert_eq!(
            observed, expected,
            "the requested path tracer order was not exercised"
        );
    }
    let compiler = cli::Compiler {
        reverse: order[0] == 1,
        fused: Some(fused[0] == 1),
    };
    let mut count = 0;
    let mut frame = vec![0; 68 + 800 * 600 * 16];
    let camera = cli::render_pt(&data, &initial, compiler, true, |i, pass| {
        assert_eq!(count, i);
        count += 1;
        oracle.read_exact(&mut frame)?;
        let words = frame.as_chunks::<4>().0;
        let word = |k: usize| u32::from_ne_bytes(words[k]);
        assert_eq!((pass.index, pass.samples), (word(0), word(1)), "tick {i}");
        for (k, v) in pass.camera.into_iter().flatten().enumerate() {
            assert_eq!(v.to_bits(), word(2 + k), "camera tick {i} component {k}");
        }
        assert_eq!(pass.sum.len(), 800 * 600);
        for (k, v) in pass.sum.iter().flatten().enumerate() {
            assert_eq!(
                v.to_bits(),
                word(17 + k),
                "light tick {i} pixel ({},{}) channel {}",
                k / 3 % 800,
                k / 2400,
                k % 3
            );
        }
        let expected = &frame[68 + 800 * 600 * 12..];
        assert_eq!(pass.pixels.len(), expected.len());
        if let Some(k) = expected.iter().zip(pass.pixels).position(|(a, b)| *a != b) {
            panic!("display tick {i} pixel ({},{})", k / 4 % 800, k / 3200);
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(count, 8);
    let mut pose = cli::Pose::load(&camera).unwrap();
    for mask in 0..1024 {
        let mut expected = [0; 61];
        oracle.read_exact(&mut expected).unwrap();
        let input = std::array::from_fn(|i| mask & (1 << i) != 0);
        let moved = pose.advance((mask % 17) as f32 / 503., input);
        assert_eq!(u8::from(moved), expected[0], "motion {mask}");
        let (vectors, _) = pose.projection();
        for (k, v) in vectors.into_iter().flatten().enumerate() {
            assert_eq!(
                v.to_ne_bytes(),
                expected[1 + k * 4..5 + k * 4],
                "motion {mask} component {k}"
            );
        }
    }
    assert_eq!(oracle.read(&mut order).unwrap(), 0);
    assert_eq!(camera.as_slice(), fs::read(dir.join("camera.bin")).unwrap());
    fs::remove_dir_all(dir).unwrap();
}
