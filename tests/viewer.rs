#[path = "support/cache_fields.rs"]
mod cache_fields;
#[path = "../examples/common/scene_cli.rs"]
pub mod cli;

use std::{fs, process::Command};

#[test]
fn viewer_and_raybundle_camera_files() {
    let root = std::env::current_dir().unwrap();
    let dir = root
        .join("target")
        .join(format!("viewer-camera-{}", std::process::id()));
    fs::create_dir_all(dir.join("testdata")).unwrap();
    let data = "testdata/cryteksponza.bin";
    fs::copy(root.join("cpp-reference").join(data), dir.join(data)).unwrap();
    // Preserve signed zero and a non-unit input direction during the first Tick.
    let mut camera: Vec<u8> = [-15.24_f32, 21.5, -0., 0.826, -0.438, -0.356]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect();
    for (name, serial) in [("viewer", false), ("viewer", true), ("raybundle", false)] {
        let bundle = name == "raybundle";
        let program = dir
            .join(name)
            .with_extension(std::env::consts::EXE_EXTENSION);
        if !serial {
            assert!(
                Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
                    .args([
                        "-std=c++17",
                        "-O2",
                        "-pthread",
                        "-ffp-contract=off",
                        "-Icpp-reference",
                        "-DCAMERA_SEQUENCE",
                        if bundle { "-DBUNDLE" } else { "-DVIEWER" },
                        "tests/custom.cpp",
                        "-o"
                    ])
                    .arg(&program)
                    .status()
                    .unwrap()
                    .success()
            );
        }
        fs::write(dir.join("camera.bin"), &camera).unwrap();
        let result = Command::new(&program)
            .current_dir(&dir)
            .arg("frames.raw")
            .args(serial.then_some("serial"))
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let fused = if bundle {
            false
        } else {
            let output = String::from_utf8_lossy(&result.stdout);
            match output.lines().find_map(|line| line.strip_prefix("fused=")) {
                Some("1") => true,
                Some("0") => false,
                _ => panic!("missing FMA probe in {output}"),
            }
        };
        let reference = fs::read(dir.join("frames.raw")).unwrap();
        let (width, height) = if bundle { (800, 800) } else { (1600, 900) };
        let size = width * height * 4;
        assert_eq!(reference.len(), size * 4);
        let mut count = 0;
        let mut cache = Vec::new();
        let saved = cli::render_viewer(
            &fs::read(dir.join(data)).unwrap(),
            &camera,
            cli::Viewer {
                bundle,
                fused,
                animate: true,
                serial,
            },
            (!bundle).then_some(&mut cache as &mut dyn std::io::Write),
            |tick, pixels, _| {
                assert_eq!(tick, count);
                assert_eq!(pixels.len(), size);
                let expected = &reference[tick * size..][..size];
                if let Some(i) = expected.iter().zip(&pixels).position(|(a, b)| a != b) {
                    let pixel = i / 4;
                    panic!(
                        "{name} frame {tick}, pixel ({},{}), expected {:?}, got {:?}",
                        pixel % width,
                        pixel / width,
                        &expected[pixel * 4..][..4],
                        &pixels[pixel * 4..][..4]
                    );
                }
                count += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(count, 4);
        let output = fs::read(dir.join("camera.bin")).unwrap();
        assert_eq!(saved.as_slice(), output, "{name} camera");
        if !bundle {
            let cpp = fs::read(dir.join("testdata/bistro_opt.bvh")).unwrap();
            let (base, size) = cache_fields::compare(&cpp, &cache, 4, "viewer");
            assert_eq!(&cpp[..base], &cache[..base]);
            let payload = base + size;
            compare_payload(&cpp, &cache, payload, serial);

            // Have the original viewer traverse Rust's serialized tree too.
            fs::write(dir.join("rust.bvh"), &cache).unwrap();
            fs::write(dir.join("camera.bin"), &camera).unwrap();
            let replay = Command::new(&program)
                .current_dir(&dir)
                .args(["reload.raw", "reload"])
                .output()
                .unwrap();
            assert!(
                replay.status.success(),
                "{}",
                String::from_utf8_lossy(&replay.stderr)
            );
            let replay = fs::read(dir.join("reload.raw")).unwrap();
            assert_eq!(replay.len(), reference.len());
            if let Some(i) = reference.iter().zip(&replay).position(|(a, b)| a != b) {
                panic!(
                    "C++ reload serial={serial} frame {} pixel {}",
                    i / size,
                    i % size / 4
                );
            }
        }
        // Start both viewer configurations at the same pose, then feed the
        // resulting camera to the other program.
        if serial {
            camera = output;
        }
    }
    fs::remove_dir_all(dir).unwrap();
}

// In a parallel C++ build, the next pair of slots goes to the first worker
// that requests it. Compare every reachable record by ordered path instead.
fn compare_payload(cpp: &[u8], rust: &[u8], start: usize, serial: bool) {
    let check_bytes = |from: usize| {
        if let Some(i) = cpp[from..]
            .iter()
            .zip(&rust[from..])
            .position(|(a, b)| a != b)
        {
            panic!(
                "cache byte {}, C++ {}, Rust {}",
                from + i,
                cpp[from + i],
                rust[from + i]
            );
        }
    };
    if serial {
        return check_bytes(start);
    }
    let nodes = |cache: &[u8]| {
        let tree = tinybvh_rust::Bvh::load(cache).unwrap();
        tree.nodes().len()
    };
    let n = nodes(cpp);
    assert_eq!(n, nodes(rust));
    check_bytes(start + 32 * n);
    let mut stack = vec![(0, 0)];
    let mut seen = [vec![false; n], vec![false; n]];
    while let Some((a, b)) = stack.pop() {
        for (visited, id) in seen.iter_mut().zip([a, b]) {
            assert_ne!(id, 1);
            assert!(!std::mem::replace(&mut visited[id], true));
        }
        let left = &cpp[start + a * 32..][..32];
        let right = &rust[start + b * 32..][..32];
        assert_eq!(&left[..12], &right[..12], "min bounds at {a} and {b}");
        assert_eq!(
            &left[16..],
            &right[16..],
            "max bounds and leaf size at {a} and {b}"
        );
        let first = |record: &[u8]| u32::from_ne_bytes(record[12..16].try_into().unwrap()) as usize;
        if left[28..] == [0; 4] {
            let pair = (first(left), first(right));
            stack.push(pair);
            stack.push((pair.0 + 1, pair.1 + 1));
        } else {
            assert_eq!(first(left), first(right), "leaf range at {a} and {b}");
        }
    }
    for visited in seen {
        assert_eq!(visited.into_iter().filter(|&v| v).count(), n - 1);
    }
}
