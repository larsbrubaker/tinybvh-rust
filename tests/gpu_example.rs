use std::{fs, process::Command};
fn section<'a>(src: &'a str, start: &str, end: &str) -> &'a str {
    let tail = &src[src.find(start).unwrap()..];
    &tail[..tail.find(end).unwrap()]
}
const COMPACT_SAMPLES: u32 = 10;
fn oracle(w: u32, h: u32) -> Vec<u8> {
    let src = fs::read_to_string("cpp-reference/examples/tiny_bvh_gpu.cpp").unwrap();
    let kernel =
        |file: &str| fs::read_to_string(format!("cpp-reference/kernels/{file}.cl")).unwrap();
    let mut cl = format!(
        "{}\n{}\n{}\n{}",
        section(&kernel("traverse"), "struct BVHNode", "struct Ray"),
        section(
            &kernel("traverse_bvh2"),
            "float4 traverse(",
            "void kernel batch_nearest"
        ),
        section(&kernel("tools"), "// Common constants", "// TransformPoint"),
        kernel("wavefront")
            .split_once("#include \"tools.cl\"")
            .unwrap()
            .1
    );
    // Clang C++ accepts OpenCL swizzles but requires constructor helpers
    // and explicit pointer conversions at the two BVH traversal calls.
    for n in 2..=4 {
        cl = cl.replace(&format!("(float{n})("), &format!("make{n}("));
    }
    cl = cl.replace(
        "( bvhNodes, bvhTris,",
        "( reinterpret_cast<BVHNode*>(bvhNodes), bvhTris,",
    );
    let include = format!(
        "#if HOST == 1\n{}\n{}\n#elif HOST == 2\n{}\n#elif HOST == 3\n{}\n#else\n{cl}\n#endif\n",
        section(&src, "struct RenderData", "// Application init"),
        section(&src, "bool UpdateCamera", "// Application Tick"),
        section(
            &src,
            "// load raw vertex data",
            "// create OpenCL buffers for BVH data"
        ),
        section(&src, "float mousex", "// print frame")
    );
    let base = format!("target/gpu-example-{}", std::process::id());
    let header = format!("{base}.inc");
    fs::write(&header, include).unwrap();
    assert!(Command::new("clang++")
        .args([
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-fno-strict-aliasing",
            "-pthread",
            "-Icpp-reference",
            "tests/gpu_example.cpp",
            "-o",
            &base
        ])
        .arg(format!(
            "-DGPU_EXAMPLE=\"{}\"",
            fs::canonicalize(&header).unwrap().display()
        ))
        .status()
        .unwrap()
        .success());
    let result = Command::new(fs::canonicalize(&base).unwrap())
        .args([w.to_string(), h.to_string(), COMPACT_SAMPLES.to_string()])
        .current_dir("cpp-reference")
        .output()
        .unwrap();
    fs::remove_file(header).unwrap();
    fs::remove_file(base).unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    result.stdout
}
#[path = "../examples/gpu/scene.rs"]
mod scene;
fn check(input: &mut &[u8], data: &[u8], label: &str) {
    let (expected, tail) = input.split_at(data.len());
    if let Some(i) = expected.iter().zip(data).position(|(a, b)| a != b) {
        panic!("{label} byte {i}: Rust {}, C++ {}", data[i], expected[i]);
    }
    *input = tail;
}

#[test]
fn sponza_gpu_frame() {
    let (w, h) = if cfg!(debug_assertions) {
        (128, 72)
    } else {
        (1280, 720)
    };
    let bytes = oracle(w, h);
    let mut stream = bytes.as_slice();
    let world = scene::Scene::load(tinybvh_rust::BuildSettings {
        threads: 1,
        simd: None,
        ..Default::default()
    });
    check(
        &mut stream,
        &((world.mesh.len() / 48) as u32).to_ne_bytes(),
        "triangles",
    );
    check(&mut stream, &world.mesh, "original geometry");
    check(
        &mut stream,
        &(world.gpu.nodes().len() as u32).to_ne_bytes(),
        "node count",
    );
    check(&mut stream, &world.gpu.node_bytes(), "BVH_GPU");
    for id in &world.order {
        check(&mut stream, &id.to_ne_bytes(), "primitive order");
    }
    check(&mut stream, &world.gpu.vertex_bytes(), "orderedVerts");
    check(&mut stream, &world.noise, "noise");
    let mut initial = scene::Pose::default();
    initial.advance(&[], 0.);
    for v in std::iter::once(initial.eye).chain(initial.corners) {
        for f in v.into_iter().chain([0.]) {
            check(&mut stream, &f.to_ne_bytes(), "camera");
        }
    }
    for y in (0..720).step_by(8) {
        for x in (0..1280).step_by(8) {
            for u in world.pick(x, y) {
                check(&mut stream, &u.to_ne_bytes(), "pick");
            }
        }
    }
    // Compare the same progressive sequence through the first four
    // blue-noise samples and six subsequent XorShift samples.
    for (width, height, samples, threads, moving) in [
        (w, h, 1, 0, false),
        (128, 72, COMPACT_SAMPLES, 1, false),
        (128, 72, 9, 4, true),
    ] {
        // Copy the four full-resolution C++ blue-noise frames for Chromium.
        if moving {
            if let Some(path) = std::env::var_os("TINYBVH_SPONZA_RGBA") {
                let (pixels, tail) = stream.split_at(4 * 1280 * 720 * 4);
                stream = tail;
                let mut rgba = pixels.to_vec();
                for pixel in rgba.as_chunks_mut::<4>().0 {
                    let [_, r, g, b] = u32::from_ne_bytes(*pixel).to_be_bytes();
                    *pixel = [r, g, b, 255];
                }
                fs::write(path, rgba).unwrap();
            }
        }
        let inputs = (0..samples).map(|step| {
            let keys: &[u8] = if moving && matches!(step, 2 | 3) {
                b"WR\x13\x11"
            } else {
                b""
            };
            (keys, 1. / 32.)
        });
        world.frame(width, height, threads, inputs, |pose, frame| {
            let spp = pose.spp;
            check(&mut stream, &spp.to_ne_bytes(), "spp");
            for v in std::iter::once(pose.eye).chain(pose.corners) {
                for f in v.into_iter().chain([0.]) {
                    check(&mut stream, &f.to_ne_bytes(), "frustum");
                }
            }
            for (i, record) in frame.iter().enumerate() {
                let bytes = record.path.map(u32::to_ne_bytes);
                check(
                    &mut stream,
                    bytes.as_flattened(),
                    &format!("sample {spp} path {i}"),
                );
            }
            for (i, record) in frame.iter().enumerate() {
                let bytes = record.sum.map(f32::to_ne_bytes);
                check(
                    &mut stream,
                    bytes.as_flattened(),
                    &format!("sample {spp} sum {i}"),
                );
            }
            for record in frame {
                check(&mut stream, &record.pixel(spp).to_ne_bytes(), "finalize");
            }
        });
    }
    assert!(stream.is_empty());
}
