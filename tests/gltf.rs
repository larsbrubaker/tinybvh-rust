// The pin omits the OBJ requested by tiny_bvh_gltf.cpp. Put a deterministic
// OBJ made from its Suzanne mesh at that path without changing Init or Tick.
#[path = "../examples/gltf/scene.rs"]
mod scene;
use scene::*;
use std::{fs, process::Command};
use tinybvh_rust::{Bvh, Instance};

struct Words<'a>(&'a [u8]);
impl Words<'_> {
    #[track_caller]
    fn word(&mut self, actual: u32) {
        let (bytes, rest) = self.0.split_at(4);
        self.0 = rest;
        let expected = u32::from_ne_bytes(bytes.try_into().unwrap());
        assert_eq!(actual, expected, "Rust {actual:08x}, C++ {expected:08x}");
    }
    #[track_caller]
    fn floats(&mut self, v: impl IntoIterator<Item = f32>) {
        for f in v {
            self.word(f.to_bits());
        }
    }
}

#[test]
fn original_gltf_obj_camera_queries_and_frame() {
    let root = std::env::current_dir().unwrap();
    let dir = root.join(format!("target/gltf-{}", std::process::id()));
    let data = dir.join("testdata");
    fs::create_dir_all(&data).unwrap();
    let obj = fixture(&fs::read("cpp-reference/testdata/suzanne.bin").unwrap()).unwrap();
    fs::write(data.join("dragon.obj"), &obj).unwrap();
    fs::copy(
        "cpp-reference/testdata/fairytale.jpeg",
        data.join("fairytale.jpeg"),
    )
    .unwrap();
    let exe = dir.join("reference");
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "-Icpp-reference/external",
                "tests/gltf.cpp",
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

    let bytes = fs::read(dir.join("reference.bin")).unwrap();
    let mut oracle = Words(&bytes);
    let camera = Camera::default();
    let camera = Camera::load(&camera.to_bytes()).unwrap();
    for p in [camera.eye, camera.view, camera.p1, camera.p2, camera.p3] {
        oracle.floats(p);
    }
    let mesh = Mesh::parse(&obj).unwrap();
    let blas = Bvh::build(&mesh.positions);
    let instances = [Instance::new(&blas, world())];
    oracle.floats(*instances[0].transform());
    let tlas = Bvh::build_instances(&instances);
    oracle.word(mesh.positions.len() as u32);
    for (tri, n) in mesh.positions.iter().zip(&mesh.normals) {
        oracle.floats(tri.iter().flatten().copied());
        oracle.floats(*n);
    }
    let sky = Sky::load(&data.join("fairytale.jpeg.bin")).unwrap();
    let renderer = Renderer {
        tlas: &tlas,
        mesh: &mesh,
        sky: Some(&sky),
    };
    let mut hits = 0;
    for y in (0..HEIGHT).step_by(5) {
        for x in (0..WIDTH).step_by(5) {
            let primary = camera.ray(x, y, 0);
            oracle.floats(primary.direction);
            let mut r = primary;
            oracle.word(tlas.intersect(&mut r) as u32);
            oracle.word(r.hit.t.to_bits());
            if r.hit.t < 10000. {
                hits += 1;
                oracle.floats([r.hit.u, r.hit.v]);
                oracle.word(r.hit.prim);
                oracle.word(r.hit.inst);
                let (n, smooth) = renderer.shading(&r);
                oracle.floats(n);
                oracle.floats(smooth);
            }
            oracle.floats(renderer.trace(primary));
        }
    }
    assert!(hits > 0 && hits < WIDTH * HEIGHT / 25);
    eprintln!("{hits} hits, {} probes", WIDTH * HEIGHT / 25);
    let saved = fs::read(dir.join("camera.bin")).unwrap();
    let moved = Camera::load(&saved).unwrap();
    assert_ne!(camera.eye, moved.eye);
    assert_ne!(camera.view, moved.view);
    assert_eq!(moved.to_bytes(), saved.as_slice());
    for (pose, current) in [("initial", &camera), ("restored", &moved)] {
        if pose == "restored" {
            for p in [
                current.eye,
                current.view,
                current.p1,
                current.p2,
                current.p3,
            ] {
                oracle.floats(p);
            }
        }
        for (i, p) in renderer.render(current).into_iter().enumerate() {
            let expected = u32::from_ne_bytes(oracle.0[..4].try_into().unwrap());
            assert_eq!(p, expected, "{pose} pixel ({},{})", i % WIDTH, i / WIDTH);
            oracle.0 = &oracle.0[4..];
        }
    }
    assert!(oracle.0.is_empty());
    fs::remove_dir_all(dir).unwrap();
}
