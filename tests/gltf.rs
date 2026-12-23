// The pin omits the OBJ requested by tiny_bvh_gltf.cpp. Put a deterministic
// OBJ made from its Suzanne mesh at that path without changing Init or Tick.
#[path = "gltf/hdr.rs"]
mod hdr;
#[path = "gltf/images.rs"]
mod images;
#[path = "gltf/materials.rs"]
mod materials;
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
    fs::create_dir_all(&dir).unwrap();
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
    images::ldr_caches(&exe, &dir);
    hdr::compare(&exe, &dir);
    let plain = fixture(&fs::read("cpp-reference/testdata/suzanne.bin").unwrap()).unwrap();
    check(&exe, &dir.join("plain"), &plain, "fairytale.jpeg");
    check(&exe, &dir.join("hdr"), &plain, "nightsky.hdr");
    // Reuse normal indices across faces. Include relative indices, mirrored
    // normals, different UV seams, and a collapsed UV edge.
    let mut authored = String::from("vn 0.875 -0.25 0.5\nvn -0.125 1 0.25\nvn 0.25 0.5 -0.75\nvt -0.25 0.25\nvt 1 0.75\nvt 0.5 1\n");
    let mut face = 0;
    for line in plain.lines() {
        if let Some(corners) = line.strip_prefix("f ") {
            let indices = match face % 5 {
                0 => ["//1", "//2", "//3"],
                1 => ["/1/-1", "/2/-2", "/3/-3"],
                2 => ["/-2/2", "/-2/1", "/-1/3"],
                3 => ["/1", "/3", "/2"],
                _ => ["", "", ""],
            };
            authored.push('f');
            for (id, suffix) in corners.split_whitespace().zip(indices) {
                authored.push_str(&format!(" {id}{suffix}"));
            }
            face += 1;
        } else {
            authored.push_str(line);
        }
        authored.push('\n');
    }
    check(&exe, &dir.join("authored"), &authored, "fairytale.jpeg");
    let textured = dir.join("textured");
    let mapped = materials::fixture(&textured.join("testdata"), &authored, false);
    check(&exe, &textured, &mapped, "fairytale.jpeg");
    let options = dir.join("options");
    let mapped = materials::fixture(&options.join("testdata"), &authored, true);
    check(&exe, &options, &mapped, "fairytale.jpeg");
    fs::remove_dir_all(dir).unwrap();
}

fn check(exe: &std::path::Path, dir: &std::path::Path, obj: &str, sky_name: &str) {
    let data = dir.join("testdata");
    fs::create_dir_all(&data).unwrap();
    fs::write(data.join("dragon.obj"), obj).unwrap();
    // Keep Init's path fixed. stb_image and the Rust loader inspect the
    // contents, so the same example also runs against the pinned HDR sky.
    fs::copy(
        std::path::Path::new("cpp-reference/testdata").join(sky_name),
        data.join("fairytale.jpeg"),
    )
    .unwrap();
    let images = [
        "cut.tga",
        "normal.tga",
        "color.ppm",
        "relief.pgm",
        "tile.bmp",
    ];
    let mesh = Mesh::load(&data.join("dragon.obj"), false).unwrap();
    for image in images {
        assert!(!data.join(image).with_extension("bin").exists());
    }
    assert!(Command::new(exe)
        .current_dir(dir)
        .status()
        .unwrap()
        .success());

    let bytes = fs::read(dir.join("reference.bin")).unwrap();
    if !mesh.materials.is_empty() {
        // Save the pin's caches before Rust writes anything, including
        // the bump image before normal conversion. Test both read directions.
        for image in images {
            let path = data.join(image);
            let cache = path.with_extension("bin");
            let reference = fs::read(&cache).unwrap();
            assert_eq!(reference.len(), 28 + 341 * 4);
            let hidden = path.with_extension("hidden");
            fs::rename(&path, &hidden).unwrap();
            let from_cpp = texture::Texture::load(&path, false).unwrap();
            fs::rename(hidden, &path).unwrap();
            fs::remove_file(&cache).unwrap();
            let fresh = texture::Texture::load(&path, true).unwrap();
            assert_eq!(fresh.pixels, from_cpp.pixels);
            assert_eq!(fs::read(&cache).unwrap(), reference, "{image}");
            fs::remove_file(&cache).unwrap();
        }
        Mesh::load(&data.join("dragon.obj"), true).unwrap();
        for image in images {
            fs::remove_file(data.join(image)).unwrap();
        }
        // C++ must reproduce the complete trace and both frames with only
        // Rust-written texture caches. Reset its persisted camera first.
        fs::remove_file(dir.join("camera.bin")).unwrap();
        fs::remove_file(dir.join("reference.bin")).unwrap();
        assert!(Command::new(exe)
            .current_dir(dir)
            .status()
            .unwrap()
            .success());
        let replay = fs::read(dir.join("reference.bin")).unwrap();
        assert_eq!(replay.len(), bytes.len());
        assert_eq!(
            bytes.iter().zip(replay).position(|(a, b)| *a != b),
            None,
            "first different cache replay byte"
        );
        let cached = Mesh::load(&data.join("dragon.obj"), false).unwrap();
        for (a, b) in mesh.materials.iter().zip(&cached.materials) {
            for (x, y) in [(&a.diffuse, &b.diffuse), (&a.normals, &b.normals)] {
                if let Some(tex) = x {
                    assert_eq!(tex.pixels, y.as_ref().unwrap().pixels);
                }
            }
        }
    }
    let mut oracle = Words(&bytes);
    let camera = Camera::default();
    let camera = Camera::load(&camera.to_bytes()).unwrap();
    for p in [camera.eye, camera.view, camera.p1, camera.p2, camera.p3] {
        oracle.floats(p);
    }
    let blas = Bvh::build(&mesh.positions);
    let instances = [Instance::new(&blas, world())];
    oracle.floats(*instances[0].transform());
    let tlas = Bvh::build_instances(&instances);
    oracle.word(mesh.positions.len() as u32);
    for (tri, face) in mesh.positions.iter().zip(&mesh.faces) {
        oracle.floats(tri.iter().flatten().copied());
        oracle.floats(face.normal);
        oracle.floats(face.corners.into_iter().flatten());
        oracle.floats(face.alpha);
        oracle.floats(face.uv.into_iter().flatten());
        oracle.floats(face.tangent);
        oracle.floats(face.bitangent);
        oracle.word(face.material.map_or(u32::MAX, |i| i as u32));
    }
    oracle.word(mesh.materials.len() as u32);
    for mat in &mesh.materials {
        oracle.floats(mat.color);
        for map in [&mat.diffuse, &mat.normals] {
            oracle.word(u32::from(map.is_some()));
            if let Some(tex) = map {
                oracle.word(tex.width as u32);
                oracle.word(tex.height as u32);
                for &p in &tex.pixels {
                    oracle.word(u32::from_ne_bytes(p));
                }
            }
        }
    }
    let sky_path = data.join("fairytale.jpeg");
    let cache = data.join("fairytale.jpeg.bin");
    let sky = if sky_name.ends_with(".hdr") {
        Sky::load(&sky_path, None).unwrap()
    } else if mesh.materials.is_empty() {
        Sky::load(&cache, None).unwrap()
    } else {
        let cached = Sky::load(&cache, None).unwrap();
        let expected = fs::read(&cache).unwrap();
        fs::remove_file(&cache).unwrap();
        let direct = Sky::load(&sky_path, Some(&cache)).unwrap();
        let actual = fs::read(&cache).unwrap();
        assert_eq!(expected.len(), actual.len());
        assert_eq!(
            expected.iter().zip(&actual).position(|(a, b)| a != b),
            None,
            "first different cache byte"
        );
        drop((actual, expected));
        assert_eq!(direct.pixels.len(), cached.pixels.len());
        for (i, (a, b)) in direct.pixels.iter().zip(&cached.pixels).enumerate() {
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits), "sky pixel {i}");
        }
        direct
    };
    let renderer = Renderer {
        tlas: &tlas,
        mesh: &mesh,
        sky: Some(&sky),
    };
    let mut hits = 0;
    let mut transparent = 0;
    if !mesh.materials.is_empty() {
        let mut through =
            tinybvh_rust::Ray::new([-1.0625, 13., -7.], [1., 0., 0.], tinybvh_rust::FAR);
        oracle.floats(renderer.trace(&mut through));
        oracle.floats(through.origin);
        oracle.floats([through.hit.t]);
        assert_eq!(through.hit.t, 1e34);
        assert_eq!(through.hit.prim as usize, mesh.positions.len() - 8);
        tlas.intersect(&mut through);
        oracle.word(through.hit.prim);
        oracle.floats([through.hit.t]);
        assert_eq!(through.hit.prim as usize, mesh.positions.len() - 9);
        assert!(through.hit.t < 0.125);
    }
    let mut threshold = [0; 2];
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
                let (n, smooth, color, opaque) = renderer.shading(&r);
                oracle.floats(n);
                oracle.floats(smooth);
                oracle.floats(color);
                oracle.floats([u8::from(opaque) as f32]);
                if !opaque {
                    transparent += 1;
                }
                let sum = color.iter().sum::<f32>() * 256.;
                if sum == 5. || sum == 6. {
                    threshold[sum as usize - 5] += 1;
                }
            }
            let mut traced = primary;
            oracle.floats(renderer.trace(&mut traced));
            oracle.floats(traced.origin);
            oracle.floats([traced.hit.t]);
        }
    }
    if !mesh.materials.is_empty() {
        eprintln!("{transparent} masked, {threshold:?} threshold");
        assert!(transparent > 0 && threshold.iter().all(|&n| n > 0));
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

#[test]
fn obj_indices_use_independent_stream_lengths_at_each_face() {
    let prefix = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 -0.875\nvt 1 0\nvt 0 1\n";
    let mesh = Mesh::parse(&format!(
        "{prefix}f -3/-2/-1 -2/-1/-1 -1/-2/-1\nv 0 0 1\nvn 1 0 0\nvt 0 0\n"
    ))
    .unwrap();
    assert_eq!(mesh.positions[0][2], [0., 1., 0.]);
    assert_eq!(mesh.faces[0].uv[1], [0., 1.]);
    assert_eq!(mesh.faces[0].normal, [0., 0., -1.]);
    assert_eq!(mesh.faces[0].corners, [[0., 0., -0.875]; 3]);
    let d = 0.125_f32;
    assert_eq!(
        mesh.faces[0].alpha,
        [0.875_f32.acos() * (1. + 0.03632 * d * d); 3]
    );
    for f in [
        "0 2 3",
        "-4 2 3",
        "4 2 3",
        "1//1 2 3",
        "1//0 2//1 3//1",
        "1/-3 2/2 3/1",
        "1//-2 2//1 3//1",
        "1/ 2/ 3/",
        "1///1 2///1 3///1",
        "1 2",
        "1 2 3 1",
        "-9223372036854775808 2 3",
    ] {
        assert!(Mesh::parse(&format!("{prefix}f {f}")).is_err(), "{f}");
    }
}
