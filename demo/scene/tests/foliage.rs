use std::path::Path;
use tinybvh_scene::foliage::*;
struct Records<'a>(&'a [u8]);
impl Records<'_> {
    fn word(&mut self) -> u32 {
        let (w, rest) = self.0.split_at(4);
        self.0 = rest;
        u32::from_ne_bytes(w.try_into().unwrap())
    }
    #[track_caller]
    fn check(&mut self, x: u32) {
        assert_eq!(x, self.word(), "{} bytes left", self.0.len())
    }
    #[track_caller]
    fn floats<const N: usize>(&mut self, v: [f32; N]) {
        for x in v {
            self.check(x.to_bits())
        }
    }
}
#[test]
fn foliage() {
    let dir = std::path::PathBuf::from(format!("target/foliage-{}", std::process::id()));
    assert!(std::process::Command::new("python3")
        .arg("tests/reference.py")
        .arg(&dir)
        .status()
        .unwrap()
        .success());
    let data_dir = Path::new("../../cpp-reference/testdata");
    let sky = Sky::load(data_dir).unwrap();
    for warm in [false, true] {
        let scene = load(data_dir, warm).unwrap();
        let data = std::fs::read(dir.join(if warm { "warm.bin" } else { "cold.bin" })).unwrap();
        let mut r = Records(&data);
        r.check(scene.textures.len() as u32);
        for t in &scene.textures {
            r.check(t.width());
            r.check(t.height());
            let (tex, rest) = r.0.split_at(t.as_raw().len());
            assert!(tex == t.as_raw());
            r.0 = rest;
        }
        r.check(scene.materials.len() as u32);
        for m in &scene.materials {
            for id in [m.color, m.normal] {
                r.check(id.map_or(u32::MAX, |i| i as u32))
            }
        }
        r.check(scene.meshes.len() as u32);
        for mesh in &scene.meshes {
            r.check(mesh.positions.len() as u32);
            for (p, s) in mesh.positions.iter().zip(&mesh.shading) {
                r.check(s.material as u32);
                for v in p {
                    r.floats(*v)
                }
                for n in s.normals {
                    r.floats(n)
                }
                for uv in s.uv {
                    r.floats(uv)
                }
                for v in s.basis {
                    r.floats(v)
                }
            }
            r.check(u32::from(!mesh.maps.is_empty()));
            for w in &mesh.maps {
                r.check(*w)
            }
        }
        r.check(scene.placements.len() as u32);
        for &(idx, m) in &scene.placements {
            r.check(idx as u32);
            r.floats(m)
        }
        let trees = scene.build();
        let instances = scene.instances(&trees);
        let tlas = tinybvh_rust::Bvh::build_instances(&instances);
        let renderer = Renderer {
            scene: &scene,
            tlas: &tlas,
            sky: &sky,
        };
        let camera = Camera::default();
        for y in (0..HEIGHT).step_by(5) {
            for x in (0..WIDTH).step_by(5) {
                let mut ray = camera.ray(x, y);
                r.floats(ray.direction);
                r.check(tlas.intersect(&mut ray) as u32);
                r.check(ray.hit.t.to_bits());
                if ray.hit.t < 10000. {
                    r.floats([ray.hit.u, ray.hit.v]);
                    r.check(ray.hit.prim);
                    r.check(ray.hit.inst);
                    let s = renderer.surface(&ray);
                    r.floats(s.color);
                    r.check(s.alpha.to_bits());
                    r.floats(s.normal);
                    r.floats(s.smooth);
                }
                r.floats(renderer.trace(camera.ray(x, y), None));
            }
        }
        for voxel in 0..=usize::from(warm) {
            let volume = (voxel == 1).then(|| renderer.voxelize());
            let frame = renderer.render(volume.as_ref(), 4);
            let mut mismatches = 0;
            for (i, pixel) in frame.into_iter().enumerate() {
                let expected = r.word();
                if pixel != expected {
                    if mismatches < 5 {
                        eprintln!("pixel {i}: {pixel:06x} vs {expected:06x}")
                    }
                    mismatches += 1;
                }
            }
            println!("warm={warm} voxel={voxel} differences {mismatches}");
            assert_eq!(mismatches, 0);
        }
        assert!(r.0.is_empty());
    }
    std::fs::remove_dir_all(dir).unwrap();
}
