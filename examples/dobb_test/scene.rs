use std::{array::from_fn, io};
use tinybvh_rust::{math::*, Ray, Triangle, Vec3, FAR};

pub const SCENES: [(&str, f32, &[&str]); 6] = [
    ("hairball", 1., &["hairball"]),
    ("bistro", 0.2, &["bistro_ext_part1", "bistro_ext_part2"]),
    ("white_oak", 1., &["white_oak"]),
    ("powerplant", 0.15, &["powerplant"]),
    ("dragon", 1., &["dragon_scene"]),
    ("sponza", 0.15, &["cryteksponza"]),
];

pub fn title(name: &str) -> String {
    match name {
        "sponza" => "CRYTEKSPONZA".to_owned(),
        "bistro" => "BISTRO_EXTERIOR".to_owned(),
        other => other.to_ascii_uppercase(),
    }
}

pub fn load(data: &std::path::Path, files: &[&str]) -> io::Result<Vec<Triangle>> {
    let mut mesh = Vec::new();
    for name in files {
        let path = data.join(format!("{name}.bin"));
        let invalid = || {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid mesh {}", path.display()),
            )
        };
        let bytes = std::fs::read(&path)
            .map_err(|e| io::Error::new(e.kind(), format!("{} {e}", path.display())))?;
        let (header, data) = bytes.split_first_chunk::<4>().ok_or_else(invalid)?;
        let (records, tail) = data.as_chunks::<48>();
        if !tail.is_empty()
            || records.is_empty()
            || records.len() != u32::from_le_bytes(*header) as usize
        {
            return Err(invalid());
        }
        for record in records {
            mesh.push(from_fn(|i| {
                from_fn(|k| {
                    let pos = i * 16 + k * 4;
                    // AddMesh applies the identity transform and zero translation.
                    f32::from_le_bytes(record[pos..pos + 4].try_into().unwrap()) + 0.
                })
            }));
        }
    }
    Ok(mesh)
}

pub struct Camera(pub [Vec3; 5]);
impl Camera {
    pub fn ray(&self, x: usize, y: usize) -> Ray {
        let [eye, _, a, b, c] = self.0;
        let p = add(
            add(a, scale(sub(b, a), x as f32 / 400.)),
            scale(sub(c, a), y as f32 / 400.),
        );
        Ray::new(eye, normalize(sub(p, eye)), FAR)
    }
}

pub fn cameras(mesh: &[Triangle], radius: f32) -> [Camera; 25] {
    viewpoints(mesh, radius).0
}

pub fn viewpoints(mesh: &[Triangle], radius: f32) -> ([Camera; 25], f32) {
    let mut lo = [FAR; 3];
    let mut hi = [-FAR; 3];
    let mut sum = [0f64; 3];
    for &v in mesh.as_flattened() {
        lo = min_components(lo, v);
        hi = max_components(hi, v);
        for k in 0..3 {
            sum[k] += f64::from(v[k]);
        }
    }
    let center = sum.map(|s| (s / mesh.as_flattened().len() as f64) as f32);
    let dist = length(sub(hi, lo)) * 0.5 * radius;
    let cameras = from_fn(|i| {
        let h = 1. - 2. * (i as f32 + 0.5) / 25.;
        let r = (1. - h * h).sqrt();
        let phi = i as f32 * std::f32::consts::PI * (3. - 5f32.sqrt());
        // Clang combines the pair on Darwin. At viewpoint 23 standalone
        // cosf returns 0x3e60bea7 instead of the paired 0x3e60bea6.
        #[cfg(any(target_vendor = "apple", target_arch = "wasm32"))]
        let (sin, cos) = {
            let (s, c) = f64::from(phi).sin_cos();
            (s as f32, c as f32)
        };
        #[cfg(not(any(target_vendor = "apple", target_arch = "wasm32")))]
        let (sin, cos) = phi.sin_cos();
        let d = [cos * r, h, sin * r];
        let eye = add(center, scale(d, dist));
        let view = normalize(d.map(|v| -v));
        let right = normalize(cross([0., 1., 0.], view));
        let up = scale(cross(view, right), 0.8);
        let c = add(eye, scale(view, 1.2));
        Camera([
            eye,
            view,
            add(sub(c, right), up),
            add(add(c, right), up),
            sub(sub(c, right), up),
        ])
    });
    (cameras, dist)
}
