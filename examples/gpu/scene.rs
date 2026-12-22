// Sponza scene and initial UpdateCamera in tiny_bvh_gpu.cpp.
use std::{array::from_fn, fs};
use tinybvh_rust::{BuildSettings, Bvh, GpuBvh, VertexSlice};
#[path = "angles.rs"]
mod angles;
#[path = "wavefront.rs"]
mod wavefront;

pub struct Scene {
    pub mesh: Vec<u8>,
    pub order: Vec<u32>,
    pub gpu: GpuBvh,
    pub noise: Vec<u8>,
    blue_angles: [[f32; 2]; 256],
    angle: fn(f32) -> [f32; 2],
}
#[path = "camera.rs"]
mod camera;
pub use camera::Pose;
impl Scene {
    pub fn load(cfg: BuildSettings) -> Self {
        let raw = fs::read("cpp-reference/testdata/cryteksponza.bin").unwrap();
        let noise = fs::read("cpp-reference/testdata/blue_noise_128x128x8_2d.raw").unwrap();
        Self::from_buffers(&raw, noise, cfg)
    }
    pub fn from_buffers(raw: &[u8], noise: Vec<u8>, cfg: BuildSettings) -> Self {
        Self::with_sampling(raw, noise, cfg, angles::blue_angles(), angles::angle)
    }
    pub fn with_sampling(
        raw: &[u8],
        noise: Vec<u8>,
        cfg: BuildSettings,
        blue_angles: [[f32; 2]; 256],
        angle: fn(f32) -> [f32; 2],
    ) -> Self {
        let count = u32::from_le_bytes(raw[..4].try_into().unwrap()) as usize;
        assert_eq!(raw.len(), 4 + count * 48);
        let mut mesh = Vec::with_capacity(48 * (count + 2));
        // AddQuad prepends the light. Material occupies the high byte of W.
        for (x, z) in [
            (-1., -1.),
            (1., -1.),
            (1., 1.),
            (-1., -1.),
            (1., 1.),
            (-1., 1.),
        ] {
            for f in [-22. + x * 4.5, 12., 2. + z * 2.5, f32::from_bits(0x1ffffff)] {
                mesh.extend(f.to_ne_bytes());
            }
        }
        for vertex in raw[4..].as_chunks::<16>().0 {
            for bytes in vertex[..12].as_chunks::<4>().0 {
                mesh.extend((f32::from_le_bytes(*bytes) + 0.).to_ne_bytes());
            }
            mesh.extend(0xffffffu32.to_ne_bytes());
        }
        let vertices = VertexSlice::new(&mesh, mesh.len() / 16, 16).unwrap();
        let bvh = Bvh::build_strided_configured(vertices, None, cfg);
        let gpu = GpuBvh::from_bvh(&bvh);
        let order = bvh.primitive_indices().to_vec();
        assert_eq!(noise.len(), 128 * 128 * 8 * 4);
        Self {
            mesh,
            order,
            gpu,
            noise,
            blue_angles,
            angle,
        }
    }
    pub fn pick(&self, x: u32, y: u32) -> [u32; 7] {
        let mut pose = Pose::default();
        pose.advance(&[], 0.);
        let mut ray = pose.ray(x as f32 / 1280., y as f32 / 720.);
        self.gpu.intersect(&mut ray);
        let h = ray.hit;
        let [a, b, c] = from_fn(|i| (ray.origin[i] + h.t * ray.direction[i]).to_bits());
        [h.t.to_bits(), h.u.to_bits(), h.v.to_bits(), h.prim, a, b, c]
    }
}
