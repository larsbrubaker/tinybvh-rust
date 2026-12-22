// Run the same packed BVH_GPU and wavefront shading as the native example.
// The web worker owns the scene and the linear accumulator across samples.
use super::hud;
use glam::Vec3;
use tinybvh_rust::{BuildSettings, Ray, FAR};

#[path = "../../examples/gpu/scene.rs"]
#[allow(dead_code)]
mod scene;
const W: u32 = 1280;
const H: u32 = 720;

pub struct WavefrontView {
    world: scene::Scene,
    sum: Vec<[f32; 4]>,
    pose: scene::Pose,
}
impl WavefrontView {
    pub fn new(mesh: &[u8], noise: Vec<u8>) -> Result<Self, String> {
        Self::with_angles(mesh, noise, tinybvh_scene::portable::blue_angles())
    }
    /// The separate C++ comparison harness supplies its host's sampling table.
    pub fn with_angles(
        mesh: &[u8],
        noise: Vec<u8>,
        angles: [[f32; 2]; 256],
    ) -> Result<Self, String> {
        if mesh.len() != 4 + 262267 * 48
            || mesh[..4] != 262267u32.to_le_bytes()
            || noise.len() != 128 * 128 * 8 * 4
        {
            return Err("Invalid Sponza scene or blue noise".into());
        }
        let world = scene::Scene::with_sampling(
            mesh,
            noise,
            BuildSettings {
                threads: 1,
                simd: None,
                ..Default::default()
            },
            angles,
            tinybvh_scene::portable::angle,
        );
        Ok(Self {
            world,
            sum: vec![[0.; 4]; (W * H) as usize],
            pose: scene::Pose::default(),
        })
    }
    pub fn triangles(&self) -> usize {
        self.world.mesh.len() / 48
    }
    pub fn samples(&self) -> u32 {
        self.pose.spp
    }
    pub fn nodes(&self) -> usize {
        self.world.gpu.nodes().len()
    }
    pub fn draw(&mut self, tick: u32) -> Vec<u32> {
        if tick == 1 {
            self.pose = scene::Pose::default();
            self.sum.fill([0.; 4]);
        }
        self.pose.advance(&[], 0.);
        let pose = self.pose;
        let lens = hud::lens_at(Vec3::from(pose.eye), Vec3::NEG_X, 18.);
        let primary = |u: f32, v: f32| {
            let Some(l) = &lens else {
                return pose.ray(u, v);
            };
            let shift = l.right * (2. * u - 1.) + l.up * (1. - 2. * v);
            let (eye, dir) = if l.ortho {
                (l.eye + shift, l.dir)
            } else {
                (l.eye, l.dir * 1.2 + shift)
            };
            let mut r = Ray::new(eye.to_array(), dir.to_array(), FAR);
            r.normalize();
            r
        };
        #[cfg(feature = "rayon")]
        use rayon::prelude::*;
        #[cfg(feature = "rayon")]
        let pixels = self.sum.par_iter_mut();
        #[cfg(not(feature = "rayon"))]
        let pixels = self.sum.iter_mut();
        pixels
            .enumerate()
            .map(|(id, sum)| {
                let record = self.world.render(id as u32, W, H, pose, *sum, primary);
                *sum = record.sum;
                let [_, r, g, b] = record.pixel(pose.spp).to_be_bytes();
                u32::from_le_bytes([r, g, b, 255])
            })
            .collect()
    }
}
