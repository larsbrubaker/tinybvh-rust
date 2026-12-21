// Host side of tiny_bvh_amd_hwrt.cpp and tiny_bvh_amd_hwrt_bvh8.cpp.
// Buffer IDs follow Init's allocation order. No device code executes here.
use std::{array::from_fn, fs, io};
use tinybvh_rust::{Amd4Bvh, Amd8Bvh, Bvh, HqOptions, Ray, Vec3, VertexSlice};
const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;
const N: u32 = WIDTH * HEIGHT;
pub const SCRATCH: [u32; 5] = [N * 4, N * 64, N * 64, N * 3 * 16 * 3, N * 16];
const PIXELS: u32 = 0;
const CONNECTIONS: u32 = 3;
const ACCUMULATOR: u32 = 4;
const NOISE: u32 = 5;
const NODES: u32 = 6;
const TRIANGLES: u32 = 7;

pub struct Scene {
    pub tris: Vec<u8>,
    pub noise: Vec<u8>,
}
impl Scene {
    pub fn load() -> io::Result<Self> {
        let src = fs::read("cpp-reference/testdata/cryteksponza.bin")?;
        let noise = fs::read("cpp-reference/testdata/blue_noise_128x128x8_2d.raw")?;
        if src.len() < 4
            || src.len() as u64 != 4 + 48 * u32::from_le_bytes(src[..4].try_into().unwrap()) as u64
            || noise.len() != 128 * 128 * 8 * 4
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid Sponza or blue noise input",
            ));
        }
        let mut tris = Vec::with_capacity(src.len() - 4 + 96);
        // AddQuad prepends both triangles, putting the light at IDs 0 and 1.
        for (x, z) in [
            (-1., -1.),
            (1., -1.),
            (1., 1.),
            (-1., -1.),
            (1., 1.),
            (-1., 1.),
        ] {
            for v in [-22. + x * 4.5, 12., 2. + z * 2.5, f32::from_bits(0x1ffffff)] {
                tris.extend(v.to_ne_bytes());
            }
        }
        for v in src[4..].as_chunks::<16>().0 {
            for &f in v[..12].as_chunks::<4>().0 {
                tris.extend((f32::from_le_bytes(f) + 0.).to_ne_bytes());
            }
            tris.extend(0xffffffu32.to_ne_bytes());
        }
        Ok(Self { tris, noise })
    }
    pub fn build(&self, width: u32, threads: usize) -> (Bvh<'_>, Vec<u8>) {
        let vertices = VertexSlice::new(&self.tris, self.tris.len() / 16, 16).unwrap();
        let mut tree = Bvh::build_hq_strided(
            vertices,
            None,
            HqOptions {
                keep_splitting: width == 4,
                threads,
                ..Default::default()
            },
        );
        let bytes = |blocks: &[[u32; 4]]| {
            let mut data = Vec::with_capacity(blocks.len() * 16);
            for word in blocks.as_flattened() {
                data.extend(word.to_ne_bytes());
            }
            data
        };
        let nodes = match width {
            4 => bytes(Amd4Bvh::from_bvh(&mut tree, threads).blocks()),
            8 => bytes(Amd8Bvh::from_bvh(&mut tree, threads).blocks()),
            _ => unreachable!(),
        };
        (tree, nodes)
    }
}

pub struct Launch {
    pub name: &'static str,
    // Global x/y and local x. Zero local size means driver-selected.
    pub grid: [u32; 3],
    pub args: Vec<u32>,
}
#[path = "../gpu/camera.rs"]
mod camera;
pub struct Camera {
    pose: camera::Pose,
    rays_in: u32,
    rays_out: u32,
}
impl Default for Camera {
    fn default() -> Self {
        Self {
            pose: camera::Pose::default(),
            rays_in: 1,
            rays_out: 2,
        }
    }
}
impl Camera {
    pub fn tick(&mut self, keys: &[u8], dt: f32, units: u32) -> Vec<Launch> {
        let mut plan = Vec::new();
        let mut launch = |name, grid, args| plan.push(Launch { name, grid, args });
        self.pose.advance(keys, dt);
        if self.pose.spp == 1 {
            launch("Clear", [N, 1, 0], vec![ACCUMULATOR]);
        }
        let mut args = vec![N];
        for v in std::iter::once(self.pose.eye).chain(self.pose.corners) {
            args.extend(v.map(f32::to_bits));
            args.push(0);
        }
        args.extend([self.pose.frame, WIDTH, HEIGHT, NODES, NOISE]);
        let single = [1, 1, 0];
        let screen = [WIDTH, HEIGHT, 0];
        let workers = [units * 64 * 16, 1, 64];
        launch("SetRenderData", single, args);
        launch(
            "Generate",
            screen,
            vec![self.rays_out, self.pose.spp.wrapping_mul(19191)],
        );
        for _ in 0..3 {
            std::mem::swap(&mut self.rays_out, &mut self.rays_in);
            launch("Extend", workers, vec![self.rays_in]);
            launch("UpdateCounters1", single, vec![]);
            launch(
                "Shade",
                workers,
                vec![
                    ACCUMULATOR,
                    self.rays_in,
                    self.rays_out,
                    CONNECTIONS,
                    TRIANGLES,
                    self.pose.spp - 1,
                ],
            );
            launch("UpdateCounters2", single, vec![]);
        }
        launch(
            "Connect",
            [units * 64 * 8, 1, 64],
            vec![ACCUMULATOR, CONNECTIONS],
        );
        launch(
            "Finalize",
            screen,
            vec![ACCUMULATOR, (1. / self.pose.spp as f32).to_bits(), PIXELS],
        );
        plan
    }
    pub fn pick(&self, tree: &Bvh<'_>, x: u32, y: u32) -> (Ray, Vec3) {
        let mut ray = self
            .pose
            .ray(x as f32 / WIDTH as f32, y as f32 / HEIGHT as f32);
        tree.intersect(&mut ray);
        (
            ray,
            from_fn(|i| ray.origin[i] + ray.hit.t * ray.direction[i]),
        )
    }
}
