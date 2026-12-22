//! tiny_bvh_foliage.cpp, preserving its default camera and shading arithmetic.
use crate::{math::*, Result, Scene};
use std::{array::from_fn, path::Path};
use tinybvh_rust::{Bvh, Ray, VoxelSet, FAR};
pub const WIDTH: usize = 800;
pub const HEIGHT: usize = 600;
pub const EYE: V = [-15.24, 21.5, 2.54];
pub fn load(data: &Path, saved: bool) -> Result<Scene> {
    Scene::load(
        &data.join("mangotree/scene.gltf"),
        WORLD,
        saved.then_some("leaves"),
    )
}
pub const WORLD: Matrix = [
    2., 0., 0., 5., 0., 2., 0., -2.9, 0., 0., 2., 0., 0., 0., 0., 1.,
];
#[derive(PartialEq)]
pub struct Camera {
    eye: V,
    parallel: Option<V>,
    p: V,
    dx: V,
    dy: V,
}
impl Default for Camera {
    fn default() -> Self {
        let view = norm([0.826, -0.438, -0.356]);
        let right = norm(cross([0., 1., 0.], view));
        let up = mul(cross(view, right), 0.8);
        Self::new(EYE, view, right, up, false)
    }
}
impl Camera {
    pub fn new(eye: V, view: V, right: V, up: V, ortho: bool) -> Self {
        let c = if ortho { eye } else { add(eye, mul(view, 1.2)) };
        let p = add(sub(c, right), up);
        Self {
            eye,
            parallel: ortho.then_some(view),
            p,
            dx: sub(add(add(c, right), up), p),
            dy: sub(sub(sub(c, right), up), p),
        }
    }
}
impl Camera {
    pub fn ray(&self, x: usize, y: usize) -> Ray {
        let p = add(
            add(self.p, mul(self.dx, x as f32 / WIDTH as f32)),
            mul(self.dy, y as f32 / HEIGHT as f32),
        );
        if let Some(d) = self.parallel {
            Ray::new(p, d, FAR)
        } else {
            Ray::new(self.eye, norm(sub(p, self.eye)), FAR)
        }
    }
}
pub struct Sky {
    image: image::Rgb32FImage,
    project: fn(V, u32, u32) -> u32,
}
impl Sky {
    pub fn load(data: &Path) -> Result<Self> {
        Self::decode(&std::fs::read(data.join("sky_15.hdr"))?)
    }
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let mut img =
            image::load_from_memory_with_format(bytes, image::ImageFormat::Hdr)?.into_rgb32f();
        for p in img.as_flat_samples_mut().samples {
            let x = p.sqrt();
            *p = x * x
        }
        Ok(Self {
            image: img,
            project: sky_index,
        })
    }
    /// The native C++ comparison uses the platform math by default.
    pub fn with_projection(mut self, project: fn(V, u32, u32) -> u32) -> Self {
        self.project = project;
        self
    }
    fn sample(&self, d: V, index: Option<u32>) -> V {
        let (w, h) = self.image.dimensions();
        let idx = index.unwrap_or_else(|| (self.project)(d, w, h));
        let [r, g, b] = self.image.get_pixel(idx % w, idx / w).0;
        [b, g, r]
    }
}
pub fn sky_index([x, y, z]: V, w: u32, h: u32) -> u32 {
    sky_index_from_angles(z.atan2(x), y.acos(), w, h)
}
pub fn sky_index_from_angles(p: f32, polar: f32, w: u32, h: u32) -> u32 {
    use std::f32::consts::{FRAC_1_PI, TAU};
    let u = (w as f32 * (p + if p < 0. { TAU } else { 0. }) * (FRAC_1_PI * 0.5) - 0.5) as u32;
    let v = (h as f32 * polar * FRAC_1_PI - 0.5) as u32;
    (u + v * w).min(w * h - 1)
}
pub struct Surface {
    pub color: V,
    pub alpha: f32,
    pub normal: V,
    pub smooth: V,
}
pub struct Renderer<'a> {
    pub scene: &'a Scene,
    pub tlas: &'a Bvh<'a>,
    pub sky: &'a Sky,
}
impl Renderer<'_> {
    pub fn surface(&self, ray: &Ray) -> Surface {
        let h = ray.hit;
        let (mesh, m) = self.scene.placements[h.inst as usize];
        let t = &self.scene.meshes[mesh].shading[h.prim as usize];
        let mat = &self.scene.materials[t.material];
        let pixel = |id: usize| t.pixel(&self.scene.textures[id], h.u, h.v);
        let [r, g, b, a] = pixel(mat.color.expect("foliage uses textured materials"));
        let color = [r, g, b].map(|x| x as f32 * (1. / 256.));
        let [n, tangent, bit] = t.basis;
        let mut normal = norm(transform(m, n));
        if dot(normal, ray.direction) > 0. {
            normal = mul(normal, -1.)
        }
        let [a0, a1, a2] = t.normals;
        let mut smooth = add(add(mul(a1, h.u), mul(a2, h.v)), mul(a0, 1. - h.u - h.v));
        if let Some(id) = mat.normal {
            let [x, y, z, _] = pixel(id).map(|c| c as f32 * (1. / 128.) - 1.);
            smooth = add(add(mul(tangent, x), mul(bit, y)), mul(smooth, z));
        }
        smooth = norm(transform(m, smooth));
        if dot(smooth, normal) < 0. {
            smooth = mul(smooth, -1.)
        }
        Surface {
            color,
            alpha: if a > 2 { 1. } else { 0. },
            normal,
            smooth,
        }
    }
    pub fn trace(&self, ray: Ray, voxels: Option<&Volume>) -> V {
        self.shade(ray, voxels, None)
    }
    fn shade(&self, mut ray: Ray, voxels: Option<&Volume>, sky_index: Option<u32>) -> V {
        let d = ray.direction;
        let (color, smooth) = if let Some(vol) = voxels {
            ray.origin = add(mul(ray.origin, vol.scale), vol.offset);
            ray.direction = mul(d, vol.scale);
            vol.grid.intersect(&mut ray);
            if ray.hit.t >= 10000. {
                return self.sky.sample(d, sky_index);
            }
            let color = [16, 8, 0].map(|s| ((ray.hit.prim >> s) & 255u32) as f32 * (1. / 255.));
            (color, vol.grid.normal(&ray))
        } else {
            self.tlas.intersect(&mut ray);
            if ray.hit.t >= 10000. {
                return self.sky.sample(d, sky_index);
            }
            let s = self.surface(&ray);
            (if s.alpha > 0. { s.color } else { [1., 0., 1.] }, s.smooth)
        };
        let l = norm([2., 4., 5.]);
        let i = add(ray.origin, mul(ray.direction, ray.hit.t));
        let shadow = Ray::new(add(i, mul(l, 0.001)), l, 1000.);
        let shaded = self.tlas.is_occluded(&shadow);
        mul(
            mul(color, if shaded { 0.3 } else { 1. }),
            0.25 + 0.2f32.max(dot(smooth, l)),
        )
    }
    pub fn render(&self, volume: Option<&Volume>, workers: usize) -> Vec<u32> {
        self.view(&Camera::default(), volume, workers)
    }
    pub fn view(&self, camera: &Camera, volume: Option<&Volume>, workers: usize) -> Vec<u32> {
        self.projected_view(camera, volume, workers, None)
    }
    /// Accept the default projection only for the original lens and sky dimensions.
    pub fn projected_view(
        &self,
        camera: &Camera,
        volume: Option<&Volume>,
        workers: usize,
        home: Option<&[u32]>,
    ) -> Vec<u32> {
        let projection = home.filter(|p| {
            p.len() == WIDTH * HEIGHT
                && *camera == Camera::default()
                && self.sky.image.dimensions() == (5000, 2500)
        });
        let mut buffer = vec![0; WIDTH * HEIGHT];
        crate::chunks(
            HEIGHT,
            &mut buffer,
            WIDTH,
            |start, output| {
                for (i, pixel) in output.iter_mut().enumerate() {
                    let ray = camera.ray(i % WIDTH, start + i / WIDTH);
                    let [r, g, b] = self
                        .shade(ray, volume, projection.map(|p| p[start * WIDTH + i]))
                        .map(|x| (x.min(1.) * 255.) as u32);
                    *pixel = r + (g << 8) + (b << 16);
                }
            },
            workers,
        );
        buffer
    }
}
pub struct Volume {
    grid: VoxelSet,
    scale: f32,
    offset: V,
}
impl Renderer<'_> {
    pub fn voxelize(&self) -> Volume {
        let root = &self.tlas.nodes()[0];
        let ext = sub(root.max, root.min);
        let c = mul(add(root.max, root.min), 0.5);
        let size = ext[0].max(ext[1]).max(ext[2]);
        let low = sub(c, [0.525 * size; 3]);
        let mut grid = VoxelSet::new();
        const DIM: usize = VoxelSet::OBJECT_DIM;
        for axis in 0..3 {
            let u = (axis + 1) % 3;
            let v = (axis + 2) % 3;
            let inv = 1. / ext[axis];
            let mut d = [0.; 3];
            d[axis] = 1.;
            for x in 0..DIM {
                for y in 0..DIM {
                    let mut o = low;
                    o[axis] -= 0.0001;
                    o[u] += size * (x as f32 / DIM as f32);
                    o[v] += size * (y as f32 / DIM as f32);
                    let mut ray = Ray::new(o, d, FAR);
                    loop {
                        self.tlas.intersect(&mut ray);
                        if ray.hit.t >= 10000. {
                            break;
                        }
                        let point = add(ray.origin, mul(d, ray.hit.t));
                        ray.origin = add(point, mul(d, 0.0001));
                        ray.hit.t = 1e34;
                        let s = self.surface(&ray);
                        if s.alpha == 0. {
                            continue;
                        }
                        let mut p = [0; 3];
                        p[u] = x;
                        p[v] = y;
                        p[axis] =
                            ((DIM as f32 * (point[axis] - low[axis]) * inv) as usize).min(DIM - 1);
                        let [r, g, b] = s.color.map(|a| (a * 255.) as u32);
                        grid.set(p[0], p[1], p[2], (r << 16) + (g << 8) + b);
                    }
                }
            }
        }
        grid.update_top_grid();
        let scale = 1. / size;
        Volume {
            grid,
            scale,
            offset: from_fn(|i| -low[i] * scale),
        }
    }
}
