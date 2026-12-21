mod minimal;
use agg_gui::{Color, Framebuffer, GfxCtx};
use glam::Vec3;
mod camera;
mod hud;
use camera::Camera;
use tinybvh_rust::{BuildMethod, BuildOptions, Bvh, Ray, Triangle, FAR};
use wasm_bindgen::prelude::*;

self_cell::self_cell!(
    struct Scene {
        owner: Vec<Triangle>,
        #[covariant]
        dependent: Bvh,
    }
);

#[wasm_bindgen]
pub struct Viewer(Scene, Vec<u32>, Camera);

#[wasm_bindgen]
impl Viewer {
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: &[u8], method: u8) -> Result<Viewer, JsValue> {
        let invalid = "Choose a binary STL with 1 to 1,000,000 finite triangles.";
        if bytes.len() < 84 {
            return Err(invalid.into());
        }
        let count = u32::from_le_bytes(bytes[80..84].try_into().unwrap()) as usize;
        if !(1..=1_000_000).contains(&count) || bytes.len() != 84 + count * 50 {
            return Err(invalid.into());
        }
        let mut mesh = Vec::<Triangle>::with_capacity(count);
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = -lo;
        for face in bytes[84..].chunks_exact(50) {
            let mut tri = [[0.; 3]; 3];
            for (p, xyz) in tri.iter_mut().zip(face[12..48].chunks_exact(12)) {
                for (x, b) in p.iter_mut().zip(xyz.chunks_exact(4)) {
                    *x = f32::from_le_bytes(b.try_into().unwrap());
                    if !x.is_finite() {
                        return Err(invalid.into());
                    }
                }
                lo = lo.min(Vec3::from(*p));
                hi = hi.max(Vec3::from(*p));
            }
            mesh.push(tri);
        }
        let size = (hi - lo).max_element();
        if !size.is_normal() {
            return Err(invalid.into());
        }
        for v in mesh.iter_mut().flatten() {
            *v = (((Vec3::from(*v) - lo) / size - 0.5 * ((hi - lo) / size)) * 2.).to_array();
        }
        Ok(Self::from_mesh(mesh, method))
    }
    pub fn minimal() -> Viewer {
        Self::from_mesh(minimal::triangles(), 1)
    }
    pub fn sample(&self) -> String {
        let mut ray = minimal::ray();
        let cost = self.0.borrow_dependent().intersect(&mut ray);
        if ray.hit.t < FAR {
            format!(
                "Example ray · face {} · t = {:.6} · {} steps",
                ray.hit.prim, ray.hit.t, cost
            )
        } else {
            format!("Example ray · miss · {cost} steps")
        }
    }
    fn from_mesh(mesh: Vec<Triangle>, method: u8) -> Viewer {
        let scene = Scene::new(mesh, |m| {
            let method = match method {
                1 => BuildMethod::Binned,
                2 => BuildMethod::FullSweep,
                3 => BuildMethod::Hploc,
                4 => return Bvh::build_neon(m, 0, false),
                5 => return Bvh::build_bonsai(m, 0, false),
                6 => return Bvh::build_hq(m),
                7 => {
                    let mut tree = Bvh::build_quick(m);
                    tree.optimize(4, 8, 0.1);
                    return tree;
                }
                8 => return Bvh::build_presplit(m, Default::default()),
                _ => BuildMethod::Midpoint,
            };
            Bvh::build_with_options(
                m,
                BuildOptions {
                    method,
                    ..BuildOptions::default()
                },
            )
        });
        let nodes = scene.borrow_dependent().nodes();
        let mut levels = vec![0; nodes.len()];
        // Bonsai child pairs may be stored before their parents.
        for id in scene.borrow_dependent().collect_nodes(0) {
            let i = id as usize;
            let n = nodes[i];
            if !n.is_leaf() {
                let j = n.left_first as usize;
                levels[j] = levels[i] + 1;
                levels[j + 1] = levels[i] + 1;
            }
        }
        let center = (Vec3::from(nodes[0].min) + Vec3::from(nodes[0].max)) * 0.5;
        Self(scene, levels, Camera::new(center))
    }
    pub fn rebuild(&mut self, method: u8) {
        let mut replacement = Self::from_mesh(self.0.borrow_owner().clone(), method);
        replacement.2 = self.2;
        *self = replacement;
    }
    pub fn reset(&mut self) {
        let n = self.0.borrow_dependent().nodes()[0];
        self.2 = Camera::new((Vec3::from(n.min) + Vec3::from(n.max)) * 0.5);
    }
    pub fn offsets(&self) -> Vec<f32> {
        [self.2.center, self.2.pivot, self.2.local]
            .into_iter()
            .flat_map(|v| v.to_array())
            .collect()
    }
    pub fn restore(&mut self, pose: &[f32], v: &[f32]) {
        self.orbit(pose);
        self.2.center = Vec3::from_slice(v);
        self.2.pivot = Vec3::from_slice(&v[3..]);
        self.2.local = Vec3::from_slice(&v[6..]);
    }
    pub fn pick(&mut self, x: f32, y: f32, zoom: f32) {
        let c = &mut self.2;
        let mut ray = c.ray(x / (0.39 * zoom), y / (0.39 * zoom));
        self.0.borrow_dependent().intersect(&mut ray);
        let depth = if ray.hit.t < FAR {
            ray.hit.t
        } else {
            let z = (c.rot.conjugate() * (c.pivot - c.center)).z;
            (z - 4.) / (c.rot.conjugate() * Vec3::from(ray.direction)).z
        };
        let local = c.rot.conjugate()
            * (Vec3::from(ray.origin) - c.center + Vec3::from(ray.direction) * depth);
        c.pick(c.rot, local);
    }
    pub fn orbit(&mut self, pose: &[f32]) {
        let q = glam::Quat::from_slice(pose);
        self.2.rot = q;
        self.2.perspective = pose[4] != 0.;
        self.2.orbit(q);
    }
    pub fn pan(&mut self, x: f32, y: f32) {
        let delta = self.2.rot * Vec3::new(x, y, 0.);
        self.2.center -= delta;
        self.2.pivot -= delta;
    }
    pub fn nodes(&self) -> usize {
        self.0.borrow_dependent().nodes().len() - 1
    }
    // Return face, deepest level, triangle tests and one projected box per visit.
    pub fn probe(&self, x: f32, y: f32, zoom: f32) -> Vec<f32> {
        let mut ray = self.2.ray(x / (0.39 * zoom), y / (0.39 * zoom));
        let tree = self.0.borrow_dependent();
        let mut data = vec![-1., 0f32, 0.];
        tree.intersect_with_visit(&mut ray, |i| {
            let n = tree.nodes()[i];
            data[1] = data[1].max(self.1[i] as f32);
            data[2] += n.tri_count as f32;
            for mask in 0usize..8 {
                let p = Vec3::from_array(std::array::from_fn(|k| {
                    if mask & (1 << k) == 0 {
                        n.min[k]
                    } else {
                        n.max[k]
                    }
                }));
                let v = self.2.project(p) * (0.39 * zoom);
                data.extend([v.x, v.y]);
            }
        });
        if ray.hit.t < FAR {
            data[0] = ray.hit.prim as f32
        }
        data
    }
    pub fn render(&self, w: u32, zoom: f32, depth: i32, mode: u8) -> Vec<u8> {
        let w = w.clamp(100, 1800);
        let h = w * 2 / 3;
        let tree = self.0.borrow_dependent();
        let mesh = self.0.borrow_owner();
        let mut frame = Framebuffer::new(w, h);
        let rot = self.2.rot;
        let light = rot * Vec3::new(-0.55, 0.72, 0.55).normalize();
        let scale = h as f32 * 0.39 * zoom;
        for (i, pixel) in frame.pixels_mut().chunks_exact_mut(4).enumerate() {
            let x = (i as u32 % w) as f32 + 0.5 - w as f32 * 0.5;
            let y = (i as u32 / w) as f32 + 0.5 - h as f32 * 0.5;
            let mut ray = self.2.ray(x / scale, y / scale);
            let eye = -Vec3::from(ray.direction);
            let mut deepest = 0;
            let cost = tree.intersect_with_visit(&mut ray, |j| deepest = deepest.max(self.1[j]));
            let rgb = if mode != 0 {
                let t = (if mode == 1 {
                    deepest as f32 / 24.
                } else {
                    cost as f32 / 85.
                })
                .clamp(0., 1.);
                let palette = [
                    Vec3::new(12., 19., 32.),
                    Vec3::new(49., 71., 164.),
                    Vec3::new(11., 204., 182.),
                    Vec3::new(255., 216., 94.),
                    Vec3::new(255., 75., 66.),
                ];
                let k = ((t * 4.) as usize).min(3);
                palette[k].lerp(palette[k + 1], t * 4. - k as f32)
            } else if ray.hit.t < FAR {
                let [a, b, c] = mesh[ray.hit.prim as usize].map(Vec3::from);
                let mut normal = (b - a).cross(c - a).normalize_or_zero();
                if normal.dot(eye) < 0. {
                    normal = -normal
                }
                let diffuse = normal.dot(light).max(0.);
                let specular = normal.dot((eye + light).normalize()).max(0.).powi(22);
                let rim = (1. - normal.dot(eye)).powi(3);
                Vec3::new(25., 52., 83.)
                    + Vec3::new(42., 165., 149.) * diffuse
                    + Vec3::splat(135. * specular)
                    + Vec3::new(48., 110., 138.) * rim
            } else {
                let grid = if (x + 0.5).rem_euclid(w as f32 / 24.) < 1.
                    || (y + 0.5).rem_euclid(w as f32 / 24.) < 1.
                {
                    5.
                } else {
                    0.
                };
                Vec3::new(12., 20., 32.)
                    + Vec3::splat(grid + 8. * (1. - (x * x + y * y) / (scale * scale * 2.)).max(0.))
            };
            pixel.copy_from_slice(&[rgb.x as u8, rgb.y as u8, rgb.z as u8, 255]);
        }
        if depth >= 0 {
            let mut ctx = GfxCtx::new(&mut frame);
            ctx.set_line_width(w as f64 / 950.);
            ctx.set_stroke_color(Color::rgba(1., 0.72, 0.31, 0.68));
            let mut stack = vec![(0, 0)];
            while let Some((i, d)) = stack.pop() {
                let n = tree.nodes()[i];
                if d < depth.min(9) && !n.is_leaf() {
                    let j = n.left_first as usize;
                    stack.extend([(j, d + 1), (j + 1, d + 1)]);
                    continue;
                }
                let project = |mask: usize| {
                    let p = Vec3::from_array(std::array::from_fn(|k| {
                        if mask & (1 << k) == 0 {
                            n.min[k]
                        } else {
                            n.max[k]
                        }
                    }));
                    let v = self.2.project(p) * scale;
                    ((v.x + w as f32 * 0.5) as f64, (v.y + h as f32 * 0.5) as f64)
                };
                ctx.begin_path();
                for corner in 0..8 {
                    for bit in [1, 2, 4] {
                        if corner & bit == 0 {
                            let (x, y) = project(corner);
                            let (u, v) = project(corner | bit);
                            ctx.move_to(x, y);
                            ctx.line_to(u, v);
                        }
                    }
                }
                ctx.stroke();
            }
        }
        frame.pixels_flipped()
    }
}

#[cfg(target_arch = "wasm32")]
mod spheres;

#[cfg(test)]
#[test]
fn bonsai_levels_follow_links_even_when_children_precede_parents() {
    let viewer = Viewer::from_mesh(minimal::triangles(), 5);
    let tree = viewer.0.borrow_dependent();
    let nodes = tree.nodes();
    assert!(nodes
        .iter()
        .enumerate()
        .any(|(i, n)| i > 1 && !n.is_leaf() && (n.left_first as usize) < i));
    for i in tree.collect_nodes(0) {
        let n = nodes[i as usize];
        if !n.is_leaf() {
            for child in [n.left_first, n.left_first + 1] {
                assert_eq!(viewer.1[child as usize], viewer.1[i as usize] + 1);
            }
        }
    }
}

#[wasm_bindgen]
pub struct Batch {
    gpu: tinybvh_rust::GpuBvh,
    rays: Vec<Ray>,
}
#[wasm_bindgen]
impl Viewer {
    pub fn amd_nodes(&self) -> Vec<u32> {
        let hardware = tinybvh_rust::Amd4Bvh::build_hq(self.0.borrow_owner(), 1);
        hardware.blocks().as_flattened().to_vec()
    }
    pub fn batch(&self) -> Batch {
        let mut random = minimal::stream();
        // Continue the exact input stream after the 12 draws per triangle.
        for _ in 0..8192 * 12 {
            random();
        }
        let rays = (0..1024)
            .map(|_| Ray::new([0.5, 0.5, -1.], [0.1, random() - 0.5, 2.], FAR))
            .collect();
        Batch {
            gpu: tinybvh_rust::GpuBvh::from_bvh(self.0.borrow_dependent()),
            rays,
        }
    }
}
fn ray_words(r: Ray) -> [u32; 16] {
    let mut data = [0; 16];
    for (v, offset) in [(r.origin, 0), (r.direction, 4), (r.reciprocal(), 8)] {
        data[offset..offset + 3].copy_from_slice(&v.map(f32::to_bits));
    }
    data[3] = r.mask as u32;
    data[12..].copy_from_slice(&[
        r.hit.t.to_bits(),
        r.hit.u.to_bits(),
        r.hit.v.to_bits(),
        r.hit.prim,
    ]);
    data
}
#[wasm_bindgen]
impl Batch {
    pub fn nodes(&self) -> Vec<u8> {
        self.gpu.node_bytes()
    }
    pub fn vertices(&self) -> Vec<u8> {
        self.gpu.vertex_bytes()
    }
    pub fn input(&self) -> Vec<u32> {
        self.rays.iter().copied().flat_map(ray_words).collect()
    }
    pub fn reference(&self) -> Vec<u32> {
        self.rays
            .iter()
            .copied()
            .flat_map(|mut r| {
                self.gpu.intersect(&mut r);
                ray_words(r)
            })
            .collect()
    }
}

mod renderer;
#[wasm_bindgen]
pub fn ascii_frame(stats: &mut [u32]) -> String {
    let (text, nodes) = renderer::render();
    stats[0] = nodes;
    text
}
