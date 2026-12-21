//! Static triangle OBJ path used by tiny_bvh_gltf.cpp. Its default material
//! is opaque white and missing vertex normals use the geometric normal.
#[path = "../../demo/scene/src/math.rs"]
#[allow(dead_code)]
mod math;
use math::*;
use std::{
    f32::consts::{FRAC_1_PI, PI, TAU},
    fmt::Write,
    fs,
    io::{self, ErrorKind},
    path::Path,
};
use tinybvh_rust::{Bvh, Ray, Triangle, FAR};

pub const WIDTH: usize = 1600;
pub const HEIGHT: usize = 800;

fn invalid() -> io::Error {
    io::Error::from(ErrorKind::InvalidData)
}

fn float(b: &[u8]) -> f32 {
    f32::from_le_bytes(b.try_into().unwrap())
}

/// The upstream OBJ isn't distributed. Translate Suzanne into the initial
/// camera frustum before the example's half-turn around the Y axis.
pub fn fixture(bin: &[u8]) -> io::Result<String> {
    let (header, payload) = bin.split_at_checked(4).ok_or_else(invalid)?;
    let count = u32::from_le_bytes(header.try_into().unwrap()) as usize;
    if payload.len() / 48 != count || !payload.len().is_multiple_of(48) {
        return Err(invalid());
    }
    let mut obj = String::from("# Suzanne from TinyBVH suzanne.bin\n");
    for v in payload.as_chunks::<16>().0 {
        let x = float(&v[..4]);
        let y = float(&v[4..8]) + 13.;
        let z = float(&v[8..12]) + 4.;
        writeln!(obj, "v {x:.5} {y:.5} {z:.5}").unwrap();
    }
    for i in 0..count {
        writeln!(obj, "f {} {} {}", i * 3 + 1, i * 3 + 2, i * 3 + 3).unwrap();
    }
    Ok(obj)
}

pub struct Mesh {
    pub positions: Vec<Triangle>,
    pub normals: Vec<V>,
}
impl Mesh {
    // Accept triangulated, position-only faces. Reject unsupported records
    // rather than silently dropping authored materials or vertex normals.
    pub fn parse(obj: &str) -> io::Result<Self> {
        let mut points = Vec::<V>::new();
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        for line in obj.lines() {
            let mut fields = line.split('#').next().unwrap().split_whitespace();
            match fields.next() {
                None | Some("g" | "o" | "s") => continue,
                Some("v") => {
                    let mut p = [0f32; 3];
                    for x in &mut p {
                        *x = fields
                            .next()
                            .ok_or_else(invalid)?
                            .parse()
                            .map_err(|_| invalid())?;
                        if !x.is_finite() {
                            return Err(invalid());
                        }
                    }
                    // ts_transform_point adds the zero translation even for identity.
                    points.push(add(p, [0.; 3]));
                }
                Some("f") => {
                    let mut t = [[0.; 3]; 3];
                    for v in &mut t {
                        let id: usize = fields
                            .next()
                            .ok_or_else(invalid)?
                            .parse()
                            .map_err(|_| invalid())?;
                        *v = *points
                            .get(id.checked_sub(1).ok_or_else(invalid)?)
                            .ok_or_else(invalid)?;
                    }
                    normals.push(norm(cross(sub(t[1], t[0]), sub(t[2], t[0]))));
                    positions.push(t);
                }
                _ => {
                    return Err(io::Error::new(
                        ErrorKind::Unsupported,
                        "expected position-only triangle OBJ",
                    ))
                }
            }
            if fields.next().is_some() {
                return Err(invalid());
            }
        }
        if positions.is_empty() {
            return Err(invalid());
        }
        Ok(Self { positions, normals })
    }
}

pub fn world() -> Matrix {
    let (s, c) = PI.sin_cos();
    [c, 0., s, 0., 0., 1., 0., 0., -s, 0., c, 0., 0., 0., 0., 1.]
}

pub struct Camera {
    pub eye: V,
    pub view: V,
    pub p1: V,
    pub p2: V,
    pub p3: V,
}
impl Default for Camera {
    fn default() -> Self {
        Self::new([-15.24, 21.5, 2.54], norm([0.826, -0.438, -0.356]))
    }
}
impl Camera {
    fn new(eye: V, view: V) -> Self {
        let right = norm(cross([0., 1., 0.], view));
        let up = mul(cross(view, right), 0.8);
        let c = add(eye, mul(view, 1.2));
        Self {
            eye,
            view,
            p1: add(sub(c, right), up),
            p2: add(add(c, right), up),
            p3: sub(sub(c, right), up),
        }
    }
    pub fn load(bytes: &[u8]) -> io::Result<Self> {
        if bytes.len() != 24 {
            return Err(invalid());
        }
        let v = |i: usize| std::array::from_fn(|k| float(&bytes[i + k * 4..i + k * 4 + 4]));
        Ok(Self::new(v(0), v(12)))
    }
    pub fn to_bytes(&self) -> [u8; 24] {
        let mut bytes = [0; 24];
        for (slot, f) in bytes
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(self.eye.into_iter().chain(self.view))
        {
            slot.copy_from_slice(&f.to_le_bytes());
        }
        bytes
    }
    pub fn ray(&self, x: usize, y: usize, sample: usize) -> Ray {
        let u = x as f32 / WIDTH as f32 + (sample & 1) as f32 * (0.5 / WIDTH as f32);
        let v = y as f32 / HEIGHT as f32 + (sample >> 1) as f32 * (0.5 / HEIGHT as f32);
        let p = add(
            add(self.p1, mul(sub(self.p2, self.p1), u)),
            mul(sub(self.p3, self.p1), v),
        );
        Ray::new(self.eye, norm(sub(p, self.eye)), FAR)
    }
}

/// TinyScene's .jpeg.bin cache stores RGB floats before the sky scale.
pub struct Sky {
    width: usize,
    height: usize,
    pixels: Vec<V>,
}
impl Sky {
    pub fn load(path: &Path) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        let (header, data) = bytes.split_at_checked(8).ok_or_else(invalid)?;
        let width = u32::from_le_bytes(header[..4].try_into().unwrap()) as usize;
        let height = u32::from_le_bytes(header[4..].try_into().unwrap()) as usize;
        if width.checked_mul(height).and_then(|n| n.checked_mul(12)) != Some(data.len())
            || data.is_empty()
        {
            return Err(invalid());
        }
        let pixels = data
            .as_chunks::<12>()
            .0
            .iter()
            .map(|b| {
                std::array::from_fn(|i| {
                    let x = float(&b[8 - i * 4..12 - i * 4]);
                    x * x * 1.2
                })
            })
            .collect();
        Ok(Self {
            width,
            height,
            pixels,
        })
    }
    fn sample(&self, [x, y, z]: V) -> V {
        let p = z.atan2(x);
        let u = (self.width as f32 * (p + if p < 0. { TAU } else { 0. }) * (FRAC_1_PI * 0.5) - 0.5)
            as usize;
        let v = (self.height as f32 * y.acos() * FRAC_1_PI - 0.5) as usize;
        self.pixels[(u + v * self.width).min(self.pixels.len() - 1)]
    }
}

pub struct Renderer<'a> {
    pub mesh: &'a Mesh,
    pub tlas: &'a Bvh<'a>,
    pub sky: Option<&'a Sky>,
}
impl Renderer<'_> {
    pub fn shading(&self, r: &Ray) -> (V, V) {
        let h = r.hit;
        let face = self.mesh.normals[h.prim as usize];
        let mut n = norm(transform(world(), face));
        if dot(n, r.direction) > 0. {
            n = mul(n, -1.);
        }
        let interpolated = add(
            add(mul(face, h.u), mul(face, h.v)),
            mul(face, 1. - h.u - h.v),
        );
        let mut smooth = norm(transform(world(), interpolated));
        if dot(smooth, n) < 0. {
            smooth = mul(smooth, -1.);
        }
        (n, smooth)
    }
    pub fn trace(&self, mut r: Ray) -> V {
        let sky = |d| self.sky.map_or([0.; 3], |s| s.sample(d));
        self.tlas.intersect(&mut r);
        if r.hit.t >= 10000. {
            return sky(r.direction);
        }
        let (_, n) = self.shading(&r);
        let reflection = sub(r.direction, mul(n, 2. * dot(n, r.direction)));
        let direct = (0.2 * dot(n, norm([2., 4., 5.]))).max(0.);
        add(mul(sky(reflection), 0.8), [direct; 3])
    }
    fn pixel(&self, camera: &Camera, x: usize, y: usize) -> u32 {
        let sample = |i| self.trace(camera.ray(x, y, i));
        let e = mul(
            add(add(add(sample(0), sample(1)), sample(2)), sample(3)),
            0.25,
        );
        let [r, g, b] = e.map(|c| (c.min(1.).sqrt() * 255.) as u32);
        r + (g << 8) + (b << 16)
    }
    pub fn render(&self, camera: &Camera) -> Vec<u32> {
        let mut pixels = vec![0; WIDTH * HEIGHT];
        let workers = std::thread::available_parallelism().map_or(1, usize::from);
        let rows = HEIGHT.div_ceil(workers);
        std::thread::scope(|scope| {
            for (i, band) in pixels.chunks_mut(rows * WIDTH).enumerate() {
                scope.spawn(move || {
                    for (j, pixel) in band.iter_mut().enumerate() {
                        *pixel = self.pixel(camera, j % WIDTH, i * rows + j / WIDTH);
                    }
                });
            }
        });
        pixels
    }
}
