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
use tinybvh_rust::{Bvh, Ray, FAR};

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

mod backref;
mod hdr;
mod inflate;
mod jpeg;
mod jpeg_math;
mod material;
mod obj;
mod png;
mod rgbe;
mod texel;
pub mod texture;
pub use obj::Mesh;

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

/// TinyScene's sky cache stores RGB floats before the sky scale.
pub struct Sky {
    width: usize,
    height: usize,
    pub pixels: Vec<V>,
}
impl Sky {
    pub fn load(path: &Path, save: Option<&Path>) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        let (width, height, mut pixels) =
            if bytes.starts_with(b"#?RADIANCE\n") || bytes.starts_with(b"#?RGBE\n") {
                hdr::decode(&bytes)?
            } else if bytes.starts_with(&[0xff, 0xd8]) || bytes.starts_with(b"\x89PNG") {
                let image = texture::decode_image(&bytes)?;
                if image.channels != 3 {
                    return Err(invalid());
                }
                // stbi_loadf uses the float overload of pow. Preserve the
                // square-root rounding before scaling, even without a cache.
                let table: [f32; 256] = std::array::from_fn(|i| (i as f32 / 255.).powf(2.2).sqrt());
                let pixels = image
                    .pixels
                    .into_iter()
                    .map(|[b, g, r, _]| [r, g, b].map(|c| table[c as usize]))
                    .collect::<Vec<_>>();
                (image.width, image.height, pixels)
            } else {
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
                    .map(|b| std::array::from_fn(|i| float(&b[i * 4..i * 4 + 4])))
                    .collect();
                (width, height, pixels)
            };
        if let Some(dest) = save {
            use std::io::Write;
            let mut out = io::BufWriter::new(fs::File::create_new(dest)?);
            out.write_all(&(width as u32).to_le_bytes())?;
            out.write_all(&(height as u32).to_le_bytes())?;
            for value in pixels.as_flattened() {
                out.write_all(&value.to_le_bytes())?;
            }
            out.flush()?;
        }
        for p in &mut pixels {
            let [r, g, b] = *p;
            *p = [b, g, r].map(|x| x * x * 1.2);
        }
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
    pub fn shading(&self, r: &Ray) -> (V, V, V, bool) {
        let h = r.hit;
        let face = &self.mesh.faces[h.prim as usize];
        let [a, b, c] = face.corners;
        let mut n = norm(transform(world(), face.normal));
        if dot(n, r.direction) > 0. {
            n = mul(n, -1.);
        }
        let interpolated = add(add(mul(b, h.u), mul(c, h.v)), mul(a, 1. - h.u - h.v));
        let (color, opaque, interpolated) = if let Some(id) = face.material {
            let [p, q, s] = face.uv;
            let uv = std::array::from_fn(|i| h.u * q[i] + h.v * s[i] + (1. - h.u - h.v) * p[i]);
            self.mesh.materials[id].sample(uv, [face.tangent, face.bitangent, interpolated])
        } else {
            ([1.; 3], true, interpolated)
        };
        let mut smooth = norm(transform(world(), interpolated));
        if dot(smooth, n) < 0. {
            smooth = mul(smooth, -1.);
        }
        (n, smooth, color, opaque)
    }
    pub fn trace(&self, r: &mut Ray) -> V {
        let sky = |d| self.sky.map_or([0.; 3], |s| s.sample(d));
        let mut step = 0;
        let (n, color) = loop {
            self.tlas.intersect(r);
            if r.hit.t >= 10000. {
                return sky(r.direction);
            }
            let (_, normal, albedo, opaque) = self.shading(r);
            if opaque {
                break (normal, albedo);
            }
            let point = add(r.origin, mul(r.direction, r.hit.t));
            r.origin = add(point, mul(r.direction, 0.0001));
            r.hit.t = 1e34;
            step += 1;
            // C++ shades the last sample even if all eight were masked.
            if step == 8 {
                break (normal, albedo);
            }
        };
        let reflection = sub(r.direction, mul(n, 2. * dot(n, r.direction)));
        let direct = (0.2 * dot(n, norm([2., 4., 5.]))).max(0.);
        let light = add(mul(sky(reflection), 0.8), [direct; 3]);
        std::array::from_fn(|i| color[i] * light[i])
    }
    fn pixel(&self, camera: &Camera, x: usize, y: usize) -> u32 {
        let sample = |i| self.trace(&mut camera.ray(x, y, i));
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
