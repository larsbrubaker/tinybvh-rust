// Native wavefront2.cl for the dragon grid. Each worker owns whole paths,
// including their shadow contributions. No shared accumulator writes.
use super::path::{normalize::inverse_length, sample, wang, Camera, PathState};
use std::{
    array::from_fn,
    f32::consts::{FRAC_1_PI, TAU},
};
use tinybvh_rust::{Bvh, Ray, FAR};

type V = [f32; 3];
const LIGHT: V = [25., 25., 22.];
const EPS: f32 = 0.0001;
const ANGLES: &[u8; 2048] = include_bytes!("m5-angles.bin");

fn dot(a: V, b: V) -> f32 {
    a[2].mul_add(b[2], a[1].mul_add(b[1], a[0] * b[0]))
}
fn unit(a: V) -> V {
    let s = inverse_length(dot(a, a));
    a.map(|v| v * s)
}
fn offset(a: V, t: f32, b: V) -> V {
    from_fn(|i| a[i] + t * b[i])
}
fn light_pdf(dist: f32, d: V) -> f32 {
    (45. * (dist * dist).recip() * d[1].abs()).min(TAU).recip()
}

fn read(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
fn face(t: &[u8]) -> V {
    let vertex = |i: usize| -> V { from_fn(|k| f32::from_bits(read(t, i * 16 + 4 * k)) + 0.) };
    let v = vertex(0);
    let a = offset(vertex(1), -1., v);
    let b = offset(vertex(2), -1., v);
    // All instances share the same uniform scale.
    unit(from_fn(|i| {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        a[j].mul_add(b[k], -(a[k] * b[j])) * super::scene::SCALE
    }))
}

pub struct Render<'a> {
    pub mesh: &'a [u8],
    pub noise: &'a [u8],
    pub width: u32,
    pub height: u32,
}

impl Render<'_> {
    fn samples(&self, state: u32, spp: u32) -> ([f32; 4], [f32; 2]) {
        if state & 0xf0 == 0 && spp <= 4 {
            let id = state >> 8;
            // The original indexes both coordinates using height.
            let x = (id % self.height) & 127;
            let y = (id / self.height) & 127;
            let at = (((spp - 1) << 15) + (y << 7) + x) as usize * 4;
            let a = read(self.noise, at);
            let b = read(self.noise, at + 65536);
            let r = [a >> 16, (a >> 8) & 255, b >> 16, (b >> 8) & 255].map(|v| v as f32 * 0.00392);
            let j = (b >> 16) as usize * 8;
            (r, from_fn(|k| f32::from_bits(read(ANGLES, j + 4 * k))))
        } else {
            let mut seed = wang(state.wrapping_add(spp.wrapping_mul(17117)));
            let r = from_fn(|_| sample(&mut seed));
            let (s, c) = (2. * TAU * r[2]).sin_cos();
            (r, [c, s])
        }
    }

    fn trace(&self, tree: &Bvh<'_>, p: &PathState, spp: u32, sum: &mut [f32; 4]) {
        let vec = |base: usize| -> V { from_fn(|i| f32::from_bits(p[base + i])) };
        let (mut o, mut d, mut throughput) = (vec(4), vec(8), vec(0));
        let mut flags = p[7] & 15;
        let mut pdf = f32::from_bits(p[3]);
        let mut shadows = [None; 3];
        for (depth, shadow) in shadows.iter_mut().enumerate() {
            let mut ray = Ray::new(o, d, FAR);
            tree.intersect(&mut ray);
            let hit = ray.hit;
            if hit.t == FAR {
                for i in 0..3 {
                    sum[i] += throughput[i] * [0.7, 0.7, 1.2][i];
                }
                sum[3] += 1.;
                break;
            }
            let packed = hit.packed_prim(8);
            let inst = packed >> 24;
            let tri = &self.mesh[4 + 48 * (packed & 0xffffff) as usize..];
            let data = read(tri, 12);
            let mut material = data >> 24;
            if material == 1 {
                let w = if flags & 1 != 0 {
                    1.
                } else {
                    (light_pdf(FAR, d) + pdf).recip()
                };
                for i in 0..3 {
                    sum[i] += throughput[i] * w * LIGHT[i];
                }
                sum[3] += 1.;
                break;
            }
            throughput = throughput.map(|v| v * pdf.recip());
            let point = offset(o, hit.t, d);
            let mut n = face(tri);
            if dot(n, d) > 0. {
                n = n.map(|v| -v);
            }
            let color = match inst {
                0 => [16, 8, 0].map(|s| ((data >> s) & 255) as f32 * 0.00392),
                66 => {
                    material = 2;
                    [1., 1., 0.]
                }
                _ if inst & 1 != 0 => {
                    material = 2;
                    [0.13, 0.13, 0.16]
                }
                _ => [1.; 3],
            };
            if material == 2 {
                d = offset(d, -dot(n, d), n.map(|v| 2. * v));
                throughput = from_fn(|i| throughput[i] * color[i]);
                flags = 1;
                pdf = 1.;
            } else {
                let state = super::path::state::bounce(p[7], depth as u32, flags);
                let ([x, y, _, z], [c, s]) = self.samples(state, spp);
                let brdf = color.map(|v| v * FRAC_1_PI);
                let delta = offset(
                    [-22. + (x * 9. - 4.5), 12., 2. + (y * 5. - 2.5)],
                    -1.,
                    point,
                );
                let dist = dot(delta, delta).sqrt();
                let l = delta.map(|v| v * dist.recip());
                let cosine = dot(n, l);
                if cosine > 0. {
                    let factor = cosine / (light_pdf(dist, l) + cosine * FRAC_1_PI);
                    let contribution: V = from_fn(|i| throughput[i] * LIGHT[i] * brdf[i] * factor);
                    *shadow = Some((
                        Ray::new(offset(point, EPS, l), l, dist - 2. * EPS),
                        contribution,
                    ));
                }
                if flags & 2 != 0 {
                    break;
                }
                let radius = (1. - z * z).sqrt();
                d = unit(offset(n, 1., [c * radius, s * radius, z]));
                let cosine = dot(n, d);
                pdf = cosine * FRAC_1_PI;
                throughput = from_fn(|i| throughput[i] * (cosine * brdf[i]));
                flags = 2;
            }
            o = offset(point, EPS, d);
        }
        // Connect consumes the newest shadow first.
        for (ray, light) in shadows.into_iter().rev().flatten() {
            if !tree.is_occluded(&ray) {
                for i in 0..3 {
                    sum[i] += light[i];
                }
            }
        }
    }

    pub fn accumulate(
        &self,
        tree: &Bvh<'_>,
        camera: &Camera,
        spp: u32,
        sum: &mut [[f32; 4]],
        threads: usize,
    ) {
        let paths = camera.generate(self.width, self.height, spp);
        assert_eq!(sum.len(), paths.len());
        let workers = if threads == 0 {
            std::thread::available_parallelism().map_or(1, usize::from)
        } else {
            threads
        };
        let chunk = sum.len().div_ceil(workers).max(1);
        let render = |pixels: &mut [[f32; 4]], rays: &[PathState]| {
            for (pixel, ray) in pixels.iter_mut().zip(rays) {
                self.trace(tree, ray, spp, pixel);
            }
        };
        if workers == 1 {
            return render(sum, &paths);
        }
        std::thread::scope(|scope| {
            for (pixels, rays) in sum.chunks_mut(chunk).zip(paths.chunks(chunk)) {
                scope.spawn(move || render(pixels, rays));
            }
        });
    }
}
