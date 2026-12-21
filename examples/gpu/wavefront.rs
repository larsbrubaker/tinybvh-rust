// wavefront.cl and traverse_bvh2.cl under scalar IEEE arithmetic. Reuse
// GpuBvh's packed buffers. The kernel has different slab and triangle
// comparisons from the host Intersect used for mouse picking.
#[path = "sampling.rs"]
mod sampling;
use super::{Pose, Scene};
use std::{
    array::from_fn,
    f32::consts::{FRAC_1_PI, TAU},
};
use tinybvh_rust::{Vec3, FAR};

fn sub(a: Vec3, b: Vec3) -> Vec3 {
    from_fn(|i| a[i] - b[i])
}
fn mad(a: Vec3, s: f32, b: Vec3) -> Vec3 {
    from_fn(|i| a[i] + s * b[i])
}
fn cross([x, y, z]: Vec3, [u, v, w]: Vec3) -> Vec3 {
    [y * w - z * v, z * u - x * w, x * v - y * u]
}
fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn unit(v: Vec3) -> Vec3 {
    let k = 1. / dot(v, v).sqrt();
    v.map(|x| x * k)
}
fn wang(mut s: u32) -> u32 {
    s = (s ^ 61) ^ (s >> 16);
    s = s.wrapping_mul(9);
    s ^= s >> 4;
    s = s.wrapping_mul(0x27d4eb2d);
    s ^ (s >> 15)
}
fn sample(s: &mut u32) -> f32 {
    *s ^= *s << 13;
    *s ^= *s >> 17;
    *s ^= *s << 5;
    *s as f32 * (1. / 4294967296.)
}

#[derive(Default, Clone, Copy)]
pub struct Record {
    pub path: [u32; 16],
    pub sum: [f32; 4],
}
impl Record {
    pub fn pixel(&self, spp: u32) -> u32 {
        let scale = 1. / spp as f32;
        let [r, g, b, _] = self.sum.map(|x| ((x * scale).sqrt().min(1.) * 255.) as u32);
        (r << 16) + (g << 8) + b
    }
}

impl Scene {
    fn trace(&self, o: Vec3, d: Vec3, limit: f32, shadow: bool) -> [u32; 4] {
        let inv = d.map(|x| 1. / x);
        let offset: Vec3 = from_fn(|i| o[i] * -inv[i]);
        let mut stack = [0; 32];
        let mut len = 0;
        let mut id = 0u32;
        let mut best = limit;
        let mut hit = [limit.to_bits(), 0, 0, 0];
        loop {
            if id & 0x80000000 != 0 {
                let n = ((id >> 24) & 127) as usize;
                let first = (id & 0xffffff) as usize * 3;
                let xyz = |[x, y, z, _]: [f32; 4]| [x, y, z];
                for &[a, b, c] in self.gpu.vertices()[first..first + 3 * n].as_chunks::<3>().0 {
                    let h = cross(d, xyz(c));
                    let f = 1. / dot(xyz(b), h);
                    let s = sub(o, xyz(a));
                    let u = f * dot(s, h);
                    let q = cross(s, xyz(b));
                    let v = f * dot(d, q);
                    if u < 0. || v < 0. || u + v > 1. {
                        continue;
                    }
                    let t = f * dot(xyz(c), q);
                    if t <= 0. || t >= best {
                        continue;
                    }
                    best = t;
                    hit = [t.to_bits(), u.to_bits(), v.to_bits(), a[3].to_bits()];
                    if shadow {
                        return hit;
                    }
                }
            } else {
                let node = &self.gpu.nodes()[id as usize];
                let slab = |lo: Vec3, hi: Vec3| {
                    let mut near = 0f32;
                    let mut far = best;
                    for i in 0..3 {
                        let a = lo[i].mul_add(inv[i], offset[i]);
                        let b = hi[i].mul_add(inv[i], offset[i]);
                        near = near.max(a.min(b));
                        far = far.min(a.max(b));
                    }
                    (near <= far).then_some(near)
                };
                match (slab(node.lmin, node.lmax), slab(node.rmin, node.rmax)) {
                    (Some(a), Some(b)) => {
                        (id, stack[len]) = if b < a {
                            (node.right, node.left)
                        } else {
                            (node.left, node.right)
                        };
                        len += 1;
                        continue;
                    }
                    (Some(_), None) => {
                        id = node.left;
                        continue;
                    }
                    (None, Some(_)) => {
                        id = node.right;
                        continue;
                    }
                    _ => {}
                }
            }
            if len == 0 {
                return hit;
            }
            len -= 1;
            id = stack[len];
        }
    }
    fn noise_pair(&self, at: usize) -> [u32; 2] {
        let v = u32::from_le_bytes(self.noise[at..at + 4].try_into().unwrap());
        [v >> 16, (v >> 8) & 255]
    }
    pub fn render(
        &self,
        id: u32,
        w: u32,
        h: u32,
        pose: Pose,
        mut sum: [f32; 4],
        primary: impl FnOnce(f32, f32) -> tinybvh_rust::Ray,
    ) -> Record {
        let spp = pose.spp;
        let mut seed = wang(id.wrapping_mul(13131).wrapping_add(spp.wrapping_mul(19191)));
        let ray = primary(
            ((id % w) as f32 + sample(&mut seed)) / w as f32,
            ((id / w) as f32 + sample(&mut seed)) / h as f32,
        );
        let mut d = ray.direction;
        let mut o = ray.origin;
        let mut path = [1f32.to_bits(); 16];
        path[4..7].copy_from_slice(&o.map(f32::to_bits));
        path[7] = (id << 8) + 1;
        path[8..11].copy_from_slice(&d.map(f32::to_bits));
        path[11] = FAR.to_bits();

        let mut shadows = [[0.; 3]; 2];
        let mut throughput = 1.;
        let mut pdf = 1.;
        const EPS: f32 = 0.0001;
        const LIGHT: Vec3 = [25., 25., 22.];
        // The source has only white diffuse surfaces and the emitter.
        // PATH_VIA_DIFFUSE suppresses extensions after the second hit.
        for (depth, shadow) in shadows.iter_mut().enumerate() {
            let hit = self.trace(o, d, FAR, false);
            if depth == 0 {
                path[12..].copy_from_slice(&hit);
            }
            let t = f32::from_bits(hit[0]);
            if t == FAR {
                for (value, light) in sum.iter_mut().zip([0.7, 0.7, 1.2]) {
                    *value += throughput * light;
                }
                sum[3] += 1.;
                break;
            }
            let light_pdf =
                |dist: f32, d: Vec3| 1. / TAU.min(45. * (1. / (dist * dist)) * d[1].abs());
            if hit[3] < 2 {
                let mis = if depth == 0 {
                    1.
                } else {
                    1. / (light_pdf(FAR, d) + pdf)
                };
                for (value, light) in sum.iter_mut().zip(LIGHT) {
                    *value += throughput * mis * light;
                }
                sum[3] += 1.;
                break;
            }
            throughput *= 1. / pdf;
            let mut blue = None;
            let [r0, r1, r2, r3] = if depth == 0 && spp <= 4 {
                let (first, second) = sampling::noise_offsets(id, h, spp);
                let [a, b] = self.noise_pair(first);
                let [c, d] = self.noise_pair(second);
                blue = self.blue_angles.get(c as usize);
                [a, b, c, d].map(|x| x as f32 * 0.00392)
            } else {
                let state = (id << 8) + if depth == 0 { 1 } else { 18 };
                let mut s = wang(state.wrapping_add(pose.frame.wrapping_mul(17117)));
                from_fn(|_| sample(&mut s))
            };
            let p = mad(o, t, d);
            let vertex = |i: usize| -> Vec3 {
                let at = hit[3] as usize * 48 + i * 16;
                from_fn(|k| {
                    f32::from_ne_bytes(self.mesh[at + k * 4..at + k * 4 + 4].try_into().unwrap())
                })
            };
            let mut normal = unit(cross(sub(vertex(1), vertex(0)), sub(vertex(2), vertex(0))));
            if dot(normal, d) > 0. {
                normal = normal.map(|x| -x);
            }
            let brdf = (255. * 0.00392) * FRAC_1_PI;
            let l = sub([-22. + (r0 * 9. - 4.5), 12., 2. + (r1 * 5. - 2.5)], p);
            let dist = dot(l, l).sqrt();
            let l = l.map(|x| x * (1. / dist));
            let cosine = dot(normal, l);
            if cosine > 0. {
                let limit = dist - 2. * EPS;
                if self.trace(mad(p, EPS, l), l, limit, true)[0] == limit.to_bits() {
                    let weight = cosine / (light_pdf(dist, l) + cosine * FRAC_1_PI);
                    *shadow = LIGHT.map(|x| throughput * x * brdf * weight);
                }
            }
            if depth == 0 {
                let r = (1. - r3 * r3).sqrt();
                let [cos, sin] = blue.copied().unwrap_or_else(|| super::angles::angle(r2));
                d = unit(mad(normal, 1., [cos * r, sin * r, r3]));
                pdf = dot(normal, d) * FRAC_1_PI;
                throughput *= dot(normal, d) * brdf;
                o = mad(p, EPS, d);
            }
        }
        // Serial Connect consumes the last generated shadow first.
        for s in shadows.into_iter().rev() {
            for k in 0..3 {
                sum[k] += s[k];
            }
        }
        Record { path, sum }
    }
    pub fn frame<'a>(
        &self,
        w: u32,
        h: u32,
        threads: usize,
        inputs: impl IntoIterator<Item = (&'a [u8], f32)>,
        mut observe: impl FnMut(Pose, &[Record]),
    ) -> Vec<Record> {
        let n = w.checked_mul(h).unwrap();
        assert!(n > 0 && n <= 1 << 24);
        let workers = if threads == 0 {
            std::thread::available_parallelism().map_or(1, usize::from)
        } else {
            threads
        };
        let mut pixels = vec![Record::default(); n as usize];
        let chunk = pixels.len().div_ceil(workers);
        let mut pose = Pose::default();
        for (keys, dt) in inputs {
            pose.advance(keys, dt);
            if pose.spp == 1 {
                pixels.fill(Record::default());
            }
            std::thread::scope(|scope| {
                for (j, part) in pixels.chunks_mut(chunk).enumerate() {
                    scope.spawn(move || {
                        for (i, item) in part.iter_mut().enumerate() {
                            *item = self.render(
                                (j * chunk + i) as u32,
                                w,
                                h,
                                pose,
                                item.sum,
                                |u, v| pose.ray(u, v),
                            );
                        }
                    });
                }
            });
            observe(pose, &pixels);
        }
        pixels
    }
}
