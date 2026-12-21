// hairviewer.cl SetRenderData, traverse_hair_bvh and Render.
use super::scene::Hair;
use std::array::from_fn;
use tinybvh_rust::{Vec3, FAR};
#[path = "rocap.rs"]
mod rocap;
use rocap::Segment;

#[path = "../gpu2/interpolate.rs"]
mod model;

// native_recip on Apple M5. Scale the normalized result by the inverse
// exponent, restoring the sign separately. The table covers normal inputs
// with normal reciprocals, including all nonzero camera components.
pub fn reciprocal(x: f32) -> f32 {
    let bits = x.to_bits();
    let exponent = (bits >> 23) & 255;
    if exponent == 0 || exponent >= 253 {
        return x.recip();
    }
    let normalized = model::interpolate::<13>(
        include_bytes!("m5-recip.bin"),
        1024 * 32,
        super::scene::indices::reciprocal_interval(bits),
    );
    let scaled = normalized + ((127 - exponent as i32) << 23);
    f32::from_bits((scaled as u32) | (bits & 0x80000000))
}

pub type Record = [u32; 12];
struct Renderer<'a> {
    scene: &'a Hair,
    curves: Vec<Vec<Segment>>,
}
impl Renderer<'_> {
    fn pixel(&self, eye: Vec3, d: Vec3) -> Record {
        let inv = d.map(reciprocal);
        let offset: Vec3 = from_fn(|k| eye[k] * -inv[k]);
        let slab = |lo: Vec3, hi: Vec3, limit: f32| {
            let mut near = 0f32;
            let mut far = limit;
            for k in 0..3 {
                let a = lo[k].mul_add(inv[k], offset[k]);
                let b = hi[k].mul_add(inv[k], offset[k]);
                near = near.max(a.min(b));
                far = far.min(a.max(b));
            }
            (near <= far).then_some(near)
        };
        let mut stack = [0; 32];
        let (mut sp, mut node, mut steps) = (0, 0u32, 0);
        let (mut t, mut u, mut seg, mut id) = (FAR, 0., 0, u32::MAX);
        loop {
            steps += 1;
            if node & 0x80000000 != 0 {
                let first = (node & 0xffffff) as usize;
                let count = ((node >> 24) & 127) as usize;
                for &i in &self.scene.indices[first..first + count] {
                    for (j, curve) in self.curves[i as usize].iter().enumerate() {
                        if let Some((distance, param)) = curve.trace(eye, d, t) {
                            (t, u, seg, id) = (distance, param, j as u32, i);
                        }
                    }
                }
            } else {
                let n = self.scene.nodes[node as usize];
                let a = slab(n.lmin, n.lmax, t);
                let b = slab(n.rmin, n.rmax, t);
                match (a, b) {
                    (Some(l), Some(r)) => {
                        (node, stack[sp]) = if r < l {
                            (n.right, n.left)
                        } else {
                            (n.left, n.right)
                        };
                        sp += 1;
                        continue;
                    }
                    (Some(_), None) => {
                        node = n.left;
                        continue;
                    }
                    (None, Some(_)) => {
                        node = n.right;
                        continue;
                    }
                    _ => {}
                }
            }
            if sp == 0 {
                break;
            }
            sp -= 1;
            node = stack[sp];
        }
        let mut normal = [0.; 3];
        let mut color = 0;
        if t < FAR {
            let p = from_fn(|k| eye[k] + t * d[k]);
            normal = self.curves[id as usize][seg as usize].normal(p, u);
            for v in normal {
                color = (color << 8) + (((v + 1.) * 0.5).sqrt().min(1.) * 255.) as u32;
            }
        }
        let mut out = [0; 12];
        out[..6].copy_from_slice(&[color, steps, t.to_bits(), u.to_bits(), seg, id]);
        out[6..9].copy_from_slice(&d.map(f32::to_bits));
        out[9..].copy_from_slice(&normal.map(f32::to_bits));
        out
    }
}

#[cfg(target_arch = "wasm32")]
pub fn curve_words(curve: [[f32; 4]; 4]) -> [f32; 24] {
    Segment::new(curve).words()
}

#[cfg(not(target_arch = "wasm32"))]
pub fn render(scene: &Hair, width: usize, height: usize, threads: usize) -> Vec<Record> {
    view(scene, width, height, threads, super::scene::camera(), None)
}

pub fn view(
    scene: &Hair,
    width: usize,
    height: usize,
    threads: usize,
    camera: [Vec3; 4],
    ortho: Option<Vec3>,
) -> Vec<Record> {
    let renderer = Renderer {
        scene,
        curves: (0..scene.strands.len())
            .map(|i| scene.segments(i).map(Segment::new).collect())
            .collect(),
    };
    let [eye, a, b, c] = camera;
    let mut records = vec![[0; 12]; width * height];
    let workers = if threads == 0 {
        std::thread::available_parallelism().map_or(1, usize::from)
    } else {
        threads
    };
    let draw = |first: usize, chunk: &mut [Record]| {
        for (j, out) in chunk.iter_mut().enumerate() {
            let i = first + j;
            let u = (i % width) as f32 / width as f32;
            let v = (i / width) as f32 / height as f32;
            let p: Vec3 = from_fn(|k| a[k] + u * (b[k] - a[k]) + v * (c[k] - a[k]));
            *out = match ortho {
                Some(d) => renderer.pixel(p, d),
                None => renderer.pixel(eye, rocap::unit(from_fn(|k| p[k] - eye[k]))),
            };
        }
    };
    if workers == 1 {
        draw(0, &mut records);
    } else {
        let size = records.len().div_ceil(workers * 16).max(1);
        let next = std::sync::Mutex::new(records.chunks_mut(size).enumerate());
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    let item = next.lock().unwrap().next();
                    let Some((i, chunk)) = item else {
                        break;
                    };
                    draw(i * size, chunk);
                });
            }
        });
    }
    records
}
