use super::{
    scene::Camera,
    tile::offset,
    traverse::{Layout, Stats},
};
use tinybvh_rust::{math::*, Ray, Triangle, Vec3, FAR};

fn random(seed: &mut u32) -> f32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 17;
    *seed ^= *seed << 5;
    *seed as f32 * (1. / 4294967296.)
}

#[derive(Clone, Copy)]
pub struct View<'a> {
    pub layout: Layout<'a>,
    pub camera: &'a Camera,
    pub mesh: &'a [Triangle],
    pub reverse: bool,
    pub heat: bool,
}

impl View<'_> {
    fn trace(
        &self,
        mut ray: Ray,
        seed: &mut u32,
        stack: &mut Vec<(u32, f32)>,
        stats: &mut [Stats; 3],
    ) -> u32 {
        let mut leaves = 0;
        // Only the primary leaf count and traversal work affect these two
        // modes. Keep every RNG draw, shadow test and bounce in Trace order.
        for depth in 0..=2 {
            let count = self.layout.query::<false>(
                self.mesh,
                &mut ray,
                &mut stats[usize::from(depth != 0)],
                stack,
            );
            if depth == 0 {
                leaves = count;
            }
            if ray.hit.t == FAR {
                break;
            }
            let p = add(ray.origin, scale(ray.direction, ray.hit.t));
            let [a, b, c] = self.mesh[ray.hit.prim as usize];
            let mut n = normalize(cross(sub(b, a), sub(a, c)));
            if dot(n, ray.direction) > 0. {
                n = n.map(|v| -v);
            }
            let mut draws = [random(seed), random(seed)];
            if self.reverse {
                draws.reverse()
            }
            let light = sub([draws[0] * 30. - 15., 40., draws[1] * 6. - 3.], p);
            let dist = length(light);
            let l = scale(light, 1. / dist);
            if dot(n, l) > 0. {
                let mut shadow = Ray::new(add(p, scale(l, 0.001)), l, dist);
                self.layout
                    .query::<true>(self.mesh, &mut shadow, &mut stats[2], stack);
            }
            if depth == 2 {
                break;
            }
            let mut r: Vec3;
            loop {
                r = std::array::from_fn(|_| random(seed) * 2. - 1.);
                if self.reverse {
                    r.reverse()
                }
                if dot(r, r) <= 1. {
                    break;
                }
            }
            if dot(r, n) >= 0. {
                r = r.map(|v| -v)
            }
            let bounce = normalize(add(n, normalize(r)));
            ray = Ray::new(add(p, scale(bounce, 0.001)), bounce, FAR);
        }
        leaves
    }

    pub fn sample(
        &self,
        tile: usize,
        spp: u32,
        acc: &mut [Vec3; 400],
        stats: &mut [Stats; 3],
    ) -> [u32; 400] {
        self.sample_with(tile, spp, acc, stats, |x, y| self.camera.ray(x, y))
    }

    // The explorer supplies the shared orbit, pan and projection transform.
    pub fn sample_with(
        &self,
        tile: usize,
        spp: u32,
        acc: &mut [Vec3; 400],
        stats: &mut [Stats; 3],
        primary: impl Fn(usize, usize) -> Ray,
    ) -> [u32; 400] {
        let mut seed = (tile as u32 + 17) * 171717 + spp * 1023;
        let mut stack = Vec::with_capacity(64);
        std::array::from_fn(|i| {
            let index = offset(tile, i);
            let ray = primary(index % 400, index / 400);
            let old = *stats;
            let leaves = self.trace(ray, &mut seed, &mut stack, stats);
            let value = if self.heat {
                let work = |field: fn(Stats) -> u64| {
                    stats.iter().copied().map(field).sum::<u64>()
                        - old.into_iter().map(field).sum::<u64>()
                };
                [
                    work(|s| s.nodes) as f32 * (1. / 250.),
                    work(|s| s.triangles) as f32 * (1. / 1000.),
                    work(|s| s.boxes) as f32 * (1. / 2000.),
                ]
            } else {
                scale([0.01, 0.02, 0.04], leaves as f32)
            };
            acc[i] = add(acc[i], value);
            let [r, g, b] =
                scale(acc[i], 1. / spp as f32).map(|v| (v.sqrt() * 255.).min(255.) as u32);
            r << 16 | g << 8 | b
        })
    }
}

#[derive(Clone)]
pub struct Tile {
    pub(super) acc: [Vec3; 400],
    pub(super) colors: [u32; 400],
    pub(super) stats: [Stats; 3],
}
pub fn tiles() -> Vec<Tile> {
    vec![
        Tile {
            acc: [[0.; 3]; 400],
            colors: [0; 400],
            stats: [Stats::default(); 3]
        };
        400
    ]
}
pub fn add_stats(total: &mut [Stats; 3], stats: [Stats; 3]) {
    for (sum, part) in total.iter_mut().zip(stats) {
        sum.rays += part.rays;
        sum.nodes += part.nodes;
        sum.boxes += part.boxes;
        sum.triangles += part.triangles;
    }
}
impl View<'_> {
    pub fn frame(&self, tiles: &mut [Tile], sample: u32, workers: usize) -> (Vec<u32>, [Stats; 3]) {
        let chunk = tiles.len().div_ceil(workers);
        std::thread::scope(|scope| {
            for (group, batch) in tiles.chunks_mut(chunk).enumerate() {
                scope.spawn(move || {
                    for (i, tile) in batch.iter_mut().enumerate() {
                        tile.stats = [Stats::default(); 3];
                        tile.colors =
                            self.sample(group * chunk + i, sample, &mut tile.acc, &mut tile.stats);
                    }
                });
            }
        });
        let mut pixels = vec![0; 400 * 400];
        let mut total = [Stats::default(); 3];
        for (id, tile) in tiles.iter().enumerate() {
            add_stats(&mut total, tile.stats);
            for (i, &color) in tile.colors.iter().enumerate() {
                pixels[offset(id, i)] = color;
            }
        }
        (pixels, total)
    }
}
