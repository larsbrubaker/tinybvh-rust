// wavefront2.cl Generate and Extend. O.w and hit.w carry integers whose
// bit patterns must survive a trip through subnormal and NaN float ranges.
use tinybvh_rust::{Bvh, Ray, FAR};

#[path = "normalize.rs"]
pub mod normalize;
#[path = "state.rs"]
pub(super) mod state;

pub type PathState = [u32; 16];

pub(super) fn wang(mut seed: u32) -> u32 {
    seed = (seed ^ 61) ^ (seed >> 16);
    seed = seed.wrapping_mul(9);
    seed ^= seed >> 4;
    seed = seed.wrapping_mul(0x27d4eb2d);
    seed ^= seed >> 15;
    seed
}

pub(super) fn sample(seed: &mut u32) -> f32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 17;
    *seed ^= *seed << 5;
    *seed as f32 * (1. / 4294967296.)
}

pub struct Camera {
    pub eye: [f32; 3],
    pub dir: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
}

impl Camera {
    pub fn generate(&self, width: u32, height: u32, spp: u32) -> Vec<PathState> {
        self.generate_observed(width, height, spp, |_, _| {})
    }
    pub fn generate_observed(
        &self,
        width: u32,
        height: u32,
        spp: u32,
        mut observe: impl FnMut([f32; 3], f32),
    ) -> Vec<PathState> {
        let count = width.checked_mul(height).unwrap();
        assert!(count <= 1 << 24 && spp > 0);
        let corner = |x: f32, y: f32| -> [f32; 3] {
            std::array::from_fn(|k| {
                self.eye[k] + 1.2 * self.dir[k] + x * self.right[k] + y * self.up[k]
            })
        };
        let a = corner(-1., 1.);
        let b = corner(1., 1.);
        let c = corner(-1., -1.);
        (0..count)
            .map(|i| {
                let mut seed = i.wrapping_mul(13131).wrapping_add(spp.wrapping_mul(19191));
                seed = wang(seed);
                let u = ((i % width) as f32 + sample(&mut seed)) / width as f32;
                let v = ((i / width) as f32 + sample(&mut seed)) / height as f32;
                let d: [f32; 3] = std::array::from_fn(|k| {
                    a[k] + u * (b[k] - a[k]) + v * (c[k] - a[k]) - self.eye[k]
                });
                let norm2 = d[2].mul_add(d[2], d[1].mul_add(d[1], d[0] * d[0]));
                observe(d, norm2);
                let inv = normalize::inverse_length(norm2);
                let mut path = [0u32; 16];
                path[..4].fill(1f32.to_bits());
                path[4..7].copy_from_slice(&self.eye.map(f32::to_bits));
                path[7] = state::initial_state(i);
                path[8..11].copy_from_slice(&d.map(|v| (v * inv).to_bits()));
                path[11] = FAR.to_bits();
                path[12] = FAR.to_bits();
                path
            })
            .collect()
    }
}

pub fn extend(tree: &Bvh<'_>, paths: &mut [PathState], threads: usize) {
    let mut rays: Vec<_> = paths
        .iter()
        .map(|p| {
            let v = |base: usize| std::array::from_fn(|k| f32::from_bits(p[base + k]));
            Ray::new(v(4), v(8), FAR)
        })
        .collect();
    tree.intersect_batch(&mut rays, threads);
    for (p, r) in paths.iter_mut().zip(rays) {
        let h = r.hit;
        p[12..].copy_from_slice(&[
            h.t.to_bits(),
            h.u.to_bits(),
            h.v.to_bits(),
            h.packed_prim(8),
        ]);
    }
}
