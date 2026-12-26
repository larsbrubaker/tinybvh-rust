//! DensityField from tools/bvhopt.cpp. Deposit directly into the padded
//! prefix table, keeping the accumulation order of the separate cell grid.
use tinybvh_rust::{math::*, Triangle, Vec3};
#[path = "grid.rs"]
mod grid;
use grid::offset;
pub struct Density {
    n: usize,
    pub origin: Vec3,
    pub scale: Vec3,
    pub cell_size: Vec3,
    pub diagonal: f32,
    pub table: Vec<f64>,
}

impl Density {
    pub fn build(
        triangles: impl Iterator<Item = Triangle>,
        lo: Vec3,
        hi: Vec3,
        res: u32,
    ) -> Result<Self, &'static str> {
        if res == 0 {
            return Err("density resolution must be positive");
        }
        let n = res as usize;
        let size = n
            .checked_add(1)
            .and_then(|s| s.checked_pow(3))
            .ok_or("density grid too large")?;
        let mut table = Vec::new();
        table
            .try_reserve_exact(size)
            .map_err(|_| "cannot allocate density grid")?;
        table.resize(size, 0.);
        let pad = sub(hi, lo).map(|v| v * 1e-4 + 1e-6);
        let origin = sub(lo, pad);
        let span = sub(add(hi, pad), origin);
        let mut grid = Self {
            n,
            origin,
            scale: span.map(|d| res as f32 / d),
            cell_size: span.map(|d| d / res as f32),
            diagonal: length(span) / res as f32,
            table,
        };
        let [x, y, z] = grid.cell_size;
        let step = max(min(x, min(y, z)), 1e-9);
        for [a, b, c] in triangles {
            let ab = sub(b, a);
            let ac = sub(c, a);
            let area = 0.5 * length(cross(ab, ac));
            if area <= 0. || area.is_nan() {
                continue;
            }
            let extent = max(length(ab), max(length(ac), length(sub(c, b))));
            let k = ((extent / step) as u32).min(63) + 1;
            let share = area as f64 / (k * k) as f64;
            for i in 0..k {
                for j in 0..k {
                    let mut u = (i as f32 + 0.5) / k as f32;
                    let mut v = (j as f32 + 0.5) / k as f32;
                    if u + v > 1. {
                        u = 1. - u;
                        v = 1. - v;
                    }
                    let p = add(add(a, scale_left(u, ab)), scale_left(v, ac));
                    let [x, y, z] = grid.coords(p).map(|v| (v as usize).min(n - 1) + 1);
                    grid.table[offset(x, y, z, n + 1)] += share;
                }
            }
        }
        // Each pass reads the previous entry on its axis. The zero
        // boundary planes are untouched in all three passes.
        let s = n + 1;
        for stride in [1, s, s * s] {
            for z in 1..s {
                for y in 1..s {
                    for x in 1..s {
                        let i = offset(x, y, z, s);
                        grid.table[i] += grid.table[i - stride];
                    }
                }
            }
        }
        Ok(grid)
    }
    fn coords(&self, p: Vec3) -> Vec3 {
        mul(sub(p, self.origin), self.scale)
    }
    pub fn sample(&self, x: f64, y: f64, z: f64) -> f64 {
        let axis = |v: f64| {
            let q = v.clamp(0., self.n as f64);
            let i = q as usize;
            (i, (i + 1).min(self.n), q - i as f64)
        };
        let (x0, x1, fx) = axis(x);
        let (y0, y1, fy) = axis(y);
        let (z0, z1, fz) = axis(z);
        let at = |x, y, z| self.table[offset(x, y, z, self.n + 1)];
        let row = |y, z| at(x0, y, z) * (1. - fx) + at(x1, y, z) * fx;
        let plane = |z| row(y0, z) * (1. - fy) + row(y1, z) * fy;
        plane(z0) * (1. - fz) + plane(z1) * fz
    }
    pub fn inside(&self, lo: Vec3, hi: Vec3) -> f32 {
        let [x, y, z] = self.coords(lo).map(f64::from);
        let [a, b, c] = self.coords(hi).map(f64::from);
        let v = self.sample(a, b, c)
            - self.sample(x, b, c)
            - self.sample(a, y, c)
            - self.sample(a, b, z)
            + self.sample(x, y, c)
            + self.sample(x, b, z)
            + self.sample(a, y, z)
            - self.sample(x, y, z);
        max(0., v) as f32
    }
}
pub fn bounds(triangles: impl Iterator<Item = Triangle>) -> (Vec3, Vec3) {
    triangles.flatten().fold(
        ([tinybvh_rust::FAR; 3], [-tinybvh_rust::FAR; 3]),
        |(lo, hi), p| (min_components(lo, p), max_components(hi, p)),
    )
}
