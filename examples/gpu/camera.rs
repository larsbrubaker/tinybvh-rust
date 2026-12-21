// Shared UpdateCamera and Tick counters in the Sponza wavefront examples.
use std::array::from_fn;
use tinybvh_rust::{Ray, Vec3, FAR};
#[derive(Clone, Copy)]
pub struct Pose {
    pub eye: Vec3,
    view: Vec3,
    pub corners: [Vec3; 3],
    pub frame: u32,
    pub spp: u32,
}
impl Default for Pose {
    fn default() -> Self {
        Self {
            eye: [0., 30., 0.],
            view: [-1., 0., 0.],
            corners: [[0.; 3]; 3],
            frame: 0,
            spp: 0,
        }
    }
}
fn normalize(v: Vec3) -> Vec3 {
    let mut ray = Ray::new([0.; 3], v, FAR);
    ray.normalize();
    ray.direction
}
fn cross([x, y, z]: Vec3, [a, b, c]: Vec3) -> Vec3 {
    [y * c - z * b, z * a - x * c, x * b - y * a]
}
impl Pose {
    fn axes(&self) -> (Vec3, Vec3) {
        let right = normalize(cross([0., 1., 0.], self.view));
        (right, cross(self.view, right).map(|v| 0.8 * v))
    }
    fn update(&mut self, keys: &[u8], dt: f32) -> bool {
        let (right, up) = self.axes();
        let mut moved = false;
        let speed = 10. * dt;
        for (neg, pos, dir) in [
            (b'A', b'D', right),
            (b'S', b'W', self.view),
            (b'F', b'R', up.map(|x| x * 2.)),
        ] {
            if keys.contains(&neg) || keys.contains(&pos) {
                let step = if keys.contains(&pos) { speed } else { -speed };
                self.eye = from_fn(|i| self.eye[i] + dir[i] * step);
                moved = true;
            }
        }
        for (key, dir, turn) in [
            (20, right, -0.1),
            (19, right, 0.1),
            (17, up, -0.1),
            (18, up, 0.1),
        ] {
            if keys.contains(&key) {
                self.view = normalize(from_fn(|i| self.view[i] + dir[i] * turn * speed));
                moved = true;
            }
        }
        let (right, up) = self.axes();
        let c: Vec3 = from_fn(|i| self.eye[i] + 1.2 * self.view[i]);
        self.corners = [
            from_fn(|i| c[i] - right[i] + up[i]),
            from_fn(|i| c[i] + right[i] + up[i]),
            from_fn(|i| c[i] - right[i] - up[i]),
        ];
        moved
    }
    pub fn advance(&mut self, keys: &[u8], dt: f32) {
        // Tick short-circuits frameIdx++ on motion. Shade uses frameIdx
        // for the random seed even when the sample count resets to one.
        let moved = self.update(keys, dt);
        if moved || self.frame == 0 {
            self.spp = 0;
        }
        if !moved {
            self.frame += 1;
        }
        self.spp += 1;
    }
    pub fn ray(&self, u: f32, v: f32) -> Ray {
        let [a, b, c] = self.corners;
        let d = from_fn(|i| a[i] + u * (b[i] - a[i]) + v * (c[i] - a[i]) - self.eye[i]);
        let mut ray = Ray::new(self.eye, d, FAR);
        ray.normalize();
        ray
    }
}
