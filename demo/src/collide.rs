// tiny_bvh_collide.cpp. Physics advances one fixed step per upstream Tick.
use super::narrow::{add, camera, cross, dot, scale, sub, triangles, unit, Spheres};
use tinybvh_rust::{Bvh, Instance, Ray, Triangle, FAR};

#[cfg(target_arch = "wasm32")]
self_cell::self_cell!(
    pub struct Room {
        owner: Vec<Triangle>,
        #[covariant]
        dependent: Bvh,
    }
);
#[cfg(target_arch = "wasm32")]
impl Room {
    pub fn load(bytes: &[u8]) -> Self {
        Self::new(triangles(bytes).collect(), |mesh| Bvh::build(mesh))
    }
    pub fn frame(&self, ball: &mut Ball, tick: usize, wide_fabs: bool) -> (Vec<u8>, usize) {
        draw(
            self.borrow_owner(),
            self.borrow_dependent(),
            ball.seek(self.borrow_dependent(), tick),
            wide_fabs,
        )
    }
}
// Camera changes can render the same tick repeatedly. Advance only on a
// later tick and replay from the initial conditions when seeking backwards.
pub struct Ball {
    tick: usize,
    y: f32,
    velocity: f32,
}
impl Default for Ball {
    fn default() -> Self {
        Self {
            tick: 0,
            y: 20.,
            velocity: 0.,
        }
    }
}
impl Ball {
    fn seek(&mut self, room: &Bvh<'_>, tick: usize) -> f32 {
        if tick < self.tick {
            *self = Self::default();
        }
        while self.tick < tick {
            self.velocity -= 0.05;
            self.y += self.velocity;
            if room.intersect_sphere([0., self.y, 0.], 2.) {
                self.velocity = -self.velocity;
            }
            self.tick += 1;
        }
        self.y
    }
}

#[cfg(test)]
pub fn collision(bytes: &[u8], wide_fabs: bool, heights: &[u32]) -> Vec<u8> {
    let mesh: Vec<_> = triangles(bytes).collect();
    let room = Bvh::build(&mesh);
    let mut ball = Ball::default();
    let mut frames = Vec::new();
    for (i, &bits) in heights.iter().enumerate() {
        let tick = i + 1;
        let y = ball.seek(&room, tick);
        assert_eq!(y.to_bits(), bits, "sphere height at tick {tick}");
        if matches!(tick, 1 | 2 | 28 | 1024) {
            frames.extend(draw(&mesh, &room, y, wide_fabs).0);
        }
    }
    for tick in [1, 28, 28, 1024, 2, 1] {
        assert_eq!(
            ball.seek(&room, tick).to_bits(),
            heights[tick - 1],
            "seek {tick}"
        );
    }
    frames
}
fn draw(mesh: &[Triangle], room: &Bvh<'_>, y: f32, wide_fabs: bool) -> (Vec<u8>, usize) {
    let ball = Spheres(vec![([0.; 3], 2.)], vec![]);
    let sphere = Bvh::build_custom(&ball);
    let translation = |h| {
        [
            1., 0., 0., 0., 0., 1., 0., h, 0., 0., 1., 0., 0., 0., 0., 1.,
        ]
    };
    let instances = [
        Instance::new(room, translation(0.)),
        Instance::new(&sphere, translation(y)),
    ];
    let tree = Bvh::build_instances(&instances);
    let (primary, light) = camera(true);
    let pixels = super::pixels(|x, row| {
        let (eye, d) = primary(x, row);
        let mut ray = Ray::new(eye, d, FAR);
        tree.intersect(&mut ray);
        if ray.hit.t >= FAR {
            return 0xaaaaff;
        }
        let packed = ray.hit.packed_prim(8);
        let normal = if packed >> 24 == 0 {
            let [a, b, c] = mesh[(packed & 0xffffff) as usize];
            unit(cross(sub(b, a), sub(c, a)))
        } else {
            unit(sub(add(eye, scale(d, ray.hit.t)), [0., y, 0.]))
        };
        // Match the overload selected by the example's unqualified fabs call.
        let cosine = dot(normal, light).abs();
        let gray = if wide_fabs {
            (255.9f32 as f64 * cosine as f64) as u32
        } else {
            (255.9f32 * cosine) as u32
        };
        gray * 0x010101
    });
    (pixels, tree.node_count() as usize)
}
