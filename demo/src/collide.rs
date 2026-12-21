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
    pub fn frame(&self, moves: &[u8], wide_fabs: bool) -> (Vec<u8>, usize) {
        draw(
            self.borrow_owner(),
            self.borrow_dependent(),
            moves,
            wide_fabs,
        )
    }
}
#[cfg(test)]
pub fn collision(bytes: &[u8], wide_fabs: bool) -> (Vec<u8>, usize) {
    let mesh: Vec<_> = triangles(bytes).collect();
    draw(&mesh, &Bvh::build(&mesh), &[], wide_fabs)
}
fn draw(mesh: &[Triangle], room: &Bvh<'_>, moves: &[u8], wide_fabs: bool) -> (Vec<u8>, usize) {
    let mut y = 20.;
    let mut velocity = 0.;
    // Replay fixed ticks so reset and camera motion are deterministic.
    for _ in 0..=moves.iter().filter(|&&k| k == b' ').count() {
        velocity -= 0.05;
        y += velocity;
        if room.intersect_sphere([0., y, 0.], 2.) {
            velocity = -velocity;
        }
    }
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
    let (eye, primary, light) = camera(moves, true);
    let pixels = super::pixels(|x, row| {
        let d = primary(x, row);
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
