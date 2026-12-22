// tiny_bvh_pt.cpp. Keep the sample sequence local to each 20x20 tile.
use super::narrow::{add, cross, dot, scale, sub, triangles, unit};
use tinybvh_rust::{Bvh, Ray, Triangle, Vec3, FAR};

const WIDTH: usize = 800;
const HEIGHT: usize = 600;
const TILE: usize = 20;
const PARTS: [(usize, f32, Vec3, u32); 9] = [
    (262267, 1., [0.; 3], 0xffffff),
    (871306, 1.1, [29., 3.01, 0.], 0xffbb88),
    (99970, 1.1, [-2., 4.1, -3.], 0xaaaaff),
    (69630, 0.2, [-7., 0.13, 0.], 0x333333),
    (10992, 0.3, [-12., 0.8, -5.], 0),
    (99976, 0.3, [7., 1., 3.], 0xff2020),
    (249882, 0.5, [-22., 0.95, 0.], 0xffffaa),
    (15488, 0.2, [-18., 0.95, -16.], 0x90ff90),
    (17684, 0.5, [0., 3., 9.], 0),
];
pub struct Mesh {
    pub tris: Vec<Triangle>,
    pub colors: Vec<u32>,
    next: usize,
}
impl Mesh {
    pub fn new() -> Self {
        let count = PARTS.iter().map(|p| p.0).sum();
        Self {
            tris: Vec::with_capacity(count),
            colors: Vec::with_capacity(count),
            next: 0,
        }
    }
    pub fn append(&mut self, bytes: &[u8]) -> Result<(), &'static str> {
        let &(n, f, p, override_color) =
            PARTS.get(self.next).ok_or("Too many path tracer meshes")?;
        if bytes.len() != 4 + 48 * n || bytes[..4] != (n as u32).to_le_bytes() {
            return Err("Incorrect path tracer mesh");
        }
        for (t, b) in triangles(bytes).zip(bytes[4..].as_chunks::<48>().0) {
            self.tris.push(t.map(|v| add(scale(v, f), p)));
            self.colors.push(if override_color == 0 {
                u32::from_le_bytes(b[12..16].try_into().unwrap())
            } else {
                override_color
            });
        }
        self.next += 1;
        Ok(())
    }
}

struct Sampler {
    state: u32,
    // Compilers differ in the evaluation order of constructor arguments.
    reverse: bool,
}
impl Sampler {
    fn random(&mut self) -> f32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        x as f32 * (1. / 4294967296.)
    }
    fn bounce(&mut self, n: Vec3) -> Vec3 {
        loop {
            let mut r = std::array::from_fn(|_| self.random() * 2. - 1.);
            if self.reverse {
                r.reverse();
            }
            if dot(r, r) > 1. {
                continue;
            }
            if dot(r, n) >= 0. {
                r = r.map(|x| -x);
            }
            return unit(add(n, unit(r)));
        }
    }
}

struct World<'a> {
    mesh: &'a [Triangle],
    colors: &'a [u32],
    bvh: &'a Bvh<'a>,
}
impl World<'_> {
    #[allow(
        clippy::approx_constant,
        reason = "Preserve the path tracer's truncated pi"
    )]
    fn trace(&self, mut ray: Ray, rng: &mut Sampler, depth: u8) -> Vec3 {
        self.bvh.intersect(&mut ray);
        if ray.hit.t == 1e30 {
            return [0.6, 0.7, 1.];
        }
        let i = ray.hit.prim as usize;
        let hit = add(ray.origin, scale(ray.direction, ray.hit.t));
        let [a, b, c] = self.mesh[i];
        let mut n = unit(cross(sub(b, a), sub(a, c)));
        if dot(n, ray.direction) > 0. {
            n = n.map(|x| -x);
        }
        let rgb = self.colors[i];
        let brdf = scale(
            scale(
                [rgb >> 16, (rgb >> 8) & 255, rgb & 255].map(|v| v as f32),
                1. / 255.,
            ),
            1. / 3.14159,
        );
        let (mut x, mut z) = (rng.random(), rng.random());
        if rng.reverse {
            std::mem::swap(&mut x, &mut z);
        }
        let delta = sub([x * 30. - 15., 40., z * 6. - 3.], hit);
        let dist = dot(delta, delta).sqrt();
        let l = scale(delta, 1. / dist);
        let cosine = dot(n, l);
        let mut direct = [0.; 3];
        if cosine > 0.
            && !self
                .bvh
                .is_occluded(&Ray::new(add(hit, scale(l, 0.001)), l, dist))
        {
            direct = std::array::from_fn(|k| {
                brdf[k] * cosine * l[1].abs() * [9., 9., 8.][k] * 500. * (1. / (dist * dist))
            });
        }
        let mut indirect = [0.; 3];
        if depth < 2 {
            let r = rng.bounce(n);
            let pdf = 1. / dot(n, r);
            let bounce = Ray::new(add(hit, scale(r, 0.001)), r, FAR);
            let light = self.trace(bounce, rng, depth + 1);
            indirect = std::array::from_fn(|k| brdf[k] * light[k] * (1. / pdf));
        }
        add(direct, indirect)
    }
}

pub fn draw(
    mesh: &[Triangle],
    colors: &[u32],
    tree: &Bvh<'_>,
    sum: &mut [Vec3],
    sample: u32,
    reverse: bool,
) -> Vec<u8> {
    let world = World {
        mesh,
        colors,
        bvh: tree,
    };
    let camera = super::viewer::camera(1.);
    let fill = |start: usize, stripe: &mut [Vec3]| {
        for (row, tiles) in stripe.chunks_mut(WIDTH * TILE).enumerate() {
            for col in 0..WIDTH / TILE {
                let tile = (start + row) * (WIDTH / TILE) + col;
                let state = ((tile as u32 + 17) * 171717).wrapping_add(sample.wrapping_mul(1023));
                let mut rng = Sampler { state, reverse };
                for y in 0..TILE {
                    for x in col * TILE..(col + 1) * TILE {
                        let ray = camera(
                            x as f32 / WIDTH as f32,
                            ((start + row) * TILE + y) as f32 / HEIGHT as f32,
                        );
                        let p = &mut tiles[y * WIDTH + x];
                        *p = add(*p, world.trace(ray, &mut rng, 0));
                    }
                }
            }
        }
    };
    let threads = if cfg!(target_family = "wasm") {
        1
    } else {
        std::thread::available_parallelism().map_or(1, usize::from)
    };
    if threads == 1 {
        fill(0, sum);
    } else {
        let rows = (HEIGHT / TILE).div_ceil(threads);
        std::thread::scope(|scope| {
            for (i, stripe) in sum.chunks_mut(rows * TILE * WIDTH).enumerate() {
                let work = &fill;
                scope.spawn(move || work(i * rows, stripe));
            }
        });
    }
    let inv = 1. / sample as f32;
    let mut pixels = Vec::with_capacity(WIDTH * HEIGHT * 4);
    for p in sum {
        let [r, g, b] = p.map(|v| ((v * inv).sqrt() * 255.).min(255.) as u8);
        pixels.extend([b, g, r, 0]);
    }
    pixels
}

#[cfg(test)]
pub fn reference_frames(reverse: bool) -> Vec<u8> {
    let mut mesh = Mesh::new();
    for name in [
        "cryteksponza",
        "dragon",
        "lucy",
        "bunny",
        "legocar",
        "armadillo",
        "xyzrgb_dragon",
        "suzanne",
        "head",
    ] {
        let data = std::fs::read(format!("cpp-reference/testdata/{name}.bin")).unwrap();
        mesh.append(&data).unwrap();
    }
    let bvh = Bvh::build(&mesh.tris);
    let mut sum = vec![[0.; 3]; WIDTH * HEIGHT];
    let mut pixels = draw(&mesh.tris, &mesh.colors, &bvh, &mut sum, 1, reverse);
    pixels.extend(draw(&mesh.tris, &mesh.colors, &bvh, &mut sum, 2, reverse));
    pixels
}

#[cfg(not(test))]
pub mod view {
    use super::*;
    self_cell::self_cell!(
        struct Scene {
            owner: Mesh,
            #[covariant]
            dependent: Bvh,
        }
    );
    pub struct PathTracer {
        building: Option<Mesh>,
        scene: Option<Scene>,
        sum: Vec<Vec3>,
        samples: u32,
        reverse: bool,
    }
    impl PathTracer {
        pub fn new(reverse: bool) -> Self {
            Self {
                building: Some(Mesh::new()),
                scene: None,
                sum: vec![[0.; 3]; WIDTH * HEIGHT],
                samples: 0,
                reverse,
            }
        }
        pub fn append(&mut self, bytes: &[u8]) -> Result<(), String> {
            self.building
                .as_mut()
                .ok_or("Scene already built")?
                .append(bytes)?;
            Ok(())
        }
        pub fn build(&mut self) -> Result<(), String> {
            let mesh = self.building.take().ok_or("Scene already built")?;
            if mesh.next != PARTS.len() {
                return Err("Missing scene geometry".into());
            }
            self.scene = Some(Scene::new(mesh, |m| Bvh::build(&m.tris)));
            Ok(())
        }
        pub fn triangles(&self) -> usize {
            self.scene.as_ref().unwrap().borrow_owner().tris.len()
        }
        pub fn samples(&self) -> u32 {
            self.samples
        }
        pub fn nodes(&self) -> usize {
            self.scene
                .as_ref()
                .unwrap()
                .borrow_dependent()
                .nodes()
                .len()
        }
        pub fn render(&mut self, tick: u32) -> Vec<u8> {
            if tick == 1 {
                self.samples = 0;
                self.sum.fill([0.; 3]);
            }
            self.samples += 1;
            let scene = self.scene.as_ref().unwrap();
            let mesh = scene.borrow_owner();
            let mut pixels = draw(
                &mesh.tris,
                &mesh.colors,
                scene.borrow_dependent(),
                &mut self.sum,
                self.samples,
                self.reverse,
            );
            for pixel in pixels.as_chunks_mut::<4>().0 {
                pixel.swap(0, 2);
                pixel[3] = 255;
            }
            pixels
        }
    }
}
