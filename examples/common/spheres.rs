// Shared CPU rendering for the custom geometry and instancing examples.
// The shell supplies an optional interactive camera override via lens().
use super::lens;
#[path = "scanline.rs"]
mod scanline;
use tinybvh_rust::{self as single, double};

pub struct Lens {
    pub eye: [f32; 3],
    pub dir: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub ortho: bool,
}

pub struct Step {
    pub seconds: f32,
    // Signed movement along right, forward and up.
    pub movement: [i8; 3],
    // Left, right, down, up in the upstream update order.
    pub turns: [bool; 4],
}

// Repeatable reference poses for both precision variants. The last
// step exercises the original priority for opposing movement inputs.
pub const STEPS: [Step; 3] = [
    Step {
        seconds: 1. / 32.,
        movement: [-1, 1, 1],
        turns: [true, false, true, false],
    },
    Step {
        seconds: 1. / 32.,
        movement: [1, -1, -1],
        turns: [false, true, false, true],
    },
    Step {
        seconds: 1. / 32.,
        movement: [1, 1, 1],
        turns: [true; 4],
    },
];

// Preserve scanline order across worker counts without a shared framebuffer lock.
pub(crate) fn pixels(shade: impl Fn(usize, usize) -> u32 + Sync) -> Vec<u8> {
    frame(800, 600, shade)
}
pub(crate) fn frame(
    width: usize,
    height: usize,
    shade: impl Fn(usize, usize) -> u32 + Sync,
) -> Vec<u8> {
    rows(width, height, 1, |start, chunk| {
        for (i, px) in chunk.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let (x, y) = scanline::position(width, start, i);
            *px = shade(x, y).to_ne_bytes();
        }
    })
}
pub(crate) fn rows(
    width: usize,
    height: usize,
    group: usize,
    fill: impl Fn(usize, &mut [u8]) + Sync,
) -> Vec<u8> {
    let mut pixels = vec![0; width * height * 4];
    let workers = if cfg!(target_family = "wasm") {
        1
    } else {
        std::thread::available_parallelism().map_or(1, usize::from)
    };
    if workers == 1 {
        fill(0, &mut pixels)
    } else {
        let rows = height.div_ceil(workers).next_multiple_of(group);
        std::thread::scope(|scope| {
            let fill = &fill;
            for (j, chunk) in pixels.chunks_mut(width * 4 * rows).enumerate() {
                scope.spawn(move || fill(j * rows, chunk));
            }
        });
    }
    pixels
}
macro_rules! sphere_renderer {
    ($name:ident, $api:ident, $scalar:ty, $index:ty) => {
        pub(crate) mod $name {
            use super::$api::{Bvh, CustomGeometry, Hit, Instance, Ray, Triangle, Vec3 as V, FAR};
            type F = $scalar;
            type I = $index;
            pub(crate) fn add(a: V, b: V) -> V {
                std::array::from_fn(|i| a[i] + b[i])
            }
            pub(crate) fn sub(a: V, b: V) -> V {
                std::array::from_fn(|i| a[i] - b[i])
            }
            pub(crate) fn scale(a: V, b: F) -> V {
                a.map(|x| x * b)
            }
            pub(crate) fn dot(a: V, b: V) -> F {
                a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
            }
            pub(crate) fn cross([x, y, z]: V, [a, b, c]: V) -> V {
                [y * c - z * b, z * a - x * c, x * b - y * a]
            }
            fn length(a: V) -> F {
                dot(a, a).sqrt()
            }
            pub(crate) fn unit(a: V) -> V {
                let l = length(a);
                scale(a, if l == 0. { 0. } else { 1. / l })
            }
            #[derive(Debug)]
            pub(crate) struct Spheres(pub(crate) Vec<(V, F)>, pub(crate) Vec<Triangle>);
            impl CustomGeometry for Spheres {
                fn primitive_count(&self) -> usize {
                    self.0.len()
                }
                fn bounds(&self, id: I) -> (V, V) {
                    let (p, r) = self.0[id as usize];
                    (p.map(|x| x - r), p.map(|x| x + r))
                }
                fn intersect(&self, ray: &Ray, id: I) -> Option<Hit> {
                    let (p, r) = self.0[id as usize];
                    let oc = sub(ray.origin, p);
                    let mag = if self.1.is_empty() {
                        1.
                    } else {
                        length(ray.direction)
                    };
                    let inv = 1. / mag;
                    let b = dot(oc, ray.direction) * inv;
                    let c = dot(oc, oc) - r * r;
                    let d = b * b - c;
                    if d <= 0. {
                        return None;
                    }
                    let t = -b - d.sqrt();
                    (t < ray.hit.t * mag && t > 0.).then_some(Hit {
                        t: t * inv,
                        prim: id,
                        ..ray.hit
                    })
                }
            }

            pub(crate) fn triangles(bytes: &[u8]) -> impl Iterator<Item = Triangle> + '_ {
                bytes[4..].as_chunks::<48>().0.iter().map(|v| {
                    std::array::from_fn(|vertex| {
                        std::array::from_fn(|k| {
                            let i = vertex * 16 + k * 4;
                            f32::from_le_bytes(v[i..i + 4].try_into().unwrap()) as F
                        })
                    })
                })
            }
            pub(crate) fn load(bytes: &[u8], bunny: &[u8]) -> Spheres {
                let grid = !bunny.is_empty();
                let mesh = if grid {
                    triangles(bytes).collect()
                } else {
                    vec![]
                };
                let spheres = triangles(if grid { bunny } else { bytes })
                    .map(|[a, b, c]| {
                        let edge = length(sub(b, a)).min(length(sub(c, a)));
                        let sum = add(add(a, b), c);
                        if grid {
                            (scale(sum, 0.33333), (1.2 as F).min(0.55 * edge))
                        } else {
                            (sum.map(|x| x / 3.), (0.35 as F).min(0.25 * edge))
                        }
                    })
                    .collect();
                Spheres(spheres, mesh)
            }
            pub(crate) struct Trees<'a> {
                obj: Bvh<'a>,
                mesh: Option<Bvh<'a>>,
            }
            impl<'a> Trees<'a> {
                pub(crate) fn build(data: &'a Spheres) -> Self {
                    Self {
                        obj: Bvh::build_custom(data),
                        mesh: (!data.1.is_empty()).then(|| Bvh::build(&data.1)),
                    }
                }
                pub(crate) fn frame(
                    &self,
                    data: &Spheres,
                    steps: &[super::Step],
                ) -> (Vec<u8>, usize) {
                    let Some(mesh) = &self.mesh else {
                        return draw(&self.obj, data, steps);
                    };
                    let mut instances = Vec::with_capacity(9);
                    let room = Instance::new(
                        mesh,
                        [
                            1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
                        ],
                    );
                    const DOUBLE: bool = size_of::<F>() == 8;
                    if DOUBLE {
                        instances.push(room)
                    }
                    for x in 0..2 {
                        for y in 0..2 {
                            for z in 0..2 {
                                instances.push(Instance::new(
                                    &self.obj,
                                    [
                                        0.6,
                                        0.,
                                        0.,
                                        x as F * 5. - 5.,
                                        0.,
                                        0.6,
                                        0.,
                                        y as F * 5. + 2.,
                                        0.,
                                        0.,
                                        0.6,
                                        z as F * 5. - 4.,
                                        0.,
                                        0.,
                                        0.,
                                        1.,
                                    ],
                                ));
                            }
                        }
                    }
                    if !DOUBLE {
                        instances.push(room)
                    }
                    let tree = Bvh::build_instances(&instances);
                    // Both instancing examples use float camera and light vectors.
                    let (primary, light) = super::narrow::camera(false, steps);

                    let light = light.map(|v| v as F);
                    let pixels = super::pixels(|x, y| {
                        let (eye, d) = primary(x, y);
                        let eye = eye.map(|v| v as F);
                        let d = d.map(|v| v as F);
                        let mut ray = Ray::new(eye, d, 1e30f32 as F);
                        tree.intersect(&mut ray);
                        if ray.hit.t >= 10000. {
                            return 0xaaaaff;
                        }
                        let id = ray.hit.prim as usize;
                        let instance = ray.hit.inst as usize;
                        let point = add(eye, scale(d, ray.hit.t));
                        let normal = if instance == if DOUBLE { 0 } else { 8 } {
                            let [a, b, c] = data.1[id];
                            let n = unit(cross(sub(b, a), sub(c, a)));
                            if !DOUBLE && dot(n, d) > 0. {
                                scale(n, -1.)
                            } else {
                                n
                            }
                        } else {
                            let m = instances[instance].transform();
                            let center = add(scale(data.0[id].0, 0.6), [m[3], m[7], m[11]]);
                            unit(sub(point, center))
                        };
                        let c = if DOUBLE {
                            255.9 * dot(normal, light).abs()
                        } else {
                            let l = sub([20., 27., 3.], point);
                            let distance = length(l);
                            let l = scale(l, 1. / distance);
                            let shadow = Ray::new(add(point, scale(l, 0.0001)), l, distance);
                            let brightness = if tree.is_occluded(&shadow) {
                                50.
                            } else {
                                255.9
                            };
                            brightness * dot(normal, l).max(0.)
                        };
                        (c as u32) * 0x010101
                    });
                    (pixels, tree.node_count() as usize)
                }
            }
            pub(crate) fn camera(
                collision: bool,
                steps: &[super::Step],
            ) -> (impl Fn(usize, usize) -> (V, V) + Sync, V) {
                let eye = [-15.24, 21.5, 2.54];
                let view = unit(if collision {
                    [0.83, -0.44, -0.36]
                } else {
                    [0.826, -0.438, -0.356]
                });
                let light = unit([1., 2., 3.]);
                let basis = |view| {
                    let right = unit(cross([0., 1., 0.], view));
                    (right, scale(cross(view, right), 0.8))
                };
                let (mut eye, mut view) = (eye, view);
                for step in steps {
                    let (right, up) = basis(view);
                    let speed = 10. * step.seconds as F;
                    for (axis, sign) in [right, view, scale(up, 2.)].into_iter().zip(step.movement)
                    {
                        if sign != 0 {
                            eye = add(eye, scale(axis, speed * sign as F));
                        }
                    }
                    // All four rotations use the basis from before the step.
                    for ((axis, sign), turn) in [(right, -0.1), (right, 0.1), (up, -0.1), (up, 0.1)]
                        .into_iter()
                        .zip(step.turns)
                    {
                        if turn {
                            view = unit(add(view, scale(scale(axis, sign), speed)));
                        }
                    }
                }
                let (eye, view, (right, up), ortho) =
                    if let Some(l) = super::lens(eye.map(|v| v as f32), view.map(|v| v as f32)) {
                        let output = |v: [f32; 3]| v.map(|a| a as F);
                        (
                            output(l.eye),
                            output(l.dir),
                            (output(l.right), output(l.up)),
                            l.ortho,
                        )
                    } else {
                        (eye, view, basis(view), false)
                    };
                let center = add(eye, scale(view, 1.2));
                let p1 = add(sub(center, right), up);
                let p2 = add(add(center, right), up);
                let p3 = sub(sub(center, right), up);
                (
                    move |x: usize, y: usize| {
                        let u = x as F / 800.;
                        let v = y as F / 600.;
                        if ortho {
                            return (
                                add(eye, add(scale(right, 2. * u - 1.), scale(up, 1. - 2. * v))),
                                view,
                            );
                        }
                        let d = unit(sub(
                            add(add(p1, scale(sub(p2, p1), u)), scale(sub(p3, p1), v)),
                            eye,
                        ));
                        (eye, d)
                    },
                    light,
                )
            }
            fn draw(tree: &Bvh<'_>, spheres: &Spheres, steps: &[super::Step]) -> (Vec<u8>, usize) {
                let (primary, light) = camera(false, steps);
                let pixels = super::pixels(|x, y| {
                    let (eye, d) = primary(x, y);
                    let mut ray = Ray::new(eye, d, FAR);
                    tree.intersect(&mut ray);
                    let mut color = 0xaaaaffu32;
                    if ray.hit.t < FAR {
                        let point = add(eye, scale(d, ray.hit.t));
                        let normal = unit(sub(point, spheres.0[ray.hit.prim as usize].0));
                        let mut c = (255.9 * dot(normal, light).max(0.)) as u32;
                        let shadow = Ray::new(add(point, scale(normal, 0.001)), light, FAR);
                        if tree.is_occluded(&shadow) {
                            c /= 4
                        }
                        color = c * 0x010101;
                    }
                    color
                });
                (pixels, tree.node_count() as usize)
            }
        }
    };
}
sphere_renderer!(narrow, single, f32, u32);
sphere_renderer!(wide, double, f64, u64);

// Start with the original stationary Tick and reuse both BLASes across frames.
pub fn sequence(
    bytes: &[u8],
    wide: bool,
    bunny: &[u8],
    steps: &[Step],
    mut write: impl FnMut(usize, Vec<u8>, usize) -> std::io::Result<()>,
) -> std::io::Result<()> {
    for data in std::iter::once(bytes).chain((!bunny.is_empty()).then_some(bunny)) {
        let Some((count, records)) = data.split_first_chunk::<4>() else {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "missing triangle count",
            ));
        };
        if records.is_empty()
            || !records.len().is_multiple_of(48)
            || records.len() / 48 != u32::from_le_bytes(*count) as usize
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid triangle records",
            ));
        }
    }
    macro_rules! run {
        ($api:ident) => {{
            let data = $api::load(bytes, bunny);
            let trees = $api::Trees::build(&data);
            for tick in 0..=steps.len() {
                let (pixels, nodes) = trees.frame(&data, &steps[..tick]);
                write(tick, pixels, nodes)?;
            }
        }};
    }
    if wide {
        run!(wide);
    } else {
        run!(narrow);
    }
    Ok(())
}
