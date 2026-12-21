// Port of examples/tiny_bvh_custom.cpp and tiny_bvh_custom_double.cpp.
// Keep the upstream scalar expression order in camera, lighting and shadows.
use tinybvh_rust::{self as single, double};
#[path = "collide.rs"]
mod collide;
#[path = "viewer.rs"]
mod viewer;
#[cfg(test)]
pub use collide::collision;
#[cfg(test)]
pub use viewer::{viewer, Bundle};

// Preserve scanline order across worker counts without a shared framebuffer lock.
fn pixels(shade: impl Fn(usize, usize) -> u32 + Sync) -> Vec<u8> {
    frame(800, 600, shade)
}
fn frame(width: usize, height: usize, shade: impl Fn(usize, usize) -> u32 + Sync) -> Vec<u8> {
    rows(width, height, 1, |start, chunk| {
        for (i, px) in chunk.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *px = shade(i % width, start + i / width).to_ne_bytes();
        }
    })
}
fn rows(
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
        mod $name {
            use super::$api::{Bvh, CustomGeometry, Hit, Instance, Ray, Triangle, Vec3 as V, FAR};
            type F = $scalar;
            type I = $index;
            pub(super) fn add(a: V, b: V) -> V {
                std::array::from_fn(|i| a[i] + b[i])
            }
            pub(super) fn sub(a: V, b: V) -> V {
                std::array::from_fn(|i| a[i] - b[i])
            }
            pub(super) fn scale(a: V, b: F) -> V {
                a.map(|x| x * b)
            }
            pub(super) fn dot(a: V, b: V) -> F {
                a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
            }
            pub(super) fn cross([x, y, z]: V, [a, b, c]: V) -> V {
                [y * c - z * b, z * a - x * c, x * b - y * a]
            }
            fn length(a: V) -> F {
                dot(a, a).sqrt()
            }
            pub(super) fn unit(a: V) -> V {
                let l = length(a);
                scale(a, if l == 0. { 0. } else { 1. / l })
            }
            #[derive(Debug)]
            pub(super) struct Spheres(pub(super) Vec<(V, F)>, pub(super) Vec<Triangle>);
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

            pub(super) fn triangles(bytes: &[u8]) -> impl Iterator<Item = Triangle> + '_ {
                bytes[4..].as_chunks::<48>().0.iter().map(|v| {
                    std::array::from_fn(|vertex| {
                        std::array::from_fn(|k| {
                            let i = vertex * 16 + k * 4;
                            f32::from_le_bytes(v[i..i + 4].try_into().unwrap()) as F
                        })
                    })
                })
            }
            fn load(bytes: &[u8], bunny: &[u8]) -> Spheres {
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
            struct Trees<'a> {
                obj: Bvh<'a>,
                mesh: Option<Bvh<'a>>,
            }
            impl<'a> Trees<'a> {
                fn build(data: &'a Spheres) -> Self {
                    Self {
                        obj: Bvh::build_custom(data),
                        mesh: (!data.1.is_empty()).then(|| Bvh::build(&data.1)),
                    }
                }
                fn frame(&self, data: &Spheres, moves: &[u8]) -> (Vec<u8>, usize) {
                    let Some(mesh) = &self.mesh else {
                        return draw(&self.obj, data, moves);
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
                    let (eye, primary, light) = super::narrow::camera(moves, false);
                    let eye = eye.map(|v| v as F);
                    let light = light.map(|v| v as F);
                    let pixels = super::pixels(|x, y| {
                        let d = primary(x, y).map(|v| v as F);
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
            #[cfg(test)]
            pub fn render(bytes: &[u8], moves: &[u8], bunny: &[u8]) -> (Vec<u8>, usize) {
                let data = load(bytes, bunny);
                Trees::build(&data).frame(&data, moves)
            }
            #[cfg(target_arch = "wasm32")]
            self_cell::self_cell!(
                pub struct Scene {
                    owner: Spheres,
                    #[covariant]
                    dependent: Trees,
                }
            );
            #[cfg(target_arch = "wasm32")]
            impl Scene {
                pub fn load(bytes: &[u8], bunny: &[u8]) -> Self {
                    Self::new(load(bytes, bunny), |data| Trees::build(data))
                }
                pub fn frame(&self, moves: &[u8]) -> (Vec<u8>, usize) {
                    self.borrow_dependent().frame(self.borrow_owner(), moves)
                }
            }
            pub(super) fn camera(
                moves: &[u8],
                collision: bool,
            ) -> (V, impl Fn(usize, usize) -> V + Sync, V) {
                let mut eye = [-15.24, 21.5, 2.54];
                let mut view = unit(if collision {
                    [0.83, -0.44, -0.36]
                } else {
                    [0.826, -0.438, -0.356]
                });
                let light = unit([1., 2., 3.]);
                let basis = |view| {
                    let right = unit(cross([0., 1., 0.], view));
                    (right, scale(cross(view, right), 0.8))
                };
                for &key in moves {
                    let (right, up) = basis(view);
                    let speed = 10. * (0.05f32 as F);
                    match key {
                        b'A' | b'D' => {
                            eye = add(eye, scale(right, if key == b'A' { -speed } else { speed }))
                        }
                        b'S' | b'W' => {
                            eye = add(eye, scale(view, if key == b'S' { -speed } else { speed }))
                        }
                        b'F' | b'R' => {
                            eye = add(
                                eye,
                                scale(scale(up, 2.), if key == b'F' { -speed } else { speed }),
                            )
                        }
                        19 | 20 => {
                            view = unit(add(
                                view,
                                scale(scale(right, if key == 20 { -0.1 } else { 0.1 }), speed),
                            ))
                        }
                        17 | 18 => {
                            view = unit(add(
                                view,
                                scale(scale(up, if key == 18 { -0.1 } else { 0.1 }), speed),
                            ))
                        }
                        _ => {}
                    }
                }
                let (right, up) = basis(view);
                let center = add(eye, scale(view, 1.2));
                let p1 = add(sub(center, right), up);
                let p2 = add(add(center, right), up);
                let p3 = sub(sub(center, right), up);
                (
                    eye,
                    move |x: usize, y: usize| {
                        let u = x as F / 800.;
                        let v = y as F / 600.;
                        let d = unit(sub(
                            add(add(p1, scale(sub(p2, p1), u)), scale(sub(p3, p1), v)),
                            eye,
                        ));
                        d
                    },
                    light,
                )
            }
            fn draw(tree: &Bvh<'_>, spheres: &Spheres, moves: &[u8]) -> (Vec<u8>, usize) {
                let (eye, primary, light) = camera(moves, false);
                let pixels = super::pixels(|x, y| {
                    let d = primary(x, y);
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

#[cfg(test)]
pub fn render(bytes: &[u8], wide: bool, moves: &[u8], bunny: &[u8]) -> (Vec<u8>, usize) {
    let count = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
    assert!(count > 0 && count == (bytes.len() - 4) / 48 && (bytes.len() - 4).is_multiple_of(48));
    if wide {
        wide::render(bytes, moves, bunny)
    } else {
        narrow::render(bytes, moves, bunny)
    }
}

#[cfg(target_arch = "wasm32")]
mod web {
    use super::{narrow, wide};
    use wasm_bindgen::prelude::*;
    enum Precision {
        Single(narrow::Scene),
        Double(wide::Scene),
        Collision(super::collide::Room, bool),
        Viewer(super::collide::Room),
        Bundle(super::viewer::Bundle),
    }
    #[wasm_bindgen]
    pub struct SphereView(Precision, usize);
    #[wasm_bindgen]
    impl SphereView {
        #[wasm_bindgen(constructor)]
        pub fn new(
            bytes: &[u8],
            double: bool,
            bunny: &[u8],
            collision: bool,
            wide_fabs: bool,
            viewer: bool,
            bundle: bool,
        ) -> Result<SphereView, JsValue> {
            if bytes.len() != 4 + 262267 * 48 || bytes[..4] != 262267u32.to_le_bytes() {
                return Err("Invalid Sponza data".into());
            }
            if !bunny.is_empty()
                && (bunny.len() != 4 + 69630 * 48 || bunny[..4] != 69630u32.to_le_bytes())
            {
                return Err("Invalid bunny data".into());
            }
            Ok(Self(
                if bundle {
                    Precision::Bundle(super::viewer::Bundle::load(bytes))
                } else if viewer {
                    Precision::Viewer(super::collide::Room::load(bytes))
                } else if collision {
                    Precision::Collision(super::collide::Room::load(bytes), wide_fabs)
                } else if double {
                    Precision::Double(wide::Scene::load(bytes, bunny))
                } else {
                    Precision::Single(narrow::Scene::load(bytes, bunny))
                },
                0,
            ))
        }
        pub fn nodes(&self) -> usize {
            self.1
        }
        pub fn render(&mut self, moves: &[u8]) -> Vec<u8> {
            let (mut pixels, count) = match &self.0 {
                Precision::Bundle(s) => s.draw(moves),
                Precision::Viewer(s) => super::viewer::draw(s.borrow_dependent(), moves, true),
                Precision::Collision(s, wide) => s.frame(moves, *wide),
                Precision::Single(s) => s.frame(moves),
                Precision::Double(s) => s.frame(moves),
            };
            self.1 = count;
            for pixel in pixels.as_chunks_mut::<4>().0 {
                pixel.swap(0, 2);
                pixel[3] = 255;
            }
            pixels
        }
    }
}
