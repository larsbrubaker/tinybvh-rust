// Port of examples/tiny_bvh_custom.cpp and tiny_bvh_custom_double.cpp.
// Keep the upstream scalar expression order in camera, lighting and shadows.
use tinybvh_rust::{self as single, double};

macro_rules! sphere_renderer {
    ($name:ident, $api:ident, $scalar:ty, $index:ty) => {
        mod $name {
            use super::$api::{Bvh, CustomGeometry, Hit, Ray, Vec3 as V, FAR};
            type F = $scalar;
            type I = $index;
            fn add(a: V, b: V) -> V {
                std::array::from_fn(|i| a[i] + b[i])
            }
            fn sub(a: V, b: V) -> V {
                std::array::from_fn(|i| a[i] - b[i])
            }
            fn scale(a: V, b: F) -> V {
                a.map(|x| x * b)
            }
            fn dot(a: V, b: V) -> F {
                a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
            }
            fn cross([x, y, z]: V, [a, b, c]: V) -> V {
                [y * c - z * b, z * a - x * c, x * b - y * a]
            }
            fn length(a: V) -> F {
                dot(a, a).sqrt()
            }
            fn unit(a: V) -> V {
                let l = length(a);
                scale(a, if l == 0. { 0. } else { 1. / l })
            }
            #[derive(Debug)]
            struct Spheres(Vec<(V, F)>);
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
                    let b = dot(oc, ray.direction);
                    let c = dot(oc, oc) - r * r;
                    let d = b * b - c;
                    if d <= 0. {
                        return None;
                    }
                    let t = -b - d.sqrt();
                    (t < ray.hit.t && t > 0.).then_some(Hit {
                        t,
                        prim: id,
                        ..ray.hit
                    })
                }
            }
            fn load(bytes: &[u8]) -> Spheres {
                let records = bytes[4..].as_chunks::<48>().0;
                Spheres(
                    records
                        .iter()
                        .map(|v| {
                            let vertex = |index: usize| -> V {
                                std::array::from_fn(|k| {
                                    let i = index * 16 + k * 4;
                                    f32::from_le_bytes(v[i..i + 4].try_into().unwrap()) as F
                                })
                            };
                            let (a, b, c) = (vertex(0), vertex(1), vertex(2));
                            let radius =
                                (0.35 as F).min(0.25 * length(sub(b, a)).min(length(sub(c, a))));
                            (add(add(a, b), c).map(|x| x / 3.), radius)
                        })
                        .collect(),
                )
            }
            #[cfg(test)]
            pub fn render(bytes: &[u8], moves: &[u8]) -> (Vec<u8>, usize) {
                let spheres = load(bytes);
                let tree = Bvh::build_custom(&spheres);
                draw(&tree, &spheres, moves)
            }
            #[cfg(target_arch = "wasm32")]
            self_cell::self_cell!(
                pub struct Scene {
                    owner: Spheres,
                    #[covariant]
                    dependent: Bvh,
                }
            );
            #[cfg(target_arch = "wasm32")]
            impl Scene {
                pub fn load(bytes: &[u8]) -> Self {
                    Self::new(load(bytes), |s| Bvh::build_custom(s))
                }
                pub fn frame(&self, moves: &[u8]) -> (Vec<u8>, usize) {
                    draw(self.borrow_dependent(), self.borrow_owner(), moves)
                }
            }
            fn draw(tree: &Bvh<'_>, spheres: &Spheres, moves: &[u8]) -> (Vec<u8>, usize) {
                let mut eye = [-15.24, 21.5, 2.54];
                let mut view = unit([0.826, -0.438, -0.356]);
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
                let mut pixels = Vec::with_capacity(800 * 600 * 4);
                for y in 0..600 {
                    for x in 0..800 {
                        let u = x as F / 800.;
                        let v = y as F / 600.;
                        let d = unit(sub(
                            add(add(p1, scale(sub(p2, p1), u)), scale(sub(p3, p1), v)),
                            eye,
                        ));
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
                        pixels.extend(color.to_ne_bytes());
                    }
                }
                (pixels, tree.node_count() as usize)
            }
        }
    };
}
sphere_renderer!(narrow, single, f32, u32);
sphere_renderer!(wide, double, f64, u64);

#[cfg(test)]
pub fn render(bytes: &[u8], wide: bool, moves: &[u8]) -> (Vec<u8>, usize) {
    let count = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
    assert!(count > 0 && count == (bytes.len() - 4) / 48 && (bytes.len() - 4).is_multiple_of(48));
    if wide {
        wide::render(bytes, moves)
    } else {
        narrow::render(bytes, moves)
    }
}

#[cfg(target_arch = "wasm32")]
mod web {
    use super::{narrow, wide};
    use wasm_bindgen::prelude::*;
    enum Precision {
        Single(narrow::Scene),
        Double(wide::Scene),
    }
    #[wasm_bindgen]
    pub struct SphereView(Precision, usize);
    #[wasm_bindgen]
    impl SphereView {
        #[wasm_bindgen(constructor)]
        pub fn new(bytes: &[u8], double: bool) -> Result<SphereView, JsValue> {
            if bytes.len() != 4 + 262267 * 48 || bytes[..4] != 262267u32.to_le_bytes() {
                return Err("Invalid Sponza data".into());
            }
            Ok(Self(
                if double {
                    Precision::Double(wide::Scene::load(bytes))
                } else {
                    Precision::Single(narrow::Scene::load(bytes))
                },
                0,
            ))
        }
        pub fn nodes(&self) -> usize {
            self.1
        }
        pub fn render(&mut self, moves: &[u8]) -> Vec<u8> {
            let (mut pixels, count) = match &self.0 {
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
