// Heatmap branch of tiny_bvh_viewer.cpp. Preserve both the 1600 x 900
// sampling grid and the polynomial evaluation order of the original.
use super::narrow::{add, cross, scale, sub, unit};
use tinybvh_rust::{Bvh, CpuBvh, Ray, Vec3, FAR};

#[cfg(test)]
pub fn viewer(bytes: &[u8], fused: bool) -> (Vec<u8>, usize) {
    let mesh: Vec<_> = super::narrow::triangles(bytes).collect();
    draw(&Bvh::build(&mesh), &[], fused)
}
fn heat(t: f32) -> u32 {
    let channel = |[a, b, c, d, e, f]: [f32; 6]| {
        let v = a + t * (b + t * (c + t * (d + t * (e + t * f))));
        (255. * v.clamp(0., 1.)) as u32
    };
    let r = channel([0.1357, 4.5974, -42.3277, 130.5887, -150.5666, 58.1375]);
    let g = channel([0.0914, 2.1856, 4.8052, -14.0195, 4.2109, 2.7747]);
    let b = channel([0.1067, 12.5925, -60.1097, 109.0745, -88.5066, 26.8183]);
    (r << 16) | (g << 8) | b
}
fn camera(moves: &[u8], aspect: f32) -> [Vec3; 4] {
    let mut eye = [0., 30., 0.];
    let mut view = [-1., 0., 0.];
    let basis = |v| {
        let right = unit(cross([0., 1., 0.], v));
        (right, scale(cross(v, right), 0.8))
    };
    for &key in moves {
        let (right, up) = basis(view);
        let dt = 0.05;
        match key {
            b'A' | b'D' => {
                eye = add(
                    eye,
                    scale(scale(right, if key == b'A' { -dt } else { dt }), 10.),
                )
            }
            b'W' | b'S' => {
                eye = add(
                    eye,
                    scale(scale(view, if key == b'S' { -dt } else { dt }), 10.),
                )
            }
            b'R' | b'F' => {
                eye = add(
                    eye,
                    scale(scale(up, if key == b'F' { -dt } else { dt }), 20.),
                )
            }
            19 | 20 => view = unit(add(view, scale(right, if key == 20 { -dt } else { dt }))),
            17 | 18 => view = unit(add(view, scale(up, if key == 17 { -dt } else { dt }))),
            _ => {}
        }
    }
    let (right, up) = basis(view);
    let center = add(eye, scale(view, 1.2));
    let across = scale(right, aspect);
    let p1 = add(sub(center, across), up);
    let p2 = add(add(center, across), up);
    let p3 = sub(sub(center, across), up);
    [eye, p1, sub(p2, p1), sub(p3, p1)]
}
pub(super) fn draw(tree: &Bvh<'_>, moves: &[u8], fused: bool) -> (Vec<u8>, usize) {
    let [eye, p1, du, dv] = camera(moves, 1600. / 900.);
    let palette: [u32; 257] = std::array::from_fn(|i| heat(i as f32 / 256.));
    let pixels = super::frame(1600, 900, |x, y| {
        let p = add(
            add(p1, scale(du, x as f32 / 1600.)),
            scale(dv, y as f32 / 900.),
        );
        let mut r = Ray::new(eye, unit(sub(p, eye)), FAR);
        let cost = tree.intersect_mesh_with_fma(&mut r, fused);
        if r.hit.t == FAR {
            0xffffff
        } else {
            palette[(cost as usize).min(256)]
        }
    });
    (pixels, tree.node_count() as usize)
}

// tiny_bvh_raybundle.cpp. A 16x16 tile contains four contiguous 64-ray bundles.
pub struct Bundle {
    tree: CpuBvh<'static, 4>,
    normals: Vec<Vec3>,
}
impl Bundle {
    pub fn load(bytes: &[u8]) -> Self {
        let mesh: Vec<_> = super::narrow::triangles(bytes).collect();
        let normals = mesh
            .iter()
            .map(|&[a, b, c]| unit(cross(sub(b, a), sub(a, c))))
            .collect();
        Self {
            tree: CpuBvh::build_hq(&mesh, 0),
            normals,
        }
    }
    pub fn draw(&self, moves: &[u8]) -> (Vec<u8>, usize) {
        let [eye, p1, du, dv] = camera(moves, 1.);
        let pixels = super::rows(800, 800, 16, |start, chunk| {
            for (strip, band) in chunk
                .as_chunks_mut::<{ 800 * 4 * 4 }>()
                .0
                .iter_mut()
                .enumerate()
            {
                for x in (0..800).step_by(16) {
                    let mut batch = std::array::from_fn(|i| {
                        let u = (x + i % 16) as f32 / 800.;
                        let v = (start + strip * 4 + i / 16) as f32 / 800.;
                        let p = add(add(p1, scale(du, u)), scale(dv, v));
                        Ray::new(eye, unit(sub(p, eye)), FAR)
                    });
                    self.tree.intersect_bundle(&mut batch);
                    for (i, r) in batch.iter().enumerate() {
                        let color = if r.hit.t < FAR {
                            let mut n = self.normals[r.hit.prim as usize];
                            if super::narrow::dot(n, r.direction) > 0. {
                                n = scale(n, -1.);
                            }
                            n.map(|a| (a + 1.) * 0.5)
                        } else {
                            [0.6, 0.7, 1.]
                        };
                        let [r, g, b] = color.map(|x| (255. * x) as u32);
                        let j = (x + i % 16 + 800 * (i / 16)) * 4;
                        band[j..j + 4].copy_from_slice(&((r << 16) | (g << 8) | b).to_ne_bytes());
                    }
                }
            }
        });
        (pixels, self.tree.node_count())
    }
}
