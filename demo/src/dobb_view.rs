// tiny_bvh_dobb_test.cpp, first golden-angle camera, Sponza, LEAFXRAY.
use super::narrow::{add, dot, scale, sub, unit};
use tinybvh_rust::{Bvh, DobbBvh, Triangle};

pub fn mesh(bytes: &[u8]) -> Vec<Triangle> {
    super::narrow::triangles(bytes).collect()
}
pub fn build(mesh: &[Triangle]) -> DobbBvh<'_> {
    // InitBvhs deliberately keeps nodes without leaf slots in the world frame.
    DobbBvh::from_bvh(Bvh::build(mesh), true)
}
pub fn render(tree: &DobbBvh<'_>, mesh: &[Triangle]) -> Vec<u8> {
    let mut sum = [0f64; 3];
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for v in mesh.as_flattened() {
        for i in 0..3 {
            sum[i] += f64::from(v[i]);
            lo[i] = lo[i].min(v[i]);
            hi[i] = hi[i].max(v[i]);
        }
    }
    let center = sum.map(|x| (x / (mesh.len() * 3) as f64) as f32);
    let extent = sub(hi, lo);
    let distance = dot(extent, extent).sqrt() * 0.5 * 0.15;
    let height = 1f32 - 1. / 25.;
    let direction = [(1. - height * height).sqrt(), height, 0.];
    let camera = super::viewer::camera_at(
        1.,
        add(center, scale(direction, distance)),
        unit(direction.map(|x| -x)),
        distance,
    );
    // Secondary and shadow rays affect only the separate heatmap mode.
    super::frame(400, 400, |x, y| {
        let mut ray = camera(x as f32 / 400., y as f32 / 400.);
        let mut leaves = 0u32;
        tree.intersect_with_visit(&mut ray, |_, slot| leaves += u32::from(slot.is_some()));
        let channel = |v: f32| ((v * leaves as f32).sqrt() * 255.).min(255.) as u32;
        channel(0.01) << 16 | channel(0.02) << 8 | channel(0.04)
    })
}

#[cfg(target_arch = "wasm32")]
mod web {
    use super::*;
    use wasm_bindgen::prelude::*;
    self_cell::self_cell!(
        struct Scene {
            owner: Vec<Triangle>,
            #[covariant]
            dependent: DobbBvh,
        }
    );
    #[wasm_bindgen]
    pub struct DobbView(Scene);
    #[wasm_bindgen]
    impl DobbView {
        #[wasm_bindgen(constructor)]
        pub fn new(bytes: &[u8]) -> Result<DobbView, JsValue> {
            if bytes.len() != 4 + 262267 * 48 {
                return Err("Invalid Sponza mesh".into());
            }
            Ok(Self(Scene::new(mesh(bytes), |v| build(v))))
        }
        pub fn nodes(&self) -> usize {
            self.0.borrow_dependent().nodes().len()
        }
        pub fn render(&self) -> Vec<u8> {
            let mut pixels = render(self.0.borrow_dependent(), self.0.borrow_owner());
            for p in pixels.as_chunks_mut::<4>().0 {
                p.swap(0, 2);
                p[3] = 255
            }
            pixels
        }
    }
}
