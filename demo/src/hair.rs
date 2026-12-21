use super::hud;
use glam::Vec3;
use wasm_bindgen::prelude::*;

#[path = "../../examples/gpu_hair/render.rs"]
mod render;
#[path = "../../examples/gpu_hair/scene.rs"]
mod scene;

#[wasm_bindgen]
pub struct HairView(scene::Hair);

fn camera() -> ([[f32; 3]; 4], Option<[f32; 3]>) {
    let dir = Vec3::new(-1., -0.1, 0.5).normalize();
    let Some(l) = hud::lens_at(Vec3::new(35., 5., -20.), dir, 40.) else {
        return (scene::camera(), None);
    };
    let c = if l.ortho { l.eye } else { l.eye + 1.2 * l.dir };
    let (r, u) = (l.right, l.up);
    (
        [l.eye, c - r + u, c + r + u, c - r - u].map(|v| v.to_array()),
        l.ortho.then_some(l.dir.to_array()),
    )
}

#[wasm_bindgen]
impl HairView {
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: &[u8]) -> Result<HairView, JsValue> {
        Ok(Self(scene::Hair::load(bytes)?))
    }
    pub fn camera(&self) -> Vec<f32> {
        let (plane, dir) = camera();
        let mut data = Vec::with_capacity(20);
        for v in plane {
            data.extend(v);
            data.push(0.);
        }
        data.extend(dir.unwrap_or_default());
        data.push(if dir.is_some() { 1. } else { 0. });
        data
    }
    pub fn nodes(&self) -> usize {
        self.0.nodes.len()
    }
    pub fn strands(&self) -> usize {
        self.0.bounds.len()
    }
    pub fn segments(&self) -> usize {
        self.0.vertices.len() - self.strands()
    }
    pub fn tree(&self) -> Vec<u8> {
        self.0.nodes.iter().flat_map(|n| n.to_ne_bytes()).collect()
    }
    pub fn order(&self) -> Vec<u32> {
        self.0.indices.clone()
    }
    pub fn ranges(&self) -> Vec<u32> {
        self.0
            .strands
            .iter()
            .enumerate()
            .flat_map(|(i, &[first, count])| {
                let (offset, len) = scene::indices::segment_span(first, count, i as u32);
                [offset, len]
            })
            .collect()
    }
    pub fn curves(&self) -> Vec<f32> {
        (0..self.strands())
            .flat_map(|i| self.0.segments(i))
            .flat_map(render::curve_words)
            .collect()
    }
    pub fn reciprocal_table(&self) -> Vec<u8> {
        include_bytes!("../../examples/gpu_hair/m5-recip.bin").to_vec()
    }
    pub fn trace(&self, width: usize) -> Result<Vec<u32>, JsValue> {
        if !matches!(width, 64 | 320 | 640 | 1280) {
            return Err("Unsupported hair frame size".into());
        }
        let (plane, dir) = camera();
        Ok(render::view(&self.0, width, width * 9 / 16, 1, plane, dir).into_flattened())
    }
}
