use super::{batch::ray_words, hud};
use glam::Vec3;
use tinybvh_rust::{Bvh, CwBvh, Ray, FAR};
use wasm_bindgen::prelude::*;

#[path = "../../examples/gpu2/scene.rs"]
mod scene;

#[wasm_bindgen]
pub struct Dragons {
    dragon: CwBvh,
    tlas: Vec<u8>,
    order: Vec<u32>,
    records: Vec<u8>,
}

#[wasm_bindgen]
impl Dragons {
    #[wasm_bindgen(constructor)]
    pub fn new(mesh: &[u8]) -> Result<Dragons, JsValue> {
        if mesh.len() != 4 + 48 * 871306 || mesh[..4] != 871306u32.to_le_bytes() {
            return Err("Invalid dragon mesh".into());
        }
        let dragon = scene::dragon(mesh, 1, false);
        let grid = scene::instances(&dragon);
        let tree = Bvh::build_instances_with_threads(&grid, 1);
        let tlas = tree
            .gpu_instance_nodes()
            .iter()
            .flat_map(|n| n.to_ne_bytes())
            .collect();
        let order = tree.primitive_indices().to_vec();
        let records = grid.iter().flat_map(|item| item.to_ne_bytes(1)).collect();
        Ok(Self {
            dragon,
            tlas,
            order,
            records,
        })
    }
    pub fn nodes(&self) -> usize {
        self.tlas.len() / 64
    }
    pub fn top(&self) -> Vec<u8> {
        self.tlas.clone()
    }
    pub fn indices(&self) -> Vec<u32> {
        self.order.clone()
    }
    pub fn placements(&self) -> Vec<u8> {
        self.records.clone()
    }
    pub fn wide(&self) -> Vec<u32> {
        self.dragon.node_blocks().as_flattened().to_vec()
    }
    pub fn triangles(&self) -> Vec<u32> {
        self.dragon.triangle_blocks().as_flattened().to_vec()
    }
    pub fn probes(&self) -> Vec<u32> {
        let (primary, shadow) = scene::probes();
        primary
            .into_iter()
            .chain(shadow)
            .flat_map(ray_words)
            .collect()
    }
    pub fn reference(&self) -> Vec<u32> {
        let grid = scene::instances(&self.dragon);
        let tree = Bvh::build_instances_with_threads(&grid, 1);
        scene::records(&tree, 1).into_flattened()
    }
    pub fn camera(&self) -> Vec<f32> {
        // The upstream default is above the entire grid looking away.
        // Start facing the grid and use its center as the shared orbit pivot.
        let eye = Vec3::new(7., 7., -8.);
        let lens = hud::lens_at(eye, Vec3::Z, 15.).unwrap_or(hud::Lens {
            eye,
            dir: Vec3::Z,
            right: Vec3::X,
            up: Vec3::Y * 0.8,
            ortho: false,
        });
        [
            lens.eye.extend(if lens.ortho { 1. } else { 0. }),
            lens.dir.extend(0.),
            lens.right.extend(0.),
            lens.up.extend(0.),
        ]
        .map(|v| v.to_array())
        .as_flattened()
        .to_vec()
    }
    // CPU inspection view when the browser cannot obtain a WebGPU adapter.
    pub fn preview(&self) -> Vec<u8> {
        let c = self.camera();
        let eye = Vec3::from_slice(&c);
        let dir = Vec3::from_slice(&c[4..]);
        let right = Vec3::from_slice(&c[8..]);
        let up = Vec3::from_slice(&c[12..]);
        let grid = scene::instances(&self.dragon);
        let tree = Bvh::build_instances_with_threads(&grid, 1);
        let mut pixels = Vec::with_capacity(320 * 180 * 4);
        for y in 0..180 {
            for x in 0..320 {
                let offset =
                    right * ((x as f32 + 0.5) / 160. - 1.) + up * (1. - (y as f32 + 0.5) / 90.);
                let (o, d) = if c[3] == 1. {
                    (eye + offset, dir)
                } else {
                    (eye, (dir * 1.2 + offset).normalize())
                };
                let mut r = Ray::new(o.to_array(), d.to_array(), FAR);
                tree.intersect(&mut r);
                let rgba = if r.hit.t == FAR {
                    [213, 213, 255, 255]
                } else {
                    let shade = (255. * (1. - r.hit.t / 40.).clamp(0., 1.)) as u8;
                    [shade / 2, shade, shade, 255]
                };
                pixels.extend(rgba);
            }
        }
        pixels
    }
}

#[path = "../../examples/gpu2/finalize.rs"]
mod finalize;

#[wasm_bindgen]
pub fn dragon_pixels(sum: &[f32], samples: u32) -> Result<Vec<u8>, JsValue> {
    finalize::rgba(sum, samples).map_err(JsValue::from_str)
}
