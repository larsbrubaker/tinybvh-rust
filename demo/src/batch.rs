use super::{minimal, Viewer};
use tinybvh_rust::{BuildSettings, CwBvh, CwFormat, GpuBvh, Ray, SahCosts, FAR};
use wasm_bindgen::prelude::*;

enum Layout {
    Binary(GpuBvh),
    Wide(CwBvh),
}

#[wasm_bindgen]
pub struct Batch {
    gpu: Layout,
    rays: Vec<Ray>,
}
#[wasm_bindgen]
impl Viewer {
    pub fn amd_nodes(&self) -> Vec<u32> {
        let hardware = tinybvh_rust::Amd4Bvh::build_hq(self.0.borrow_owner(), 1);
        hardware.blocks().as_flattened().to_vec()
    }
    pub fn batch(&self, wide: bool, precomputed: bool) -> Batch {
        let mut random = minimal::stream();
        // Continue the exact input stream after the 12 draws per triangle.
        for _ in 0..8192 * 12 {
            random();
        }
        let rays = (0..1024)
            .map(|i| {
                let mut o = [0.5, 0.5, -1.];
                let mut d = [0.1, random() - 0.5, 2.];
                // Keep the first half of minimal_gpu. Widen the remaining fan
                // and mirror it to exercise misses and all traversal octants.
                if wide && i >= 512 {
                    if i & 1 != 0 {
                        d[0] = -d[0];
                    }
                    if i & 2 != 0 {
                        d[1] = -d[1];
                    }
                    if i & 4 != 0 {
                        o[2] = 2.;
                        d[2] = -2.;
                    }
                    d[1] *= 3.;
                }
                Ray::new(o, d, FAR)
            })
            .collect();
        let gpu = if wide {
            let format = CwFormat {
                precomputed,
                avx2_order: false,
            };
            Layout::Wide(format.build(
                self.0.borrow_owner(),
                BuildSettings {
                    threads: 1,
                    simd: None,
                    use_spatial_splits: true,
                    costs: SahCosts {
                        traversal: 1.75,
                        intersection: 0.625,
                    },
                    ..Default::default()
                },
            ))
        } else {
            Layout::Binary(GpuBvh::from_bvh(self.0.borrow_dependent().binary()))
        };
        Batch { gpu, rays }
    }
}
pub(super) fn ray_words(r: Ray) -> [u32; 16] {
    let mut data = [0; 16];
    for (v, offset) in [(r.origin, 0), (r.direction, 4), (r.reciprocal(), 8)] {
        data[offset..offset + 3].copy_from_slice(&v.map(f32::to_bits));
    }
    data[3] = r.mask;
    data[12..].copy_from_slice(&[
        r.hit.t.to_bits(),
        r.hit.u.to_bits(),
        r.hit.v.to_bits(),
        r.hit.prim,
    ]);
    data
}
#[wasm_bindgen]
impl Batch {
    pub fn nodes(&self) -> Vec<u8> {
        match &self.gpu {
            Layout::Binary(tree) => tree.node_bytes(),
            Layout::Wide(tree) => bytes(tree.node_blocks()),
        }
    }
    pub fn vertices(&self) -> Vec<u8> {
        match &self.gpu {
            Layout::Binary(tree) => tree.vertex_bytes(),
            Layout::Wide(tree) => bytes(tree.triangle_blocks()),
        }
    }
    pub fn input(&self) -> Vec<u32> {
        self.records(false)
    }
    pub fn reference(&self) -> Vec<u32> {
        self.records(true)
    }
}

fn bytes(blocks: &[[u32; 4]]) -> Vec<u8> {
    blocks
        .iter()
        .flatten()
        .flat_map(|w| w.to_le_bytes())
        .collect()
}

impl Batch {
    // Wide layouts append one bounded shadow query per primary. Its t slot
    // carries the boolean as a float so the shader can also report overflow.
    fn records(&self, trace: bool) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.rays.len() * 16);
        for mut ray in self.rays.iter().copied() {
            if trace {
                match &self.gpu {
                    Layout::Binary(tree) => tree.intersect(&mut ray),
                    Layout::Wide(tree) => tree.intersect(&mut ray),
                };
            }
            out.extend(ray_words(ray));
        }
        if let Layout::Wide(tree) = &self.gpu {
            for (i, mut ray) in self.rays.iter().copied().enumerate() {
                ray.hit.t = 0.5 + (i % 32) as f32 / 64.;
                if trace {
                    ray.hit.t = if tree.is_occluded(&ray) { 1. } else { 0. };
                }
                out.extend(ray_words(ray));
            }
        }
        out
    }
}
