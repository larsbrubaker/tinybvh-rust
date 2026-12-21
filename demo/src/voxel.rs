// tiny_bvh_voxel.cpp, with gzip handled by the browser or test driver.
use super::narrow::{dot, unit};
use tinybvh_rust::{VoxelSet, FAR};

pub fn load(bytes: &[u8]) -> Result<(VoxelSet, usize), &'static str> {
    let (words, tail) = bytes.as_chunks::<4>();
    let [x, y, z, values @ ..] = words else {
        return Err("Missing voxel dimensions");
    };
    let [x, y, z] = [*x, *y, *z].map(|v| u32::from_le_bytes(v) as usize);
    if !tail.is_empty()
        || values.is_empty()
        || x.checked_mul(y).and_then(|n| n.checked_mul(z)) != Some(values.len())
    {
        return Err("Invalid voxel dimensions");
    }
    let mut grid = VoxelSet::new();
    let mut count = 0;
    for k in 0..z.min(256) {
        for j in 0..y.min(256) {
            let start = x * (j + y * k);
            for (i, &raw) in values[start..start + x.min(256)].iter().enumerate() {
                let v = u32::from_le_bytes(raw);
                if v != 0 {
                    grid.set(i, j, k, v);
                    count += 1;
                }
            }
        }
    }
    grid.update_top_grid();
    Ok((grid, count))
}
pub fn render(grid: &VoxelSet) -> Vec<u8> {
    let camera = super::viewer::camera_at(
        1.,
        [0.15, 0.354, -0.105],
        unit([0.350, -0.402, 0.717]),
        0.45,
    );
    let light = unit([1., 2., -3.]);
    super::pixels(|x, y| {
        let mut ray = camera(x as f32 / 800., y as f32 / 600.);
        grid.intersect(&mut ray);
        if ray.hit.t >= FAR {
            return 0xff00ff;
        }
        let brightness = dot(grid.normal(&ray), light).max(0.);
        let channel = |bit: u32| {
            (((ray.hit.prim >> bit) & 255) as f32 * (1. / 255.) * brightness * 255.) as u32
        };
        channel(0) | (channel(8) << 8) | (channel(16) << 16)
    })
}
#[cfg(target_arch = "wasm32")]
mod web {
    use super::*;
    use wasm_bindgen::prelude::*;
    #[wasm_bindgen]
    pub struct VoxelView(VoxelSet, usize);
    #[wasm_bindgen]
    impl VoxelView {
        #[wasm_bindgen(constructor)]
        pub fn new(bytes: &[u8]) -> Result<VoxelView, JsValue> {
            let (grid, count) = load(bytes)?;
            Ok(Self(grid, count))
        }
        pub fn nodes(&self) -> usize {
            self.0.brick_count()
        }
        pub fn voxels(&self) -> usize {
            self.1
        }
        pub fn render(&self) -> Vec<u8> {
            let mut pixels = render(&self.0);
            for p in pixels.as_chunks_mut::<4>().0 {
                p.swap(0, 2);
                p[3] = 255
            }
            pixels
        }
    }
}
