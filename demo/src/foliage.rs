use super::hud;
use glam::Vec3;
use std::collections::HashMap;
use tinybvh_rust::{Bvh, CpuBvh};
use tinybvh_scene::{foliage::*, Scene};

type Trees<'a> = Vec<CpuBvh<'a, 4>>;
self_cell::self_cell!(
    struct Built {
        owner: Scene,
        #[covariant]
        dependent: Trees,
    }
);

#[derive(Default)]
pub struct FoliageView {
    files: HashMap<String, Vec<u8>>,
    built: Option<Built>,
    sky: Option<Sky>,
    volume: Option<Volume>,
    projection: Vec<u32>,
}
impl FoliageView {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn file(&mut self, path: String, bytes: Vec<u8>) {
        self.files.insert(path, bytes);
    }
    pub fn projection(&mut self, deltas: &[u32]) -> Result<(), String> {
        if deltas.len() != WIDTH * HEIGHT {
            return Err("Invalid projection size".into());
        }
        let mut index = 0u32;
        self.projection.clear();
        for delta in deltas {
            index = index.wrapping_add(*delta);
            if index >= 5000 * 2500 {
                return Err("Invalid sky index".into());
            }
            self.projection.push(index);
        }
        Ok(())
    }
    pub fn build(&mut self, hdr: &[u8], masked: bool, voxel: bool) -> Result<usize, String> {
        let gltf = self
            .files
            .remove("scene.gltf")
            .ok_or("Missing mango tree")?;
        let scene = Scene::decode(&gltf, WORLD, masked.then_some("leaves"), |uri| {
            self.files
                .remove(uri)
                .ok_or_else(|| format!("Missing {uri}").into())
        })
        .map_err(|e| e.to_string())?;
        let built = Built::new(scene, |scene| scene.build());
        let sky = Sky::decode(hdr)
            .map_err(|e| e.to_string())?
            .with_projection(tinybvh_scene::portable::sky);
        self.volume = voxel.then(|| with_renderer(&built, &sky, |r| r.voxelize()));
        let count = built
            .borrow_dependent()
            .iter()
            .map(CpuBvh::node_count)
            .sum();
        self.built = Some(built);
        self.sky = Some(sky);
        Ok(count)
    }
    pub fn draw(&self) -> Result<Vec<u32>, String> {
        let camera = hud::lens_at(
            Vec3::from(EYE),
            Vec3::new(0.826, -0.438, -0.356).normalize(),
            26.,
        )
        .map(|l| {
            Camera::new(
                l.eye.to_array(),
                l.dir.to_array(),
                l.right.to_array(),
                l.up.to_array(),
                l.ortho,
            )
        })
        .unwrap_or_default();
        let mut pixels = with_renderer(
            self.built.as_ref().ok_or("Missing scene")?,
            self.sky.as_ref().ok_or("Missing sky")?,
            |r| {
                r.projected_view(
                    &camera,
                    self.volume.as_ref(),
                    crate::workers(),
                    Some(&self.projection),
                )
            },
        );
        for p in &mut pixels {
            *p |= 0xff000000
        }
        Ok(pixels)
    }
}
fn with_renderer<T>(built: &Built, sky: &Sky, run: impl FnOnce(Renderer<'_>) -> T) -> T {
    let scene = built.borrow_owner();
    let instances = scene.instances(built.borrow_dependent());
    let tlas = Bvh::build_instances(&instances);
    run(Renderer {
        scene,
        tlas: &tlas,
        sky,
    })
}
