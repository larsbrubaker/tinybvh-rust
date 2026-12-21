//! Render the TinyScene foliage example to PNG using the local submodule assets.
use std::path::Path;
use tinybvh_scene::{foliage::*, worker_count, Result};
fn main() -> Result<()> {
    let mode = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "masked".to_string());
    if !matches!(mode.as_str(), "masked" | "raw" | "voxel") {
        return Err("expected masked, raw or voxel".into());
    }
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cpp-reference/testdata");
    let scene = load(&data, mode != "raw")?;
    let sky = Sky::load(&data)?;
    let trees = scene.build();
    let instances = scene.instances(&trees);
    let tlas = tinybvh_rust::Bvh::build_instances(&instances);
    let renderer = Renderer {
        scene: &scene,
        tlas: &tlas,
        sky: &sky,
    };
    let volume = (mode == "voxel").then(|| renderer.voxelize());
    let pixels = renderer.render(volume.as_ref(), worker_count());
    let bytes: Vec<_> = pixels
        .into_iter()
        .flat_map(|c| (c | 0xff000000).to_le_bytes())
        .collect();
    let path = format!("foliage-{mode}.png");
    image::save_buffer(
        &path,
        &bytes,
        WIDTH as u32,
        HEIGHT as u32,
        image::ColorType::Rgba8,
    )?;
    println!("Saved {path}");
    Ok(())
}
