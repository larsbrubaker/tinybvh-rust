//! Render the initial OBJ view from tiny_bvh_gltf.cpp to a binary PPM.
//! cargo run --release --example gltf > scene.ppm
//! Options: --obj mesh.obj --sky fairytale.jpeg --camera camera.bin
//! --save-camera camera.bin --save-sky sky.bin --cache-textures. Use --sky with an RGB JPEG, PNG, Radiance HDR or TinyScene cache.
#[path = "gltf/scene.rs"]
mod scene;
use scene::*;
use std::{
    fs,
    io::{self, Write},
    path::Path,
};
use tinybvh_rust::{Bvh, Instance};

fn main() -> io::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let mut obj = None;
    let mut cache_textures = false;
    let mut sky = std::path::PathBuf::from("cpp-reference/testdata/fairytale.jpeg");
    let mut save_sky = None;
    let mut save = None;
    let mut camera = Camera::default();
    while let Some(arg) = args.next() {
        if arg == "--cache-textures" {
            cache_textures = true;
            continue;
        }
        let path = args
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing path"))?;
        match arg.to_str() {
            Some("--obj") => obj = Some(path),
            Some("--sky") => sky = path.into(),
            Some("--save-sky") => save_sky = Some(std::path::PathBuf::from(path)),
            Some("--camera") => camera = Camera::load(&fs::read(path)?)?,
            Some("--save-camera") => save = Some(path),
            _ => return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected --obj, --cache-textures, --sky, --save-sky, --camera or --save-camera",
            )),
        }
    }
    let sky = Sky::load(&sky, save_sky.as_deref())?;
    let mesh = match obj {
        Some(path) => Mesh::load(Path::new(&path), cache_textures)?,
        None => {
            eprintln!("Using Suzanne from the pin because dragon.obj is absent");
            Mesh::parse(&fixture(&fs::read("cpp-reference/testdata/suzanne.bin")?)?)?
        }
    };
    let blas = Bvh::build(&mesh.positions);
    let instances = [Instance::new(&blas, world())];
    let tlas = Bvh::build_instances(&instances);
    let renderer = Renderer {
        tlas: &tlas,
        mesh: &mesh,
        sky: Some(&sky),
    };
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(out, "P6\n{WIDTH} {HEIGHT}\n255")?;
    for pixel in renderer.render(&camera) {
        out.write_all(&pixel.to_le_bytes()[..3])?;
    }
    out.flush()?;
    if let Some(path) = save {
        fs::write(path, camera.to_bytes())?;
    }
    Ok(())
}
