//! Render the initial OBJ view from tiny_bvh_gltf.cpp to a binary PPM.
//! cargo run --release --example gltf > scene.ppm
//! Options: --obj mesh.obj --sky fairytale.jpeg.bin --camera camera.bin
//! --save-camera camera.bin. Without a sky cache the background is black.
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
    let mut sky = None;
    let mut save = None;
    let mut camera = Camera::default();
    while let Some(arg) = args.next() {
        let path = args
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing path"))?;
        match arg.to_str() {
            Some("--obj") => obj = Some(fs::read_to_string(path)?),
            Some("--sky") => sky = Some(Sky::load(Path::new(&path))?),
            Some("--camera") => camera = Camera::load(&fs::read(path)?)?,
            Some("--save-camera") => save = Some(path),
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "expected --obj, --sky, --camera or --save-camera",
                ))
            }
        }
    }
    let obj = match obj {
        Some(text) => text,
        None => {
            eprintln!("Using Suzanne from the pin because dragon.obj is absent");
            fixture(&fs::read("cpp-reference/testdata/suzanne.bin")?)?
        }
    };
    let mesh = Mesh::parse(&obj)?;
    let blas = Bvh::build(&mesh.positions);
    let instances = [Instance::new(&blas, world())];
    let tlas = Bvh::build_instances(&instances);
    let renderer = Renderer {
        tlas: &tlas,
        mesh: &mesh,
        sky: sky.as_ref(),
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
