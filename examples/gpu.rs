//! Progressive rendering of tiny_bvh_gpu.cpp, using native CPU workers and the GPU
//! buffer layout. Writes a portable pixmap. Run from the repository root:
//! cargo run --release --example gpu -- --samples 8 target/sponza.ppm
#[path = "gpu/scene.rs"]
mod scene;
use std::{
    fs::File,
    io::{self, BufWriter, Write},
};
use tinybvh_rust::BuildSettings;

fn main() -> io::Result<()> {
    let mut cfg = BuildSettings::default();
    let mut output = None;
    let mut args = std::env::args().skip(1);
    let mut samples = 1;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--scalar" => cfg.simd = None,
            "--serial" => cfg.threads = 1,
            "--samples" => {
                samples = args
                    .next()
                    .and_then(|v| v.parse::<std::num::NonZeroU32>().ok())
                    .ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidInput,
                            "--samples requires a positive integer",
                        )
                    })?
                    .get()
            }
            _ if output.is_none() => output = Some(arg),
            _ => panic!("expected [--serial] [--scalar] [--samples N] [output.ppm]"),
        }
    }
    let scene = scene::Scene::load(cfg);
    let pick = scene.pick(640, 360);
    println!(
        "{} triangles, {} GPU nodes, center primitive {}",
        scene.order.len(),
        scene.gpu.nodes().len(),
        pick[3]
    );
    let pixels = scene.frame(
        1280,
        720,
        cfg.threads,
        std::iter::repeat_n((&[][..], 0.), samples as usize),
        |_, _| {},
    );
    let hits = pixels
        .iter()
        .filter(|p| p.path[12] != tinybvh_rust::FAR.to_bits())
        .count();
    println!("{samples} samples, {hits} primary hits in last sample");
    let mut file = BufWriter::new(File::create(
        output.unwrap_or_else(|| "target/sponza.ppm".into()),
    )?);
    file.write_all(b"P6\n1280 720\n255\n")?;
    for item in pixels {
        file.write_all(&item.pixel(samples).to_be_bytes()[1..])?;
    }
    file.flush()
}
