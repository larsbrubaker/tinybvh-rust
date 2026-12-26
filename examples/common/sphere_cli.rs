#[path = "spheres.rs"]
mod spheres;
use std::{
    fs,
    io::{self, Write},
    path::PathBuf,
};

// Only the AGG explorer overrides the example camera.
fn lens(_: [f32; 3], _: [f32; 3]) -> Option<spheres::Lens> {
    None
}

pub fn run(name: &str, double: bool, instanced: bool) -> io::Result<()> {
    let mut out = PathBuf::from("target").join(name);
    let mut args = std::env::args_os().skip(1);
    let mut animate = false;
    while let Some(arg) = args.next() {
        if arg == "--sequence" {
            animate = true;
        } else if arg == "--out" {
            out = args
                .next()
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "missing output directory")
                })?
                .into();
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected --sequence or --out DIR",
            ));
        }
    }
    let data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("cpp-reference/testdata");
    let room = fs::read(data.join("cryteksponza.bin"))?;
    let bunny = if instanced {
        fs::read(data.join("bunny.bin"))?
    } else {
        Vec::new()
    };
    fs::create_dir_all(&out)?;
    let steps: &[spheres::Step] = if animate { &spheres::STEPS } else { &[] };
    spheres::sequence(&room, double, &bunny, steps, |tick, pixels, nodes| {
        let file = out.join(format!("{name}-{tick:02}.ppm"));
        let mut writer = io::BufWriter::new(fs::File::create(&file)?);
        writer.write_all(b"P6\n800 600\n255\n")?;
        for &word in pixels.as_chunks::<4>().0 {
            let [_, r, g, b] = u32::from_ne_bytes(word).to_be_bytes();
            writer.write_all(&[r, g, b])?;
        }
        writer.flush()?;
        println!("{}  {nodes} nodes", file.display());
        Ok(())
    })
}
