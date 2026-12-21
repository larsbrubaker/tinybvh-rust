#[path = "host.rs"]
mod host;
use host::{Camera, Scene, SCRATCH};
use std::{env, error::Error, fs, io::Write, path::PathBuf};

pub fn run(width: u32) -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let (mut x, mut y) = (640, 360);
    let mut units = 1;
    let mut threads = 0;
    let mut out = None;
    while let Some(key) = args.next() {
        match key.as_str() {
            "--serial" => threads = 1,
            "--mouse" => {
                x = args.next().ok_or("missing mouse x")?.parse()?;
                y = args.next().ok_or("missing mouse y")?.parse()?;
            }
            "--units" => units = args.next().ok_or("missing compute unit count")?.parse()?,
            "--out" => {
                out = Some(PathBuf::from(
                    args.next().ok_or("missing export directory")?,
                ))
            }
            _ => return Err("expected [--serial] [--mouse X Y] [--units N] [--out DIR]".into()),
        }
    }
    if !(1..=65535).contains(&units) {
        return Err("compute units must be in 1..=65535".into());
    }
    let scene = Scene::load()?;
    let (tree, nodes) = scene.build(width, threads);
    let mut camera = Camera::default();
    let launches = camera.tick(&[], 1. / 32., units);
    let (ray, point) = camera.pick(&tree, x, y);
    let layout = if width == 4 { "BOX32" } else { "GFX12" };
    println!("AMD {layout} host only. No device code executed.");
    println!(
        "{} triangles, {} node bytes, {} blue noise bytes",
        scene.tris.len() / 48,
        nodes.len(),
        scene.noise.len()
    );
    println!(
        "{} launches planned for {units} compute units, {} scratch bytes",
        launches.len(),
        SCRATCH.iter().sum::<u32>()
    );
    if ray.hit.t == tinybvh_rust::FAR {
        println!("Mouse ({x}, {y}) missed the scene");
    } else {
        println!(
            "Mouse ({x}, {y}) hit primitive {} at {point:?}",
            ray.hit.prim
        );
    }
    if let Some(dir) = out {
        fs::create_dir_all(&dir)?;
        fs::write(dir.join("nodes.bin"), nodes)?;
        fs::write(dir.join("triangles.bin"), scene.tris)?;
        fs::write(dir.join("noise.bin"), scene.noise)?;
        let mut schedule = fs::File::create(dir.join("dispatch.txt"))?;
        writeln!(schedule,"# {layout} kernel, global x/y, local x (0 = auto), argument words (buffers in allocation order)")?;
        writeln!(
            schedule,
            "# buffers 0-4 pixels, rays in, rays out, connections, accumulator (bytes {SCRATCH:?})"
        )?;
        writeln!(
            schedule,
            "# buffers 5-7 noise.bin, nodes.bin (128-byte aligned), triangles.bin"
        )?;
        for launch in launches {
            let [gx, gy, local] = launch.grid;
            write!(schedule, "{} {gx} {gy} {local}", launch.name)?;
            for arg in launch.args {
                write!(schedule, " {arg:08x}")?;
            }
            writeln!(schedule)?;
        }
    }
    Ok(())
}
