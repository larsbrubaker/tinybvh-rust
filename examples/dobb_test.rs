//! Native tiny_bvh_dobb_test.cpp camera sweep. Writes both layouts and
//! separate primary, secondary and shadow statistics for each viewpoint.
//! Use --reverse-rng for C++ compilers evaluating arguments right to left.
#[path = "dobb_test/render.rs"]
mod render;
#[path = "dobb_test/report.rs"]
mod report;
#[path = "dobb_test/scene.rs"]
mod scene;
#[path = "dobb_test/tile.rs"]
mod tile;
#[path = "dobb_test/traverse.rs"]
mod traverse;

use std::{fs, io::Write, path::PathBuf, thread};
use tinybvh_rust::{Bvh, DobbBvh, DobbOptions};
use traverse::{Layout, Stats};

fn frame(view: render::View<'_>, spp: u32, workers: usize) -> (Vec<u8>, [Stats; 3]) {
    let mut tiles = render::tiles();
    let mut total = [Stats::default(); 3];
    let mut rgb = Vec::with_capacity(400 * 400 * 3);
    for sample in 1..=spp {
        let (pixels, stats) = view.frame(&mut tiles, sample, workers);
        render::add_stats(&mut total, stats);
        if sample == spp {
            for c in pixels {
                rgb.extend_from_slice(&c.to_be_bytes()[1..]);
            }
        }
    }
    (rgb, total)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut name = String::from("sponza");
    let mut data = PathBuf::from("cpp-reference/testdata");
    let mut output = PathBuf::from("target/dobb-sweep");
    let mut workers = thread::available_parallelism().map_or(1, usize::from);
    let mut views = 25usize;
    let mut spp = 8u32;
    let mut reverse = false;
    let mut heat = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut next = || args.next().ok_or("missing option value");
        match arg.as_str() {
            "--data" => data = next()?.into(),
            "--scene" => name = next()?,
            "--views" => views = next()?.parse()?,
            "--samples" => spp = next()?.parse()?,
            "--threads" => workers = next()?.parse()?,
            "--out" => output = next()?.into(),
            "--heatmap" => heat = true,
            "--reverse-rng" => reverse = true,
            _ => return Err(format!("unknown option {arg}").into()),
        }
    }
    if !(1..=25).contains(&views) || !(1..=8).contains(&spp) || workers == 0 {
        return Err("expected 1..25 views, 1..8 samples and positive threads".into());
    }
    let (_, radius, files) = scene::SCENES
        .into_iter()
        .find(|s| s.0 == name)
        .ok_or("unknown scene")?;
    let mesh = scene::load(&data, files)?;
    let cameras = scene::cameras(&mesh, radius);
    let mut tree = Bvh::build_with_threads(&mesh, workers);
    let (dobb, mut wide) = DobbBvh::from_bvh_with_source_nodes(
        &mut tree,
        DobbOptions {
            force_internal_aabb: true,
            threads: workers,
            ..Default::default()
        },
    );
    traverse::compress(&mut wide);
    fs::create_dir_all(&output)?;
    println!("layout,view,kind,rays,nodes,boxes,triangles");
    let mode = if heat { "heatmap" } else { "xray" };
    let title = scene::title(&name);
    let mut tables = report::hierarchy(&wide, &dobb);
    for (label, layout) in [
        ("mbvh8", Layout::Wide(&wide, tree.primitive_indices())),
        ("dobb", Layout::Oriented(&dobb)),
    ] {
        let mut aggregate = [Stats::default(); 3];
        for (i, camera) in cameras.iter().take(views).enumerate() {
            let view = render::View {
                layout,
                camera,
                mesh: &mesh,
                reverse,
                heat,
            };
            let (pixels, total) = frame(view, spp, workers);
            render::add_stats(&mut aggregate, total);
            let mut out =
                fs::File::create(output.join(format!("{name}-{label}-{mode}-{i:02}.ppm")))?;
            out.write_all(b"P6\n400 400\n255\n")?;
            out.write_all(&pixels)?;
            for (kind, s) in ["primary", "bounce", "shadow"].into_iter().zip(total) {
                println!(
                    "{label},{i},{kind},{},{},{},{}",
                    s.rays, s.nodes, s.boxes, s.triangles
                );
            }
        }
        report::traversal(
            &mut tables,
            &format!("{} BVH, scene: {title}", label.to_ascii_uppercase()),
            aggregate,
        );
    }
    fs::write(output.join(format!("{name}-{mode}.txt")), tables)?;
    Ok(())
}
