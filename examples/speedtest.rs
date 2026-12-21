// Sponza refit and primary-ray sections of the upstream speedtest.
#[path = "speedtest/scene.rs"]
mod scene;
use std::time::Instant;
use tinybvh_rust::{BuildSettings, FAR};

fn main() {
    let mesh = scene::sponza();
    println!("Crytek Sponza, {} triangles", mesh.len());
    let cfg = BuildSettings {
        threads: 1,
        ..Default::default()
    };
    let (tree, stats) = scene::refits(&mesh, cfg);
    for (name, duration, sah) in stats {
        println!(
            "{name:5} refit  {:7.2} ms  SAH {sah:.2}",
            duration.as_secs_f64() * 1000.
        );
    }
    let mut rays: Vec<_> = scene::primary().step_by(8).collect();
    let start = Instant::now();
    tree.intersect_batch(&mut rays, 0);
    let elapsed = start.elapsed();
    let hits = rays.iter().filter(|r| r.hit.t < FAR).count();
    println!(
        "BVH2 f32  {} primary rays, {hits} hits, {:.2} Mrays/s",
        rays.len(),
        rays.len() as f64 / elapsed.as_secs_f64() / 1e6
    );

    scene::double_precision(&mesh, &rays, 0, |name, sah, duration, rays, costs| {
        let hits = rays
            .iter()
            .filter(|r| r.hit.t < tinybvh_rust::double::FAR)
            .count();
        let avg = costs.iter().map(|&x| x as f64).sum::<f64>() / rays.len() as f64;
        println!(
            "{name}  {hits} hits, {:.2} Mrays/s, SAH {sah:.2}, mean cost {avg:.2}",
            rays.len() as f64 / duration.as_secs_f64() / 1e6
        );
    });
}
