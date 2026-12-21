// Sponza refit, primary, shadow and diffuse sections of tiny_bvh_speedtest.cpp.
#[path = "speedtest/scene.rs"]
mod scene;
use scene::{Batches, Layout};
use std::time::{Duration, Instant};
use tinybvh_rust::{BuildSettings, CpuKernel};

// As in TestRays and TestShadowRays, warm view zero and measure 2, 1, 0.
// Restore the input before timing so each closest-hit query starts at FAR.
fn rate<R: Copy>(source: [&[R]; 3], mut query: impl FnMut(&mut [R])) -> f64 {
    let mut work = source[0].to_vec();
    query(&mut work);
    let mut elapsed = Duration::ZERO;
    for batch in source.into_iter().rev() {
        work.copy_from_slice(batch);
        let start = Instant::now();
        query(&mut work);
        elapsed += start.elapsed();
    }
    3. * work.len() as f64 / elapsed.as_secs_f64() / 1e6
}
fn measure<R: Copy>(layout: Layout<'_, R>, input: &Batches<R>) {
    let trace = |rays: &mut [R]| {
        std::hint::black_box((layout.intersect)(rays));
    };
    let primary = rate([&input.primary; 3], trace);
    let shadow = rate(input.shadow.each_ref().map(Vec::as_slice), |rays| {
        std::hint::black_box((layout.occlude)(rays));
    });
    let diffuse = rate(input.diffuse.each_ref().map(Vec::as_slice), trace);
    println!(
        "{:<18} {primary:9.2} {shadow:9.2} {diffuse:9.2}",
        layout.name
    );
}

fn main() {
    let mesh = scene::sponza();
    println!("Crytek Sponza, {} triangles", mesh.len());
    let mut cfg = BuildSettings::default();
    let mut kernel = CpuKernel::native();
    for option in std::env::args().skip(1) {
        match option.as_str() {
            "--scalar" => {
                kernel = CpuKernel::Scalar;
                cfg.simd = None;
            }
            "--serial" => cfg.threads = 1,
            _ => panic!("expected --serial or --scalar"),
        }
    }
    let (tree, stats) = scene::refits(&mesh, BuildSettings { threads: 1, ..cfg });
    for (name, duration, sah) in stats {
        println!(
            "{name:5} refit  {:7.2} ms  SAH {sah:.2}",
            duration.as_secs_f64() * 1000.
        );
    }
    let mut rays: Vec<_> = scene::primary().step_by(8).collect();
    let fused = cfg!(any(target_arch = "aarch64", target_feature = "fma"));
    tree.intersect_mesh_batch_with_fma(&mut rays, cfg.threads, fused);
    println!(
        "{} rays per batch, {kernel:?}, {} workers",
        rays.len(),
        if cfg.threads == 0 {
            std::thread::available_parallelism().map_or(1, usize::from)
        } else {
            cfg.threads
        }
    );
    // GCC evaluates the three rand() calls right-to-left, Apple Clang left-to-right.
    let batches = Batches::from_hits(&mesh, rays, cfg!(target_os = "linux"));
    println!(
        "{:<18} {:>9} {:>9} {:>9}",
        "Mrays/s", "primary", "shadow", "diffuse"
    );
    scene::reference(&tree, cfg.threads, fused, |layout| {
        measure(layout, &batches)
    });
    drop(tree);
    {
        let double = batches.widen();
        scene::double_precision(&mesh, cfg.threads, kernel, |layout, _| {
            measure(layout, &double)
        });
    }
    scene::spatial(&mesh, cfg, kernel, fused, |layout| {
        measure(layout, &batches)
    });
}
