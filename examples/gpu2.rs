// The scene, traversal and shadow stages of tiny_bvh_gpu2.cpp.
#[path = "gpu2/finalize.rs"]
mod finalize;
#[path = "gpu2/path.rs"]
mod path;
#[path = "gpu2/scene.rs"]
mod scene;
#[path = "gpu2/wavefront.rs"]
mod wavefront;
use tinybvh_rust::{BuildSettings, Bvh, GpuBvh, FAR};

fn main() {
    let threads = if std::env::args().any(|s| s == "--serial") {
        1
    } else {
        0
    };
    let start = std::time::Instant::now();
    let mesh = std::fs::read("cpp-reference/testdata/dragon.bin").unwrap();
    let mut dragon = scene::dragon(&mesh, threads, false);
    let grid = scene::instances(&dragon);
    let tree = GpuBvh::build_instances_configured(
        &grid,
        BuildSettings {
            threads,
            ..Default::default()
        },
    );
    println!(
        "{} instances, {} TLAS nodes, {} dragon nodes built in {:.2?}",
        grid.len(),
        tree.nodes().len(),
        dragon.node_blocks().len() / 5,
        start.elapsed()
    );
    let start = std::time::Instant::now();
    let records = scene::records(tree.binary(), threads);
    println!(
        "{} rays, {} hits and {} blocked shadows in {:.2?}",
        records.len(),
        records.iter().filter(|r| r[0] != FAR.to_bits()).count(),
        records.iter().filter(|r| r[4] != 0).count(),
        start.elapsed()
    );

    let mut args = std::env::args_os();
    let output = args
        .any(|s| s == "--render")
        .then(|| args.next().expect("--render requires an output file"));
    if output.is_some() || std::env::args_os().any(|s| s == "--camera") {
        dragon.set_kernel(tinybvh_rust::CwKernel::OpenClFused);
        let grid = scene::instances(&dragon);
        let tree = Bvh::build_instances_with_threads(&grid, threads);
        let camera = path::Camera {
            eye: [7., 7., -8.],
            dir: [0., 0., 1.],
            right: [1., 0., 0.],
            up: [0., 0.8, 0.],
        };
        if let Some(file) = output {
            let render = wavefront::Render {
                width: 1280,
                height: 720,
                mesh: &mesh,
                noise: &std::fs::read("cpp-reference/testdata/blue_noise_128x128x8_2d.raw")
                    .unwrap(),
            };
            let mut sum = vec![[0.; 4]; 1280 * 720];
            let start = std::time::Instant::now();
            for spp in 1..=5 {
                render.accumulate(&tree, &camera, spp, &mut sum, threads);
            }
            let pixels = finalize::rgba(sum.as_flattened(), 5).unwrap();
            let mut ppm = b"P6\n1280 720\n255\n".to_vec();
            for p in pixels.as_chunks::<4>().0 {
                ppm.extend_from_slice(&p[..3]);
            }
            std::fs::write(&file, ppm).unwrap();
            println!("Rendered 5 samples to {file:?} in {:.2?}", start.elapsed());
            return;
        }
        let mut paths = camera.generate(1280, 720, 1);
        let start = std::time::Instant::now();
        path::extend(&tree, &mut paths, threads);
        println!(
            "{} CPU primary rays, {} hits in {:.2?}",
            paths.len(),
            paths.iter().filter(|r| r[12] != FAR.to_bits()).count(),
            start.elapsed()
        );
    }
}
