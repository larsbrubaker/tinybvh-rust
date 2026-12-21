// The scene, traversal and shadow stages of tiny_bvh_gpu2.cpp.
#[path = "gpu2/path.rs"]
mod path;
#[path = "gpu2/scene.rs"]
mod scene;
use tinybvh_rust::{Bvh, FAR};

fn main() {
    let threads = if std::env::args().any(|s| s == "--serial") {
        1
    } else {
        0
    };
    let start = std::time::Instant::now();
    let mut dragon = scene::dragon(
        &std::fs::read("cpp-reference/testdata/dragon.bin").unwrap(),
        threads,
        false,
    );
    let grid = scene::instances(&dragon);
    let tree = Bvh::build_instances_with_threads(&grid, threads);
    println!(
        "{} instances, {} TLAS nodes, {} dragon nodes built in {:.2?}",
        grid.len(),
        tree.gpu_instance_nodes().len(),
        dragon.node_blocks().len() / 5,
        start.elapsed()
    );
    let start = std::time::Instant::now();
    let records = scene::records(&tree, threads);
    println!(
        "{} rays, {} hits and {} blocked shadows in {:.2?}",
        records.len(),
        records.iter().filter(|r| r[0] != FAR.to_bits()).count(),
        records.iter().filter(|r| r[4] != 0).count(),
        start.elapsed()
    );

    if std::env::args().any(|s| s == "--camera") {
        dragon.set_kernel(tinybvh_rust::CwKernel::OpenClFused);
        let grid = scene::instances(&dragon);
        let tree = Bvh::build_instances_with_threads(&grid, threads);
        let camera = path::Camera {
            eye: [7., 7., -8.],
            dir: [0., 0., 1.],
            right: [1., 0., 0.],
            up: [0., 0.8, 0.],
        };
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
