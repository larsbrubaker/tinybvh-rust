// The scene, traversal and shadow stages of tiny_bvh_gpu2.cpp.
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
    let dragon = scene::dragon(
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
}
