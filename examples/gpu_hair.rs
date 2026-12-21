// Host-side scene preparation for tiny_bvh_gpu_hair.cpp.
#[path = "gpu_hair/scene.rs"]
mod scene;
fn main() {
    println!("Camera and image plane {:?}", scene::camera());
    for style in ["curly", "straight"] {
        let name = format!("cpp-reference/testdata/strands_S_{style}.data");
        let hair = scene::Hair::load(&std::fs::read(name).unwrap()).unwrap();
        let segments = hair
            .indices
            .iter()
            .map(|&i| hair.segments(i as usize).count())
            .sum::<usize>();
        println!(
            "{style}: {} strands, {} vertices, {segments} segments, {} boxes, {} GPU nodes",
            hair.strands.len(),
            hair.vertices.len(),
            hair.bounds.len(),
            hair.nodes.len()
        );
    }
}
