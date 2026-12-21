// Native rendering of tiny_bvh_gpu_hair.cpp's initial camera.
#[path = "gpu_hair/render.rs"]
mod render;
#[path = "gpu_hair/scene.rs"]
mod scene;
fn main() {
    let threads = usize::from(std::env::args_os().any(|s| s == "--serial"));
    let mut args = std::env::args_os();
    let dir = args.any(|s| s == "--render").then(|| {
        std::path::PathBuf::from(args.next().expect("--render requires an output directory"))
    });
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
        if let Some(dir) = &dir {
            let now = std::time::Instant::now();
            let frame = render::render(&hair, 1280, 720, threads);
            let mut image = b"P6\n1280 720\n255\n".to_vec();
            for r in frame {
                image.extend_from_slice(&r[0].to_be_bytes()[1..]);
            }
            std::fs::create_dir_all(dir).unwrap();
            let path = dir.join(format!("hair-{style}.ppm"));
            std::fs::write(&path, image).unwrap();
            println!("Rendered {} in {:.2?}", path.display(), now.elapsed());
        }
    }
}
