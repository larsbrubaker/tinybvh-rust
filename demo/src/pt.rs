pub use super::path_kernel::PT_PARTS;
use super::path_kernel::{draw, Compiler, Mesh, Progress, HEIGHT, WIDTH};
use tinybvh_rust::Bvh;

#[cfg(test)]
pub fn reference_frames(reverse: bool, fused: bool) -> Vec<u8> {
    let mut mesh = Mesh::new();
    for name in PT_PARTS {
        let data = std::fs::read(format!("cpp-reference/testdata/{name}")).unwrap();
        mesh.append(&data).unwrap();
    }
    assert!(mesh.complete());
    let bvh = Bvh::build(&mesh.tris);
    let mut sum = vec![[0.; 3]; WIDTH * HEIGHT];
    let mut pixels = Vec::new();
    let mut pass = Progress::default();
    for _ in 0..2 {
        pass = pass.advance(false);
        pixels.extend(draw(
            &mesh,
            &bvh,
            &mut sum,
            pass,
            super::viewer::camera(1.),
            Compiler {
                reverse,
                fused: Some(fused),
            },
        ));
    }
    pixels
}

#[cfg(not(test))]
pub mod view {
    use super::*;
    use tinybvh_rust::Vec3;
    self_cell::self_cell!(
        struct Scene {
            owner: Mesh,
            #[covariant]
            dependent: Bvh,
        }
    );
    pub struct PathTracer {
        building: Option<Mesh>,
        scene: Option<Scene>,
        sum: Vec<Vec3>,
        progress: Progress,
        reverse: bool,
    }
    impl PathTracer {
        pub fn new(reverse: bool) -> Self {
            Self {
                building: Some(Mesh::new()),
                scene: None,
                sum: vec![[0.; 3]; WIDTH * HEIGHT],
                progress: Progress::default(),
                reverse,
            }
        }
        pub fn append(&mut self, bytes: &[u8]) -> Result<(), String> {
            self.building
                .as_mut()
                .ok_or("Scene already built")?
                .append(bytes)?;
            Ok(())
        }
        pub fn build(&mut self) -> Result<(), String> {
            let mesh = self.building.take().ok_or("Scene already built")?;
            if !mesh.complete() {
                return Err("Missing scene geometry".into());
            }
            self.scene = Some(Scene::new(mesh, |m| Bvh::build(&m.tris)));
            Ok(())
        }
        pub fn triangles(&self) -> usize {
            self.scene.as_ref().unwrap().borrow_owner().tris.len()
        }
        pub fn samples(&self) -> u32 {
            self.progress.samples
        }
        pub fn nodes(&self) -> usize {
            self.scene
                .as_ref()
                .unwrap()
                .borrow_dependent()
                .nodes()
                .len()
        }
        pub fn reset(&mut self) {
            self.progress = Progress::default();
        }
        pub fn render(&mut self, tick: u32) -> Vec<u8> {
            let moved = tick == 1 && self.progress.samples != 0;
            self.progress = self.progress.advance(moved);
            let scene = self.scene.as_ref().unwrap();
            let mut pixels = draw(
                scene.borrow_owner(),
                scene.borrow_dependent(),
                &mut self.sum,
                self.progress,
                super::super::viewer::camera(1.),
                Compiler {
                    reverse: self.reverse,
                    fused: None,
                },
            );
            for pixel in pixels.as_chunks_mut::<4>().0 {
                pixel.swap(0, 2);
                pixel[3] = 255;
            }
            pixels
        }
    }
}
