// Port of examples/tiny_bvh_custom.cpp and tiny_bvh_custom_double.cpp.
// Keep the upstream scalar expression order in camera, lighting and shadows.

#[path = "collide.rs"]
mod collide;
#[path = "../../examples/common/viewer.rs"]
mod projection;
#[path = "viewer.rs"]
mod viewer;
#[cfg(test)]
pub use collide::collision;
#[cfg(test)]
pub use viewer::{viewer, Bundle};

#[path = "../../examples/common/spheres.rs"]
mod shared;
use shared::{frame, narrow, pixels, rows, Lens};
pub use shared::{sequence, STEPS};

#[cfg(test)]
#[test]
fn scanline_order_matches_serial_pixels() {
    for (width, height) in [(1, 1), (17, 101), (800, 37), (1600, 7)] {
        let image = frame(width, height, |x, y| (y * width + x) as u32);
        assert_eq!(image.len(), width * height * 4);
        for (index, word) in image.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(u32::from_ne_bytes(*word) as usize, index);
        }
    }
}

fn lens(eye: [f32; 3], dir: [f32; 3]) -> Option<Lens> {
    lens_at(eye, dir, 18.)
}

#[cfg(test)]
fn lens_at(_: [f32; 3], _: [f32; 3], _: f32) -> Option<Lens> {
    None
}

#[cfg(not(test))]
fn lens_at(eye: [f32; 3], dir: [f32; 3], focus: f32) -> Option<Lens> {
    crate::hud::lens_at(eye.into(), dir.into(), focus).map(|l| Lens {
        eye: l.eye.to_array(),
        dir: l.dir.to_array(),
        right: l.right.to_array(),
        up: l.up.to_array(),
        ortho: l.ortho,
    })
}

#[cfg(not(test))]
pub mod view {
    use super::shared::{narrow, wide};
    macro_rules! scene {
        ($binding:ident, $api:ident) => {
            mod $binding {
                use super::$api::{load, Spheres, Trees};
                self_cell::self_cell!(
                    pub struct Scene {
                        owner: Spheres,
                        #[covariant]
                        dependent: Trees,
                    }
                );
                impl Scene {
                    pub fn load(bytes: &[u8], bunny: &[u8]) -> Self {
                        Self::new(load(bytes, bunny), |data| Trees::build(data))
                    }
                    pub fn frame(&self) -> (Vec<u8>, usize) {
                        self.borrow_dependent().frame(self.borrow_owner(), &[])
                    }
                }
            }
        };
    }
    scene!(single_scene, narrow);
    scene!(double_scene, wide);
    enum Precision {
        Single(single_scene::Scene),
        Double(double_scene::Scene),
        Collision(super::collide::Room, super::collide::Ball, bool),
        Viewer(super::collide::Room),
        Bundle(super::viewer::Bundle),
    }
    pub struct SphereView(Precision, usize);
    impl SphereView {
        pub fn new(
            bytes: &[u8],
            double: bool,
            bunny: &[u8],
            collision: bool,
            wide_fabs: bool,
            viewer: bool,
            bundle: bool,
        ) -> Result<SphereView, String> {
            if bytes.len() != 4 + 262267 * 48 || bytes[..4] != 262267u32.to_le_bytes() {
                return Err("Invalid Sponza data".into());
            }
            if !bunny.is_empty()
                && (bunny.len() != 4 + 69630 * 48 || bunny[..4] != 69630u32.to_le_bytes())
            {
                return Err("Invalid bunny data".into());
            }
            Ok(Self(
                if bundle {
                    Precision::Bundle(super::viewer::Bundle::load(bytes))
                } else if viewer {
                    Precision::Viewer(super::collide::Room::load(bytes))
                } else if collision {
                    Precision::Collision(
                        super::collide::Room::load(bytes),
                        Default::default(),
                        wide_fabs,
                    )
                } else if double {
                    Precision::Double(double_scene::Scene::load(bytes, bunny))
                } else {
                    Precision::Single(single_scene::Scene::load(bytes, bunny))
                },
                0,
            ))
        }
        pub fn nodes(&self) -> usize {
            self.1
        }
        pub fn render(&mut self, tick: usize) -> Vec<u8> {
            let (mut pixels, count) = match &mut self.0 {
                Precision::Bundle(s) => s.draw(),
                Precision::Viewer(s) => super::viewer::draw(s.borrow_dependent(), true),
                Precision::Collision(s, ball, wide) => s.frame(ball, tick, *wide),
                Precision::Single(s) => s.frame(),
                Precision::Double(s) => s.frame(),
            };
            self.1 = count;
            for pixel in pixels.as_chunks_mut::<4>().0 {
                pixel.swap(0, 2);
                pixel[3] = 255;
            }
            pixels
        }
    }
}

#[path = "../../examples/common/pt.rs"]
mod path_kernel;
#[path = "pt.rs"]
pub mod pt;

#[path = "voxel.rs"]
pub mod voxel;

#[cfg(not(test))]
#[path = "dobb_view.rs"]
pub mod dobb_view;

#[cfg(test)]
#[cfg(feature = "diagnostics")]
#[path = "dobb_view.rs"]
pub mod dobb_view;
