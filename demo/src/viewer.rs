pub(super) use super::projection::camera_at;
use super::projection::draw_at;
pub use super::projection::Bundle;
use tinybvh_rust::{Bvh, Ray};

#[cfg(test)]
pub fn viewer(bytes: &[u8], fused: bool) -> (Vec<u8>, usize) {
    let mesh: Vec<_> = super::narrow::triangles(bytes).collect();
    draw(&Bvh::build(&mesh), fused)
}
pub(super) fn camera(aspect: f32) -> impl Fn(f32, f32) -> Ray + Sync {
    camera_at(aspect, [0., 30., 0.], [-1., 0., 0.], 18.)
}

pub(super) fn draw(tree: &Bvh<'_>, fused: bool) -> (Vec<u8>, usize) {
    draw_at(tree, fused, [0., 30., 0.], [-1., 0., 0.])
}

impl Bundle {
    pub fn draw(&self) -> (Vec<u8>, usize) {
        self.draw_at([0., 30., 0.], [-1., 0., 0.])
    }
}
