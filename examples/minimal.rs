#[path = "../demo/src/minimal.rs"]
mod minimal;
use tinybvh_rust::{Bvh, FAR};
fn main() {
    let mesh = minimal::triangles();
    let mut ray = minimal::ray();
    let tree = Bvh::build(&mesh);
    let cost = tree.intersect(&mut ray);
    if ray.hit.t < FAR {
        println!(
            "hit prim {} at t={:.6} ({cost} steps)",
            ray.hit.prim, ray.hit.t
        );
    } else {
        println!("no hit ({cost} steps)")
    }
}
