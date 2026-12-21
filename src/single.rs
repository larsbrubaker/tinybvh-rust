// Both precision variants compile the same builder and traversal sources.
type Float = f32;
type Index = u32;
pub type Vec3 = [Float; 3];
pub type Triangle = [Vec3; 3];
pub const FAR: Float = 1e30;
const RCP_LIMIT: Float = Float::from_bits(227 << 23);
#[path = "ray.rs"]
mod ray;
#[path = "sah.rs"]
mod sah;
#[path = "stats.rs"]
mod stats;
#[path = "tree.rs"]
mod tree;
pub use ray::{Hit, Ray};
pub use tree::{Bvh, Node};

#[path = "geometry.rs"]
mod geometry;
pub use geometry::CustomGeometry;

#[path = "sphere.rs"]
mod sphere;
#[path = "sweep.rs"]
mod sweep;
