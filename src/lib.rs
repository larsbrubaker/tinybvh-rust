//! Scalar TinyBVH SAH and midpoint construction and ray traversal for triangle meshes.
//!
//! ```
//! use tinybvh_rust::{Bvh, Ray, FAR};
//! let mesh = [[[0.,0.,0.], [1.,0.,0.], [0.,1.,0.]]];
//! let bvh = Bvh::build_quick(&mesh);
//! let mut ray = Ray::new([0.25,0.25,2.], [0.,0.,-1.], FAR);
//! assert!(bvh.is_occluded(&ray));
//! bvh.intersect(&mut ray);
//! assert_eq!(ray.hit.t, 2.0);
//! ```
#![forbid(unsafe_code)]
#![allow(
    clippy::duplicate_mod,
    reason = "Compile the same algorithms at the two upstream precision and index widths"
)]
mod parallel;
mod partition;
mod single;
pub use single::*;
/// Double-precision coordinates and 64-bit primitive and node indices.
pub mod double;
