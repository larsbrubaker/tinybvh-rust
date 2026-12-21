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

/// Select the arithmetic, traversal order and costs of a packed CPU layout.
/// All variants are portable safe Rust. Layouts without a corresponding
/// upstream specialization use scalar traversal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CpuKernel {
    #[default]
    Scalar,
    /// ARM four-way traversal at both precisions.
    Neon,
    /// SSE4.2 without FMA, single-precision BVH4.
    Sse42,
    /// AVX2 with FMA, BVH4 at both precisions and single-precision BVH8.
    Avx2,
}

/// CPU construction strategy. All methods use the same binary node format.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum BuildMethod {
    Midpoint,
    #[default]
    Binned,
    FullSweep,
    /// Hierarchical locally ordered clustering, with one primitive per leaf.
    Hploc,
}

/// Build-time settings shared by both precision variants.
#[derive(Debug, Clone, Copy, Default)]
pub struct BuildOptions {
    pub method: BuildMethod,
    /// Continue splitting, even when the SAH cost would favor a leaf.
    pub keep_splitting: bool,
    /// Zero selects the host CPU count. One selects sequential construction.
    pub threads: usize,
}

/// Spatial split settings shared by both precisions.
#[derive(Debug, Clone, Copy, Default)]
pub struct HqOptions {
    /// Stop splitting groups of at most this size, even with forced splits.
    /// Zero leaves the decision to SAH.
    pub leaf_prims: u32,
    pub keep_splitting: bool,
    /// Zero selects available native CPUs. One disables parallel builds.
    pub threads: usize,
}

/// Preallocate spatial splits by triangle priority before SAH construction.
#[derive(Debug, Clone, Copy)]
pub struct PresplitOptions {
    /// Extra fragment budget as a fraction of the input primitive count.
    pub factor: f32,
    /// Remove duplicate triangle references within a leaf after construction.
    pub post_pass: bool,
    pub full_sweep: bool,
    pub keep_splitting: bool,
    pub threads: usize,
}
impl Default for PresplitOptions {
    fn default() -> Self {
        Self {
            factor: 0.3,
            post_pass: true,
            full_sweep: false,
            keep_splitting: false,
            threads: 0,
        }
    }
}
