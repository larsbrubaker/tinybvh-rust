//! Build bounding volume hierarchies and trace rays through triangle meshes.
//!
//! This dependency-free port of [TinyBVH](https://github.com/jbikker/tinybvh)
//! uses safe Rust. Start with [Bvh] and [Ray] for single precision or
//! [double::Bvh] and [double::Ray] for double precision. The tree borrows
//! the mesh. Use [Bvh::build_quick] for midpoint splits or [Bvh::build]
//! for a surface area heuristic build.
//!
//! The return value of [Bvh::intersect] measures traversal work. Check the
//! updated distance to detect a closer hit, or call [Bvh::is_occluded]
//! when you only need a yes or no answer.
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
mod block_offsets;
mod build_pool;
pub use build_pool::{builtin_barrier, builtin_parallel_for, builtin_spawn, shutdown_builtin_pool};
pub mod c_api;
mod context;
mod convert_tasks;
mod maintenance_slicing;
pub use maintenance_slicing::MaintenanceSlicing;
mod packed_load;
mod presplit_leaf;
mod spawn_rules;
pub use context::BvhContext;
mod arm_stack;
mod avx_scatter;
mod decode_order;
mod dominant_axis;
mod error_buffer;
mod fit_count;
mod hit_ids;
mod hploc_order;
mod hq_slicing;
mod hq_tasks;
pub use hq_slicing::HqSlicing;
mod move_order;
mod octant_sort;
mod opacity_bits;
mod optimize_schedule;
mod parallel;
mod partition;
mod plane_sides;
mod pool_ranges;
mod refit_order;
mod reload_policy;
mod single;
mod sweep_partition;
mod task_slices;
mod vector_lanes;
mod wide_state;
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

impl CpuKernel {
    /// Select the upstream traversal arithmetic for this host. Each packed
    /// layout falls back to scalar where the specialization is unavailable.
    pub fn native() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                return Self::Avx2;
            }
            if is_x86_feature_detected!("sse4.2") {
                return Self::Sse42;
            }
        }
        if cfg!(target_arch = "aarch64") {
            Self::Neon
        } else {
            Self::Scalar
        }
    }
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

/// Precision and value of the C++ `W_EPO` expression. The weight's type
/// controls rounding independently of the tree's coordinate precision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EpoWeight {
    /// A float literal, such as the upstream default `0.71f`.
    F32(f32),
    /// A double literal, such as `0.71` without a suffix.
    F64(f64),
}

impl Default for EpoWeight {
    fn default() -> Self {
        Self::F32(0.71)
    }
}

/// TinyBVH c_trav and c_int. Both are f32 even for double-precision trees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SahCosts {
    pub traversal: f32,
    pub intersection: f32,
}
impl Default for SahCosts {
    fn default() -> Self {
        Self {
            traversal: 1.,
            intersection: 1.,
        }
    }
}
impl SahCosts {
    pub(crate) fn weight(self, count: impl Into<u64>) -> f64 {
        let count = count.into();
        if count == 0 {
            self.traversal as f64
        } else {
            self.intersection as f64 * count as f64
        }
    }
}

/// Selection and tuning for the upstream `Build` overloads.
/// Bounds-only inputs use only costs, bins, keep_splitting and threads.
/// `Default` follows the host's SIMD support. Use `simd: None` to request
/// the scalar reference path on all machines. Double precision has no
/// BuildSIMD path. Its SBVH bins use ARM zero-sign rules with `Some(SimdBuilder::Neon)`.
#[derive(Clone, Copy, Debug)]
pub struct BuildSettings {
    /// Weights for construction, SAH, EPO and ray cost accumulation.
    pub costs: SahCosts,
    /// Full sweep takes precedence over H-PLOC and spatial splitting.
    pub use_full_sweep: bool,
    pub use_hploc: bool,
    pub use_spatial_splits: bool,
    /// Prefer the binned builder over Bonsai. With spatial splits this
    /// selects SBVH even when SIMD is enabled.
    pub binned_bvh: bool,
    pub simd: Option<SimdBuilder>,
    pub bonsai: BonsaiOptions,
    /// Extra fragment budget. None disables presplitting.
    pub presplit_factor: Option<f32>,
    pub presplit_post_pass: bool,
    /// SBVH overlap threshold relative to the root's half surface area.
    pub min_spatial_overlap: f32,
    /// Skip the shortest eligible dimension when another axis is available.
    pub spatial_skip_smallest_axis: bool,
    /// Regular scalar SAH bins per axis (upstream `BVHBINS`, default 8).
    /// Applies to scalar binned and bounds builds, including presplit fragments.
    /// Set `simd: None` for scalar triangle construction. Must be in 2..=i32::MAX.
    /// Other builders, including SBVH and SIMD, have separate binning rules.
    pub bins: u32,
    /// Release the binary and wide source after an owned CPU build.
    /// External wide trees remain available regardless of this flag.
    pub discard_intermediates: bool,
    /// Count the exact compact MBVH node pool instead of reserving a binary-size bound.
    pub minimize_mem_use: bool,
    /// Bins per axis for SBVH, from 2 through (u32::MAX / 96) - 1.
    /// Counts above the upstream default capacity of 128 use heap storage.
    pub hq_bins: u32,
    /// Add a bin at odd depths.
    pub hq_odd_even: bool,
    /// Stop SBVH subdivision at this many primitives. Zero leaves it to SAH.
    pub hq_leaf_prims: u32,
    pub keep_splitting: bool,
    /// Reinsertion iterations after construction. Upstream uses 25 when enabled.
    pub post_optimize: Option<u32>,
    /// Zero uses available native workers. One disables parallelism.
    pub threads: usize,
}

impl BuildSettings {
    // BuildFromBounds calls the scalar Build(node, depth) overload directly.
    fn bounds_options(self) -> BuildOptions {
        BuildOptions {
            method: BuildMethod::Binned,
            keep_splitting: self.keep_splitting,
            threads: self.threads,
        }
    }
}
impl Default for BuildSettings {
    fn default() -> Self {
        Self {
            costs: SahCosts::default(),
            use_full_sweep: false,
            use_hploc: false,
            use_spatial_splits: false,
            binned_bvh: false,
            simd: SimdBuilder::native(),
            bonsai: BonsaiOptions::default(),
            presplit_factor: None,
            presplit_post_pass: true,
            min_spatial_overlap: 1e-3,
            spatial_skip_smallest_axis: true,
            bins: 8,
            discard_intermediates: false,
            minimize_mem_use: true,
            hq_bins: 8,
            hq_odd_even: false,
            hq_leaf_prims: 0,
            keep_splitting: false,
            post_optimize: None,
            threads: 0,
        }
    }
}
