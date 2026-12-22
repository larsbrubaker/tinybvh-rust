//! Versioned settings from tiny_bvh_c.h. The scalar controls, including
//! SAH costs, stay single precision for both single and double trees.
use super::{fail, Code};
use crate::{BonsaiOptions, BonsaiTopTree, BuildSettings, SahCosts, SimdBuilder};

pub const BUILD_PRESPLIT: u32 = 1 << 0;
pub const BUILD_SPATIAL_SPLITS: u32 = 1 << 1;
pub const BUILD_SPATIAL_SKIP_SMALLEST: u32 = 1 << 2;
pub const BUILD_PRESPLIT_POST_PASS: u32 = 1 << 3;
pub const BUILD_FULL_SWEEP: u32 = 1 << 4;
pub const BUILD_BINNED: u32 = 1 << 5;
pub const BUILD_HPLOC: u32 = 1 << 6;
pub const BUILD_KEEP_SPLITTING: u32 = 1 << 7;
pub const BUILD_POST_OPTIMIZE: u32 = 1 << 8;
pub const BUILD_USE_SIMD: u32 = 1 << 9;
pub const BUILD_THREADED: u32 = 1 << 10;
pub const BUILD_DISCARD_INTERMEDIATES: u32 = 1 << 11;
pub const BUILD_MINIMIZE_MEM_USE: u32 = 1 << 12;
pub const BUILD_HQ_ODD_EVEN: u32 = 1 << 13;

pub const BONSAI_TOP_BINNED: u32 = 0;
pub const BONSAI_TOP_FULLSWEEP: u32 = 1;
pub const BONSAI_TOP_HPLOC: u32 = 2;
pub const BONSAI_TOP_CHEAPEST: u32 = 3;

/// Safe value representation of `tbvh_build_settings`. Keeps parameters
/// even when the associated feature is disabled in the flags.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    pub struct_size: u32,
    pub flags: u32,
    pub min_spatial_overlap: f32,
    pub presplit_factor: f32,
    pub bonsai_grid_prims: u32,
    pub bonsai_prune_factor: f32,
    pub bonsai_top_tree: u32,
    pub optimize_iterations: u32,
    pub c_int: f32,
    pub c_trav: f32,
    pub hq_bins: u32,
    pub hq_leaf_prims: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Self>() as u32,
            flags: BUILD_SPATIAL_SKIP_SMALLEST
                | BUILD_PRESPLIT_POST_PASS
                | BUILD_USE_SIMD
                | BUILD_THREADED
                | BUILD_MINIMIZE_MEM_USE,
            min_spatial_overlap: 1e-3,
            presplit_factor: 0.3,
            bonsai_grid_prims: 256,
            bonsai_prune_factor: 0.1,
            bonsai_top_tree: BONSAI_TOP_BINNED,
            optimize_iterations: 25,
            c_int: 1.,
            c_trav: 1.,
            hq_bins: 8,
            hq_leaf_prims: 0,
        }
    }
}

impl Settings {
    /// Apply the three checks in `tbvh_set_build_settings` in reference order.
    /// Individual builders have additional preconditions. For example,
    /// alternating bin counts require at most 127 base bins for SBVH.
    pub fn validate(&self) -> Result<(), Code> {
        let message = if self.struct_size < std::mem::size_of::<Self>() as u32 {
            "tbvh_set_build_settings: settings missing or struct_size too small"
        } else if !(2..=128).contains(&self.hq_bins) {
            "tbvh_set_build_settings: hq_bins must be in [2, 128]"
        } else if self.bonsai_top_tree > BONSAI_TOP_CHEAPEST {
            "tbvh_set_build_settings: unknown bonsai_top_tree"
        } else {
            return Ok(());
        };
        Err(fail(Code::InvalidArgument, message))
    }

    /// Reproduce a settings write followed by `tbvh_get_build_settings`.
    /// Larger records are accepted. Only recognized flags survive readback.
    pub fn normalized(&self) -> Result<Self, Code> {
        self.validate()?;
        Ok(Self {
            struct_size: std::mem::size_of::<Self>() as u32,
            flags: self.flags & ((BUILD_HQ_ODD_EVEN << 1) - 1),
            ..*self
        })
    }

    /// Select active parameters for a Rust build after [Self::validate].
    /// The host chooses the available SIMD builder for single precision.
    /// Double precision always uses scalar construction.
    pub fn to_build_settings(&self) -> Result<BuildSettings, Code> {
        self.validate()?;
        let enabled = |mask| self.flags & mask != 0;
        Ok(BuildSettings {
            costs: SahCosts {
                traversal: self.c_trav,
                intersection: self.c_int,
            },
            use_full_sweep: enabled(BUILD_FULL_SWEEP),
            use_hploc: enabled(BUILD_HPLOC),
            use_spatial_splits: enabled(BUILD_SPATIAL_SPLITS),
            binned_bvh: enabled(BUILD_BINNED),
            simd: if enabled(BUILD_USE_SIMD) {
                SimdBuilder::native()
            } else {
                None
            },
            bonsai: BonsaiOptions {
                grid_prims: self.bonsai_grid_prims,
                prune_factor: self.bonsai_prune_factor,
                top_tree: match self.bonsai_top_tree {
                    BONSAI_TOP_BINNED => BonsaiTopTree::Binned,
                    BONSAI_TOP_FULLSWEEP => BonsaiTopTree::FullSweep,
                    BONSAI_TOP_HPLOC => BonsaiTopTree::Hploc,
                    BONSAI_TOP_CHEAPEST => BonsaiTopTree::Cheapest,
                    _ => unreachable!(),
                },
            },
            presplit_factor: enabled(BUILD_PRESPLIT).then_some(self.presplit_factor),
            presplit_post_pass: enabled(BUILD_PRESPLIT_POST_PASS),
            min_spatial_overlap: self.min_spatial_overlap,
            spatial_skip_smallest_axis: enabled(BUILD_SPATIAL_SKIP_SMALLEST),
            bins: 8,
            discard_intermediates: enabled(BUILD_DISCARD_INTERMEDIATES),
            minimize_mem_use: enabled(BUILD_MINIMIZE_MEM_USE),
            hq_bins: self.hq_bins,
            hq_odd_even: enabled(BUILD_HQ_ODD_EVEN),
            hq_leaf_prims: self.hq_leaf_prims,
            keep_splitting: enabled(BUILD_KEEP_SPLITTING),
            post_optimize: enabled(BUILD_POST_OPTIMIZE).then_some(self.optimize_iterations),
            threads: usize::from(!enabled(BUILD_THREADED)),
        })
    }
}
