//! Versioned settings from tiny_bvh_c.h. The scalar controls, including
//! SAH costs, stay single precision for both single and double trees.
use super::{fail, Code, Quality};
use crate::{BonsaiOptions, BonsaiTopTree, BuildSettings, CpuKernel, SahCosts, SimdBuilder};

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

    pub(super) fn for_build<const DOUBLE: bool>(
        &self,
        kernel: CpuKernel,
        quality: Quality,
    ) -> Result<BuildSettings, Code> {
        let mut s = self.stored_settings();
        s.use_spatial_splits |= quality == Quality::High;
        s.simd = match kernel {
            CpuKernel::Neon if self.flags & BUILD_USE_SIMD != 0 => Some(SimdBuilder::Neon),
            CpuKernel::Avx2 if self.flags & BUILD_USE_SIMD != 0 => Some(SimdBuilder::Avx),
            // Disabling BuildSIMD routes spatial builds to SBVH. ARM
            // still uses its BinBox helpers within that builder. Keep
            // this dispatch choice local to the build, not saved flags.
            CpuKernel::Neon if s.use_spatial_splits && quality != Quality::Quick => {
                s.binned_bvh = true;
                Some(SimdBuilder::Neon)
            }
            _ => None,
        };
        // A native file may carry a larger MAXHQBINS. Keep the metadata
        // available to queries and nonspatial rebuilds, but never allocate
        // SBVH scratch from an untrusted count beyond the C build limit.
        if quality != Quality::Quick
            && s.use_spatial_splits
            && !s.use_full_sweep
            && !s.use_hploc
            && (DOUBLE || s.simd.is_none() || s.binned_bvh)
            && !crate::reload_policy::fits_c_hq(s.hq_bins, s.hq_odd_even)
        {
            let op = if DOUBLE { "tbvh_buildd" } else { "tbvh_build" };
            let reason = if s.hq_odd_even {
                "alternating spatial splits require at most 127 base bins"
            } else {
                "spatial splits require at most 128 bins"
            };
            return Err(fail(Code::InvalidArgument, &format!("{op}: {reason}")));
        }
        Ok(s)
    }

    /// Select active parameters for a Rust build after [Self::validate].
    /// The host chooses the available SIMD builder for single precision.
    /// Double precision uses scalar construction with target-specific SBVH bin reductions.
    pub fn to_build_settings(&self) -> Result<BuildSettings, Code> {
        self.validate()?;
        Ok(self.stored_settings())
    }

    // Only for settings already checked by the setter or native cache reader.
    pub(super) fn stored_settings(&self) -> BuildSettings {
        let enabled = |mask| self.flags & mask != 0;
        BuildSettings {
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
        }
    }
}

use super::Layout;
use crate::{double::SavedSettings as Double, single::SavedSettings as Single};

impl Settings {
    pub(crate) fn from_cache(bytes: &[u8], layout: Layout) -> Option<Self> {
        let tag = crate::reload_policy::cache_layout(layout as i32)?;
        match layout {
            Layout::Double | Layout::Cpu4Double => Double::protocol_read(bytes, tag),
            _ => Single::protocol_read(bytes, tag),
        }
    }

    pub(crate) fn write_cache(&self, bytes: &mut [u8], layout: Layout) {
        let tag = crate::reload_policy::cache_layout(layout as i32).expect("cache layout");
        match layout {
            Layout::Double | Layout::Cpu4Double => Double::protocol_write(self, bytes, tag),
            _ => Single::protocol_write(self, bytes, tag),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{double, Bvh, CpuBvh};

    fn images() -> [(Layout, Vec<u8>); 9] {
        let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
        let mut binary = Vec::new();
        let mut cpu4 = Vec::new();
        let mut cpu8 = Vec::new();
        Bvh::build(&mesh).save(&mut binary, true).unwrap();
        CpuBvh::<4>::build(&mesh, 1).save(&mut cpu4).unwrap();
        CpuBvh::<8>::build(&mesh, 1).save(&mut cpu8).unwrap();
        let upload = |layout: Layout| {
            let triangles: [crate::Triangle; 16] =
                std::array::from_fn(|i| mesh[0].map(|[x, y, z]| [x + i as f32 * 2., y, z]));
            let mut h = crate::c_api::SingleHandle::new(layout as i32).unwrap();
            h.build(&triangles, crate::c_api::Quality::Default).unwrap();
            (layout, h.save_bytes().unwrap())
        };
        let mesh = mesh.map(|t| t.map(|v| v.map(f64::from)));
        let mut dbl = Vec::new();
        let mut packed = Vec::new();
        double::Bvh::build(&mesh).save(&mut dbl, true).unwrap();
        double::CpuBvh::<4>::build(&mesh, 1)
            .save(&mut packed)
            .unwrap();
        [
            (Layout::Bvh, binary),
            (Layout::Cpu4, cpu4),
            (Layout::Cpu8, cpu8),
            (Layout::Double, dbl),
            (Layout::Cpu4Double, packed),
            upload(Layout::Gpu4),
            upload(Layout::Cw),
            upload(Layout::Amd4),
            upload(Layout::Amd8),
        ]
    }

    #[test]
    fn native_cache_preserves_settings_and_conversion_uses_destination_defaults() {
        let mut images = images();
        // Inactive payloads must survive too. SIMD selection is independent
        // of the CPU running the reader.
        let defaults = Settings::default();
        for flags in 0..(BUILD_HQ_ODD_EVEN << 1) {
            let settings = Settings {
                flags,
                min_spatial_overlap: 0.92,
                presplit_factor: 0.923,
                bonsai_grid_prims: 438,
                bonsai_prune_factor: 0.534,
                bonsai_top_tree: BONSAI_TOP_CHEAPEST,
                optimize_iterations: 568,
                c_int: 2.25,
                c_trav: 3.5,
                hq_bins: 15,
                hq_leaf_prims: 8,
                ..defaults
            };
            for (layout, image) in &mut images {
                settings.write_cache(image, *layout);
                assert_eq!(Settings::from_cache(image, *layout), Some(settings));
            }
            let converted = Settings {
                flags: flags & !BUILD_HQ_ODD_EVEN,
                c_int: defaults.c_int,
                c_trav: defaults.c_trav,
                hq_bins: defaults.hq_bins,
                hq_leaf_prims: defaults.hq_leaf_prims,
                ..settings
            };
            assert_eq!(
                Settings::from_cache(&images[0].1, Layout::Gpu),
                Some(converted)
            );
            for (src, dst) in [(0, 1), (0, 2), (3, 4), (0, 5), (0, 6), (0, 7), (0, 8)] {
                assert_eq!(
                    Settings::from_cache(&images[src].1, images[dst].0),
                    Some(converted)
                );
            }
        }
    }

    #[test]
    fn cache_settings_reject_incompatible_and_invalid_images() {
        let images = images();
        for (i, (layout, bytes)) in images.iter().enumerate() {
            for (j, (target, _)) in images.iter().enumerate() {
                if i != j && !matches!((i, j), (0, 1 | 2 | 5..=8) | (3, 4)) {
                    assert_eq!(Settings::from_cache(bytes, *target), None);
                }
            }
            let (build, hq) = if !matches!(layout, Layout::Double | Layout::Cpu4Double) {
                (8 + Single::BUILD, 8 + Single::HQ)
            } else {
                (12 + Double::BUILD, 12 + Double::HQ)
            };
            for n in 0..hq + 12 {
                assert_eq!(Settings::from_cache(&bytes[..n], *layout), None);
            }
            let prefix = if !matches!(layout, Layout::Double | Layout::Cpu4Double) {
                8
            } else {
                12
            };
            let mut shifted = bytes.clone();
            shifted[prefix..].copy_within(120..160, 112);
            assert_eq!(Settings::from_cache(&shifted, *layout), None);
            let mut mismatched = bytes.clone();
            mismatched[4] ^= 1;
            assert_eq!(Settings::from_cache(&mismatched, *layout), None);
            for pos in [0, build, hq + 4] {
                let mut invalid = bytes.clone();
                invalid[pos] = 2;
                assert_eq!(Settings::from_cache(&invalid, *layout), None);
            }
            for (pos, value) in [
                (hq, 1u32),
                (hq, u32::MAX / 96),
                (hq, u32::MAX),
                (build + 28, 4),
                (build + 12, f32::NAN.to_bits()),
                (build + 12, (-1f32).to_bits()),
            ] {
                let mut invalid = bytes.clone();
                invalid[build] = 1;
                invalid[pos..pos + 4].copy_from_slice(&value.to_ne_bytes());
                assert_eq!(Settings::from_cache(&invalid, *layout), None);
            }
        }
    }
}
