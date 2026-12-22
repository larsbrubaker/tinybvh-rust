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

// The native double caches start with CacheHeader and an eight-byte
// triangle count. The BVHBase image that follows is shared by both layouts.
use crate::double::SavedSettings;
const PREFIX: usize = 12;
const BINARY: u32 = super::Config::for_kernel(crate::CpuKernel::Scalar).cache_version
    + (8 << 16)
    + (8 << 20)
    + (1 << 24);
const CPU4: u32 = BINARY + (4 << 24);

impl Settings {
    // Read the settings independently of the borrowed geometry and nodes.
    // The layout decoder checks the count, complete object and payload.
    pub(crate) fn from_cache(bytes: &[u8], packed: bool) -> Option<Self> {
        let header = u32::from_ne_bytes(bytes.get(..4)?.try_into().ok()?);
        if header != BINARY && !(packed && header == CPU4) {
            return None;
        }
        let obj = bytes.get(PREFIX..PREFIX + SavedSettings::HQ + 12)?;
        if SavedSettings::FLAGS
            .iter()
            .any(|&k| obj[SavedSettings::BUILD + k] > 1)
            || obj[SavedSettings::HQ + 4] > 1
        {
            return None;
        }
        let saved = SavedSettings::read(obj);
        let mut flags = 0;
        for (bit, k) in SavedSettings::FLAGS.into_iter().enumerate() {
            flags |= u32::from(saved.build[k]) << bit;
        }
        let word = |data: &[u8], i: usize| u32::from_ne_bytes(data[i..i + 4].try_into().unwrap());
        let mut s = Self {
            flags,
            min_spatial_overlap: f32::from_bits(word(&saved.build, 4)),
            presplit_factor: f32::from_bits(word(&saved.build, 12)),
            bonsai_grid_prims: word(&saved.build, 20),
            bonsai_prune_factor: f32::from_bits(word(&saved.build, 24)),
            bonsai_top_tree: word(&saved.build, 28),
            optimize_iterations: word(&saved.build, 36),
            ..Self::default()
        };
        // Static BVH4_CPU::Load copies only BVHBuildSettings from a BVH2.
        // A native load restores the receiver's SAH and SBVH fields too.
        if !packed || header == CPU4 {
            let (trav, int) = crate::partition::cost_offsets(8);
            s.c_trav = f32::from_bits(word(obj, trav));
            s.c_int = f32::from_bits(word(obj, int));
            s.hq_bins = word(&saved.hq, 0);
            s.hq_leaf_prims = word(&saved.hq, 8);
            if saved.hq[4] != 0 {
                s.flags |= BUILD_HQ_ODD_EVEN;
            }
        }
        // Avoid publishing a settings error or invoking a callback while
        // probing a cache. The caller reports the load error.
        if !(2..=128).contains(&s.hq_bins)
            || s.bonsai_top_tree > BONSAI_TOP_CHEAPEST
            || (s.flags & BUILD_PRESPLIT != 0
                && (!s.presplit_factor.is_finite() || s.presplit_factor < 0.))
        {
            return None;
        }
        Some(s)
    }

    // Patch only initialized settings fields of a freshly saved image.
    // BuildSettings alone loses inactive payloads and host-disabled SIMD.
    pub(crate) fn write_cache(&self, bytes: &mut [u8], packed: bool) {
        let header = if packed { CPU4 } else { BINARY };
        assert!(bytes.starts_with(&header.to_ne_bytes()));
        let obj = &mut bytes[PREFIX..];
        let mut saved = SavedSettings {
            build: [0; 44],
            hq: [0; 12],
        };
        for (bit, k) in SavedSettings::FLAGS.into_iter().enumerate() {
            saved.build[k] = u8::from(self.flags & (1 << bit) != 0);
        }
        let put =
            |data: &mut [u8], i: usize, x: u32| data[i..i + 4].copy_from_slice(&x.to_ne_bytes());
        put(&mut saved.build, 4, self.min_spatial_overlap.to_bits());
        put(&mut saved.build, 12, self.presplit_factor.to_bits());
        put(&mut saved.build, 20, self.bonsai_grid_prims);
        put(&mut saved.build, 24, self.bonsai_prune_factor.to_bits());
        put(&mut saved.build, 28, self.bonsai_top_tree);
        put(&mut saved.build, 36, self.optimize_iterations);
        let (trav, int) = crate::partition::cost_offsets(8);
        put(obj, trav, self.c_trav.to_bits());
        put(obj, int, self.c_int.to_bits());
        put(&mut saved.hq, 0, self.hq_bins);
        saved.hq[4] = u8::from(self.flags & BUILD_HQ_ODD_EVEN != 0);
        put(&mut saved.hq, 8, self.hq_leaf_prims);
        saved.write(obj);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::double::{Bvh, CpuBvh};

    #[test]
    fn native_cache_preserves_settings_and_conversion_uses_destination_defaults() {
        let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
        let mut binary = Vec::new();
        Bvh::build(&mesh).save(&mut binary, true).unwrap();
        let mut packed = Vec::new();
        CpuBvh::<4>::build(&mesh, 1).save(&mut packed).unwrap();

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
            settings.write_cache(&mut binary, false);
            settings.write_cache(&mut packed, true);
            assert_eq!(Settings::from_cache(&binary, false), Some(settings));
            assert_eq!(Settings::from_cache(&packed, true), Some(settings));
            assert_eq!(
                Settings::from_cache(&binary, true),
                Some(Settings {
                    flags: flags & !BUILD_HQ_ODD_EVEN,
                    c_int: defaults.c_int,
                    c_trav: defaults.c_trav,
                    hq_bins: defaults.hq_bins,
                    hq_leaf_prims: defaults.hq_leaf_prims,
                    ..settings
                })
            );
        }
        assert_eq!(Settings::from_cache(&packed, false), None);
        for n in 0..PREFIX + SavedSettings::HQ + 12 {
            assert_eq!(Settings::from_cache(&binary[..n], false), None);
        }
        binary[PREFIX + SavedSettings::BUILD] = 2;
        assert_eq!(Settings::from_cache(&binary, false), None);
        packed[PREFIX + SavedSettings::HQ..][..4].copy_from_slice(&129u32.to_ne_bytes());
        assert_eq!(Settings::from_cache(&packed, true), None);
    }
}
