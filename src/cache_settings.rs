use super::{put32, INDICES, W};

// BVHBuildSettings and the three SBVH tuning fields are persisted by
// BVH::Save. They describe the source build, never control a loaded tree.
#[derive(Debug, Clone)]
pub struct SavedSettings {
    pub(crate) build: [u8; 44],
    pub(crate) hq: [u8; 12],
    // Native loads and binary rebuilds retain lQuads. Cross-layout
    // conversions use the destination default.
    pub(super) native_quads: Option<bool>,
}

impl From<crate::BuildSettings> for SavedSettings {
    fn from(s: crate::BuildSettings) -> Self {
        let mut build = [0; 44];
        build[0] = u8::from(s.presplit_factor.is_some());
        build[1] = u8::from(s.use_spatial_splits);
        put32(&mut build, 4, s.min_spatial_overlap.to_bits());
        build[8] = u8::from(s.spatial_skip_smallest_axis);
        build[9] = u8::from(s.presplit_post_pass);
        put32(&mut build, 12, s.presplit_factor.unwrap_or(0.3).to_bits());
        build[16] = u8::from(s.use_full_sweep);
        build[17] = u8::from(s.binned_bvh);
        put32(&mut build, 20, s.bonsai.grid_prims);
        put32(&mut build, 24, s.bonsai.prune_factor.to_bits());
        put32(&mut build, 28, s.bonsai.top_tree as u32);
        build[32] = u8::from(s.use_hploc);
        build[33] = u8::from(s.keep_splitting);
        build[34] = u8::from(s.post_optimize.is_some());
        put32(&mut build, 36, s.post_optimize.unwrap_or(25));
        build[40] = u8::from(s.simd.is_some());
        build[41] = u8::from(s.threads != 1);
        build[42] = u8::from(s.discard_intermediates);
        build[43] = u8::from(s.minimize_mem_use);
        let mut hq = [0; 12];
        put32(&mut hq, 0, s.hq_bins);
        hq[4] = u8::from(s.hq_odd_even);
        put32(&mut hq, 8, s.hq_leaf_prims);
        Self {
            build,
            hq,
            native_quads: None,
        }
    }
}
impl SavedSettings {
    pub(super) fn scalar() -> Box<Self> {
        Box::new(
            crate::BuildSettings {
                simd: None,
                threads: 1,
                ..Default::default()
            }
            .into(),
        )
    }

    // Spatial builders ignore presplitting. Full sweep and H-PLOC take
    // precedence over the spatial flag in the Build dispatcher.
    pub(super) fn presplit_factor(&self) -> Option<f32> {
        let b = &self.build;
        (b[0] != 0 && (b[1] == 0 || b[16] != 0 || b[32] != 0))
            .then(|| f32::from_ne_bytes(b[12..16].try_into().unwrap()))
    }

    // Offsets in tbvh_build_settings flag order, excluding the separate HQ flag.
    pub(crate) const FLAGS: [usize; 13] = [0, 1, 8, 9, 16, 17, 32, 33, 34, 40, 41, 42, 43];
    pub(crate) const BUILD: usize = 12 + W;
    pub(crate) const HQ: usize = INDICES + W + 4;
    pub(crate) fn read(obj: &[u8]) -> Self {
        let mut build = [0; 44];
        let mut hq = [0; 12];
        // Never retain padding or allow invalid bool representations in
        // the C++ object image if an untrusted cache is saved again.
        let s = &obj[Self::BUILD..];
        for k in Self::FLAGS {
            build[k] = u8::from(s[k] != 0);
        }
        for range in [4..8, 12..16, 20..32, 36..40] {
            build[range.clone()].copy_from_slice(&s[range]);
        }
        let t = &obj[Self::HQ..];
        hq[..4].copy_from_slice(&t[..4]);
        hq[4] = u8::from(t[4] != 0);
        hq[8..].copy_from_slice(&t[8..12]);
        let (_, quads) = crate::reload_policy::base_flag_offsets(W);
        Self {
            build,
            hq,
            native_quads: Some(obj[quads] != 0),
        }
    }
    pub(crate) fn write(&self, obj: &mut [u8]) {
        if let Some(enabled) = self.native_quads {
            let (_, quads) = crate::reload_policy::base_flag_offsets(W);
            obj[quads] = u8::from(enabled);
        }
        obj[Self::BUILD..Self::BUILD + 44].copy_from_slice(&self.build);
        obj[Self::HQ..Self::HQ + 12].copy_from_slice(&self.hq);
    }
}

use super::{number, take, u32_word, CPU_SIZE, HEADER, OBJECT, TRIS};
use crate::c_api::{Settings, BONSAI_TOP_CHEAPEST, BUILD_HQ_ODD_EVEN, BUILD_PRESPLIT};

impl SavedSettings {
    // The cache layout numbers belong to BVHBase, not the C layout enum.
    fn header(layout: u32) -> u32 {
        HEADER + ((layout - 1) << 24)
    }

    // Require the pinned ABI here. Older checked-in float images have
    // different settings offsets despite sharing the same cache version.
    pub(crate) fn protocol_read(mut bytes: &[u8], layout: u32) -> Option<Settings> {
        let header = u32_word(&mut bytes).ok()?;
        let native = layout != 3 && header == Self::header(layout);
        if !native && header != HEADER {
            return None;
        }
        let count = number(take(&mut bytes, 1, W).ok()?, 0).ok()?;
        let size = if header == HEADER {
            OBJECT
        } else if layout == 7 {
            848
        } else {
            CPU_SIZE
        };
        let obj = take(&mut bytes, 1, size).ok()?;
        if obj[120..124] != (header >> 24).to_ne_bytes()
            || count == 0
            || number(obj, TRIS).ok()? != count
        {
            return None;
        }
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
        let mut s = Settings {
            flags,
            min_spatial_overlap: f32::from_bits(word(&saved.build, 4)),
            presplit_factor: f32::from_bits(word(&saved.build, 12)),
            bonsai_grid_prims: word(&saved.build, 20),
            bonsai_prune_factor: f32::from_bits(word(&saved.build, 24)),
            bonsai_top_tree: word(&saved.build, 28),
            optimize_iterations: word(&saved.build, 36),
            ..Settings::default()
        };
        // Static CPU4 and CPU8 Load copy only BVHBuildSettings from a BVH2.
        // A native load restores the receiver's SAH and SBVH fields too.
        if native {
            let (trav, int) = crate::partition::cost_offsets(W);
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
        // Native caches can come from a build with larger MAXHQBINS.
        // Loading does not use the bin arrays. Bound the saved count by
        // the upstream uint32_t slice budget, not the default setter.
        if !crate::reload_policy::cache_hq_count(s.hq_bins)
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
    pub(crate) fn protocol_write(settings: &Settings, bytes: &mut [u8], layout: u32) {
        assert!(bytes.starts_with(&Self::header(layout).to_ne_bytes()));
        let obj = &mut bytes[4 + W..];
        let mut saved = SavedSettings {
            build: [0; 44],
            hq: [0; 12],
            native_quads: None,
        };
        for (bit, k) in SavedSettings::FLAGS.into_iter().enumerate() {
            saved.build[k] = u8::from(settings.flags & (1 << bit) != 0);
        }
        put32(&mut saved.build, 4, settings.min_spatial_overlap.to_bits());
        put32(&mut saved.build, 12, settings.presplit_factor.to_bits());
        put32(&mut saved.build, 20, settings.bonsai_grid_prims);
        put32(&mut saved.build, 24, settings.bonsai_prune_factor.to_bits());
        put32(&mut saved.build, 28, settings.bonsai_top_tree);
        put32(&mut saved.build, 36, settings.optimize_iterations);
        let (trav, int) = crate::partition::cost_offsets(W);
        put32(obj, trav, settings.c_trav.to_bits());
        put32(obj, int, settings.c_int.to_bits());
        put32(&mut saved.hq, 0, settings.hq_bins);
        saved.hq[4] = u8::from(settings.flags & BUILD_HQ_ODD_EVEN != 0);
        put32(&mut saved.hq, 8, settings.hq_leaf_prims);
        saved.write(obj);
    }
}

impl super::PackedInfo {
    pub(crate) fn cpu_leaf_quads(&self) -> bool {
        self.saved_settings
            .as_ref()
            .and_then(|s| s.native_quads)
            .unwrap_or(true)
    }

    pub(crate) fn set_cpu_leaf_quads(&mut self, enabled: bool) {
        if self.cpu_leaf_quads() != enabled {
            self.saved_settings
                .get_or_insert_with(SavedSettings::scalar)
                .native_quads = Some(enabled);
        }
    }
}
