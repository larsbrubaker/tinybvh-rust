use super::{put32, INDICES, W};

// BVHBuildSettings and the three SBVH tuning fields are persisted by
// BVH::Save. They describe the source build, never control a loaded tree.
#[derive(Debug)]
pub struct SavedSettings {
    pub(super) loaded_pool: Option<usize>,
    pub(super) build: [u8; 44],
    pub(super) hq: [u8; 12],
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
            loaded_pool: None,
            build,
            hq,
        }
    }
}
impl SavedSettings {
    // Spatial builders ignore presplitting. Full sweep and H-PLOC take
    // precedence over the spatial flag in the Build dispatcher.
    pub(super) fn presplit_factor(&self) -> Option<f32> {
        let b = &self.build;
        (b[0] != 0 && (b[1] == 0 || b[16] != 0 || b[32] != 0))
            .then(|| f32::from_ne_bytes(b[12..16].try_into().unwrap()))
    }

    const BUILD: usize = 12 + W;
    const HQ: usize = INDICES + W + 4;
    pub(super) fn read(obj: &[u8]) -> Self {
        let mut build = [0; 44];
        let mut hq = [0; 12];
        // Never retain padding or allow invalid bool representations in
        // the C++ object image if an untrusted cache is saved again.
        let s = &obj[Self::BUILD..];
        for k in [0, 1, 8, 9, 16, 17, 32, 33, 34, 40, 41, 42, 43] {
            build[k] = u8::from(s[k] != 0);
        }
        for range in [4..8, 12..16, 20..32, 36..40] {
            build[range.clone()].copy_from_slice(&s[range]);
        }
        let t = &obj[Self::HQ..];
        hq[..4].copy_from_slice(&t[..4]);
        hq[4] = u8::from(t[4] != 0);
        hq[8..].copy_from_slice(&t[8..12]);
        Self {
            loaded_pool: None,
            build,
            hq,
        }
    }
    pub(super) fn write(&self, obj: &mut [u8]) {
        obj[Self::BUILD..Self::BUILD + 44].copy_from_slice(&self.build);
        obj[Self::HQ..Self::HQ + 12].copy_from_slice(&self.hq);
    }
}
