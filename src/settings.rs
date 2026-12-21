// BVH::Build, tiny_bvh_base.h. The same precedence applies to triangle soup,
// shared vertices and vertex slices. Only the f32 specialization has BuildSIMD.
use super::{
    geometry::{Faces, Geometry},
    Bvh, Index, Triangle, Vec3, VertexSlice, SIMD_BUILD,
};
use crate::{BuildMethod, BuildOptions, BuildSettings, HqOptions, SimdBuildOptions};

pub(super) type SimdBuild = for<'a> fn(Geometry<'a>, SimdBuildOptions, crate::SahCosts) -> Bvh<'a>;

impl<'a> Bvh<'a> {
    /// Select a triangle builder as in TinyBVH's Build, including optional optimization.
    pub fn build_configured(mesh: &'a [Triangle], settings: BuildSettings) -> Self {
        Self::configured(Geometry::Soup(mesh), settings)
    }

    /// Configured Build with shared vertices and zero-based triangle indices.
    pub fn build_indexed_configured(
        vertices: &'a [Vec3],
        faces: &'a [[Index; 3]],
        settings: BuildSettings,
    ) -> Self {
        Self::configured(Geometry::Indexed(vertices, faces), settings)
    }

    /// Configured Build over interleaved vertex records, optionally indexed.
    pub fn build_strided_configured(
        vertices: VertexSlice<'a>,
        faces: Option<&'a [[Index; 3]]>,
        settings: BuildSettings,
    ) -> Self {
        Self::configured(
            Geometry::Strided(vertices, faces.map(Faces::Native)),
            settings,
        )
    }

    pub(super) fn configured(g: Geometry<'a>, s: BuildSettings) -> Self {
        let simd = SIMD_BUILD.zip(s.simd);
        let scalar = |method| {
            let options = BuildOptions {
                method,
                keep_splitting: s.keep_splitting,
                threads: s.threads,
            };
            if let Some(factor) = s.presplit_factor {
                Self::presplit_using(g, options, factor, s.presplit_post_pass, s.costs, s.bins)
            } else {
                Self::build_weighted(g, options, s.costs, s.bins)
            }
        };
        let mut tree = if s.use_full_sweep {
            scalar(BuildMethod::FullSweep)
        } else if s.use_hploc {
            scalar(BuildMethod::Hploc)
        } else if s.use_spatial_splits && (simd.is_none() || s.binned_bvh) {
            let options = HqOptions {
                threads: s.threads,
                keep_splitting: s.keep_splitting,
                leaf_prims: s.hq_leaf_prims,
            };
            let bins = crate::partition::hq_bins(s.hq_bins, s.hq_odd_even);
            if bins == [8, 8] {
                Self::spatial_build_tuned::<8, 8>(
                    g,
                    options,
                    s.min_spatial_overlap,
                    s.spatial_skip_smallest_axis,
                    bins,
                    s.costs,
                )
            } else {
                Self::spatial_build_tuned::<128, 128>(
                    g,
                    options,
                    s.min_spatial_overlap,
                    s.spatial_skip_smallest_axis,
                    bins,
                    s.costs,
                )
            }
        } else if let Some((build, builder)) = simd {
            build(
                g,
                SimdBuildOptions {
                    builder,
                    bonsai: (!s.binned_bvh).then_some(s.bonsai),
                    presplit_factor: s.presplit_factor,
                    presplit_post_pass: s.presplit_post_pass,
                    spatial_splits: s.use_spatial_splits,
                    keep_splitting: s.keep_splitting,
                    threads: s.threads,
                },
                s.costs,
            )
        } else {
            scalar(BuildMethod::Binned)
        };
        tree.saved_settings = Some(Box::new(super::cache::SavedSettings::from(s)));
        if s.keep_splitting {
            tree.leaf_limit = s.hq_leaf_prims.max(1) as Index;
        }
        if let Some(iterations) = s.post_optimize {
            tree.optimize_with_threads(iterations, 8, 0.1, s.threads);
        }
        tree
    }
}
