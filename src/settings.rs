// BVH::Build, tiny_bvh_base.h. The same precedence applies to triangle soup,
// shared vertices and vertex slices. Only the f32 specialization has BuildSIMD.
use super::{
    geometry::{Faces, Geometry},
    tree::BuildPool,
    Bvh, Index, Triangle, Vec3, VertexSlice, SIMD_BUILD,
};
use crate::{BuildMethod, BuildOptions, BuildSettings, HqOptions, SimdBuildOptions};

pub(super) type SuppliedBonsai = fn(
    &crate::c_api::allocation::Storage<crate::c_api::allocation::Header>,
    &mut super::protocol_binary::BinaryBuffers,
    Geometry<'_>,
    BuildSettings,
    bool,
) -> Option<bool>;
pub(super) type SimdPrepare = fn(
    Geometry<'_>,
    crate::SimdBuilder,
    &mut Vec<super::Node>,
    Option<&crate::BvhContext<'_>>,
) -> super::Node;
pub(super) type SimdBuild =
    for<'a> fn(Geometry<'a>, SimdBuildOptions, crate::SahCosts, BuildPool) -> Bvh<'a>;

impl<'a> Bvh<'a> {
    // Direct scalar entry points bypass the configured dispatcher. Retain
    // the caller's policy even when the mesh is too small to spawn jobs.
    pub(super) fn scalar_options(
        g: Geometry<'a>,
        options: BuildOptions,
        costs: crate::SahCosts,
        bins: u32,
        pool: BuildPool,
    ) -> Self {
        let mut tree = Self::build_in(g, options, costs, bins, pool);
        let settings = BuildSettings {
            simd: None,
            threads: options.threads,
            keep_splitting: options.keep_splitting,
            use_full_sweep: options.method == BuildMethod::FullSweep,
            use_hploc: options.method == BuildMethod::Hploc,
            ..Default::default()
        };
        tree.saved_settings = Some(Box::new(settings.into()));
        tree
    }

    /// Select a triangle builder as in TinyBVH's Build, including optional optimization.
    pub fn build_configured(mesh: &'a [Triangle], settings: BuildSettings) -> Self {
        Self::configured(Geometry::Soup(mesh), settings)
    }

    /// Configured Build with caller-supplied job hooks. Select `binned_bvh`
    /// for SIMD binning or clear it for Bonsai. Spatial builds (including
    /// Bonsai HQ) copy positions for owned jobs.
    pub fn build_configured_with_context(
        mesh: &'a [Triangle],
        settings: BuildSettings,
        ctx: &crate::BvhContext<'static>,
    ) -> Self {
        Self::configured_with_pool(Geometry::Soup(mesh), settings, BuildPool::scheduled(ctx))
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
        Self::configured_with_pool(g, s, BuildPool::default())
    }

    pub(super) fn configured_with_pool(g: Geometry<'a>, s: BuildSettings, pool: BuildPool) -> Self {
        let simd = SIMD_BUILD.zip(s.simd);
        let prior_capacity = pool.capacity;
        let ctx = pool.context;
        let scalar = |method, pool| {
            let options = BuildOptions {
                method,
                keep_splitting: s.keep_splitting,
                threads: s.threads,
            };
            if let Some(factor) = s.presplit_factor {
                Self::presplit_using(
                    g,
                    options,
                    factor,
                    s.presplit_post_pass,
                    s.costs,
                    s.bins,
                    pool,
                )
            } else {
                Self::build_in(g, options, s.costs, s.bins, pool)
            }
        };
        let mut tree = if s.use_full_sweep {
            scalar(BuildMethod::FullSweep, pool)
        } else if s.use_hploc {
            scalar(BuildMethod::Hploc, pool)
        } else if s.use_spatial_splits && (simd.is_none() || s.binned_bvh) {
            let options = HqOptions {
                threads: s.threads,
                keep_splitting: s.keep_splitting,
                leaf_prims: s.hq_leaf_prims,
            };
            let bins = crate::partition::hq_bins(s.hq_bins, s.hq_odd_even);
            // Double has no BuildSIMD entry point, but its ARM header
            // specializes the SBVH BinBox reductions too.
            let neon = matches!(s.simd, Some(crate::SimdBuilder::Neon));
            let build = match (bins, neon) {
                ([8, 8], false) => Self::spatial_build_tuned::<8, 8, false>,
                ([8, 8], true) => Self::spatial_build_tuned::<8, 8, true>,
                ([_, odd], false) if odd > 128 => Self::spatial_build_tuned::<0, 0, false>,
                ([_, odd], true) if odd > 128 => Self::spatial_build_tuned::<0, 0, true>,
                (_, false) => Self::spatial_build_tuned::<128, 128, false>,
                (_, true) => Self::spatial_build_tuned::<128, 128, true>,
            };
            build(
                g,
                options,
                s.min_spatial_overlap,
                s.spatial_skip_smallest_axis,
                bins,
                s.costs,
                pool,
            )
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
                pool,
            )
        } else {
            scalar(BuildMethod::Binned, pool)
        };
        if prior_capacity != 0 {
            tree.pool = Some(crate::wide_state::rebuild_pool(
                prior_capacity,
                tree.allocated_nodes(),
                true,
            ));
        }
        tree.saved_settings = Some(Box::new(super::cache::SavedSettings::from(s)));
        tree.leaf_limit =
            crate::reload_policy::build_leaf_hint(s.keep_splitting, s.hq_leaf_prims) as Index;
        if let Some(iterations) = s.post_optimize {
            tree.optimize_in(iterations, 8, 0.1, s.threads, ctx.as_ref());
        }
        tree
    }
}
