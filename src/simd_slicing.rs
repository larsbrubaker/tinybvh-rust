// BuildSIMDSubtree's compile-time controls are local to one Rust build.
// They do not change BVHSettings or the binary cache format.
use super::{
    geometry::{Faces, Geometry},
    tree::BuildPool,
    Bvh, Triangle, Vec3, VertexSlice,
};
use crate::{BuildSettings, BvhContext};

/// Horizontal slicing for single-precision NEON and AVX builds, including
/// binned Bonsai top trees. Mini trees always use serial binning. Changing
/// the AVX slice boundaries can change primitive order on equal hits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimdSlicing {
    max_slices: u32,
    threshold: u32,
}

impl Default for SimdSlicing {
    fn default() -> Self {
        Self::new(24, 50_000)
    }
}

impl SimdSlicing {
    /// Match `MT_SIMD_MAX_SLICES` and `MT_SIMD_SLICE_THRESHOLD`.
    /// A node must exceed the threshold. Two fewer slices are used per
    /// level, down to one. The usual build threading rules still apply.
    /// Panics for a zero slice budget.
    pub const fn new(max_slices: u32, threshold: u32) -> Self {
        assert!(max_slices > 0);
        Self {
            max_slices,
            threshold,
        }
    }

    #[inline]
    pub(super) fn count(self, n: usize, depth: u32) -> usize {
        crate::hq_tasks::simd(n, depth, self.max_slices, self.threshold)
    }

    fn pool(self, ctx: Option<&BvhContext<'static>>) -> BuildPool<'static> {
        BuildPool {
            slicing: self,
            context: ctx.copied(),
            ..Default::default()
        }
    }

    /// Configured triangle build. Pass `None` for native worker scheduling.
    pub fn build<'a>(
        self,
        mesh: &'a [Triangle],
        settings: BuildSettings,
        ctx: Option<&BvhContext<'static>>,
    ) -> Bvh<'a> {
        Bvh::configured_with_pool(Geometry::Soup(mesh), settings, self.pool(ctx))
    }

    /// Configured indexed build with the same slicing and scheduler rules.
    pub fn build_indexed<'a>(
        self,
        vertices: &'a [Vec3],
        faces: &'a [[u32; 3]],
        settings: BuildSettings,
        ctx: Option<&BvhContext<'static>>,
    ) -> Bvh<'a> {
        Bvh::configured_with_pool(Geometry::Indexed(vertices, faces), settings, self.pool(ctx))
    }

    /// Configured strided build with optional indices.
    pub fn build_strided<'a>(
        self,
        vertices: VertexSlice<'a>,
        faces: Option<&'a [[u32; 3]]>,
        settings: BuildSettings,
        ctx: Option<&BvhContext<'static>>,
    ) -> Bvh<'a> {
        Bvh::configured_with_pool(
            Geometry::Strided(vertices, faces.map(Faces::Native)),
            settings,
            self.pool(ctx),
        )
    }
}
