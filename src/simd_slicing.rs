// BuildSIMDSubtree's compile-time controls are local to one Rust build.
// They do not change BVHSettings or the binary cache format.
use super::{
    geometry::{Faces, Geometry},
    tree::BuildPool,
    Bvh, Triangle, Vec3, VertexSlice,
};
use crate::{hq_slicing::Preparation, BuildSettings, BvhContext};

/// Horizontal slicing for single-precision NEON and AVX builds, including
/// binned Bonsai top trees. Mini trees always use serial binning. Changing
/// the AVX slice boundaries can change primitive order on equal hits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimdSlicing {
    pub(super) preparation: Preparation,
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
            preparation: Preparation::DEFAULT,
            max_slices,
            threshold,
        }
    }

    /// Set MT_PREP_TASK_PRIMS and MT_PREP_MAX_TASKS for fragment preparation,
    /// Bonsai grid passes and Bonsai HQ partitioning. Both must be positive.
    /// The cap is independent of the SIMD binning budget and worker count.
    pub const fn with_preparation(mut self, prims: u32, maximum: u32) -> Self {
        self.preparation = Preparation::new(prims, maximum);
        self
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
