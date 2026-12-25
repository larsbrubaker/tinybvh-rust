// BVH8_CWBVH::Build, Optimize and SAHCost, tiny_bvh_base.h.
use super::super::triangle::MapConflict;
use super::super::{
    geometry::{Faces, Geometry},
    CwFormat, DynamicMbvh, Triangle, VertexSlice,
};
use super::{Bvh, CwBvh, CwKernel, Mbvh, Vec3};
use crate::BuildSettings;

/// Compressed GPU hierarchy with the BVH2 and MBVH8 retained for optimization.
/// Set `settings.use_spatial_splits` for BuildHQ. Query [Self::packed] or
/// release both intermediate trees with [Self::into_packed].
#[derive(Debug)]
pub struct DynamicCwBvh<'a> {
    conflict: MapConflict,
    source: DynamicMbvh<'a, 8>,
    packed: CwBvh,
    format: CwFormat,
    threads: usize,
}

impl<'a> DynamicCwBvh<'a> {
    pub fn build(mesh: &'a [Triangle], settings: BuildSettings, format: CwFormat) -> Self {
        Self::configured(Geometry::Soup(mesh), settings, format)
    }

    pub fn build_indexed(
        vertices: &'a [Vec3],
        faces: &'a [[u32; 3]],
        settings: BuildSettings,
        format: CwFormat,
    ) -> Self {
        Self::configured(Geometry::Indexed(vertices, faces), settings, format)
    }

    pub fn build_strided(
        vertices: VertexSlice<'a>,
        faces: Option<&'a [[u32; 3]]>,
        settings: BuildSettings,
        format: CwFormat,
    ) -> Self {
        Self::configured(
            Geometry::Strided(vertices, faces.map(Faces::Native)),
            settings,
            format,
        )
    }

    fn configured(g: Geometry<'a>, settings: BuildSettings, format: CwFormat) -> Self {
        let binary = CwBvh::configured_source(g, settings);
        let mut result = Self::from_bvh(binary, settings.threads, format);
        result.packed.cache.info.saved_settings = Some(Box::new(settings.into()));
        result
    }

    /// Take ownership of a triangle tree. Split oversized leaves once, then
    /// price individual primitives during each collapse, using the tree's costs.
    pub fn from_bvh(binary: Bvh<'a>, threads: usize, format: CwFormat) -> Self {
        Self::from_bvh_in(binary, threads, format, None)
            .expect("native conversion uses a growable stack")
    }
    pub(crate) fn from_bvh_in(
        mut binary: Bvh<'a>,
        threads: usize,
        format: CwFormat,
        ctx: Option<&crate::BvhContext<'_>>,
    ) -> Result<Self, crate::convert_tasks::TooDeep> {
        binary.ensure_ordered(threads, ctx);
        assert!(!binary.is_tlas() && !binary.has_custom_geometry());
        let leaf_limit = CwBvh::prepare_wide(&mut binary, threads);
        let source = DynamicMbvh::from_bvh_in(binary, leaf_limit, false, threads, ctx)?;
        let packed = Self::pack(&source, format, threads);
        Ok(Self {
            conflict: MapConflict::default(),
            source,
            packed,
            format,
            threads,
        })
    }

    fn pack(source: &DynamicMbvh<'a, 8>, format: CwFormat, threads: usize) -> CwBvh {
        let mut packed = CwBvh::pack(
            source.binary(),
            source.wide(),
            format.precomputed,
            format.avx2_order,
            threads,
        );
        packed.cache.info.costs = source.wide().costs();
        packed
    }

    pub fn binary(&self) -> &Bvh<'a> {
        self.source.binary()
    }

    pub fn wide(&self) -> &Mbvh<8> {
        self.source.wide()
    }

    pub fn packed(&self) -> &CwBvh {
        &self.packed
    }

    /// Set map metadata on the upload layout independently of its source.
    pub fn set_opacity_micro_maps(&mut self, data: &[u32], resolution: u32) {
        self.conflict = MapConflict::new(self.source.opacity, data, resolution);
        self.packed.set_opacity_micro_maps(data, resolution);
    }

    pub fn into_packed(self) -> CwBvh {
        self.packed
    }

    pub(crate) fn set_protocol_costs(&mut self, costs: crate::SahCosts) {
        self.packed.set_protocol_costs(costs);
    }

    pub fn set_kernel(&mut self, kernel: CwKernel) {
        self.packed.set_kernel(kernel);
    }

    /// Normalized SAH of the retained MBVH8, before quantization.
    pub fn sah_cost(&self) -> f32 {
        self.subtree_sah_cost(0)
    }

    /// Index into [Self::wide]. Only the root cost is normalized.
    pub fn subtree_sah_cost(&self, root: u32) -> f32 {
        self.wide().sah_cost(root)
    }

    /// Reinsert subtrees in BVH2 and rebuild both wide representations.
    pub fn optimize(&mut self, iterations: u32, mu: u32) {
        self.optimize_in(iterations, mu, None)
            .expect("native conversion uses a growable stack");
    }
    pub(crate) fn optimize_in(
        &mut self,
        iterations: u32,
        mu: u32,
        ctx: Option<&crate::BvhContext<'_>>,
    ) -> Result<(), crate::convert_tasks::TooDeep> {
        self.source.optimize_in(iterations, mu, ctx)?;
        self.conflict.check();
        let mut next = Self::pack(&self.source, self.format, self.threads);
        next.kernel = self.packed.kernel;
        next.cache.inherit_maps(&self.packed.cache);
        next.cache.info.costs = self.packed.costs();
        next.cache.info.saved_settings = self.packed.cache.info.saved_settings.take();
        self.packed = next;
        Ok(())
    }
}
