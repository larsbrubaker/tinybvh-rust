// BVH4_CPU and BVH8_CPU keep their binary source for Optimize and Refit.
use super::super::DynamicMbvh;
use super::super::VertexSlice;
use super::{Bvh, CpuBvh, Faces, Geometry, Index, PackThreads, Triangle, Vec3};
use crate::{convert_tasks::TooDeep, BuildSettings, BvhContext, CpuKernel};

/// Packed CPU hierarchy. Owned builds retain BVH2 and MBVH for edits unless
/// `discard_intermediates` is set.
/// Query [Self::packed] directly or use [Self::into_packed] to release the
/// source hierarchy when no further changes are needed.
#[derive(Debug)]
pub struct DynamicCpuBvh<'a, const M: usize> {
    source: Option<DynamicMbvh<'a, M>>,
    packed: CpuBvh<'a, M>,
    threads: PackThreads,
}

impl<'a, const M: usize> DynamicCpuBvh<'a, M> {
    pub fn build(mesh: &'a [Triangle], settings: BuildSettings) -> Self {
        Self::build_with_leaf_quads(mesh, settings, true)
    }
    pub fn build_indexed(
        vertices: &'a [Vec3],
        faces: &'a [[Index; 3]],
        settings: BuildSettings,
    ) -> Self {
        Self::build_indexed_with_leaf_quads(vertices, faces, settings, true)
    }
    pub fn build_strided(
        vertices: VertexSlice<'a>,
        faces: Option<&'a [[Index; 3]]>,
        settings: BuildSettings,
    ) -> Self {
        Self::build_strided_with_leaf_quads(vertices, faces, settings, true)
    }
    /// Set the CPU destination's BVHBase::lQuads before Build or BuildHQ.
    /// When false, collapse charges for the actual triangle count. Leaves
    /// still hold up to four triangles. The binary builder is unaffected.
    pub fn build_with_leaf_quads(
        mesh: &'a [Triangle],
        settings: BuildSettings,
        quads: bool,
    ) -> Self {
        Self::configured(Geometry::Soup(mesh), settings, quads)
    }
    /// Indexed variant of [Self::build_with_leaf_quads].
    pub fn build_indexed_with_leaf_quads(
        vertices: &'a [Vec3],
        faces: &'a [[Index; 3]],
        settings: BuildSettings,
        quads: bool,
    ) -> Self {
        Self::configured(Geometry::Indexed(vertices, faces), settings, quads)
    }
    /// Interleaved variant of [Self::build_with_leaf_quads].
    pub fn build_strided_with_leaf_quads(
        vertices: VertexSlice<'a>,
        faces: Option<&'a [[Index; 3]]>,
        settings: BuildSettings,
        quads: bool,
    ) -> Self {
        Self::configured(
            Geometry::Strided(vertices, faces.map(Faces::Native)),
            settings,
            quads,
        )
    }
    fn configured(g: Geometry<'a>, settings: BuildSettings, quads: bool) -> Self {
        let threads = settings.threads;
        if settings.discard_intermediates {
            return Self {
                source: None,
                packed: CpuBvh::configured(g, settings, quads),
                threads: PackThreads::new(threads),
            };
        }
        let binary = CpuBvh::<M>::binary(g, settings);
        Self::from_configured_binary(binary, settings, quads, None)
            .expect("native conversion uses a growable stack")
    }

    // The C protocol can configure the inner SBVH bins independently.
    pub(crate) fn from_configured_binary(
        binary: Bvh<'a>,
        settings: BuildSettings,
        quads: bool,
        ctx: Option<&crate::BvhContext<'_>>,
    ) -> Result<Self, crate::convert_tasks::TooDeep> {
        let mut result = Self::from_bvh_in(binary, settings.threads, quads, ctx)?;
        result.set_destination_settings(settings);
        result.set_leaf_quads(quads);
        if settings.discard_intermediates {
            result.discard_source();
        }
        Ok(result)
    }
    pub(crate) fn discard_source(&mut self) {
        self.source = None;
    }

    pub(crate) fn set_destination_settings(&mut self, settings: BuildSettings) {
        self.threads.destination = settings.threads;
        self.packed.info.costs = settings.costs;
        self.packed.info.saved_settings = Some(Box::new(settings.into()));
    }

    /// Wrap a native or converted cache without retaining intermediate trees.
    /// The resulting layout supports traversal. Refit and optimize need a rebuild.
    pub fn from_packed(packed: CpuBvh<'a, M>) -> Self {
        Self {
            source: None,
            packed,
            threads: PackThreads::new(0),
        }
    }

    /// Take ownership of an existing triangle tree and retain its costs.
    pub fn from_bvh(binary: Bvh<'a>, threads: usize) -> Self {
        Self::from_bvh_in(binary, threads, true, None)
            .expect("native conversion uses a growable stack")
    }

    fn from_bvh_in(
        mut binary: Bvh<'a>,
        threads: usize,
        quads: bool,
        ctx: Option<&crate::BvhContext<'_>>,
    ) -> Result<Self, crate::convert_tasks::TooDeep> {
        binary.ensure_ordered(threads, ctx);
        binary.split_leaves(4);
        let source = DynamicMbvh::from_bvh_in(binary, 4, quads, threads, ctx)?;
        let packed = CpuBvh::pack_using(
            source.binary(),
            source.wide(),
            PackThreads::new(threads),
            source.opacity,
            source.binary().costs(),
            Vec::new(),
            ctx,
        );
        Ok(Self {
            source: Some(source),
            packed,
            threads: PackThreads::new(threads),
        })
    }
    /// Keep a caller-supplied wide tree for CPU refits and optimizations.
    /// Recover the updated tree with [Self::into_parts].
    pub fn from_mbvh(source: DynamicMbvh<'a, M>, settings: BuildSettings) -> Self {
        Self::from_mbvh_with_leaf_quads(source, settings, true)
    }
    /// Apply the destination's leaf pricing during conversion and subsequent edits.
    pub fn from_mbvh_with_leaf_quads(
        mut source: DynamicMbvh<'a, M>,
        settings: BuildSettings,
        quads: bool,
    ) -> Self {
        let packed = CpuBvh::from_mbvh_with_leaf_quads(&mut source, settings, quads);
        Self {
            source: Some(source),
            packed,
            threads: PackThreads::new(settings.threads),
        }
    }
    /// None after an owned build with discard enabled.
    pub fn intermediates(&self) -> Option<&DynamicMbvh<'a, M>> {
        self.source.as_ref()
    }
    /// Return both layouts, including edits to a caller-supplied tree.
    pub fn into_parts(self) -> (CpuBvh<'a, M>, Option<DynamicMbvh<'a, M>>) {
        (self.packed, self.source)
    }
    /// Panics if the build discarded its intermediates, as do refit and optimize.
    pub fn binary(&self) -> &Bvh<'a> {
        self.intermediates()
            .expect("CPU intermediates discarded")
            .binary()
    }
    fn binary_mut(&mut self) -> &mut Bvh<'a> {
        &mut self
            .source
            .as_mut()
            .expect("CPU intermediates discarded")
            .binary
    }
    pub fn packed(&self) -> &CpuBvh<'a, M> {
        &self.packed
    }
    pub fn into_packed(self) -> CpuBvh<'a, M> {
        self.packed
    }
    /// Set BVHBase::lQuads for the next refit or optimization. This changes
    /// the saved flag immediately. Existing blocks and the four-triangle
    /// capacity of each CPU leaf stay unchanged.
    pub fn set_leaf_quads(&mut self, enabled: bool) {
        self.packed.info.set_cpu_leaf_quads(enabled);
    }
    pub fn set_kernel(&mut self, kernel: CpuKernel) {
        self.packed.set_kernel(kernel);
    }
    /// Set maps on the packed destination alone. Refit and optimization
    /// inherit the retained wide maps when the destination has none.
    pub fn set_opacity_micro_maps(&mut self, data: &'a [u32], resolution: u32) {
        self.packed.set_opacity_micro_maps(data, resolution);
    }
    fn repack(&mut self, ctx: Option<&BvhContext<'_>>) -> Result<(), TooDeep> {
        let old = &mut self.packed;
        let source = self.source.as_mut().expect("CPU intermediates discarded");
        source.prepare_cpu_in(old.costs(), old.leaf_quads(), ctx)?;
        let mut next = CpuBvh::pack_using(
            source.binary(),
            source.wide(),
            self.threads,
            super::Opacity::inherit(old.opacity, source.opacity),
            old.costs(),
            old.data.take_for_repack(),
            ctx,
        );
        next.kernel = old.kernel;
        next.info.rebuildable = old.info.rebuildable;
        next.info.saved_settings = old.info.saved_settings.take();
        self.packed = next;
        Ok(())
    }
    /// Refit the binary bounds, then recollapse and emit the CPU blocks.
    /// As in BVH2, primitive counts must match and spatial splits require a rebuild.
    pub fn refit(&mut self, mesh: &'a [Triangle]) {
        self.refit_in(mesh, None)
            .expect("native conversion uses a growable stack");
    }
    /// Refit and repack using the caller's synchronous loops. One build thread
    /// disables dispatch. Panics if the upstream conversion stack overflows.
    pub fn refit_with_context(&mut self, mesh: &'a [Triangle], ctx: &BvhContext<'_>) {
        self.refit_in(mesh, Some(ctx))
            .expect("CPU conversion tree too deep");
    }
    pub(crate) fn refit_in(
        &mut self,
        mesh: &'a [Triangle],
        ctx: Option<&BvhContext<'_>>,
    ) -> Result<(), TooDeep> {
        let threads = self.prepare_refit(ctx);
        self.binary_mut().refit_with_threads(mesh, threads);
        self.repack(ctx)
    }
    pub fn refit_indexed(&mut self, vertices: &'a [Vec3], faces: &'a [[Index; 3]]) {
        self.refit_indexed_in(vertices, faces, None)
            .expect("native conversion uses a growable stack");
    }
    /// Indexed variant of [Self::refit_with_context].
    pub fn refit_indexed_with_context(
        &mut self,
        vertices: &'a [Vec3],
        faces: &'a [[Index; 3]],
        ctx: &BvhContext<'_>,
    ) {
        self.refit_indexed_in(vertices, faces, Some(ctx))
            .expect("CPU conversion tree too deep");
    }
    pub(crate) fn refit_indexed_in(
        &mut self,
        vertices: &'a [Vec3],
        faces: &'a [[Index; 3]],
        ctx: Option<&BvhContext<'_>>,
    ) -> Result<(), TooDeep> {
        let threads = self.prepare_refit(ctx);
        self.binary_mut()
            .refit_indexed_with_threads(vertices, faces, threads);
        self.repack(ctx)
    }
    pub fn refit_strided(&mut self, vertices: VertexSlice<'a>, faces: Option<&'a [[Index; 3]]>) {
        self.refit_strided_in(vertices, faces, None)
            .expect("native conversion uses a growable stack");
    }
    /// Strided variant of [Self::refit_with_context].
    pub fn refit_strided_with_context(
        &mut self,
        vertices: VertexSlice<'a>,
        faces: Option<&'a [[Index; 3]]>,
        ctx: &BvhContext<'_>,
    ) {
        self.refit_strided_in(vertices, faces, Some(ctx))
            .expect("CPU conversion tree too deep");
    }
    pub(crate) fn refit_strided_in(
        &mut self,
        vertices: VertexSlice<'a>,
        faces: Option<&'a [[Index; 3]]>,
        ctx: Option<&BvhContext<'_>>,
    ) -> Result<(), TooDeep> {
        let threads = self.prepare_refit(ctx);
        self.binary_mut()
            .refit_strided_with_threads(vertices, faces, threads);
        self.repack(ctx)
    }
    // BVH2::Refit runs a serial reverse sweep after any required compaction.
    // A borrowed scheduler must not silently fall back to native workers.
    fn prepare_refit(&mut self, ctx: Option<&BvhContext<'_>>) -> usize {
        let threads = self.threads.source;
        if ctx.is_some() {
            self.binary_mut().ensure_ordered(threads, ctx);
            1
        } else {
            threads
        }
    }
    /// Apply the upstream CPU layout's Optimize call using BVH2's default epsilon.
    pub fn optimize(&mut self, iterations: u32, mu: u32) {
        self.optimize_in(iterations, mu, None)
            .expect("native conversion uses a growable stack");
    }
    /// Optimize BVH2, then collapse and repack once using the borrowed scheduler.
    /// Panics if the upstream conversion stack overflows.
    pub fn optimize_with_context(&mut self, iterations: u32, mu: u32, ctx: &BvhContext<'_>) {
        self.optimize_in(iterations, mu, Some(ctx))
            .expect("CPU conversion tree too deep");
    }
    pub(crate) fn optimize_in(
        &mut self,
        iterations: u32,
        mu: u32,
        ctx: Option<&BvhContext<'_>>,
    ) -> Result<(), TooDeep> {
        let threads = self.threads.source;
        self.binary_mut()
            .optimize_in(iterations, mu, 0.1, threads, ctx);
        self.repack(ctx)
    }
}
