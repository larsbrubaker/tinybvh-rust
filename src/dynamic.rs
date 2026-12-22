// BVH4_CPU and BVH8_CPU keep their binary source for Optimize and Refit.
use super::super::DynamicMbvh;
use super::super::VertexSlice;
use super::{Bvh, CpuBvh, Faces, Geometry, Index, Triangle, Vec3};
use crate::{BuildSettings, CpuKernel};

/// Packed CPU hierarchy. Owned builds retain BVH2 and MBVH for edits unless
/// `discard_intermediates` is set.
/// Query [Self::packed] directly or use [Self::into_packed] to release the
/// source hierarchy when no further changes are needed.
#[derive(Debug)]
pub struct DynamicCpuBvh<'a, const M: usize> {
    source: Option<DynamicMbvh<'a, M>>,
    packed: CpuBvh<'a, M>,
    threads: usize,
}

impl<'a, const M: usize> DynamicCpuBvh<'a, M> {
    pub fn build(mesh: &'a [Triangle], settings: BuildSettings) -> Self {
        Self::configured(Geometry::Soup(mesh), settings)
    }
    pub fn build_indexed(
        vertices: &'a [Vec3],
        faces: &'a [[Index; 3]],
        settings: BuildSettings,
    ) -> Self {
        Self::configured(Geometry::Indexed(vertices, faces), settings)
    }
    pub fn build_strided(
        vertices: VertexSlice<'a>,
        faces: Option<&'a [[Index; 3]]>,
        settings: BuildSettings,
    ) -> Self {
        Self::configured(
            Geometry::Strided(vertices, faces.map(Faces::Native)),
            settings,
        )
    }
    fn configured(g: Geometry<'a>, settings: BuildSettings) -> Self {
        let threads = settings.threads;
        if settings.discard_intermediates {
            return Self {
                source: None,
                packed: CpuBvh::configured(g, settings),
                threads,
            };
        }
        let binary = CpuBvh::<M>::binary(g, settings);
        Self::from_configured_binary(binary, settings, None)
            .expect("native conversion uses a growable stack")
    }

    // The C protocol can configure the inner SBVH bins independently.
    pub(crate) fn from_configured_binary(
        binary: Bvh<'a>,
        settings: BuildSettings,
        ctx: Option<&crate::BvhContext<'_>>,
    ) -> Result<Self, crate::convert_tasks::TooDeep> {
        let mut result = Self::from_bvh_in(binary, settings.threads, ctx)?;
        result.set_destination_settings(settings);
        if settings.discard_intermediates {
            result.discard_source();
        }
        Ok(result)
    }
    pub(crate) fn discard_source(&mut self) {
        self.source = None;
    }

    pub(crate) fn set_destination_settings(&mut self, settings: BuildSettings) {
        self.packed.info.costs = settings.costs;
        self.packed.info.saved_settings = Some(Box::new(settings.into()));
    }

    /// Wrap a native or converted cache without retaining intermediate trees.
    /// The resulting layout supports traversal. Refit and optimize need a rebuild.
    pub fn from_packed(packed: CpuBvh<'a, M>) -> Self {
        Self {
            source: None,
            packed,
            threads: 0,
        }
    }

    /// Take ownership of an existing triangle tree and retain its costs.
    pub fn from_bvh(binary: Bvh<'a>, threads: usize) -> Self {
        Self::from_bvh_in(binary, threads, None).expect("native conversion uses a growable stack")
    }

    fn from_bvh_in(
        mut binary: Bvh<'a>,
        threads: usize,
        ctx: Option<&crate::BvhContext<'_>>,
    ) -> Result<Self, crate::convert_tasks::TooDeep> {
        binary.ensure_ordered(threads, ctx);
        binary.split_leaves(4);
        let source = DynamicMbvh::from_bvh_in(binary, 4, true, threads, ctx)?;
        let packed = CpuBvh::pack_using(
            source.binary(),
            source.wide(),
            threads,
            source.binary().opacity,
            source.binary().costs(),
            Vec::new(),
            ctx,
        );
        Ok(Self {
            source: Some(source),
            packed,
            threads,
        })
    }
    /// Keep a caller-supplied wide tree for CPU refits and optimizations.
    /// Recover the updated tree with [Self::into_parts].
    pub fn from_mbvh(mut source: DynamicMbvh<'a, M>, settings: BuildSettings) -> Self {
        let packed = CpuBvh::from_mbvh(&mut source, settings);
        Self {
            source: Some(source),
            packed,
            threads: settings.threads,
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
    pub fn set_kernel(&mut self, kernel: CpuKernel) {
        self.packed.set_kernel(kernel);
    }
    pub fn set_opacity_micro_maps(&mut self, data: &'a [u32], resolution: u32) {
        if let Some(source) = &mut self.source {
            source.binary.set_opacity_micro_maps(data, resolution);
        }
        self.packed.set_opacity_micro_maps(data, resolution);
    }
    fn repack(&mut self) {
        let old = &mut self.packed;
        let source = self.source.as_mut().expect("CPU intermediates discarded");
        source.prepare_cpu(old.costs());
        let mut next = CpuBvh::pack_into(
            source.binary(),
            source.wide(),
            self.threads,
            old.opacity,
            old.costs(),
            std::mem::take(&mut old.data),
        );
        next.kernel = old.kernel;
        next.info.rebuildable = old.info.rebuildable;
        next.info.saved_settings = old.info.saved_settings.take();
        self.packed = next;
    }
    /// Refit the binary bounds, then recollapse and emit the CPU blocks.
    /// As in BVH2, primitive counts must match and spatial splits require a rebuild.
    pub fn refit(&mut self, mesh: &'a [Triangle]) {
        let threads = self.threads;
        self.binary_mut().refit_with_threads(mesh, threads);
        self.repack();
    }
    pub fn refit_indexed(&mut self, vertices: &'a [Vec3], faces: &'a [[Index; 3]]) {
        let threads = self.threads;
        self.binary_mut()
            .refit_indexed_with_threads(vertices, faces, threads);
        self.repack();
    }
    pub fn refit_strided(&mut self, vertices: VertexSlice<'a>, faces: Option<&'a [[Index; 3]]>) {
        let threads = self.threads;
        self.binary_mut()
            .refit_strided_with_threads(vertices, faces, threads);
        self.repack();
    }
    /// Apply the upstream CPU layout's Optimize call using BVH2's default epsilon.
    pub fn optimize(&mut self, iterations: u32, mu: u32) {
        let threads = self.threads;
        self.binary_mut()
            .optimize_with_threads(iterations, mu, 0.1, threads);
        self.repack();
    }
}
