// BVH4_CPU and BVH8_CPU keep their binary source for Optimize and Refit.
// The wide nodes are transient. Each conversion collapses the binary tree again.
use super::super::VertexSlice;
use super::{Bvh, CpuBvh, Faces, Geometry, Index, Triangle, Vec3};
use crate::{BuildSettings, CpuKernel};

/// Packed CPU hierarchy with the intermediate BVH2 retained for edits.
/// Query [Self::packed] directly or use [Self::into_packed] to release the
/// source hierarchy when no further changes are needed.
#[derive(Debug)]
pub struct DynamicCpuBvh<'a, const M: usize> {
    binary: Bvh<'a>,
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
        let mut binary = CpuBvh::<M>::binary(g, settings);
        let threads = settings.threads;
        let mut packed = CpuBvh::pack(&mut binary, threads, None, settings.costs);
        packed.info.saved_settings = Some(Box::new(settings.into()));
        Self {
            binary,
            packed,
            threads,
        }
    }
    /// Take ownership of an existing triangle tree and retain its costs.
    pub fn from_bvh(mut binary: Bvh<'a>, threads: usize) -> Self {
        let costs = binary.costs();
        let opacity = binary.opacity;
        let packed = CpuBvh::pack(&mut binary, threads, opacity, costs);
        Self {
            binary,
            packed,
            threads,
        }
    }
    pub fn binary(&self) -> &Bvh<'a> {
        &self.binary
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
        self.binary.set_opacity_micro_maps(data, resolution);
        self.packed.set_opacity_micro_maps(data, resolution);
    }
    fn repack(&mut self) {
        let old = &mut self.packed;
        let mut next = CpuBvh::pack_into(
            &mut self.binary,
            self.threads,
            old.opacity,
            old.costs(),
            std::mem::take(&mut old.data),
        );
        next.kernel = old.kernel;
        next.info.saved_settings = old.info.saved_settings.take();
        self.packed = next;
    }
    /// Refit the binary bounds, then recollapse and emit the CPU blocks.
    /// As in BVH2, primitive counts must match and spatial splits require a rebuild.
    pub fn refit(&mut self, mesh: &'a [Triangle]) {
        self.binary.refit_with_threads(mesh, self.threads);
        self.repack();
    }
    pub fn refit_indexed(&mut self, vertices: &'a [Vec3], faces: &'a [[Index; 3]]) {
        self.binary
            .refit_indexed_with_threads(vertices, faces, self.threads);
        self.repack();
    }
    pub fn refit_strided(&mut self, vertices: VertexSlice<'a>, faces: Option<&'a [[Index; 3]]>) {
        self.binary
            .refit_strided_with_threads(vertices, faces, self.threads);
        self.repack();
    }
    /// Apply the upstream CPU layout's Optimize call using BVH2's default epsilon.
    pub fn optimize(&mut self, iterations: u32, mu: u32) {
        self.binary
            .optimize_with_threads(iterations, mu, 0.1, self.threads);
        self.repack();
    }
}
