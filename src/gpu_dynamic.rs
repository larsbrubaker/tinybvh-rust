// BVH_GPU::Build, Optimize and SAHCost, tiny_bvh_base.h.
use super::{BuildSettings, Bvh, GpuBvh, SahCosts, Triangle, Vec3, VertexSlice};

/// Two-way GPU buffers with the source BVH2 retained for optimization and SAH.
/// Set `use_spatial_splits` for BuildHQ. Use [Self::packed] for host queries
/// or upload, and [Self::into_packed] to discard the source after the last edit.
#[derive(Debug)]
pub struct DynamicGpuBvh<'a> {
    binary: Bvh<'a>,
    gpu: GpuBvh,
    threads: usize,
}

impl<'a> DynamicGpuBvh<'a> {
    pub fn build(mesh: &'a [Triangle], settings: BuildSettings) -> Self {
        Self::from_bvh_with_costs(
            Bvh::build_configured(mesh, settings),
            settings.threads,
            settings.costs,
        )
    }

    pub fn build_indexed(
        vertices: &'a [Vec3],
        faces: &'a [[u32; 3]],
        settings: BuildSettings,
    ) -> Self {
        let binary = Bvh::build_indexed_configured(vertices, faces, settings);
        Self::from_bvh_with_costs(binary, settings.threads, settings.costs)
    }

    pub fn build_strided(
        vertices: VertexSlice<'a>,
        faces: Option<&'a [[u32; 3]]>,
        settings: BuildSettings,
    ) -> Self {
        let binary = Bvh::build_strided_configured(vertices, faces, settings);
        Self::from_bvh_with_costs(binary, settings.threads, settings.costs)
    }

    /// ConvertFrom uses the destination's default weights for traversal.
    pub fn from_bvh(binary: Bvh<'a>, threads: usize) -> Self {
        Self::from_bvh_with_costs(binary, threads, SahCosts::default())
    }

    /// Move a triangle hierarchy into the layout. Traversal costs may differ
    /// from the retained binary weights used for SAH and optimization.
    pub fn from_bvh_with_costs(binary: Bvh<'a>, threads: usize, costs: SahCosts) -> Self {
        let gpu = GpuBvh::from_bvh_with_costs(&binary, costs);
        Self {
            binary,
            gpu,
            threads,
        }
    }

    pub fn binary(&self) -> &Bvh<'a> {
        &self.binary
    }

    pub fn packed(&self) -> &GpuBvh {
        &self.gpu
    }

    pub fn into_packed(self) -> GpuBvh {
        self.gpu
    }

    pub fn sah_cost(&self) -> f32 {
        self.binary.sah_cost()
    }

    /// The node index refers to [Self::binary], whose leaf nodes become
    /// compact child references in the uploaded tree.
    pub fn subtree_sah_cost(&self, index: u32) -> f32 {
        self.binary.subtree_sah_cost(index)
    }

    /// Optimize the source hierarchy and refresh both upload buffers in place.
    pub fn optimize(&mut self, iterations: u32, mu: u32) {
        self.binary
            .optimize_with_threads(iterations, mu, 0.1, self.threads);
        self.gpu.update(&self.binary);
    }
}
