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
    base_queries!();
    fn flags(&self) -> super::GpuFlags {
        self.gpu.flags
    }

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
        self.gpu.flags = super::GpuFlags::from_tree(&self.binary);
        self.gpu.update(&self.binary);
    }
}

/// BVH_GPU::BuildAABB retains a bounds hierarchy and emits two-child
/// nodes. Leaves index the primitive permutation. This layout has no
/// ordered triangle buffer and provides no built-in ray intersections.
#[derive(Debug)]
pub struct GpuBoundsBvh {
    binary: super::super::BoundsBvh,
    nodes: Vec<super::GpuNode>,
    threads: usize,
}

impl GpuBvh {
    /// Build a two-way GPU hierarchy over min/max pairs.
    pub fn build_aabb(boxes: &[[Vec3; 2]]) -> GpuBoundsBvh {
        Self::build_aabb_configured(boxes, BuildSettings::default())
    }

    /// BuildAABB honors costs, worker limits and forced splitting.
    /// As with triangle trees, compact leaves encode at most 127 IDs.
    pub fn build_aabb_configured(boxes: &[[Vec3; 2]], settings: BuildSettings) -> GpuBoundsBvh {
        let binary = Bvh::build_aabb_configured(boxes, settings);
        let nodes = binary.gpu_nodes();
        GpuBoundsBvh {
            binary,
            nodes,
            threads: settings.threads,
        }
    }
}

impl GpuBoundsBvh {
    base_queries!();
    fn flags(&self) -> super::GpuFlags {
        super::GpuFlags {
            refittable: true,
            ordered: true,
            bounds: true,
            indexed: false,
            opacity: false,
        }
    }

    pub fn binary(&self) -> &super::super::BoundsBvh {
        &self.binary
    }
    pub fn nodes(&self) -> &[super::GpuNode] {
        &self.nodes
    }
    pub fn primitive_indices(&self) -> &[u32] {
        self.binary.primitive_indices()
    }
    pub fn sah_cost(&self) -> f32 {
        self.binary.sah_cost()
    }
    /// Index into the retained binary tree, not the compact GPU records.
    pub fn subtree_sah_cost(&self, index: u32) -> f32 {
        self.binary.subtree_sah_cost(index)
    }
    pub fn optimize(&mut self, iterations: u32, mu: u32) {
        self.binary
            .optimize_with_threads(iterations, mu, 0.1, self.threads);
        super::convert_nodes_into(self.binary.nodes(), &mut self.nodes);
    }
}
