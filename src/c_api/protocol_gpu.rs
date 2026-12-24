// BVH_GPU retains its binary source and reuses the GPU node allocation.
// Ordered vertices have an independent lifetime, including an early return
// for single-leaf conversions in the pinned implementation.
use super::{fatal, BuildSettings, Bvh, Code, GpuBvh, Header, Input, Storage};
use crate::{c_api::HandlePart, GpuNode, ProtocolBinary, SahCosts};

#[derive(Default)]
pub(in crate::c_api) struct Gpu<'a> {
    nodes: Option<Storage<GpuNode>>,
    vertices: Option<Storage<[f32; 4]>>,
    source: ProtocolBinary<'a>,
    packed: Option<GpuBvh>,
    threads: usize,
    costs: SahCosts,
}

impl<'a> Gpu<'a> {
    pub(super) fn binary(&self) -> &Bvh<'a> {
        self.source.tree().expect("GPU source")
    }
    pub(super) fn packed(&self) -> &GpuBvh {
        self.packed.as_ref().expect("GPU conversion")
    }
    pub(super) fn set_traversal_costs(&mut self, costs: SahCosts) {
        self.costs = costs;
        if let Some(g) = &mut self.packed {
            g.set_traversal_costs(costs);
        }
    }
    pub(super) fn ordered_vertices(&self) -> Option<&[[f32; 4]]> {
        let v = self.vertices.as_ref()?;
        if v.as_slice().is_empty() {
            Some(self.packed().vertices())
        } else {
            Some(v.as_slice())
        }
    }

    fn recover(&mut self) {
        if let Some(g) = self.packed.take() {
            let (nodes, vertices) = g.into_buffers();
            *self.nodes.as_mut().unwrap().vector() = nodes;
            if let Some(v) = &mut self.vertices {
                if v.as_slice().is_empty() {
                    *v.vector() = vertices;
                }
            }
        }
    }

    pub(super) fn build(
        &mut self,
        input: Input<'a>,
        s: BuildSettings,
        header: &mut Storage<Header>,
    ) -> Result<(), Code> {
        self.source.build_input(input, s, false, header)?;
        self.costs = s.costs;
        self.threads = s.threads;
        self.convert(header)
            .ok_or_else(|| header.allocation_failed())
    }

    pub(super) fn optimize(
        &mut self,
        iterations: u32,
        header: &mut Storage<Header>,
    ) -> Result<(), Code> {
        self.source
            .tree_mut()
            .unwrap()
            .try_optimize_in(
                iterations,
                8,
                0.1,
                self.threads,
                Some(&header.context.unwrap_or_default()),
                true,
            )
            .map_err(|_| fatal(5065, "BVH_Verbose::ConvertFrom( .. ), tree too deep."))?;
        self.convert(header)
            .ok_or_else(|| header.allocation_failed())
    }

    fn convert(&mut self, header: &Storage<Header>) -> Option<()> {
        self.recover();
        let source = self.source.tree()?;
        let previous = self.nodes.as_ref().map_or(0, Storage::slots);
        if let Some(count) = crate::reload_policy::gpu_growth(previous, source.allocated_nodes()) {
            self.nodes = None;
            self.nodes = Some(header.buffer(HandlePart::GpuNodes(count))?);
        }
        let vertices = if source.nodes()[0].is_leaf() {
            // ConvertFrom returns before touching orderedVerts. Keep the
            // old raw buffer for protocol inspection. Host queries need
            // current geometry even when the C++ buffer is absent or stale.
            Vec::new()
        } else {
            self.vertices = None;
            let n = crate::reload_policy::gpu_vertex_slots(source.primitive_indices().len())?;
            self.vertices = Some(header.buffer(HandlePart::GpuVertices(n))?);
            std::mem::take(self.vertices.as_mut()?.vector())
        };
        let nodes = std::mem::take(self.nodes.as_mut()?.vector());
        self.packed = Some(GpuBvh::from_buffers(
            source, self.costs, false, nodes, vertices,
        ));
        Some(())
    }
}
impl Drop for Gpu<'_> {
    fn drop(&mut self) {
        self.recover();
    }
}
