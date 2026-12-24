// BVH8_CWBVH::ConvertFrom for handle builds, optimization and cache loading.
use super::super::gpu_cache::{
    supplied8::{Blocks, Stack},
    Metadata,
};
use super::{edges, Bvh, CwBvh, CwKernel, Emitter, Mbvh};
use crate::{
    c_api::{
        allocation::{Header, Storage},
        HandlePart,
    },
    packed_load::Data,
};
use std::io::{
    ErrorKind::{InvalidData, OutOfMemory},
    Result,
};

impl CwBvh {
    pub(crate) fn repack_supplied(
        tree: &Bvh<'_>,
        wide: &Mbvh<8>,
        header: &Storage<Header>,
        previous: Option<Self>,
        avx2: bool,
    ) -> Result<Self> {
        let emit = Emitter {
            src: wide.nodes(),
            indices: tree.primitive_indices(),
            stride: 3,
            avx2,
        };
        // The triangle stream has its own capacity and is never trimmed.
        // Resolve its reuse only after the node pool has been acquired.
        let (old_nodes, old_triangles, kernel) = match previous {
            Some(old) => (Some(old.nodes), Some(old.triangles), old.kernel),
            None => (None, None, CwKernel::Host),
        };
        let mut nodes = Blocks::new(tree, header, old_nodes)?;
        let n = emit.indices.len();
        let capacity = n
            .checked_mul(emit.stride)
            .filter(|&size| size <= u32::MAX as usize)
            .ok_or(InvalidData)?;
        let mut triangles = nodes.triangles(capacity, old_triangles)?;
        let mut stack = Stack::<2>::new(header)?;
        stack.push([0, 0])?;
        nodes.vector().resize(5, [0; 4]);
        let mut order = header
            .buffer::<u32>(HandlePart::GpuTriangleOrder(n.max(1)))
            .ok_or(OutOfMemory)?;
        while let Some(entry) = stack.pop() {
            nodes.reserve(45, u32::MAX as usize)?;
            emit.node(entry, nodes.vector(), order.vector(), |child| {
                stack.push(child)
            })?;
        }
        drop(stack);
        // The reference loops over the ordered IDs serially after releasing
        // the stack. Only the preceding MBVH conversion dispatches jobs.
        for &id in order.as_slice() {
            triangles.vector().extend(edges(tree, id));
        }
        drop(order);
        nodes.trim()?;
        let mut cache = Metadata::new(tree, wide);
        cache.info.costs = wide.costs();
        Ok(Self {
            cache,
            nodes: nodes.finish(),
            triangles: Data::from_supplied(triangles),
            stride: emit.stride,
            kernel,
        })
    }
}
