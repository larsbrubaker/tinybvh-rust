// BVH8_CWBVH::ConvertFrom for binary-cache loading through a handle.
use super::super::gpu_cache::{
    supplied8::{Blocks, Stack},
    Metadata,
};
use super::{edges, Block, Bvh, CwBvh, CwKernel, Emitter, Mbvh};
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
    pub(crate) fn from_supplied(
        tree: &Bvh<'_>,
        wide: &Mbvh<8>,
        header: &Storage<Header>,
        avx2: bool,
    ) -> Result<Self> {
        let emit = Emitter {
            src: wide.nodes(),
            indices: tree.primitive_indices(),
            stride: 3,
            avx2,
        };
        let mut nodes = Blocks::new(tree, header)?;
        let n = emit.indices.len();
        let capacity = n
            .checked_mul(emit.stride)
            .filter(|&size| size <= u32::MAX as usize)
            .ok_or(InvalidData)?;
        let mut triangles = header
            .buffer::<Block>(HandlePart::GpuTriangleBlocks(capacity))
            .ok_or(OutOfMemory)?;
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
        Ok(Self {
            cache: Metadata::new(tree, wide),
            nodes: nodes.finish(),
            triangles: Data::from_supplied(triangles),
            stride: emit.stride,
            kernel: CwKernel::Host,
        })
    }
}
