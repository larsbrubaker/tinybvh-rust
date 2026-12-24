//! Single-precision inspection records and borrowed buffer views.
use super::{ProtocolCpu, SingleHandle, Tree};
use crate::{
    c_api::{
        fail, Buffer, Code, Info, INFO_BUILT, INFO_CUSTOM, INFO_INDEXED, INFO_REFITTABLE, INFO_TLAS,
    },
    CacheLine, Node,
};

/// Zero-copy views from a single-precision handle. Packed nodes contain
/// their triangles inline and binary nodes refer to a primitive permutation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SingleBuffer<'a> {
    Nodes(&'a [Node]),
    Packed(&'a [CacheLine]),
    PrimIndices(&'a [u32]),
    GpuNodes(&'a [crate::GpuNode]),
    DobbNodes(&'a [crate::DobbNode]),
    Vertices(&'a [[f32; 4]]),
    Blocks(&'a [[u32; 4]]),
}

impl SingleBuffer<'_> {
    pub fn byte_len(&self) -> usize {
        match self {
            Self::GpuNodes(v) => size_of_val(*v),
            Self::DobbNodes(v) => size_of_val(*v),
            Self::Vertices(v) => size_of_val(*v),
            Self::Blocks(v) => size_of_val(*v),
            Self::Nodes(v) => size_of_val(*v),
            Self::Packed(v) => size_of_val(*v),
            Self::PrimIndices(v) => size_of_val(*v),
        }
    }
}

fn packed_info<const M: usize>(info: &mut Info, tree: &ProtocolCpu<'_, M>, count: u64)
where
    dyn crate::c_api::allocation::Pool: crate::c_api::allocation::Provide<super::WideNode<M>>,
{
    let packed = tree.packed();
    info.prim_count = count;
    info.index_count = packed.reference_count() as u64;
    let (lo, hi) = packed.root_bounds();
    info.aabb_min = lo.map(f64::from);
    info.aabb_max = hi.map(f64::from);
    if !packed.is_refittable() {
        info.flags &= !INFO_REFITTABLE;
    }
    if let Some(source) = tree.intermediates() {
        info.node_count = source.1.nodes().len() as u64;
        if source.0.is_indexed() {
            info.flags |= INFO_INDEXED;
        }
    }
}

impl SingleHandle<'_> {
    /// Report bounds widened to double precision as in `tbvh_info`.
    pub fn info(&self) -> Result<Info, Code> {
        self.ensure_valid("tbvh_get_info")?;
        let mut info = Info {
            layout: self.layout() as u32,
            flags: INFO_REFITTABLE,
            ..Default::default()
        };
        match &*self.tree {
            Tree::Pair(p) => return Ok(p.info()),
            Tree::Wide(w) => return Ok(w.info()),
            Tree::Binary(slot) => {
                if slot.callbacks.is_some() {
                    info.flags |= INFO_CUSTOM;
                }
                if !slot.is_refittable() {
                    info.flags &= !INFO_REFITTABLE;
                }
                let Some(tree) = slot.tree() else {
                    if let Some((lo, hi)) = slot.cleared_bounds() {
                        info.aabb_min = lo.map(f64::from);
                        info.aabb_max = hi.map(f64::from);
                    }
                    return Ok(info);
                };
                info.prim_count = tree.protocol_primitive_count();
                info.index_count = tree.primitive_indices().len() as u64;
                info.node_count = tree.nodes().len() as u64;
                info.aabb_min = tree.nodes()[0].min.map(f64::from);
                info.aabb_max = tree.nodes()[0].max.map(f64::from);
                if tree.is_tlas() {
                    info.flags |= INFO_TLAS;
                }
                if tree.is_indexed() {
                    info.flags |= INFO_INDEXED;
                }
            }
            Tree::Packed(Some(b)) => packed_info(&mut info, b, self.header.packed_prim_count),
            Tree::Packed8(Some(b)) => packed_info(&mut info, b, self.header.packed_prim_count),
            Tree::Packed(None) | Tree::Packed8(None) => {}
        }
        if info.prim_count > 0 {
            info.flags |= INFO_BUILT;
        }
        Ok(info)
    }

    /// Borrow a nonempty buffer until the next edit to this tree.
    ///
    /// For the binary GPU layout this mirrors the raw C interface. If the
    /// root is a single leaf, the triangle buffer is absent or still holds
    /// a previous build. For upload use [crate::GpuBvh::vertices] on a
    /// typed build, which always contains the current triangles.
    pub fn buffer(&self, which: Buffer) -> Result<SingleBuffer<'_>, Code> {
        self.ensure_valid("tbvh_get_buffer")?;
        let data = match (&*self.tree, which) {
            (Tree::Binary(slot), Buffer::Nodes) => {
                slot.tree().map(|b| SingleBuffer::Nodes(b.nodes()))
            }
            (Tree::Binary(slot), Buffer::PrimIndices) => slot
                .tree()
                .map(|b| SingleBuffer::PrimIndices(b.primitive_indices())),
            (Tree::Packed(Some(b)), Buffer::Nodes) => {
                Some(SingleBuffer::Packed(b.packed().lines()))
            }
            (Tree::Packed8(Some(b)), Buffer::Nodes) => {
                Some(SingleBuffer::Packed(b.packed().lines()))
            }
            (Tree::Pair(p), _) => p.buffer(which),
            (Tree::Wide(w), _) => w.buffer(which),
            _ => None,
        };
        data.filter(|v| v.byte_len() != 0).ok_or_else(|| {
            fail(
                Code::Unsupported,
                "tbvh_get_buffer: layout has no such buffer, or it is empty",
            )
        })
    }
}
