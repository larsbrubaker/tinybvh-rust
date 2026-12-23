//! Double-precision inspection records and borrowed buffer views.
use super::{fail, Code, DoubleHandle, Tree};
use crate::double::{CacheLine, Node, Vec3};

pub const INFO_BUILT: u32 = 1;
pub const INFO_REFITTABLE: u32 = 1 << 1;
pub const INFO_TLAS: u32 = 1 << 2;
pub const INFO_INDEXED: u32 = 1 << 3;
pub const INFO_CUSTOM: u32 = 1 << 4;
pub const INFO_DOUBLE: u32 = 1 << 5;

/// The fields of tbvh_info. A binary node count includes the reserved
/// second slot. A packed layout counts nodes in its retained wide tree.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Info {
    pub layout: u32,
    pub flags: u32,
    pub prim_count: u64,
    pub index_count: u64,
    pub node_count: u64,
    pub aabb_min: Vec3,
    pub aabb_max: Vec3,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum Buffer {
    Nodes = 0,
    Triangles = 1,
    PrimIndices = 2,
}

/// Zero-copy view of a buffer. Borrowing it prevents changes to its tree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DoubleBuffer<'a> {
    Nodes(&'a [Node]),
    Packed(&'a [CacheLine]),
    PrimIndices(&'a [u64]),
}

impl DoubleBuffer<'_> {
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Nodes(v) => size_of_val(*v),
            Self::Packed(v) => size_of_val(*v),
            Self::PrimIndices(v) => size_of_val(*v),
        }
    }
}

impl DoubleHandle<'_> {
    pub fn info(&self) -> Result<Info, Code> {
        self.ensure_valid("tbvh_get_info")?;
        let mut info = Info {
            layout: self.layout() as u32,
            flags: INFO_DOUBLE | INFO_REFITTABLE,
            ..Default::default()
        };
        let (refittable, indexed) = match &*self.tree {
            Tree::Binary(slot) => {
                let Some(tree) = slot.tree() else {
                    if let Some((lo, hi)) = slot.cleared_bounds() {
                        info.aabb_min = lo;
                        info.aabb_max = hi;
                        if !slot.is_refittable() {
                            info.flags &= !INFO_REFITTABLE;
                        }
                    }
                    return Ok(info);
                };
                info.prim_count = tree.protocol_primitive_count();
                info.index_count = tree.primitive_indices().len() as u64;
                info.node_count = tree.nodes().len() as u64;
                info.aabb_min = tree.nodes()[0].min;
                info.aabb_max = tree.nodes()[0].max;
                if tree.is_tlas() {
                    info.flags |= INFO_TLAS;
                }
                if tree.has_custom_geometry() {
                    info.flags |= INFO_CUSTOM;
                }
                (tree.is_refittable(), tree.is_indexed())
            }
            Tree::Packed(Some(tree)) => {
                let packed = tree.packed();
                info.prim_count = self.header.packed_prim_count;
                info.index_count = packed.reference_count() as u64;
                (info.aabb_min, info.aabb_max) = packed.root_bounds();
                if let Some(source) = tree.intermediates() {
                    info.node_count = source.wide().nodes().len() as u64;
                    (packed.is_refittable(), source.binary().is_indexed())
                } else {
                    (packed.is_refittable(), false)
                }
            }
            Tree::Packed(None) => return Ok(info),
        };
        if info.prim_count > 0 {
            info.flags |= INFO_BUILT;
        }
        if !refittable {
            info.flags &= !INFO_REFITTABLE;
        }
        if indexed {
            info.flags |= INFO_INDEXED;
        }
        Ok(info)
    }

    /// Packed BVH4 stores triangles in its node blocks. Neither double
    /// layout exposes a separate triangle buffer.
    pub fn buffer(&self, which: Buffer) -> Result<DoubleBuffer<'_>, Code> {
        self.ensure_valid("tbvh_get_buffer")?;
        let data = match (&*self.tree, which) {
            (Tree::Binary(slot), Buffer::Nodes) => {
                slot.tree().map(|b| DoubleBuffer::Nodes(b.nodes()))
            }
            (Tree::Binary(slot), Buffer::PrimIndices) => slot
                .tree()
                .map(|b| DoubleBuffer::PrimIndices(b.primitive_indices())),
            (Tree::Packed(Some(b)), Buffer::Nodes) => {
                Some(DoubleBuffer::Packed(b.packed().lines()))
            }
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
