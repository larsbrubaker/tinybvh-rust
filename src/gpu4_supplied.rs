// BVH4_GPU and BVH4_AMD_HW both collapse without merging. Only the
// hardware format splits the binary source into single-triangle leaves.
use super::{require, Amd4Bvh, Block, Data, Gpu4Bvh, HandlePart, Mbvh, Metadata, HEADER};
use crate::{
    c_api::allocation::{Header, Storage},
    packed_load, BvhContext, ProtocolBinary,
};
use std::io::{Error, ErrorKind};

fn convert<const AMD: bool>(
    bytes: &[u8],
    header: &Storage<Header>,
) -> packed_load::Result<(Metadata, Data<Block>)> {
    let mut source = ProtocolBinary::default();
    require(source.load_handle(bytes, None, header)?)?;
    source.prepare_wide_cache(header, u32::from(AMD))?;
    let tree = source.tree_mut().expect("loaded binary tree");
    let wide = Mbvh::<4>::convert_supplied::<false>(tree, tree.memory_settings().1, 0, header)?;
    let count = crate::wide_state::gpu4_pool(wide.nodes().len(), tree.geometry.view().count(), AMD)
        .ok_or_else(super::invalid)?;
    let mut blocks = header
        .buffer::<Block>(HandlePart::GpuBlocks(count))
        .ok_or_else(|| Error::from(ErrorKind::OutOfMemory))?;
    if AMD {
        Amd4Bvh::emit_blocks(tree, &wide, blocks.vector());
    } else {
        Gpu4Bvh::emit_blocks(tree, &wide, blocks.vector())?;
    }
    let mut cache = Metadata::new(tree, &wide);
    cache.info.saved_settings = tree.take_conversion_settings();
    Ok((cache, Data::from_supplied(blocks)))
}

impl Gpu4Bvh {
    pub(crate) fn load_handle(
        bytes: &[u8],
        ctx: &BvhContext<'_>,
        header: &Storage<Header>,
    ) -> packed_load::Result<Self> {
        let owner = header.has_allocator().then_some(header);
        if owner.is_none() || !bytes.starts_with(&HEADER.to_ne_bytes()) {
            return Self::load_in(bytes, Some(ctx), owner);
        }
        let (cache, blocks) = convert::<false>(bytes, header)?;
        Ok(Self { cache, blocks })
    }
}
impl Amd4Bvh {
    pub(crate) fn load_handle(
        bytes: &[u8],
        ctx: &BvhContext<'_>,
        header: &Storage<Header>,
    ) -> packed_load::Result<Self> {
        let owner = header.has_allocator().then_some(header);
        if owner.is_none() || !bytes.starts_with(&HEADER.to_ne_bytes()) {
            return Self::load_in(bytes, Some(ctx), owner);
        }
        let (cache, blocks) = convert::<true>(bytes, header)?;
        Ok(Self {
            cache,
            blocks,
            aligned: true,
        })
    }
}
