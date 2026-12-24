// BVH4_GPU and BVH4_AMD_HW both collapse without merging. Only the
// hardware format splits the binary source into single-triangle leaves.
use super::{require, Amd4Bvh, Block, Bvh, Data, Gpu4Bvh, HandlePart, Mbvh, Metadata, HEADER};
use crate::{
    c_api::allocation::{Header, Storage},
    packed_load, BvhContext, ProtocolBinary,
};
use std::io::{self, ErrorKind};

fn convert<const AMD: bool>(
    bytes: &[u8],
    header: &Storage<Header>,
) -> packed_load::Result<(Metadata, Data<Block>)> {
    let mut source = ProtocolBinary::default();
    require(source.load_handle(bytes, None, header)?)?;
    source.prepare_wide_cache(header, u32::from(AMD))?;
    let tree = source.tree_mut().expect("loaded binary tree");
    let wide = Mbvh::<4>::convert_supplied::<false>(tree, tree.memory_settings().1, 0, header)?;
    let blocks = emit::<AMD>(tree, &wide, header, None)?;
    let mut cache = Metadata::new(tree, &wide);
    cache.info.saved_settings = tree.take_conversion_settings();
    Ok((cache, blocks))
}

// Both layouts size their destination from used wide nodes and triCount.
// Presplitting can raise triCount above the number of input triangles.
fn emit<const AMD: bool>(
    tree: &Bvh<'_>,
    wide: &Mbvh<4>,
    header: &Storage<Header>,
    previous: Option<Data<Block>>,
) -> io::Result<Data<Block>> {
    let count = crate::wide_state::gpu4_pool(wide.nodes().len(), tree.tri_count as usize, AMD)
        .ok_or_else(super::invalid)?;
    // Release an undersized buffer before asking the caller for a larger one.
    let mut blocks = match previous.and_then(|data| data.into_supplied(count)) {
        Some(storage) => storage,
        None => header
            .buffer(HandlePart::GpuBlocks(count))
            .ok_or(ErrorKind::OutOfMemory)?,
    };
    blocks.vector().clear();
    if AMD {
        Amd4Bvh::emit_blocks(tree, wide, blocks.vector());
    } else {
        Gpu4Bvh::emit_blocks(tree, wide, blocks.vector())?;
    }
    Ok(Data::from_supplied(blocks))
}

fn repack<const AMD: bool>(
    tree: &Bvh<'_>,
    wide: &Mbvh<4>,
    header: &Storage<Header>,
    previous: Option<Data<Block>>,
) -> io::Result<(Metadata, Data<Block>)> {
    let blocks = emit::<AMD>(tree, wide, header, previous)?;
    let mut cache = Metadata::new(tree, wide);
    cache.info.costs = tree.costs();
    // The protocol attaches destination settings. The binary AMD builder
    // forces keepSplitting independently of the destination flag.
    Ok((cache, blocks))
}

impl Gpu4Bvh {
    pub(crate) fn repack_supplied(
        tree: &Bvh<'_>,
        wide: &Mbvh<4>,
        header: &Storage<Header>,
        previous: Option<Self>,
    ) -> io::Result<Self> {
        let (cache, blocks) = repack::<false>(tree, wide, header, previous.map(|p| p.blocks))?;
        Ok(Self { cache, blocks })
    }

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
    pub(crate) fn repack_supplied(
        tree: &Bvh<'_>,
        wide: &Mbvh<4>,
        header: &Storage<Header>,
        previous: Option<Self>,
    ) -> io::Result<Self> {
        let (cache, blocks) = repack::<true>(tree, wide, header, previous.map(|p| p.blocks))?;
        Ok(Self {
            cache,
            blocks,
            aligned: true,
        })
    }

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
