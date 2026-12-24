// Static BVH4_CPU / BVH8_CPU Load from a binary image. Keep the temporary
// source alive until EmitNode has read its permutation and vertex records.
use super::super::{cache, ProtocolBinary};
use super::{CpuBvh, Mbvh, WideNode};
use crate::c_api::allocation::{Header, Pool, Provide, Storage};
use crate::packed_load;

impl<const M: usize> CpuBvh<'_, M> {
    pub(crate) fn load_handle(
        bytes: &[u8],
        ctx: &crate::BvhContext<'_>,
        header: &Storage<Header>,
    ) -> packed_load::Result<Self>
    where
        dyn Pool: Provide<WideNode<M>>,
    {
        if !header.has_allocator() {
            return Self::load_in(bytes, Some(ctx));
        }
        if !bytes.starts_with(&cache::HEADER.to_ne_bytes()) {
            return Ok(Self::load_native(bytes, Some(header))?);
        }
        let mut source = ProtocolBinary::default();
        cache::require(source.load_handle(bytes, None, header)?)?;
        let tree = source.tree().expect("loaded binary source");
        let (discard, minimize) = tree.memory_settings();
        source.prepare_wide_cache(header, 4)?;
        let tree = source.tree().unwrap();
        let root = tree.nodes()[0];
        let wide = Mbvh::<M>::convert_supplied::<true>(tree, minimize, 4, header)?;
        if discard {
            source.discard_nodes();
        }
        let tree = source.tree_mut().unwrap();
        let mut cpu = Self::pack_supplied(tree, &wide, header, root)?;
        cpu.info.saved_settings = tree.take_conversion_settings();
        Ok(cpu)
    }
}
