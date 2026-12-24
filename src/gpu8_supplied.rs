// CWBVH and GFX12 share the same growable node pool and parallel arrays
// for the conversion stack. Extra capacity in a supplied Vec is private
// to its allocator and does not affect growth or saved block counts.
use super::{Block, Bvh, Data, HandlePart};
use crate::c_api::allocation::{Header, Storage};
use std::io::{
    ErrorKind::{InvalidData, OutOfMemory},
    Result,
};

pub(in super::super) struct Blocks<'a> {
    header: &'a Storage<Header>,
    data: Storage<Block>,
}

impl<'a> Blocks<'a> {
    // At the start of a conversion both layouts free an undersized
    // allocation before requesting a replacement. During growth and
    // trimming, replace() must keep the old contents until after copying.
    fn acquire(
        header: &Storage<Header>,
        part: HandlePart,
        previous: Option<Data<Block>>,
    ) -> Result<Storage<Block>> {
        if let Some(mut storage) = previous.and_then(|old| old.into_supplied(part.count())) {
            storage.vector().clear();
            return Ok(storage);
        }
        header.buffer(part).ok_or_else(|| OutOfMemory.into())
    }

    pub(in super::super) fn new(
        tree: &Bvh<'_>,
        header: &'a Storage<Header>,
        previous: Option<Data<Block>>,
    ) -> Result<Self> {
        // triCount includes presplit fragments but excludes SBVH index slack.
        let count = crate::wide_state::gpu8_initial(tree.tri_count);
        let data = Self::acquire(header, HandlePart::GpuBlocks(count), previous)?;
        Ok(Self { header, data })
    }

    pub(in super::super) fn triangles(
        &self,
        count: usize,
        previous: Option<Data<Block>>,
    ) -> Result<Storage<Block>> {
        Self::acquire(self.header, HandlePart::GpuTriangleBlocks(count), previous)
    }

    pub(in super::super) fn vector(&mut self) -> &mut Vec<Block> {
        self.data.vector()
    }
    fn replace(&mut self, count: usize) -> Result<()> {
        if count != self.data.slots() {
            let mut next: Storage<Block> = self
                .header
                .buffer(HandlePart::GpuBlocks(count))
                .ok_or(OutOfMemory)?;
            next.vector().extend_from_slice(self.data.as_slice());
            self.data = next;
        }
        Ok(())
    }
    pub(in super::super) fn reserve(&mut self, extra: usize, limit: usize) -> Result<()> {
        let count = crate::wide_state::gpu_growth(
            self.data.slots(),
            self.data.as_slice().len(),
            extra,
            limit,
        )
        .ok_or(InvalidData)?;
        self.replace(count)
    }
    pub(in super::super) fn trim(&mut self) -> Result<()> {
        self.replace(self.data.as_slice().len())
    }
    pub(in super::super) fn finish(self) -> Data<Block> {
        Data::from_supplied(self.data)
    }
}

pub(in super::super) struct Stack<'a, const N: usize> {
    header: &'a Storage<Header>,
    fields: [Storage<u32>; N],
}
impl<'a, const N: usize> Stack<'a, N> {
    pub(in super::super) fn new(header: &'a Storage<Header>) -> Result<Self> {
        Self::allocate(header, 128)
    }
    fn allocate(header: &'a Storage<Header>, slots: usize) -> Result<Self> {
        use HandlePart::{GpuStackAddresses, GpuStackNodes, GpuStackParents};
        let parts = [
            GpuStackNodes(slots),
            GpuStackAddresses(slots),
            GpuStackParents(slots),
        ];
        let mut fields = [const { None }; N];
        for (field, part) in fields.iter_mut().zip(parts) {
            *field = Some(header.buffer(part).ok_or(OutOfMemory)?);
        }
        Ok(Self {
            header,
            fields: fields.map(Option::unwrap),
        })
    }
    pub(in super::super) fn push(&mut self, item: [u32; N]) -> Result<()> {
        let cap = self.fields[0].slots();
        if self.fields[0].as_slice().len() == cap {
            let mut next = Self::allocate(
                self.header,
                crate::wide_state::doubled_stack(cap).ok_or(OutOfMemory)?,
            )?;
            for (dest, src) in next.fields.iter_mut().zip(&self.fields) {
                dest.vector().extend_from_slice(src.as_slice());
            }
            *self = next;
        }
        for (field, value) in self.fields.iter_mut().zip(item) {
            field.vector().push(value);
        }
        Ok(())
    }
    pub(in super::super) fn pop(&mut self) -> Option<[u32; N]> {
        if self.fields[0].as_slice().is_empty() {
            return None;
        }
        Some(std::array::from_fn(|i| {
            self.fields[i].vector().pop().unwrap()
        }))
    }
}

use super::{require, Amd8Bvh, CwBvh, CwFormat, Mbvh, HEADER};
use crate::{packed_load, BvhContext, ProtocolBinary};

fn convert<T>(
    bytes: &[u8],
    header: &Storage<Header>,
    limit: u32,
    emit: impl FnOnce(&mut Bvh<'_>, &Mbvh<8>) -> Result<T>,
) -> packed_load::Result<T> {
    let mut source = ProtocolBinary::default();
    require(source.load_handle(bytes, None, header)?)?;
    source.prepare_wide_cache(header, limit)?;
    let tree = source.tree_mut().expect("loaded binary tree");
    let wide = Mbvh::<8>::convert_supplied::<false>(tree, tree.memory_settings().1, limit, header)?;
    Ok(emit(tree, &wide)?)
}

impl Amd8Bvh {
    pub(crate) fn load_handle(
        bytes: &[u8],
        ctx: &BvhContext<'_>,
        header: &Storage<Header>,
    ) -> packed_load::Result<Self> {
        let owner = header.has_allocator().then_some(header);
        if owner.is_none() || !bytes.starts_with(&HEADER.to_ne_bytes()) {
            return Self::load_in(bytes, Some(ctx), owner);
        }
        convert(bytes, header, 2, |tree, wide| {
            let mut output = Self::repack_supplied(tree, wide, header, None)?;
            output.cache.info.saved_settings = tree.take_conversion_settings();
            Ok(output)
        })
    }
}

impl CwFormat {
    pub(crate) fn load_handle(
        self,
        bytes: &[u8],
        ctx: &BvhContext<'_>,
        header: &Storage<Header>,
    ) -> packed_load::Result<CwBvh> {
        let owner = header.has_allocator().then_some(header);
        if owner.is_none() || !bytes.starts_with(&HEADER.to_ne_bytes()) {
            return self.load_in(bytes, Some(ctx), owner);
        }
        debug_assert!(!self.precomputed);
        convert(bytes, header, 3, |tree, wide| {
            let mut output = CwBvh::repack_supplied(tree, wide, header, None, self.avx2_order)?;
            output.cache.info.saved_settings = tree.take_conversion_settings();
            Ok(output)
        })
    }
}

#[test]
fn pending_children_survive_stack_growth() {
    let header = Storage::<Header>::scratch(None, HandlePart::Header).unwrap();
    let mut cw = Stack::<2>::new(&header).unwrap();
    let mut amd = Stack::<3>::new(&header).unwrap();
    for i in 0..513 {
        cw.push([i, 5 * i]).unwrap();
        amd.push([i, 8 * i, !i]).unwrap();
    }
    for i in (0..513).rev() {
        assert_eq!(cw.pop(), Some([i, 5 * i]));
        assert_eq!(amd.pop(), Some([i, 8 * i, !i]));
    }
    assert!(cw.pop().is_none() && amd.pop().is_none());
}
