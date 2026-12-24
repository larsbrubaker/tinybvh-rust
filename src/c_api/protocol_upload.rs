// Static packed loads consume their intermediate hierarchy.
use super::{fail, Code, Layout, Pair, Wide};
use crate::c_api::allocation::{Header, Storage};
use crate::{Amd4Bvh, Amd8Bvh, CpuKernel, CwFormat, Gpu4Bvh};

impl Pair<'_> {
    pub(super) fn save_upload(&self, _: &mut Vec<u8>) -> Result<(), Code> {
        Err(fail(
            Code::Unsupported,
            "tbvh_save: this layout cannot be saved",
        ))
    }
    pub(super) fn load_upload(
        &self,
        bytes: &[u8],
        _: CpuKernel,
        _: &crate::BvhContext<'_>,
        header: &Storage<Header>,
    ) -> crate::packed_load::Result<Self> {
        debug_assert_eq!(self.layout(), Layout::Gpu);
        Ok(Self::load_gpu(bytes, header)?)
    }
}

impl Wide<'_> {
    pub(super) fn save_upload(&self, out: &mut Vec<u8>) -> Result<(), Code> {
        match self {
            Self::Empty(_) => return Err(fail(Code::NotBuilt, "tbvh_save: not built")),
            Self::Gpu4(v) => v.packed().save(out),
            Self::Cw(v) => v.packed().save(out),
            Self::Amd4(v) => v.packed().save(out),
            Self::Amd8(v) => v.packed().save(out),
            Self::LoadedGpu4(v) => v.save(out),
            Self::LoadedCw(v) => v.save(out),
            Self::LoadedAmd4(v) => v.save(out),
            Self::LoadedAmd8(v) => v.save(out),
        }
        .map_err(|_| fail(Code::Io, "tbvh_save: cannot encode packed cache"))
    }
    pub(super) fn load_upload(
        &self,
        bytes: &[u8],
        kernel: CpuKernel,
        ctx: &crate::BvhContext<'_>,
        header: &Storage<Header>,
    ) -> crate::packed_load::Result<Self> {
        let owner = header.has_allocator().then_some(header);
        Ok(match self.layout() {
            Layout::Gpu4 => Self::LoadedGpu4(Gpu4Bvh::load_in(bytes, Some(ctx), owner)?),
            Layout::Cw => Self::LoadedCw(
                CwFormat {
                    precomputed: false,
                    avx2_order: kernel == CpuKernel::Avx2,
                }
                .load_in(bytes, Some(ctx), owner)?,
            ),
            Layout::Amd4 => Self::LoadedAmd4(Amd4Bvh::load_in(bytes, Some(ctx), owner)?),
            Layout::Amd8 => Self::LoadedAmd8(Amd8Bvh::load_in(bytes, Some(ctx), owner)?),
            _ => unreachable!("wide GPU layout"),
        })
    }
}
