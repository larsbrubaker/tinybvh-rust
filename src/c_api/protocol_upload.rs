// Static packed loads consume their intermediate hierarchy.
use super::{fail, Code, Layout, Pair, Wide};
use crate::{Amd4Bvh, Amd8Bvh, CpuKernel, CwFormat, Gpu4Bvh};

impl Pair<'_> {
    pub(super) fn save_upload(&self, _: &mut Vec<u8>) -> Result<(), Code> {
        Err(fail(
            Code::Unsupported,
            "tbvh_save: this layout cannot be saved",
        ))
    }
    pub(super) fn load_upload(&self, bytes: &[u8], _: CpuKernel) -> std::io::Result<Self> {
        debug_assert_eq!(self.layout(), Layout::Gpu);
        Self::load_gpu(bytes)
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
    pub(super) fn load_upload(&self, bytes: &[u8], kernel: CpuKernel) -> std::io::Result<Self> {
        Ok(match self.layout() {
            Layout::Gpu4 => Self::LoadedGpu4(Gpu4Bvh::load(bytes)?),
            Layout::Cw => Self::LoadedCw(
                CwFormat {
                    precomputed: false,
                    avx2_order: kernel == CpuKernel::Avx2,
                }
                .load(bytes)?,
            ),
            Layout::Amd4 => Self::LoadedAmd4(Amd4Bvh::load(bytes)?),
            Layout::Amd8 => Self::LoadedAmd8(Amd8Bvh::load(bytes)?),
            _ => unreachable!("wide GPU layout"),
        })
    }
}
