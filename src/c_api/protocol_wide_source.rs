// A static load retains just the device data. Direct builds keep the
// binary and collapsed trees as well, even for discardIntermediates.
use super::{fail, BuildSettings, Code, CpuKernel, Input, Layout, Wide};
use crate::{
    c_api::allocation::{Header, Pool, Provide, Storage},
    packed_load, Amd4Bvh, Amd8Bvh, CwBvh, Gpu4Bvh, Mbvh, ProtocolBinary, SuppliedWide, WideNode,
};

pub(in crate::c_api) struct Source<'a, const M: usize>
where
    dyn Pool: Provide<WideNode<M>>,
{
    pub(super) wide: SuppliedWide<M>,
    pub(super) binary: ProtocolBinary<'a>,
    settings: BuildSettings,
    avx2: bool,
}

fn error(e: packed_load::Error, header: &mut Storage<Header>) -> Code {
    match e {
        packed_load::Error::Depth(e) => crate::c_api::conversion_error(e),
        packed_load::Error::Io(e) if e.kind() == std::io::ErrorKind::OutOfMemory => {
            header.allocation_failed()
        }
        packed_load::Error::Io(e) => fail(Code::Fatal, &e.to_string()),
    }
}

pub(super) enum Operation<'a> {
    Build(Input<'a>, BuildSettings),
    Optimize(u32),
}

impl<'a, const M: usize> Source<'a, M>
where
    dyn Pool: Provide<WideNode<M>>,
{
    fn convert(
        old: Option<Box<Self>>,
        op: Operation<'a>,
        header: &mut Storage<Header>,
        limit: u32,
    ) -> Result<Box<Self>, Code> {
        let (mut binary, previous, build) = match old {
            Some(old) => (old.binary, Some(old.wide), Some((old.settings, old.avx2))),
            None => (ProtocolBinary::default(), None, None),
        };
        let editing = matches!(op, Operation::Optimize(_));
        let (settings, avx2) = match op {
            Operation::Build(input, settings) => {
                binary.build_input(input, settings, false, header)?;
                (settings, header.kernel == CpuKernel::Avx2)
            }
            Operation::Optimize(iterations) => {
                let (settings, avx2) = build.expect("checked GPU source");
                binary
                    .tree_mut()
                    .unwrap()
                    .optimize_handle(iterations, settings.threads, header)?;
                (settings, avx2)
            }
        };
        binary
            .prepare_gpu_build(header, limit, editing)
            .map_err(|e| error(e.into(), header))?;
        let wide = Mbvh::reconvert_supplied::<false>(
            binary.tree().unwrap(),
            settings.minimize_mem_use,
            if M == 4 { 0 } else { limit },
            header,
            previous,
        )
        .map_err(|e| error(e, header))?;
        Ok(Box::new(Self {
            binary,
            wide,
            settings,
            avx2,
        }))
    }
}

impl<'a> Wide<'a> {
    pub(super) fn convert_supplied(
        &mut self,
        op: Operation<'a>,
        header: &mut Storage<Header>,
    ) -> Result<(), Code> {
        let layout = self.layout();
        let costs = header.settings.to_build_settings()?.costs;
        let old = std::mem::replace(self, Self::Empty(layout));
        macro_rules! pack {
            ($variant:ident, $ty:ident, $limit:expr $(, $field:ident)?) => {{
                let (previous, source) = match old {
                    Self::$variant(data, source) => (Some(data), source),
                    Self::Empty(_) => (None, None),
                    _ => unreachable!("fixed handle layout"),
                };
                let source = Source::convert(source, op, header, $limit)?;
                let mut packed = $ty::repack_supplied(
                    source.binary.tree().unwrap(),
                    &source.wide,
                    header,
                    previous,
                    $(source.$field,)?
                ).map_err(|e| error(e.into(), header))?;
                packed.set_protocol_costs(costs);
                Self::$variant(packed, Some(source))
            }};
        }
        *self = match layout {
            Layout::Gpu4 => pack!(DeviceGpu4, Gpu4Bvh, 0),
            Layout::Amd4 => pack!(DeviceAmd4, Amd4Bvh, 1),
            Layout::Amd8 => pack!(DeviceAmd8, Amd8Bvh, 2),
            Layout::Cw => pack!(DeviceCw, CwBvh, 3, avx2),
            _ => unreachable!("wide GPU layout"),
        };
        Ok(())
    }
}
