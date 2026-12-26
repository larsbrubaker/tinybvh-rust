// The packed C handle owns its build pools across rebuild, refit and optimize.
// Native handles already retain these trees inside DynamicCpuBvh.
use super::{
    Bvh, Code, CpuBvh, DynamicCpuBvh, Input, Mbvh, ProtocolBinary, SuppliedWide, WideNode,
};
use crate::{
    c_api::{
        allocation::{Header, Pool, Provide, Storage},
        conversion_error,
    },
    packed_load, BuildSettings,
};

pub(in crate::c_api) struct ProtocolCpu<'a, const M: usize>
where
    dyn Pool: Provide<WideNode<M>>,
{
    // The packed allocation is released before the wide and binary trees.
    output: Option<DynamicCpuBvh<'a, M>>,
    retained: Option<Box<Source<'a, M>>>,
}

struct Source<'a, const M: usize>
where
    dyn Pool: Provide<WideNode<M>>,
{
    wide: Option<SuppliedWide<M>>,
    binary: ProtocolBinary<'a>,
    build: BuildSettings,
}

impl<'a, const M: usize> ProtocolCpu<'a, M>
where
    dyn Pool: Provide<WideNode<M>>,
{
    pub(super) fn set_kernel(&mut self, kernel: crate::CpuKernel) {
        // This infallible setter is also callable after a failed conversion.
        if let Some(cpu) = &mut self.output {
            cpu.set_kernel(kernel);
        }
    }
    pub(super) fn set_destination_settings(&mut self, settings: BuildSettings) {
        if let Some(cpu) = &mut self.output {
            cpu.set_destination_settings(settings);
        }
    }
    pub(super) fn packed(&self) -> &CpuBvh<'a, M> {
        self.output.as_ref().expect("valid packed handle").packed()
    }
    pub(super) fn native_mut(&mut self) -> &mut DynamicCpuBvh<'a, M> {
        debug_assert!(self.retained.is_none());
        self.output.as_mut().expect("valid packed handle")
    }
    pub(super) fn from_packed(cpu: CpuBvh<'a, M>) -> Self {
        Self {
            output: Some(DynamicCpuBvh::from_packed(cpu)),
            retained: None,
        }
    }
    pub(super) fn intermediates(&self) -> Option<(&Bvh<'a>, &Mbvh<M>)> {
        if let Some(source) = &self.retained {
            Some((source.binary.tree()?, source.wide.as_deref()?))
        } else {
            self.output
                .as_ref()?
                .intermediates()
                .map(|s| (s.binary(), s.wide()))
        }
    }
    pub(super) fn build(
        dest: &mut Option<Self>,
        input: Input<'a>,
        settings: BuildSettings,
        header: &mut Storage<Header>,
    ) -> Result<(), Code> {
        let mut build = settings;
        build.keep_splitting = true;
        build.hq_leaf_prims = 4;
        if !header.has_allocator() {
            let binary = input.build(build, header.context)?;
            header.packed_prim_count = binary.protocol_primitive_count();
            let mut cpu = DynamicCpuBvh::from_configured_binary(
                binary,
                build,
                true, // C handles use the default CPU leaf pricing.
                Some(&header.context.unwrap_or_default()),
            )
            .map_err(|e| {
                header.broken = true;
                conversion_error(e)
            })?;
            cpu.set_kernel(header.kernel);
            *dest = Some(Self {
                output: Some(cpu),
                retained: None,
            });
            return Ok(());
        }
        input.presplit_budget(build, false)?;
        let cpu = dest.get_or_insert(Self {
            output: None,
            retained: None,
        });
        let source = cpu.retained.get_or_insert_with(|| {
            Box::new(Source {
                wide: None,
                binary: ProtocolBinary::default(),
                build,
            })
        });
        source.build = build;
        source.binary.build_input(input, build, false, header)?;
        header.packed_prim_count = source.binary.tree().unwrap().protocol_primitive_count();
        cpu.convert(settings, header, false)
    }

    pub(super) fn edit_supplied(
        &mut self,
        input: Option<Input<'a>>,
        iterations: u32,
        header: &mut Storage<Header>,
    ) -> Result<(), Code> {
        let source = self.retained.as_mut().unwrap();
        let tree = source.binary.tree_mut().unwrap();
        if let Some(input) = input {
            match input {
                Input::Mesh(t) => tree.refit_with_threads(t, 1),
                Input::Indexed(v, f) => tree.refit_indexed_with_threads(v, f, 1),
                Input::Strided(v, f) => tree.refit_strided_with_threads(v, f, 1),
            }
        } else {
            tree.optimize_handle(iterations, source.build.threads, header)?;
        }
        self.convert(header.settings.stored_settings(), header, true)
    }

    fn convert(
        &mut self,
        settings: BuildSettings,
        header: &mut Storage<Header>,
        editing: bool,
    ) -> Result<(), Code> {
        let source = self.retained.as_mut().unwrap();
        let discard = settings.discard_intermediates;
        let previous = self.output.take().map(DynamicCpuBvh::into_packed);
        let result = (|| -> packed_load::Result<_> {
            if editing {
                source.binary.prepare_wide_edit(header, discard)?;
            } else {
                source.binary.prepare_wide_build(header, discard)?;
            }
            let tree = source.binary.tree_mut().unwrap();
            let root = tree.nodes()[0];
            tree.set_protocol_costs(settings.costs);
            let wide = Mbvh::<M>::reconvert_supplied::<true>(
                tree,
                source.build.minimize_mem_use,
                4,
                header,
                source.wide.take(),
            )?;
            if discard {
                source.binary.discard_nodes();
            }
            let tree = source.binary.tree_mut().unwrap();
            let cpu = CpuBvh::repack_supplied(tree, &wide, header, root, previous)?;
            tree.set_protocol_costs(source.build.costs);
            if discard {
                drop(wide);
                source.binary.discard_indices();
            } else {
                source.wide = Some(wide);
            }
            Ok(cpu)
        })();
        let packed = result.map_err(|e| {
            header.broken = true;
            match e {
                packed_load::Error::Depth(e) => conversion_error(e),
                packed_load::Error::Io(e) if e.kind() == std::io::ErrorKind::OutOfMemory => {
                    header.allocation_failed()
                }
                packed_load::Error::Io(e) => super::fail(Code::Fatal, &e.to_string()),
            }
        })?;
        if discard {
            self.retained = None;
        }
        let mut cpu = DynamicCpuBvh::from_packed(packed);
        cpu.set_destination_settings(settings);
        cpu.set_kernel(header.kernel);
        self.output = Some(cpu);
        Ok(())
    }
}
