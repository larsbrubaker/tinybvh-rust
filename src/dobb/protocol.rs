use super::{build, project, Bvh, Data, Decision, DobbBvh, DobbLut, Side, WideNode};
use crate::{
    c_api::{
        allocation::{Header, Storage},
        Code, HandlePart,
    },
    BuildSettings, ProtocolBinary, ProtocolInput,
};

// The destructor releases packed nodes and indices first, followed by the
// wide node pool and then the binary builder. Scratch lives for one pass.
#[derive(Default)]
pub(crate) struct ProtocolDobb<'a> {
    output: Option<DobbBvh<'a>>,
    wide: Option<Storage<WideNode<8>>>,
    source: ProtocolBinary<'a>,
}

impl<'a> ProtocolDobb<'a> {
    pub(crate) fn binary(&self) -> &Bvh<'a> {
        self.source.tree().expect("DOBB source")
    }

    pub(crate) fn packed(&self) -> &DobbBvh<'a> {
        self.output.as_ref().expect("DOBB output")
    }

    pub(crate) fn set_cost(&mut self, traversal: f32) {
        if let Some(output) = &mut self.output {
            output.traversal = traversal as i32;
        }
    }

    pub(crate) fn build(
        &mut self,
        input: ProtocolInput<'a>,
        settings: BuildSettings,
        header: &mut Storage<Header>,
    ) -> Result<(), Code> {
        let supplied = header.has_allocator();
        if supplied {
            self.source.build_input(input, settings, false, header)?;
            self.source
                .compact_for_dobb(header, settings.threads != 1)?;
        } else {
            input.rebuild(&mut self.source, settings, false, header.context);
        }
        let tree = self.source.tree_mut().unwrap();
        let root = tree.nodes[0];
        if root.is_leaf() && root.tri_count <= 2 {
            return Err(crate::c_api::fail(Code::Fatal,
                "Fatal error in cpp-reference/tiny_bvh_base.h, line 8812:\nBVH_DOBB::WidenSAHOptimal(), binary root is a leaf.\n"));
        }
        if !supplied {
            self.output = Some(DobbBvh::build_from_source(
                tree,
                super::DobbOptions {
                    threads: settings.threads,
                    ..Default::default()
                },
                header.context.as_ref(),
            ));
            return Ok(());
        }

        build::quadify(tree, settings.threads);
        let n = tree.nodes.len();
        let mut table: Storage<Decision> = header
            .buffer(HandlePart::DobbDecisions(n))
            .ok_or_else(|| header.allocation_failed())?;
        build::decisions(tree, table.vector());
        if self
            .wide
            .as_ref()
            .is_none_or(|w| !crate::wide_state::reuse_supplied(w.slots(), n))
        {
            self.wide = None;
            self.wide = Some(
                header
                    .buffer(HandlePart::WideNodes(n))
                    .ok_or_else(|| header.allocation_failed())?,
            );
        }
        let mut order: Storage<u32> = header
            .buffer(HandlePart::DobbOrder(n))
            .ok_or_else(|| header.allocation_failed())?;
        let wide = self.wide.as_mut().unwrap().vector();
        build::emit(tree, table.as_slice(), order.vector(), wide);
        drop(order);
        drop(table);

        let mut side: Storage<Side> = header
            .buffer(HandlePart::DobbSideband(wide.len()))
            .ok_or_else(|| header.allocation_failed())?;
        side.vector().resize(wide.len(), Side::default());
        project(tree, wide, DobbLut::get(), settings.threads, side.vector());
        let interiors = wide.iter().filter(|node| !node.is_leaf()).count();
        if interiors > 0xff_ffff {
            return Err(crate::c_api::fail(Code::Fatal,
                "Fatal error in cpp-reference/tiny_bvh_base.h, line 9051:\nBVH_DOBB::ConvertFrom( .. ), too many nodes for the child index field.\n"));
        }
        let previous = self.output.take();
        let (nodes, ids) =
            previous.map_or((None, None), |old| (Some(old.nodes), Some(old.indices)));
        let mut nodes = nodes
            .and_then(|v| v.into_supplied(interiors))
            .or_else(|| header.buffer(HandlePart::DobbNodes(interiors)))
            .ok_or_else(|| header.allocation_failed())?;
        let count = tree.indices.len();
        let mut ids = ids
            .and_then(|v| v.into_supplied(count))
            .or_else(|| header.buffer(HandlePart::DobbIndices(count)))
            .ok_or_else(|| header.allocation_failed())?;
        DobbBvh::emit(
            tree,
            wide,
            side.as_slice(),
            super::DobbOptions::default(),
            nodes.vector(),
            ids.vector(),
        );
        self.output = Some(DobbBvh::from_buffers(
            tree,
            Data::from_supplied(nodes),
            Data::from_supplied(ids),
            settings.costs.traversal,
        ));
        Ok(())
    }
}
