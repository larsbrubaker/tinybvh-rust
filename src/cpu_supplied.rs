// BVH4_CPU / BVH8_CPU conversion with a protocol allocator.
use super::super::{cache::PackedInfo, Node};
use super::{
    BlockLayout, Bvh, CacheLine, CpuBvh, CpuKernel, Index, Mbvh, Opacity, SahCosts, LEAF_LINES,
    MASK,
};
use crate::{
    c_api::{
        allocation::{Header, Storage},
        HandlePart,
    },
    packed_load::Data,
};
use std::io::{self, ErrorKind::OutOfMemory};

// Restore ownership before Storage::drop, including if a scheduler panics.
// Declaration order matches the release order in BVH4/8_CPU::ConvertFrom.
struct SuppliedLayout {
    blocks: Storage<u32>,
    base: Storage<u32>,
    order: Storage<Index>,
    layout: BlockLayout,
}
impl Drop for SuppliedLayout {
    fn drop(&mut self) {
        *self.blocks.vector() = std::mem::take(&mut self.layout.blocks);
        *self.base.vector() = std::mem::take(&mut self.layout.base);
        *self.order.vector() = std::mem::take(&mut self.layout.order);
    }
}

impl<const M: usize> CpuBvh<'_, M> {
    pub(crate) fn pack_supplied(
        tree: &Bvh<'_>,
        wide: &Mbvh<M>,
        header: &Storage<Header>,
        root: Node,
    ) -> io::Result<Self> {
        // Static Load starts from an empty destination with default SAH costs.
        Self::pack_supplied_in(tree, wide, header, root, None, SahCosts::default())
    }

    pub(crate) fn repack_supplied(
        tree: &Bvh<'_>,
        wide: &Mbvh<M>,
        header: &Storage<Header>,
        root: Node,
        previous: Option<Self>,
    ) -> io::Result<Self> {
        Self::pack_supplied_in(tree, wide, header, root, previous, tree.costs())
    }

    fn pack_supplied_in(
        tree: &Bvh<'_>,
        wide: &Mbvh<M>,
        header: &Storage<Header>,
        root: Node,
        previous: Option<Self>,
        costs: SahCosts,
    ) -> io::Result<Self> {
        let n = wide.nodes().len();
        let leaves = wide.leaf_count(0) as usize;
        let lines =
            crate::wide_state::cpu_lines(n - leaves, leaves, Self::NODE_LINES, LEAF_LINES, M == 8)
                .ok_or(io::ErrorKind::InvalidData)?;
        let (kernel, opacity, old) = match previous {
            Some(cpu) => (cpu.kernel, cpu.opacity, cpu.data.into_supplied(lines)),
            None => (CpuKernel::Scalar, None, None),
        };
        if opacity.is_some_and(|map| !map.covers(tree.geometry.view().count())) {
            return Err(io::ErrorKind::InvalidData.into());
        }
        // ConvertFrom frees an undersized allocation before requesting the replacement.
        let mut data = match old {
            Some(storage) => storage,
            None => header
                .buffer(HandlePart::CpuLines(lines))
                .ok_or(OutOfMemory)?,
        };
        let mut blocks: Storage<u32> =
            header.buffer(HandlePart::CpuBlocks(n)).ok_or(OutOfMemory)?;
        let mut base: Storage<u32> = header.buffer(HandlePart::CpuBase(n)).ok_or(OutOfMemory)?;
        let mut order: Storage<Index> =
            header.buffer(HandlePart::CpuOrder(n)).ok_or(OutOfMemory)?;
        let ctx = header.context.unwrap_or_default();
        let threads = tree.conversion_threads();
        let tasks = crate::convert_tasks::count(
            n,
            crate::convert_tasks::pool_available(threads, ctx.parallel_for.is_some()),
        );
        let parallel = tasks > 1
            && wide.parallel_layout_supplied(
                tasks as u32,
                Self::NODE_LINES as u32,
                LEAF_LINES as u32,
                (blocks.vector(), base.vector(), order.vector()),
                Some(header),
                &ctx,
            )?;
        let stack: Option<Storage<Index>> = if parallel {
            None
        } else {
            Some(header.buffer(HandlePart::CpuStack(n)).ok_or(OutOfMemory)?)
        };

        // Lend the vectors to the same layout and emission passes used by
        // ordinary builds. The stack is only needed for the second sweep.
        let layout = BlockLayout {
            blocks: std::mem::take(blocks.vector()),
            base: std::mem::take(base.vector()),
            order: std::mem::take(order.vector()),
        };
        let mut scratch = SuppliedLayout {
            blocks,
            base,
            order,
            layout,
        };
        if let Some(mut stack) = stack {
            wide.serial_layout_into(
                Self::NODE_LINES as u32,
                LEAF_LINES as u32,
                &mut scratch.layout,
                stack.vector(),
            );
        }
        Self::emit_layout(
            tree,
            wide,
            &scratch.layout,
            data.vector(),
            threads,
            tasks,
            Some(&ctx),
        );
        debug_assert_eq!(lines, data.as_slice().len());
        let mut packed = Self::packed(
            tree,
            wide,
            &scratch.layout,
            Data::from_supplied(data),
            opacity,
            costs,
            root,
        );
        packed.kernel = kernel;
        Ok(packed)
    }
}

// Shared emission and metadata for owned and supplied storage.
impl<'a, const M: usize> CpuBvh<'a, M> {
    pub(super) fn emit_layout(
        tree: &Bvh<'_>,
        wide: &Mbvh<M>,
        layout: &BlockLayout,
        data: &mut Vec<CacheLine>,
        threads: usize,
        tasks: usize,
        ctx: Option<&crate::BvhContext<'_>>,
    ) {
        let len = layout.blocks[0] as usize + if M == 8 { LEAF_LINES } else { 0 };
        assert!(len <= MASK as usize);
        // Reuse the allocation across edits. Workers overwrite the active fields
        // and padding, leaving just the BVH8 null leaf outside their spans.
        // Save records allocatedBlocks separately. Match the upstream high
        // water mark without Vec's geometric growth when a refit needs more.
        data.reserve_exact(len.saturating_sub(data.len()));
        data.resize(len, CacheLine([0; 64]));
        if M == 8 {
            data[len - LEAF_LINES..].fill(CacheLine([0; 64]));
        }
        let n = layout.order.len();
        let workers = if ctx.is_none() && n >= 4096 {
            crate::parallel::workers(threads).min(n / 1024)
        } else {
            1
        };
        let emit = |out: &mut [CacheLine], order: &[Index]| {
            let base = layout.base[order[0] as usize] as usize;
            for &i in order {
                let start = layout.base[i as usize] as usize - base;
                Self::emit::<false>(
                    &mut out[start..],
                    i as usize,
                    &layout.base,
                    layout.blocks[0],
                    wide.nodes(),
                    tree,
                );
            }
        };
        if let Some(ctx) = ctx.filter(|_| tasks > 1) {
            // Each slice owns its cache lines, excluding the BVH8 null leaf.
            let end = layout.blocks[0] as usize;
            let mut remaining = &mut data[..end];
            let mut jobs = Vec::with_capacity(tasks);
            let mut first = 0;
            let mut offset = 0;
            for t in 1..=tasks {
                let last = crate::task_slices::slice_start(n, t, tasks);
                let limit = layout
                    .order
                    .get(last)
                    .map_or(end, |&id| layout.base[id as usize] as usize);
                let (out, tail) = remaining.split_at_mut(limit - offset);
                jobs.push((out, &layout.order[first..last]));
                remaining = tail;
                first = last;
                offset = limit;
            }
            crate::context::dispatch(&mut jobs, 1, Some(ctx), |batch| {
                for (out, ids) in batch {
                    if !ids.is_empty() {
                        emit(out, ids);
                    }
                }
            });
        } else if workers == 1 {
            emit(data, &layout.order)
        } else {
            // Block order gives each worker exclusive access to a contiguous range.
            std::thread::scope(|scope| {
                let end = layout.blocks[0] as usize;
                let mut remaining = &mut data[..end];
                for ids in layout.order.chunks(n.div_ceil(workers)).rev() {
                    let start = layout.base[ids[0] as usize] as usize;
                    let (before, chunk) = remaining.split_at_mut(start);
                    remaining = before;
                    if start == 0 {
                        emit(chunk, ids)
                    } else {
                        scope.spawn(move || emit(chunk, ids));
                    }
                }
            });
        }
    }

    pub(super) fn packed(
        tree: &Bvh<'_>,
        wide: &Mbvh<M>,
        layout: &BlockLayout,
        data: crate::packed_load::Data<CacheLine>,
        opacity: Option<Opacity<'a>>,
        costs: SahCosts,
        root: Node,
    ) -> Self {
        Self {
            data,
            info: PackedInfo::from_tree(tree, costs),
            opacity,
            cost: wide.sah_cost(0),
            locations: Default::default(),
            spatial_counts: if tree.spatial {
                Self::spatial_counts(wide, layout)
            } else {
                Box::default()
            },
            nodes: wide.nodes().len(),
            kernel: CpuKernel::Scalar,
            root,
        }
    }
}
