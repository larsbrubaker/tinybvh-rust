// MBVH::BlockLayoutParallel. Each worker writes a relative layout for
// disjoint subtrees. The final walk relocates them in child slot order.
use super::{BlockLayout, Index, Mbvh};
use crate::block_offsets::{advance, relocate, subtract};
use crate::c_api::{
    allocation::{Header, Storage},
    HandlePart,
};
use std::io::{self, ErrorKind::OutOfMemory};

struct Entry {
    id: Index,
    base: u32,
    blocks: u32,
}

impl<const M: usize> Mbvh<M> {
    /// The worker limit applies to the layout pass before CPU block emission.
    /// Zero uses available CPUs. Narrow hierarchies use the serial sweeps.
    pub fn block_layout_with_threads(
        &self,
        node_blocks: u32,
        leaf_blocks: u32,
        threads: usize,
    ) -> BlockLayout {
        let n = self.nodes.len();
        // Use coarser chunks than the persistent C++ pool to amortize scoped worker startup.
        if n >= 16384 && threads != 1 {
            let workers = crate::parallel::workers(threads).min(n / 8192).min(32);
            if workers > 1 {
                if let Some(layout) = self.parallel_layout(node_blocks, leaf_blocks, workers, None)
                {
                    return layout;
                }
            }
        }
        self.serial_layout(node_blocks, leaf_blocks)
    }

    fn interiors(&self, id: Index) -> impl DoubleEndedIterator<Item = Index> + '_ {
        let node = &self.nodes[id as usize];
        node.child[..node.child_count as usize]
            .iter()
            .copied()
            .filter(|&c| !self.nodes[c as usize].is_leaf())
    }

    pub(in super::super) fn scheduled_layout(
        &self,
        node_blocks: u32,
        leaf_blocks: u32,
        tasks: usize,
        ctx: &crate::BvhContext<'_>,
    ) -> BlockLayout {
        if tasks > 1 {
            if let Some(layout) = self.parallel_layout(node_blocks, leaf_blocks, tasks, Some(ctx)) {
                return layout;
            }
        }
        self.serial_layout(node_blocks, leaf_blocks)
    }

    fn parallel_layout(
        &self,
        node_blocks: u32,
        leaf_blocks: u32,
        workers: usize,
        ctx: Option<&crate::BvhContext<'_>>,
    ) -> Option<BlockLayout> {
        let n = self.nodes.len();
        let mut layout = BlockLayout {
            blocks: vec![0; n],
            base: vec![0; n],
            order: vec![0; n],
        };
        let count = self.layout_passes(
            workers as u32,
            node_blocks,
            leaf_blocks,
            (&mut layout.blocks, &mut layout.base, &mut layout.order),
            ctx,
        );
        if count == 0 {
            return None;
        }
        layout.order.truncate(count as usize);
        Some(layout)
    }

    /// TinyBVH's explicit `BlockLayoutParallel` pass. The requested task
    /// count sets the target frontier size even on a smaller host. Returns
    /// zero without writing any scratch entries when the tree is too narrow.
    /// Use [Self::block_layout_with_threads] for automatic serial fallback.
    ///
    /// On success, `blocks` and `base` are indexed by wide node ID. Leaves
    /// receive zero blocks and keep their previous base. Only the returned
    /// prefix of `order` is written. Provide room for all nodes in each slice.
    pub fn block_layout_parallel(
        &self,
        tasks: u32,
        node_blocks: u32,
        leaf_blocks: u32,
        blocks: &mut [u32],
        base: &mut [u32],
        order: &mut [Index],
    ) -> Index {
        self.layout_passes(tasks, node_blocks, leaf_blocks, (blocks, base, order), None)
    }

    fn layout_passes(
        &self,
        tasks: u32,
        node_blocks: u32,
        leaf_blocks: u32,
        (blocks, base, order): (&mut [u32], &mut [u32], &mut [Index]),
        ctx: Option<&crate::BvhContext<'_>>,
    ) -> Index {
        let target = crate::convert_tasks::block_target(tasks);
        let mut roots = vec![0];
        let mut depth = 0;
        while roots.len() < target && depth < 16 {
            roots = roots.into_iter().flat_map(|i| self.interiors(i)).collect();
            if roots.is_empty() {
                return 0;
            }
            depth += 1;
        }
        if roots.len() < 2 {
            return 0;
        }
        let mut scratch = vec![0; roots.len() * 2];
        let (inner, rank) = scratch.split_at_mut(roots.len());
        self.layout_sweeps(
            tasks,
            (node_blocks, leaf_blocks),
            (blocks, base, order),
            depth,
            (&roots, inner, rank),
            ctx,
        )
    }

    // Keep the caller's output vectors empty on fallback. C++ frees the
    // two level arrays before requesting the three depth-first work arrays.
    pub(in super::super) fn parallel_layout_supplied(
        &self,
        tasks: u32,
        node_blocks: u32,
        leaf_blocks: u32,
        (blocks, base, order): (&mut Vec<u32>, &mut Vec<u32>, &mut Vec<Index>),
        header: Option<&Storage<Header>>,
        ctx: &crate::BvhContext<'_>,
    ) -> io::Result<bool> {
        let target = crate::convert_tasks::block_target(tasks);
        let cap = M * target + M;
        let mut depth = 0;
        let mut count = 1;
        {
            let mut levels: Storage<Index> =
                Storage::scratch(header, HandlePart::CpuLevels(2 * cap)).ok_or(OutOfMemory)?;
            levels.vector().resize(2 * cap, 0 as Index);
            let (mut level, mut next) = levels.vector().split_at_mut(cap);
            while count < target && depth < 16 {
                let mut size = 0;
                for &root in &level[..count] {
                    for child in self.interiors(root) {
                        next[size] = child;
                        size += 1;
                    }
                }
                std::mem::swap(&mut level, &mut next);
                count = size;
                depth += 1;
                if count == 0 || count * M > cap {
                    break;
                }
            }
        }
        if count < 2 {
            return Ok(false);
        }
        let mut scratch: Storage<Index> =
            Storage::scratch(header, HandlePart::CpuSubtrees(count * 3)).ok_or(OutOfMemory)?;
        scratch.vector().resize(3 * count, 0 as Index);
        let (roots, rest) = scratch.vector().split_at_mut(count);
        let (inner, rank) = rest.split_at_mut(count);
        let mut stack = vec![(0, 0)];
        let mut i = 0;
        while let Some((root, d)) = stack.pop() {
            if d == depth {
                roots[i] = root;
                i += 1;
            } else {
                stack.extend(self.interiors(root).rev().map(|child| (child, d + 1)));
            }
        }
        debug_assert_eq!(count, i);
        blocks.resize(self.nodes.len(), 0);
        base.resize(self.nodes.len(), 0);
        order.resize(self.nodes.len(), 0);
        let used = self.layout_sweeps(
            tasks,
            (node_blocks, leaf_blocks),
            (blocks, base, order),
            depth,
            (roots, inner, rank),
            Some(ctx),
        );
        order.truncate(used as usize);
        Ok(true)
    }

    fn layout_sweeps(
        &self,
        tasks: u32,
        (node_blocks, leaf_blocks): (u32, u32),
        (blocks, base, order): (&mut [u32], &mut [u32], &mut [Index]),
        depth: usize,
        (roots, inner, rank): (&[Index], &mut [Index], &mut [Index]),
        ctx: Option<&crate::BvhContext<'_>>,
    ) -> Index {
        // A node starts before all its children, but its size is only
        // known on return. The exit event closes the span at the cursor.
        enum Visit {
            Open(Index, usize),
            Close(usize),
        }
        let expected = self.nodes.len() / M / roots.len();
        let mut jobs: Vec<_> = roots
            .iter()
            .zip(inner)
            .map(|(&id, size)| (id, size, Vec::<Entry>::with_capacity(expected)))
            .collect();
        let enter = |stack: &mut Vec<Visit>, id: Index, d: usize| {
            let node = &self.nodes[id as usize];
            let mut count = node_blocks;
            for &c in node.child[..node.child_count as usize].iter().rev() {
                if self.nodes[c as usize].is_leaf() {
                    count = advance(count, leaf_blocks);
                } else {
                    stack.push(Visit::Open(c, d + 1));
                }
            }
            count
        };
        crate::context::dispatch(
            &mut jobs,
            if ctx.is_some() {
                1
            } else {
                crate::parallel::workers(tasks as usize)
            },
            ctx,
            |batch| {
                let mut stack = Vec::new();
                for (root, size, entries) in batch {
                    let mut cursor = 0;
                    stack.push(Visit::Open(*root, 0));
                    while let Some(task) = stack.pop() {
                        match task {
                            Visit::Open(id, d) => {
                                stack.push(Visit::Close(entries.len()));
                                entries.push(Entry {
                                    id,
                                    base: cursor,
                                    blocks: 0,
                                });
                                cursor = advance(cursor, enter(&mut stack, id, d));
                            }
                            Visit::Close(i) => {
                                entries[i].blocks = subtract(cursor, entries[i].base)
                            }
                        }
                    }
                    **size = Index::try_from(entries.len()).unwrap();
                }
            },
        );
        // No writes before the fallback decision. Every leaf has zero
        // blocks, but only interior nodes receive an offset and an order.
        blocks[..self.nodes.len()].fill(0);
        let mut count = 0;
        let mut subtrees = jobs.into_iter();
        let mut relocations = Vec::new();
        let mut stack = vec![Visit::Open(0, 0)];
        let mut cursor = 0;
        while let Some(task) = stack.pop() {
            match task {
                Visit::Open(id, d) if d == depth => {
                    let (root, size, entries) = subtrees.next().unwrap();
                    debug_assert_eq!(root, id);
                    let next = advance(cursor, entries[0].blocks);
                    if ctx.is_some() {
                        rank[relocations.len()] = count as Index;
                        count += *size as usize;
                        relocations.push((cursor, entries));
                    } else {
                        for e in entries {
                            order[count] = e.id;
                            count += 1;
                            blocks[e.id as usize] = e.blocks;
                            base[e.id as usize] = relocate(cursor, e.base);
                        }
                    }
                    cursor = next;
                }
                Visit::Open(id, d) => {
                    order[count] = id;
                    count += 1;
                    base[id as usize] = cursor;
                    stack.push(Visit::Close(id as usize));
                    cursor = advance(cursor, enter(&mut stack, id, d));
                }
                Visit::Close(i) => blocks[i] = subtract(cursor, base[i]),
            }
        }
        debug_assert!(subtrees.next().is_none());
        if let Some(ctx) = ctx {
            // The upper walk assigned disjoint order ranges. Each task writes
            // its own range and computes absolute bases in private storage.
            let mut remaining = order;
            let mut offset = 0;
            let mut ranges = Vec::with_capacity(relocations.len());
            for ((cursor, entries), &start) in relocations.into_iter().zip(rank.iter()) {
                let start = start as usize;
                let (span, tail) = remaining[start - offset..].split_at_mut(entries.len());
                remaining = tail;
                offset = start + entries.len();
                ranges.push((cursor, span, entries));
            }
            crate::context::dispatch(&mut ranges, 1, Some(ctx), |batch| {
                for (cursor, span, entries) in batch {
                    for (id, e) in span.iter_mut().zip(entries) {
                        *id = e.id;
                        e.base = relocate(*cursor, e.base);
                    }
                }
            });
            // Child IDs need not be contiguous. Scatter only after joining.
            for (_, _, entries) in ranges {
                for e in entries {
                    blocks[e.id as usize] = e.blocks;
                    base[e.id as usize] = e.base;
                }
            }
        }
        Index::try_from(count).unwrap()
    }
}

#[cfg(test)]
#[test]
fn worker_offsets_match_serial_at_zero_and_near_u32_limit() {
    use super::{Bvh, Float};

    fn check<const M: usize>(tree: &Bvh<'_>) {
        let wide = Mbvh::<M>::with_threads(tree, 1, 1);
        let leaves = wide.nodes.iter().filter(|n| n.is_leaf()).count() as u32;
        let interiors = wide.nodes.len() as u32 - leaves;
        for (node, leaf) in [
            (0, 0),
            (0, u32::MAX / leaves),
            (u32::MAX / interiors, 0),
            (7, 5),
        ] {
            let serial = wide.serial_layout(node, leaf);
            // Exercise the worker walk even below the scheduling threshold.
            let parallel = wide.parallel_layout(node, leaf, 2, None).unwrap();
            assert_eq!(parallel.blocks[0], node * interiors + leaf * leaves);
            assert_eq!(parallel.blocks, serial.blocks);
            assert_eq!(parallel.base, serial.base);
            assert_eq!(parallel.order, serial.order);

            let calls = std::sync::Mutex::new(Vec::new());
            let reverse = |n: u32, body: &(dyn Fn(u32) + Sync)| {
                calls.lock().unwrap().push(n);
                (0..n).rev().for_each(body);
            };
            let ctx = crate::BvhContext {
                parallel_for: Some(&reverse),
                ..crate::BvhContext::serial()
            };
            let scheduled = wide.scheduled_layout(node, leaf, 2, &ctx);
            let (mut blocks, mut base, mut order) = (Vec::new(), Vec::new(), Vec::new());
            assert!(wide
                .parallel_layout_supplied(
                    2,
                    node,
                    leaf,
                    (&mut blocks, &mut base, &mut order),
                    None,
                    &ctx,
                )
                .unwrap());
            assert_eq!(blocks, serial.blocks);
            assert_eq!(base, serial.base);
            assert_eq!(order, serial.order);
            let calls = calls.into_inner().unwrap();
            assert_eq!(calls.len(), 4);
            assert_eq!(calls[..2], calls[2..]);
            assert_eq!(calls[0], calls[1]);
            assert!(calls[0] >= 32);
            assert_eq!(scheduled.blocks, serial.blocks);
            assert_eq!(scheduled.base, serial.base);
            assert_eq!(scheduled.order, serial.order);
        }
    }
    let mesh: Vec<_> = (0..2049)
        .map(|i| {
            let x = (i % 64) as Float;
            let y = (i / 64) as Float;
            [[x, y, 0.], [x + 0.5, y, 0.], [x, y + 0.5, 0.]]
        })
        .collect();
    let tree = Bvh::build_quick_with_threads(&mesh, 1);
    check::<4>(&tree);
    check::<8>(&tree);
}
