// MBVH::BlockLayoutParallel. Each worker writes a relative layout for
// disjoint subtrees. The final walk relocates them in child slot order.
use super::{BlockLayout, Index, Mbvh};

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
                if let Some(layout) = self.parallel_layout(node_blocks, leaf_blocks, workers) {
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

    fn parallel_layout(
        &self,
        node_blocks: u32,
        leaf_blocks: u32,
        workers: usize,
    ) -> Option<BlockLayout> {
        let mut roots = vec![0];
        let mut depth = 0;
        let mut prefix = 0;
        while roots.len() < 16 * workers && depth < 16 {
            prefix += roots.len();
            roots = roots.into_iter().flat_map(|i| self.interiors(i)).collect();
            if roots.is_empty() {
                return None;
            }
            depth += 1;
        }
        if roots.len() < 2 {
            return None;
        }
        // A node starts before all its children, but its size is only
        // known on return. The exit event closes the span at the cursor.
        enum Visit {
            Open(Index, usize),
            Close(usize),
        }
        let expected = self.nodes.len() / M / roots.len();
        let mut jobs: Vec<_> = roots
            .into_iter()
            .map(|id| (id, Vec::<Entry>::with_capacity(expected)))
            .collect();
        let advance =
            |base: u32, blocks: u32| base.checked_add(blocks).expect("block count exceeds u32");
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
        crate::parallel::batches(&mut jobs, workers, |batch| {
            let mut stack = Vec::new();
            for (root, entries) in batch {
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
                        Visit::Close(i) => entries[i].blocks = cursor - entries[i].base,
                    }
                }
            }
        });
        let n = self.nodes.len();
        let mut layout = BlockLayout {
            blocks: vec![0; n],
            base: vec![0; n],
            order: Vec::with_capacity(prefix + jobs.iter().map(|(_, v)| v.len()).sum::<usize>()),
        };
        let mut subtrees = jobs.into_iter();
        let mut stack = vec![Visit::Open(0, 0)];
        let mut cursor = 0;
        while let Some(task) = stack.pop() {
            match task {
                Visit::Open(id, d) if d == depth => {
                    let (root, entries) = subtrees.next().unwrap();
                    debug_assert_eq!(root, id);
                    let next = advance(cursor, entries[0].blocks);
                    for e in entries {
                        layout.order.push(e.id);
                        layout.blocks[e.id as usize] = e.blocks;
                        layout.base[e.id as usize] = cursor + e.base;
                    }
                    cursor = next;
                }
                Visit::Open(id, d) => {
                    layout.order.push(id);
                    layout.base[id as usize] = cursor;
                    stack.push(Visit::Close(id as usize));
                    cursor = advance(cursor, enter(&mut stack, id, d));
                }
                Visit::Close(i) => layout.blocks[i] = cursor - layout.base[i],
            }
        }
        debug_assert!(subtrees.next().is_none());
        Some(layout)
    }
}
