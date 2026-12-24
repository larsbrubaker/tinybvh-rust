// MBVH::ConvertFrom pass 3. Each output level owns a consecutive range.
// A leaf has no source to decode on the next level.
use super::{Index, Node, Plan, WideNode};
use crate::{block_offsets::wide_offsets, parallel, partition::wide_split};

const LEAF: usize = usize::MAX;

struct Decoder<'a, const M: usize> {
    source: &'a [Node],
    plans: &'a [Plan<M>],
}

// A pending task consumes at least one of the M terminal slots. Push
// right first so a LIFO walk preserves left-to-right emission order.
#[inline(always)]
fn walk<const M: usize>(
    root: usize,
    split: impl Fn(usize, usize) -> Option<(usize, usize)>,
    mut visit: impl FnMut(usize),
) {
    let mut stack = [(0usize, 0usize); M];
    stack[0] = (root, M);
    let mut len = 1;
    while len > 0 {
        len -= 1;
        let (i, slots) = stack[len];
        if let Some((j, k)) = split(i, slots) {
            let (right, next) = wide_split(len, slots, k, M);
            stack[len] = (j + 1, right);
            stack[len + 1] = (j, k);
            len = next;
        } else {
            visit(i);
        }
    }
}

impl<const M: usize> Decoder<'_, M> {
    // The planner already zeroes the distribution for leaves and single slots.
    #[inline(always)]
    fn walk(&self, root: usize, visit: impl FnMut(usize)) {
        walk::<M>(
            root,
            |i, slots| {
                let k = self.plans[i].split[slots - 1] as usize;
                (k != 0).then(|| (self.source[i].left_first as usize, k))
            },
            visit,
        );
    }

    // DecodeEmit. Serial and parallel paths share the same slot order.
    #[inline(always)]
    fn emit(&self, root: usize, mut append: impl FnMut(WideNode<M>, usize)) {
        if root == LEAF {
            return;
        }
        self.walk(root, |i| {
            let p = &self.plans[i];
            let mut child = WideNode::branch(self.source[i]);
            if p.leaf {
                child.first_tri = p.first;
                child.tri_count = p.count;
            } else {
                assert_ne!(i, root, "non-progressing collapse");
            }
            append(child, if p.leaf { LEAF } else { i });
        });
    }

    #[inline(always)]
    fn link(parent: &mut WideNode<M>, child: usize) {
        let slot = parent.child_count as usize;
        parent.child[slot] = child as Index;
        parent.child_count += 1;
    }

    // Record each split once while counting the exact pool size. The queue
    // already has the final breadth-first order. Even a collapsed root
    // needs a branch wrapping its single leaf.
    fn exact(&self, mut order: Vec<usize>, old: Option<&mut Vec<WideNode<M>>>) -> Vec<WideNode<M>> {
        let Self { source, plans } = *self;
        let mut counts = Vec::with_capacity(source.len() / M);
        let mut cursor = 0;
        while cursor < order.len() {
            let root = order[cursor];
            if cursor == 0 || !plans[root].leaf {
                let base = order.len();
                self.walk(root, |i| {
                    assert!(i != root || plans[i].leaf);
                    order.push(i);
                });
                counts.push((order.len() - base) as u8);
            }
            cursor += 1;
        }
        let mut nodes = output_pool(order.len(), old);
        let mut child = 1;
        let mut counts = counts.into_iter();
        for (slot, &id) in order.iter().enumerate() {
            let mut out = WideNode::branch(source[id]);
            let p = &plans[id];
            if slot != 0 && p.leaf {
                out.first_tri = p.first;
                out.tri_count = p.count;
            } else {
                let n = counts.next().unwrap();
                let end = crate::wide_state::child_end(child, n, order.len());
                out.child_count = n as u32;
                for (slot, id) in out.child[..n as usize].iter_mut().zip(child..end) {
                    *slot = id as Index;
                }
                child = end;
            }
            nodes.push(out);
        }
        assert_eq!(child, nodes.len());
        nodes
    }

    fn parallel_level(
        &self,
        nodes: &mut Vec<WideNode<M>>,
        order: &mut Vec<usize>,
        start: usize,
        workers: usize,
        ctx: Option<&crate::BvhContext<'_>>,
    ) {
        let end = order.len();
        let count = end - start;
        let boundary = |task| crate::task_slices::slice_start(count, task, workers);
        // DecodeCount. A supplied loop observes SliceStart's exact boundaries,
        // even when a level contains only already-emitted leaves.
        let mut first = vec![0; count];
        let mut counts = first.as_mut_slice();
        let mut jobs = Vec::with_capacity(workers);
        for k in 0..workers {
            let from = boundary(k);
            let to = boundary(k + 1);
            let (chunk, tail) = counts.split_at_mut(to - from);
            counts = tail;
            jobs.push((&order[start + from..start + to], chunk));
        }
        crate::context::dispatch(&mut jobs, workers, ctx, |batch| {
            for (ids, counts) in batch {
                for (&id, count) in ids.iter().zip(counts.iter_mut()) {
                    if id != LEAF {
                        self.walk(id, |_| *count += 1);
                    }
                }
            }
        });
        let next = wide_offsets(&mut first, end).expect("wide node count exceeds usize");
        if next == end && ctx.is_none() {
            return;
        }
        assert!(next <= Index::MAX as usize);
        nodes.resize(next, WideNode::branch(self.source[0]));
        order.resize(next, LEAF);
        let (parents, mut children) = nodes.split_at_mut(end);
        let (ids, mut child_ids) = order.split_at_mut(end);
        let mut parents = &mut parents[start..];
        // DecodeWrite. The prefix sum partitions both child arrays identically.
        let mut writes = Vec::with_capacity(workers);
        for k in 0..workers {
            let from = boundary(k);
            let to = boundary(k + 1);
            let base = first[from];
            let limit = first.get(to).copied().unwrap_or(next);
            let (part, tail) = parents.split_at_mut(to - from);
            parents = tail;
            let (out, rest) = children.split_at_mut(limit - base);
            children = rest;
            let (sources, rest) = child_ids.split_at_mut(limit - base);
            child_ids = rest;
            writes.push((base, part, &ids[start + from..start + to], out, sources));
        }
        crate::context::dispatch(&mut writes, workers, ctx, |batch| {
            for (base, part, ids, out, sources) in batch {
                let mut cursor = 0;
                for (parent, &id) in part.iter_mut().zip(ids.iter()) {
                    self.emit(id, |node, source| {
                        Self::link(parent, *base + cursor);
                        out[cursor] = node;
                        sources[cursor] = source;
                        cursor += 1;
                    });
                }
                assert_eq!(cursor, out.len());
            }
        });
    }
}

fn output_pool<const M: usize>(
    capacity: usize,
    old: Option<&mut Vec<WideNode<M>>>,
) -> Vec<WideNode<M>> {
    // Validate options, finish planning and size the pool before taking
    // ownership of an existing allocation.
    if let Some(old) = old.filter(|v| v.capacity() >= capacity) {
        old.clear();
        std::mem::take(old)
    } else {
        Vec::with_capacity(capacity)
    }
}

pub(super) fn levels<const M: usize>(
    source: &[Node],
    plans: &[Plan<M>],
    mut order: Vec<usize>,
    threads: usize,
    pool: Option<usize>,
    old: Option<&mut Vec<WideNode<M>>>,
    ctx: Option<&crate::BvhContext<'_>>,
) -> Vec<WideNode<M>> {
    let decoder = Decoder { source, plans };
    // Keep level dispatch for large trees and explicit schedulers.
    if pool.is_none() && ctx.is_none() && (threads == 1 || source.len() < 131_072) {
        return decoder.exact(order, old);
    }
    let capacity = pool.unwrap_or_else(|| {
        // The chosen splits are final. Count only these, reusing the
        // source queue as a stack instead of storing M counts per plan.
        let mut total = 1;
        while let Some(root) = order.pop() {
            decoder.walk(root, |i| {
                total += 1;
                if !plans[i].leaf {
                    assert_ne!(i, root, "non-progressing collapse");
                    order.push(i);
                }
            });
        }
        order.push(0);
        total
    });
    let mut nodes = output_pool(capacity, old);
    nodes.push(WideNode::branch(source[0]));
    let mut start = 0;
    while start < nodes.len() {
        let end = nodes.len();
        let count = end - start;
        let workers = if ctx.is_some() {
            crate::convert_tasks::count(count, true)
        } else if threads == 1 || count < 16384 {
            1
        } else {
            let interior = order[start..].iter().filter(|&&id| id != LEAF).count();
            if interior == 0 {
                break;
            }
            if interior < 4096 {
                1
            } else {
                parallel::workers(threads).min(count / 4096).min(32)
            }
        };
        if workers > 1 {
            decoder.parallel_level(&mut nodes, &mut order, start, workers, ctx);
        } else {
            for i in start..end {
                decoder.emit(order[i], |node, id| {
                    let child = nodes.len();
                    Decoder::<M>::link(&mut nodes[i], child);
                    nodes.push(node);
                    order.push(id);
                });
            }
        }
        start = end;
    }
    debug_assert!(nodes.len() <= capacity);
    debug_assert!(pool.is_some() || nodes.len() == capacity);
    nodes
}

/// Input arrays for the four public MBVH decoding operations. For ordinary
/// conversion use [`super::Mbvh::from_bvh`], which also calculates the plan.
///
/// Each output slot has a binary source ID in `src_node`. The maximum value
/// of the index type marks a leaf already written by its parent. Each pass
/// uses absolute output offsets, even when decoding just part of a level.
///
/// # Panics
/// Supply a valid binary tree, width 4 or 8, in-bounds indices and disjoint
/// output ranges with room for all children. Invalid plans can panic.
pub struct WideDecode<'a, const M: usize> {
    /// Original binary nodes.
    pub source: &'a [Node],
    /// Number of slots assigned left at `node * M + slots - 1`.
    /// Zero stops expansion. Positive entries must be smaller than `slots`.
    pub dist: &'a [u8],
    /// Bit 2 (mask 4) selects leaf output, including merged subtrees.
    pub flags: &'a [u8],
    /// Start in the primitive permutation for each emitted leaf.
    pub sub_first: &'a [Index],
    /// Number of primitives covered by each emitted leaf.
    pub sub_count: &'a [Index],
}

impl<const M: usize> WideDecode<'_, M> {
    /// Return the number of terminal IDs written to the prefix of `term`.
    /// Leaves and single-slot tasks never consult the distribution table.
    pub fn decode_walk(&self, src: Index, term: &mut [Index; M]) -> usize {
        assert!(M == 4 || M == 8);
        let mut n = 0;
        walk::<M>(
            usize::try_from(src).unwrap(),
            |i, slots| {
                let child = self.source[i];
                if slots == 1 || child.is_leaf() {
                    return None;
                }
                let k = self.dist[i * M + slots - 1] as usize;
                assert!(k < slots, "invalid child slot distribution");
                (k != 0).then(|| (usize::try_from(child.left_first).unwrap(), k))
            },
            |i| {
                term[n] = Index::try_from(i).unwrap();
                n += 1;
            },
        );
        n
    }

    /// Fill `first[range]` with child counts. Replace these counts with
    /// exclusive prefix offsets starting at the next level before decoding it.
    pub fn decode_count(
        &self,
        range: std::ops::Range<usize>,
        src_node: &[Index],
        first: &mut [Index],
    ) {
        let mut term = [0; M];
        for i in range {
            first[i] = if src_node[i] == Index::MAX {
                0
            } else {
                self.decode_walk(src_node[i], &mut term) as Index
            };
        }
    }

    /// Reset one parent and link the supplied terminal IDs. Write leaf
    /// records now and leave interior child records untouched until their turn.
    pub fn decode_emit(
        &self,
        i: usize,
        term: &[Index],
        first_child: Index,
        src_node: &mut [Index],
        nodes: &mut [WideNode<M>],
    ) {
        use crate::decode_order::child_range;
        assert!(M == 4 || M == 8);
        assert!(term.len() <= M);
        let first = usize::try_from(first_child).unwrap();
        let capacity = nodes.len().min(src_node.len()).min(Index::MAX as usize);
        let end = child_range(first, term.len(), capacity).expect("invalid child range");
        assert!(!(first..end).contains(&i));
        nodes[i] = self.emit_into(
            src_node[i],
            term,
            first,
            &mut src_node[first..end],
            &mut nodes[first..end],
        );
    }

    // Child slices are disjoint across parents. Global child indices remain
    // absolute even when the slices belong to different workers.
    pub(super) fn emit_into(
        &self,
        source: Index,
        term: &[Index],
        first: usize,
        src_node: &mut [Index],
        nodes: &mut [WideNode<M>],
    ) -> WideNode<M> {
        let mut parent = WideNode::branch(self.source[usize::try_from(source).unwrap()]);
        for (offset, &id) in term.iter().enumerate() {
            let j = first + offset;
            Decoder::link(&mut parent, j);
            let c = usize::try_from(id).unwrap();
            if crate::decode_order::as_leaf(self.flags[c]) {
                let mut leaf = WideNode::branch(self.source[c]);
                leaf.first_tri = self.sub_first[c];
                leaf.tri_count = self.sub_count[c];
                nodes[offset] = leaf;
                src_node[offset] = Index::MAX;
            } else {
                src_node[offset] = id;
            }
        }
        parent
    }

    /// Walk and emit the specified parents using absolute child offsets.
    /// Slots marked with the leaf sentinel retain their existing contents.
    pub fn decode_write(
        &self,
        range: std::ops::Range<usize>,
        first: &[Index],
        src_node: &mut [Index],
        nodes: &mut [WideNode<M>],
    ) {
        let mut term = [0; M];
        for i in range {
            if src_node[i] != Index::MAX {
                let n = self.decode_walk(src_node[i], &mut term);
                self.decode_emit(i, &term[..n], first[i], src_node, nodes);
            }
        }
    }
}
