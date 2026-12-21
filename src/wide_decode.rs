// MBVH::ConvertFrom pass 3. Each output level owns a consecutive range.
// A leaf has no source to decode on the next level.
use super::{Index, Node, Plan, WideNode};
use crate::{block_offsets::wide_offsets, parallel, partition::wide_split};

const LEAF: usize = usize::MAX;

struct Decoder<'a, const M: usize> {
    source: &'a [Node],
    plans: &'a [Plan<M>],
}

impl<const M: usize> Decoder<'_, M> {
    // DecodeWalk. Visit terminal nodes left first, including a root leaf.
    #[inline(always)]
    fn walk(&self, root: usize, mut visit: impl FnMut(usize)) {
        let mut stack = [(0usize, 0usize); M];
        stack[0] = (root, M);
        let mut len = 1;
        while len > 0 {
            len -= 1;
            let (i, slots) = stack[len];
            let k = self.plans[i].split[slots - 1] as usize;
            if k == 0 {
                visit(i);
            } else {
                let j = self.source[i].left_first as usize;
                let (right, next) = wide_split(len, slots, k, M);
                stack[len] = (j + 1, right);
                stack[len + 1] = (j, k);
                len = next;
            }
        }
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

    fn parallel_level(
        &self,
        nodes: &mut Vec<WideNode<M>>,
        order: &mut Vec<usize>,
        start: usize,
        workers: usize,
    ) {
        let end = order.len();
        // DecodeCount. Count first so completion order cannot affect IDs.
        let mut first = parallel::map_chunks(&order[start..], workers, |ids, counts| {
            for (&id, count) in ids.iter().zip(counts) {
                if id != LEAF {
                    self.walk(id, |_| *count += 1);
                }
            }
        });
        let next = wide_offsets(&mut first, end).expect("wide node count exceeds usize");
        if next == end {
            return;
        }
        assert!(next <= Index::MAX as usize);
        nodes.resize(next, WideNode::branch(self.source[0]));
        order.resize(next, LEAF);
        let (parents, mut children) = nodes.split_at_mut(end);
        let (ids, mut child_ids) = order.split_at_mut(end);
        let size = (end - start).div_ceil(workers);
        // DecodeWrite. The prefix sum partitions both child arrays identically.
        std::thread::scope(|scope| {
            let chunks = parents[start..]
                .chunks_mut(size)
                .zip(ids[start..].chunks(size));
            for (k, (parents, ids)) in chunks.enumerate() {
                let offset = k * size;
                let base = first[offset];
                let limit = first.get(offset + parents.len()).copied().unwrap_or(next);
                let (out, rest) = children.split_at_mut(limit - base);
                children = rest;
                let (sources, rest) = child_ids.split_at_mut(limit - base);
                child_ids = rest;
                let mut write = move || {
                    let mut cursor = 0;
                    for (parent, &id) in parents.iter_mut().zip(ids) {
                        self.emit(id, |node, source| {
                            Self::link(parent, base + cursor);
                            out[cursor] = node;
                            sources[cursor] = source;
                            cursor += 1;
                        });
                    }
                    assert_eq!(cursor, out.len());
                };
                if offset + ids.len() == first.len() {
                    write();
                } else {
                    scope.spawn(write);
                }
            }
        });
    }
}

pub(super) fn levels<const M: usize>(
    source: &[Node],
    plans: &[Plan<M>],
    mut order: Vec<usize>,
    threads: usize,
) -> Vec<WideNode<M>> {
    let decoder = Decoder { source, plans };
    let mut nodes = Vec::with_capacity(source.len());
    nodes.push(WideNode::branch(source[0]));
    let mut start = 0;
    while start < nodes.len() {
        let end = nodes.len();
        let count = end - start;
        let workers = if threads == 1 || count < 16384 {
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
            decoder.parallel_level(&mut nodes, &mut order, start, workers);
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
    nodes
}
