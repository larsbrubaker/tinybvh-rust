// MBVH::ConvertFrom with a protocol allocator. The caller supplies
// separate arrays for the cost pass and for decoding, unlike native Plan.
use super::{Bvh, Float, Index, Mbvh, Node, Plan, WideDecode, WideNode};
use crate::c_api::{
    allocation::{Header, Pool, Provide, Storage},
    HandlePart,
    HandlePart::*,
};
use crate::{convert_tasks, packed_load, BvhContext};
use std::io::{
    ErrorKind::{InvalidData, OutOfMemory},
    Result,
};

pub(in super::super) struct SuppliedWide<const M: usize>
where
    dyn Pool: Provide<WideNode<M>>,
{
    tree: Mbvh<M>,
    owner: Storage<WideNode<M>>,
}

impl<const M: usize> std::ops::Deref for SuppliedWide<M>
where
    dyn Pool: Provide<WideNode<M>>,
{
    type Target = Mbvh<M>;
    fn deref(&self) -> &Self::Target {
        &self.tree
    }
}

impl<const M: usize> Drop for SuppliedWide<M>
where
    dyn Pool: Provide<WideNode<M>>,
{
    fn drop(&mut self) {
        *self.owner.vector() = std::mem::take(&mut self.tree.nodes);
    }
}

const USED: u8 = 1;
const CONTIG: u8 = 2;
const AS_LEAF: u8 = 4;

struct Collapse<'a> {
    leaf_limit: Index,
    costs: &'a mut [Float],
    dist: &'a mut [u8],
    first: &'a mut [Index],
    count: &'a mut [Index],
    flags: &'a mut [u8],
    output: Option<&'a mut [Index]>,
}

impl Collapse<'_> {
    fn child<const M: usize>(&self, i: usize) -> Plan<M> {
        Plan {
            costs: self.costs[i * M..(i + 1) * M].try_into().unwrap(),
            first: self.first[i],
            count: self.count[i],
            contiguous: self.flags[i] & CONTIG != 0,
            ..Plan::EMPTY
        }
    }

    fn collapse<const M: usize, const QUADS: bool>(
        &mut self,
        i: usize,
        mut node: Node,
    ) -> Result<()> {
        let left = node.left_first as usize;
        let children = if node.is_leaf() {
            [Plan::<M>::EMPTY; 2]
        } else {
            // The two child plans occupy local positions zero and one.
            node.left_first = 0;
            [self.child(left), self.child(left + 1)]
        };
        let area = super::super::tree::max(0., node.surface_area());
        let plan =
            Plan::collapse::<QUADS>(node, &children, self.leaf_limit, area, Default::default());
        self.store(i, left, plan)
    }

    fn store<const M: usize>(&mut self, i: usize, left: usize, plan: Plan<M>) -> Result<()> {
        if !plan.leaf && plan.split[M - 1] == 0 {
            return Err(InvalidData.into());
        }
        self.costs[i * M..(i + 1) * M].copy_from_slice(&plan.costs);
        self.dist[i * M..(i + 1) * M].copy_from_slice(&plan.split);
        self.first[i] = plan.first;
        self.count[i] = plan.count;
        self.flags[i] |= USED;
        if plan.contiguous {
            self.flags[i] |= CONTIG;
        }
        if plan.leaf {
            self.flags[i] |= AS_LEAF;
        }

        if let Some(out) = &mut self.output {
            // Count the final chosen split. A zero entry means the subtree
            // uses its one-slot result, including when offered all M slots.
            let base = i * M;
            let mut single = 1;
            for j in (1..M).rev() {
                let k = plan.split[j] as usize;
                if k == 0 {
                    out[base + j] = single;
                } else {
                    let count = out[left * M + k - 1] + out[(left + 1) * M + j - k];
                    out[base + j] = count;
                    if j == M - 1 && !plan.leaf {
                        single += count;
                    }
                }
            }
            out[base] = single;
        }
        Ok(())
    }

    fn sweep<const M: usize, const QUADS: bool>(
        &mut self,
        source: &[Node],
        header: &Storage<Header>,
        ctx: Option<&BvhContext<'_>>,
    ) -> packed_load::Result<()> {
        if let Some(ctx) = ctx {
            let tasks = convert_tasks::count(source.len(), true);
            if tasks > 1 {
                let target = convert_tasks::target(tasks);
                let mut roots = header
                    .buffer::<Index>(WideRoots(2 * target + 2))
                    .ok_or_else(|| std::io::Error::from(OutOfMemory))?;
                let (depth, frontier) = super::super::maintenance::frontier(source, target);
                roots
                    .vector()
                    .extend(frontier.into_iter().map(|id| id as Index));
                if roots.as_slice().len() > 1 {
                    let ids = roots.as_slice().iter().map(|&id| id as usize);
                    let limit = self.leaf_limit;
                    let price = |_, node: Node, children: &[Plan<M>]| {
                        let area = super::super::tree::max(0., node.surface_area());
                        Plan::collapse::<QUADS>(node, children, limit, area, Default::default())
                    };
                    for (id, plan) in super::schedule::subtrees(source, ids, price, ctx)? {
                        self.store(id, source[id].left_first as usize, plan)?;
                    }
                    super::schedule::upper(source, depth, |id| {
                        self.collapse::<M, QUADS>(id, source[id])
                    })?;
                    return Ok(());
                }
            }
        }
        self.flags[0] = USED;
        for (i, node) in source.iter().enumerate() {
            if self.flags[i] & USED != 0 && !node.is_leaf() {
                let j = node.left_first as usize;
                self.flags[j] |= USED;
                self.flags[j + 1] |= USED;
            }
        }
        for (i, &node) in source.iter().enumerate().rev() {
            if self.flags[i] & USED != 0 {
                self.collapse::<M, QUADS>(i, node)?;
            }
        }
        Ok(())
    }
}

fn array<T: Clone>(header: &Storage<Header>, part: HandlePart, value: T) -> Result<Storage<T>>
where
    dyn Pool: Provide<T>,
{
    let mut data = header.buffer::<T>(part).ok_or(OutOfMemory)?;
    data.vector().resize(part.count(), value);
    Ok(data)
}

impl<const M: usize> Mbvh<M> {
    pub(in super::super) fn convert_supplied<const QUADS: bool>(
        tree: &Bvh<'_>,
        minimize: bool,
        leaf_limit: Index,
        header: &Storage<Header>,
    ) -> packed_load::Result<SuppliedWide<M>>
    where
        dyn Pool: Provide<WideNode<M>>,
    {
        let context = header.context.unwrap_or_default();
        let ctx = convert_tasks::pool_available(
            tree.conversion_threads(),
            context.parallel_for.is_some(),
        )
        .then_some(&context);
        let source = tree.nodes();
        let n = source.len();
        let bound = crate::wide_state::pool_bound(n, n, true)
            .ok_or_else(|| std::io::Error::from(OutOfMemory))?;
        let finish = |mut owner: Storage<WideNode<M>>| {
            let nodes = std::mem::take(owner.vector());
            SuppliedWide {
                tree: Self::from_nodes(tree, nodes, Default::default()),
                owner,
            }
        };
        let root = source[0];
        if root.is_leaf() {
            let mut owner = header
                .buffer(WideNodes(if minimize { 2 } else { bound }))
                .ok_or_else(|| std::io::Error::from(OutOfMemory))?;
            let mut parent = WideNode::branch(root);
            parent.child[0] = 1;
            parent.child_count = 1;
            let mut leaf = WideNode::branch(root);
            leaf.first_tri = root.left_first;
            leaf.tri_count = root.tri_count;
            owner.vector().extend([parent, leaf]);
            return Ok(finish(owner));
        }
        let slots = n
            .checked_mul(M)
            .ok_or_else(|| std::io::Error::from(OutOfMemory))?;
        let mut costs = array::<Float>(header, WideCosts(slots), 0.)?;
        let mut dist = array::<u8>(header, WideDistribution(slots), 0)?;
        let mut first = array::<Index>(header, WideFirst(n), 0)?;
        let mut count = array::<Index>(header, WideCount(n), 0)?;
        let mut flags = array::<u8>(header, WideFlags(n), 0)?;
        let mut output = if minimize {
            Some(array::<Index>(header, WideOutputCounts(slots), 0)?)
        } else {
            None
        };
        Collapse {
            leaf_limit,
            costs: costs.vector(),
            dist: dist.vector(),
            first: first.vector(),
            count: count.vector(),
            flags: flags.vector(),
            output: output.as_mut().map(|o| o.vector().as_mut_slice()),
        }
        .sweep::<M, QUADS>(source, header, ctx)?;
        drop(costs);
        let capacity = output
            .as_ref()
            .map_or(bound, |o| 1 + o.as_slice()[M - 1] as usize);
        drop(output);
        if capacity > Index::MAX as usize || capacity > bound {
            return Err(std::io::Error::from(InvalidData).into());
        }
        let mut owner = array::<WideNode<M>>(header, WideNodes(capacity), WideNode::branch(root))?;
        let mut ids = array::<Index>(header, WideSources(capacity), 0)?;
        let mut starts = array::<Index>(header, WideStarts(capacity), 0)?;
        let decoder = WideDecode::<M> {
            source,
            dist: dist.as_slice(),
            flags: flags.as_slice(),
            sub_first: first.as_slice(),
            sub_count: count.as_slice(),
        };
        let mut begin = 0;
        let mut end = 1;
        while begin < end {
            let next = decoder.level(
                begin..end,
                ids.vector(),
                starts.vector(),
                owner.vector(),
                ctx,
            )?;
            begin = end;
            end = next;
        }
        if minimize && end != capacity {
            return Err(std::io::Error::from(InvalidData).into());
        }
        owner.vector().truncate(end);
        drop(starts);
        drop(dist);
        drop(first);
        drop(count);
        drop(ids);
        drop(flags);
        Ok(finish(owner))
    }
}

impl<const M: usize> WideDecode<'_, M> {
    fn level(
        &self,
        range: std::ops::Range<usize>,
        ids: &mut [Index],
        starts: &mut [Index],
        nodes: &mut [WideNode<M>],
        ctx: Option<&BvhContext<'_>>,
    ) -> Result<usize> {
        let tasks = convert_tasks::count(range.len(), ctx.is_some());
        let end = range.end;
        let mut next = end;
        if tasks == 1 {
            let mut term = [0; M];
            for i in range {
                if ids[i] == Index::MAX {
                    continue;
                }
                let count = self.decode_walk(ids[i], &mut term);
                let limit = crate::decode_order::child_range(next, count, nodes.len())
                    .ok_or(InvalidData)?;
                self.decode_emit(i, &term[..count], next as Index, ids, nodes);
                next = limit;
            }
            return Ok(next);
        }

        let size = range.len();
        let boundary = |task| crate::task_slices::slice_start(size, task, tasks);
        let starts = &mut starts[range.clone()];
        let (parents, children) = nodes.split_at_mut(end);
        let (sources, child_ids) = ids.split_at_mut(end);
        let sources = &sources[range.clone()];
        let mut counts = &mut *starts;
        let mut jobs = Vec::with_capacity(tasks);
        for k in 0..tasks {
            let (from, to) = (boundary(k), boundary(k + 1));
            let (part, rest) = counts.split_at_mut(to - from);
            counts = rest;
            jobs.push((&sources[from..to], part));
        }
        crate::context::dispatch(&mut jobs, tasks, ctx, |batch| {
            for (ids, counts) in batch {
                self.decode_count(0..ids.len(), ids, counts);
            }
        });

        for value in starts.iter_mut() {
            let count = *value as usize;
            *value = next as Index;
            next = crate::decode_order::child_range(next, count, end + children.len())
                .ok_or(InvalidData)?;
        }
        let mut parents = &mut parents[range];
        let mut out = children;
        let mut src = child_ids;
        let mut writes = Vec::with_capacity(tasks);
        for k in 0..tasks {
            let (from, to) = (boundary(k), boundary(k + 1));
            let base = starts[from] as usize;
            let limit = starts.get(to).map_or(next, |&id| id as usize);
            let (part, tail) = parents.split_at_mut(to - from);
            parents = tail;
            let (nodes, tail) = out.split_at_mut(limit - base);
            out = tail;
            let (ids, tail) = src.split_at_mut(limit - base);
            src = tail;
            writes.push((base, part, &sources[from..to], nodes, ids));
        }
        crate::context::dispatch(&mut writes, tasks, ctx, |batch| {
            let mut term = [0; M];
            for (base, part, sources, out, ids) in batch {
                let mut offset = 0;
                for (parent, &id) in part.iter_mut().zip(sources.iter()) {
                    if id == Index::MAX {
                        continue;
                    }
                    let count = self.decode_walk(id, &mut term);
                    *parent = self.emit_into(
                        id,
                        &term[..count],
                        *base + offset,
                        &mut ids[offset..offset + count],
                        &mut out[offset..offset + count],
                    );
                    offset += count;
                }
                debug_assert_eq!(offset, out.len());
            }
        });
        Ok(next)
    }
}
