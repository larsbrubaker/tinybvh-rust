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

pub(crate) struct SuppliedWide<const M: usize>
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

impl<const M: usize> SuppliedWide<M>
where
    dyn Pool: Provide<WideNode<M>>,
{
    // MBVH::ConvertFrom reuses a larger pool even when the new request
    // is for an exact count. Extra spare capacity belongs to the caller.
    fn reserve(
        tree: &Bvh<'_>,
        costs: crate::SahCosts,
        header: &Storage<Header>,
        capacity: usize,
        previous: Option<Self>,
    ) -> Result<Self> {
        if let Some(mut old) = previous {
            if crate::wide_state::reuse_supplied(old.owner.slots(), capacity) {
                let mut nodes = std::mem::take(&mut old.tree.nodes);
                nodes.clear();
                old.tree = Mbvh::from_nodes(tree, nodes, costs, None);
                return Ok(old);
            }
            // The reference releases a short pool before acquiring another.
            drop(old);
        }
        let mut owner = header
            .buffer::<WideNode<M>>(WideNodes(capacity))
            .ok_or(OutOfMemory)?;
        let nodes = std::mem::take(owner.vector());
        Ok(Self {
            tree: Mbvh::from_nodes(tree, nodes, costs, None),
            owner,
        })
    }
}

const USED: u8 = 1;
const CONTIG: u8 = 2;
const AS_LEAF: u8 = 4;

struct Collapse<'a> {
    leaf_limit: Index,
    weights: crate::SahCosts,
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
        let plan = Plan::collapse::<QUADS>(node, &children, self.leaf_limit, area, self.weights);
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
                    let weights = self.weights;
                    let price = |_, node: Node, children: &[Plan<M>]| {
                        let area = super::super::tree::max(0., node.surface_area());
                        Plan::collapse::<QUADS>(node, children, limit, area, weights)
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
        // Static Load copies the saved build settings but keeps the
        // destination layout's default traversal and intersection costs.
        Self::collapse_supplied::<QUADS>(
            tree,
            minimize,
            leaf_limit,
            header,
            None,
            Default::default(),
        )
    }

    pub(crate) fn reconvert_supplied<const QUADS: bool>(
        tree: &Bvh<'_>,
        minimize: bool,
        leaf_limit: Index,
        header: &Storage<Header>,
        previous: Option<SuppliedWide<M>>,
    ) -> packed_load::Result<SuppliedWide<M>>
    where
        dyn Pool: Provide<WideNode<M>>,
    {
        Self::collapse_supplied::<QUADS>(tree, minimize, leaf_limit, header, previous, tree.costs())
    }

    fn collapse_supplied<const QUADS: bool>(
        tree: &Bvh<'_>,
        minimize: bool,
        leaf_limit: Index,
        header: &Storage<Header>,
        previous: Option<SuppliedWide<M>>,
        weights: crate::SahCosts,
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
        let root = source[0];
        if root.is_leaf() {
            let capacity = if minimize { 2 } else { bound };
            let mut result = SuppliedWide::reserve(tree, weights, header, capacity, previous)?;
            let mut parent = WideNode::branch(root);
            parent.child[0] = 1;
            parent.child_count = 1;
            let mut leaf = WideNode::branch(root);
            leaf.first_tri = root.left_first;
            leaf.tri_count = root.tri_count;
            result.tree.nodes.extend([parent, leaf]);
            return Ok(result);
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
            weights,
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
        let mut result = SuppliedWide::reserve(tree, weights, header, capacity, previous)?;
        let nodes = &mut result.tree.nodes;
        nodes.resize(capacity, WideNode::branch(root));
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
            let next = decoder.level(begin..end, ids.vector(), starts.vector(), nodes, ctx)?;
            begin = end;
            end = next;
        }
        if minimize && end != capacity {
            return Err(std::io::Error::from(InvalidData).into());
        }
        nodes.truncate(end);
        drop(starts);
        drop(dist);
        drop(first);
        drop(count);
        drop(ids);
        drop(flags);
        Ok(result)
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

#[test]
fn wide_reuse_respects_requested_slots_and_refreshes_costs() {
    let header = Storage::<Header>::scratch(None, HandlePart::Header).unwrap();
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
    let tree = Bvh::build(&mesh);
    let mut first =
        SuppliedWide::<4>::reserve(&tree, Default::default(), &header, 8, None).unwrap();
    first
        .tree
        .nodes
        .resize(8, WideNode::branch(tree.nodes()[0]));
    // Model a provider returning additional capacity with its eight slots.
    first.tree.nodes.reserve(24);
    let ptr = first.nodes().as_ptr();
    let weights = crate::SahCosts {
        traversal: 1.25,
        intersection: 0.75,
    };
    let smaller = SuppliedWide::reserve(&tree, weights, &header, 2, Some(first)).unwrap();
    assert_eq!(smaller.nodes().as_ptr(), ptr);
    assert!(smaller.nodes().is_empty());
    assert_eq!(smaller.owner.slots(), 8);
    assert_eq!(smaller.costs(), weights);
    let larger = SuppliedWide::reserve(&tree, weights, &header, 9, Some(smaller)).unwrap();
    assert_eq!(larger.owner.slots(), 9);
}
