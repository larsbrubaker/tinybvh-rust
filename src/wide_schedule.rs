// MBVH::ConvertFrom pass 2. Each scheduled subtree emits its plans in
// children-first order. Source IDs need not be contiguous within a subtree.
use super::super::maintenance::frontier;
use super::{Float, Node, Plan, WideOptions};
use crate::{context::dispatch, convert_tasks, BvhContext};

pub(super) fn collapse<const M: usize, const QUADS: bool>(
    source: &[Node],
    plans: &mut [Plan<M>],
    options: WideOptions<'_>,
    weight: impl Fn(usize) -> Float + Sync,
    ctx: &BvhContext<'_>,
) -> Result<bool, convert_tasks::TooDeep> {
    let tasks = convert_tasks::count(source.len(), ctx.parallel_for.is_some());
    if tasks == 1 || source[0].is_leaf() {
        return Ok(false);
    }
    let (depth, roots) = frontier(source, convert_tasks::target(tasks));
    if roots.len() < 2 {
        return Ok(false);
    }

    let price = |id, node, children: &[Plan<M>]| {
        Plan::collapse::<QUADS>(
            node,
            children,
            options.leaf_limit,
            weight(id),
            options.costs,
        )
    };
    for (id, plan) in subtrees(source, roots, price, ctx)? {
        plans[id] = plan;
    }
    upper(source, depth, |id| {
        plans[id] = price(id, source[id], plans);
        Ok::<_, convert_tasks::TooDeep>(())
    })?;
    Ok(true)
}

// A task owns its partial plans until the controller publishes them into
// the native plan array or into the caller's separate arrays.
pub(super) fn subtrees<const M: usize>(
    source: &[Node],
    roots: impl IntoIterator<Item = usize>,
    price: impl Fn(usize, Node, &[Plan<M>]) -> Plan<M> + Sync,
    ctx: &BvhContext<'_>,
) -> Result<impl Iterator<Item = (usize, Plan<M>)>, convert_tasks::TooDeep> {
    let mut jobs: Vec<_> = roots.into_iter().map(|id| (id, Ok(Vec::new()))).collect();
    dispatch(&mut jobs, 1, Some(ctx), |jobs| {
        for (root, output) in jobs {
            let mut pending = vec![(*root, false)];
            let mut local = Vec::new();
            let mut costs = Vec::new();
            while let Some((id, expanded)) = pending.pop() {
                let mut node = source[id];
                if !node.is_leaf() && !expanded {
                    if !convert_tasks::can_expand(pending.len()) {
                        *output = Err(convert_tasks::TooDeep);
                        break;
                    }
                    let left = node.left_first as usize;
                    pending.extend([(id, true), (left + 1, false), (left, false)]);
                    continue;
                }
                // The top two stack entries are the plans for this sibling
                // pair, left first. Rebase the branch into that local slice.
                let plan = if node.is_leaf() {
                    price(id, node, &[])
                } else {
                    let first = costs.len() - 2;
                    node.left_first = 0;
                    let plan = price(id, node, &costs[first..]);
                    costs.truncate(first);
                    plan
                };
                local.push((id, plan));
                costs.push(plan);
            }
            if output.is_ok() {
                debug_assert_eq!(costs.len(), 1);
                *output = Ok(local);
            }
        }
    });
    if jobs.iter().any(|(_, output)| output.is_err()) {
        return Err(convert_tasks::TooDeep);
    }
    Ok(jobs.into_iter().flat_map(|(_, output)| output.unwrap()))
}

pub(super) fn upper<E>(
    source: &[Node],
    depth: usize,
    mut visit: impl FnMut(usize) -> Result<(), E>,
) -> Result<(), E> {
    // Walk the remaining levels on the caller, skipping completed interiors
    // at the frontier but still processing leaves at the same depth.
    let mut pending = vec![(0, 0, false)];
    while let Some((id, level, expanded)) = pending.pop() {
        let node = source[id];
        if node.is_leaf() || expanded {
            visit(id)?;
        } else if level < depth {
            let left = node.left_first as usize;
            pending.extend([
                (id, level, true),
                (left + 1, level + 1, false),
                (left, level + 1, false),
            ]);
        }
    }
    Ok(())
}
