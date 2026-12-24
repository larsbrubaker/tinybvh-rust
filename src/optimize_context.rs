// Custom pools control each pass independently, including the leaf refit.
use super::{drop_cycles, search, touched, Float, Index, Node, VerboseNode, NONE};
use crate::c_api::{
    allocation::{Claim, Header, Storage},
    HandlePart,
};
use crate::{context::dispatch, task_slices::slice_start, BvhContext, SahCosts};
#[cfg(target_has_atomic = "64")]
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{atomic::AtomicBool, Mutex};

// All claims precede all ownership checks. The scheduler joins both
// passes, so relaxed max/load suffice even under concurrent dispatch.
fn compete(slot: &Claim, value: u64) {
    #[cfg(target_has_atomic = "64")]
    slot.fetch_max(value, Relaxed);
    #[cfg(not(target_has_atomic = "64"))]
    {
        let mut held = slot.lock().unwrap();
        *held = (*held).max(value);
    }
}
fn owner(slot: &Claim) -> u64 {
    #[cfg(target_has_atomic = "64")]
    {
        slot.load(Relaxed)
    }
    #[cfg(not(target_has_atomic = "64"))]
    {
        *slot.lock().unwrap()
    }
}

fn slices<T>(mut items: &mut [T], tasks: usize) -> impl Iterator<Item = &mut [T]> {
    let n = items.len();
    (1..=tasks).map(move |k| {
        let start = n - items.len();
        let (part, tail) =
            std::mem::take(&mut items).split_at_mut(slice_start(n, k, tasks) - start);
        items = tail;
        part
    })
}

pub(super) fn run(
    nodes: &mut [VerboseNode],
    costs: SahCosts,
    iterations: u32,
    mut mu: u32,
    epsilon: Float,
    ctx: &BvhContext<'_>,
    header: Option<&Storage<Header>>,
) -> Option<()> {
    let n = nodes.len();
    let threads = usize::from(ctx.parallel_for.is_none());
    let count = |n| crate::optimize_schedule::schedule(n, threads, 1).0;
    let tasks = count(n);
    // Keep request order independent of the Rust representation. In
    // particular, arrival flags need only distinguish first from second.
    macro_rules! scratch {
        ($part:ident,$ty:ty,$len:expr) => {{
            let mut storage = Storage::<$ty>::scratch(header, HandlePart::$part($len))?;
            storage.vector().resize_with($len, Default::default);
            storage
        }};
    }
    let mut gain_pool = scratch!(OptimizeGains, Float, n);
    let mut target_pool = scratch!(OptimizeTargets, Index, n);
    let mut claim_pool = scratch!(OptimizeClaims, Claim, n);
    let mut arrival_pool = scratch!(OptimizeArrivals, AtomicBool, n);
    let mut state_pool = scratch!(OptimizeMoving, u8, n);
    let mut jump_pool = scratch!(OptimizeJump, Index, n);
    let mut winner_pool = scratch!(OptimizeWinners, usize, n);
    let mut leaf_pool = Storage::<usize>::scratch(header, HandlePart::OptimizeLeaves(n))?;
    let leaves = leaf_pool.vector();
    leaves.extend(
        nodes
            .iter()
            .enumerate()
            .filter(|(_, node)| node.is_leaf())
            .map(|(i, _)| i),
    );
    let leaf_tasks = count(leaves.len());
    let mut partial_pool = scratch!(OptimizePartial, f64, tasks);
    let mut count_pool = scratch!(OptimizeCounts, usize, tasks);
    let gains = gain_pool.vector();
    let targets = target_pool.vector();
    let claims = claim_pool.vector();
    let arrived = arrival_pool.vector();
    let state = state_pool.vector();
    let jump = jump_pool.vector();
    let winners = winner_pool.vector();
    let counts = count_pool.vector();
    let partial = partial_pool.vector();
    let root = nodes[0].surface_area();
    let min_gain = 1e-6 * root;
    mu = mu.max(1);
    let mut prev = 0.;
    let mut proposals = vec![Vec::new(); tasks];
    for iter in 0..iterations {
        let mut jobs: Vec<_> = slices(gains, tasks)
            .zip(slices(targets, tasks))
            .zip(&mut *partial)
            .zip(&mut proposals)
            .enumerate()
            .collect();
        dispatch(&mut jobs, 1, Some(ctx), |batch| {
            for (k, (((part, dest), sum), list)) in batch {
                let base = slice_start(n, *k, tasks);
                list.clear();
                **sum = 0.;
                for (j, m) in part.iter_mut().enumerate() {
                    let i = base + j;
                    let a = &nodes[i];
                    let weight = if a.is_leaf() {
                        costs.intersection as Float * a.tri_count as Float
                    } else {
                        costs.traversal as Float
                    };
                    **sum += weight as f64 * a.surface_area() as f64;
                    if i as u32 % mu != iter % mu {
                        continue;
                    }
                    let (gain, out) = search(nodes, i as Index, min_gain);
                    *m = gain;
                    dest[j] = out;
                    if gain > 0. {
                        if let Some(ids) = touched(nodes, i as Index, out) {
                            list.push(ids);
                            #[allow(
                                clippy::unnecessary_cast,
                                reason = "Both precisions rank claims using float bits"
                            )]
                            let claim =
                                crate::partition::move_claim((gain as f32).to_bits(), i as u32);
                            for id in ids {
                                compete(&claims[id as usize], claim);
                            }
                        }
                    }
                }
            }
        });
        let mut jobs: Vec<_> = proposals
            .iter_mut()
            .zip(slices(winners, tasks))
            .zip(&mut *counts)
            .collect();
        dispatch(&mut jobs, 1, Some(ctx), |batch| {
            for ((list, slots), count) in batch {
                list.retain(|ids| {
                    ids.iter().all(|&j| {
                        #[allow(
                            clippy::unnecessary_cast,
                            reason = "The index is u64 in double precision"
                        )]
                        let id = ids[0] as u32;
                        crate::move_order::owns(owner(&claims[j as usize]), id)
                    })
                });
                **count = list.len();
                for (slot, ids) in slots.iter_mut().zip(list.iter()) {
                    *slot = ids[0] as usize;
                }
            }
        });
        // Each slice holds its winners at its start. Packing in ascending
        // order cannot overwrite any later slice, including empty runs.
        let winners = crate::optimize_schedule::pack_winners(winners, counts);
        state.fill(0);
        for &i in winners {
            state[i] = 1;
        }
        loop {
            for &i in winners {
                if state[i] != 0 {
                    state[i] = 1;
                }
            }
            let mut jobs: Vec<_> = slices(jump, tasks).zip(&proposals).enumerate().collect();
            dispatch(&mut jobs, 1, Some(ctx), |batch| {
                for (k, (part, list)) in batch {
                    let base = slice_start(n, *k, tasks);
                    for ids in list.iter() {
                        let i = ids[0] as usize;
                        if state[i] == 0 {
                            continue;
                        }
                        let mut w = nodes[targets[i] as usize].parent;
                        while w != NONE && state[w as usize] == 0 {
                            w = nodes[w as usize].parent;
                        }
                        part[i - base] = w;
                    }
                }
            });
            if !drop_cycles(|i| gains[i], winners, state, jump) {
                break;
            }
        }
        // Disjoint winning sets may span slices. Lock just one field edit at
        // a time because a single move can refer to the same node twice.
        for flag in &mut *arrived {
            *flag.get_mut() = false;
        }
        if tasks == 1 {
            clear_claims(claims);
            for &ids in &proposals[0] {
                if state[ids[0] as usize] != 0 {
                    super::reinsert(nodes, 0, ids);
                }
            }
            refit_serial(nodes, leaves, arrived);
        } else {
            let cells: Vec<_> = nodes.iter_mut().map(Mutex::new).collect();
            let at = |i: Index| cells[i as usize].lock().unwrap();
            let mut jobs: Vec<_> = slices(claims, tasks).zip(&proposals).collect();
            dispatch(&mut jobs, 1, Some(ctx), |batch| {
                for (part, list) in batch {
                    clear_claims(part);
                    for &[i, sibling, parent, grand, out, dest] in list.iter() {
                        if state[i as usize] == 0 {
                            continue;
                        }
                        at(grand).replace(parent, sibling);
                        at(sibling).parent = grand;
                        at(dest).replace(out, parent);
                        {
                            let mut p = at(parent);
                            p.parent = dest;
                            p.left = i;
                            p.right = out;
                        }
                        at(i).parent = parent;
                        at(out).parent = parent;
                    }
                }
            });
            // First child stops. The second sees both child boxes complete and
            // propagates their union, releasing the parent before ascending.
            let mut jobs: Vec<_> = slices(leaves, leaf_tasks).collect();
            dispatch(&mut jobs, 1, Some(ctx), |batch| {
                for list in batch {
                    for &leaf in list.iter() {
                        let mut id = at(leaf as Index).parent;
                        while id != NONE {
                            if !arrived[id as usize].swap(true, std::sync::atomic::Ordering::AcqRel)
                            {
                                break;
                            }
                            let mut p = at(id);
                            let l = **at(p.left);
                            let r = **at(p.right);
                            let b = combined(l, r);
                            p.min = b.min;
                            p.max = b.max;
                            id = p.parent;
                        }
                    }
                }
            });
        }
        let sum = partial.iter().fold(0., |total, &v| total + v);
        let cost = if root > 0. {
            (sum / root as f64) as Float
        } else {
            0.
        };
        if iter > 0 && prev - cost < epsilon {
            if mu == 1 {
                break;
            }
            mu -= 1;
        }
        prev = cost;
    }
    drop(count_pool);
    drop(partial_pool);
    drop(winner_pool);
    drop(jump_pool);
    drop(state_pool);
    drop(leaf_pool);
    drop(arrival_pool);
    drop(claim_pool);
    drop(target_pool);
    drop(gain_pool);
    Some(())
}

fn clear_claims(claims: &mut [Claim]) {
    for claim in claims {
        #[cfg(target_has_atomic = "64")]
        {
            *claim.get_mut() = 0;
        }
        #[cfg(not(target_has_atomic = "64"))]
        {
            *claim.get_mut().unwrap() = 0;
        }
    }
}
fn combined(l: VerboseNode, r: VerboseNode) -> Node {
    let mut b = Node {
        min: l.min,
        max: l.max,
        ..Default::default()
    };
    b.grow(r.min, r.max);

    b
}

// With a single slice the same second-arrival walk needs no mutex or
// atomic read-modify-write. The child order still controls signed zeros.
fn refit_serial(nodes: &mut [VerboseNode], leaves: &[usize], arrived: &mut [AtomicBool]) {
    for &leaf in leaves {
        let mut id = nodes[leaf].parent;
        while id != NONE {
            let i = id as usize;
            if !std::mem::replace(arrived[i].get_mut(), true) {
                break;
            }
            let p = nodes[i];
            let b = combined(nodes[p.left as usize], nodes[p.right as usize]);
            nodes[i].min = b.min;
            nodes[i].max = b.max;
            id = p.parent;
        }
    }
}
