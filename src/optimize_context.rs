// Custom pools control each pass independently, including the leaf refit.
use super::{drop_cycles, search, touched, Float, Index, Node, VerboseNode, NONE};
use crate::{context::dispatch, task_slices::slice_start, BvhContext, SahCosts};
use std::sync::Mutex;

// All claims precede all ownership checks. The scheduler joins both
// passes, so relaxed max/load suffice even under concurrent dispatch.
#[cfg(target_has_atomic = "64")]
use std::sync::atomic::{AtomicU64 as Claim, Ordering::Relaxed};
#[cfg(not(target_has_atomic = "64"))]
type Claim = Mutex<u64>;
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
) {
    let n = nodes.len();
    let count = |n| crate::optimize_schedule::schedule(n, 0, 1).0;
    let tasks = count(n);
    let mut leaves: Vec<_> = nodes
        .iter()
        .enumerate()
        .filter(|(_, node)| node.is_leaf())
        .map(|(i, _)| i)
        .collect();
    let leaf_tasks = count(leaves.len());
    let root = nodes[0].surface_area();
    let min_gain = 1e-6 * root;
    mu = mu.max(1);
    let mut prev = 0.;
    let mut moves = vec![(0., 0); n];
    let mut partial = vec![0f64; tasks];
    let mut proposals = vec![Vec::new(); tasks];
    let mut claims: Vec<_> = (0..n).map(|_| Claim::new(0)).collect();
    let mut jump = vec![NONE; n];
    let mut state = vec![0u8; n];
    let mut winners = Vec::new();
    for iter in 0..iterations {
        let mut jobs: Vec<_> = slices(&mut moves, tasks)
            .zip(&mut partial)
            .zip(&mut proposals)
            .enumerate()
            .collect();
        dispatch(&mut jobs, 1, Some(ctx), |batch| {
            for (k, ((part, sum), list)) in batch {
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
                    *m = (gain, out);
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
        dispatch(&mut proposals, 1, Some(ctx), |batch| {
            for list in batch {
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
            }
        });
        winners.clear();
        state.fill(0);
        for ids in proposals.iter().flatten() {
            let i = ids[0] as usize;
            winners.push(i);
            state[i] = 1;
        }
        loop {
            for &i in &winners {
                if state[i] != 0 {
                    state[i] = 1;
                }
            }
            let mut jobs: Vec<_> = slices(&mut jump, tasks)
                .zip(&proposals)
                .enumerate()
                .collect();
            dispatch(&mut jobs, 1, Some(ctx), |batch| {
                for (k, (part, list)) in batch {
                    let base = slice_start(n, *k, tasks);
                    for ids in list.iter() {
                        let i = ids[0] as usize;
                        if state[i] == 0 {
                            continue;
                        }
                        let mut w = nodes[moves[i].1 as usize].parent;
                        while w != NONE && state[w as usize] == 0 {
                            w = nodes[w as usize].parent;
                        }
                        part[i - base] = w;
                    }
                }
            });
            if !drop_cycles(&moves, &winners, &mut state, &jump) {
                break;
            }
        }
        // Disjoint winning sets may span slices. Lock just one field edit at
        // a time because a single move can refer to the same node twice.
        let cells: Vec<_> = nodes
            .iter_mut()
            .map(|node| Mutex::new((node, false)))
            .collect();
        let at = |i: Index| cells[i as usize].lock().unwrap();
        let mut jobs: Vec<_> = slices(&mut claims, tasks).zip(&proposals).collect();
        dispatch(&mut jobs, 1, Some(ctx), |batch| {
            for (part, list) in batch {
                for claim in part.iter_mut() {
                    #[cfg(target_has_atomic = "64")]
                    {
                        *claim.get_mut() = 0;
                    }
                    #[cfg(not(target_has_atomic = "64"))]
                    {
                        *claim.get_mut().unwrap() = 0;
                    }
                }
                for &[i, sibling, parent, grand, out, dest] in list.iter() {
                    if state[i as usize] == 0 {
                        continue;
                    }
                    at(grand).0.replace(parent, sibling);
                    at(sibling).0.parent = grand;
                    at(dest).0.replace(out, parent);
                    {
                        let mut p = at(parent);
                        p.0.parent = dest;
                        p.0.left = i;
                        p.0.right = out;
                    }
                    at(i).0.parent = parent;
                    at(out).0.parent = parent;
                }
            }
        });
        // First child stops. The second sees both child boxes complete and
        // propagates their union, releasing the parent before ascending.
        let mut jobs: Vec<_> = slices(&mut leaves, leaf_tasks).collect();
        dispatch(&mut jobs, 1, Some(ctx), |batch| {
            for list in batch {
                for &leaf in list.iter() {
                    let mut id = at(leaf as Index).0.parent;
                    while id != NONE {
                        let mut p = at(id);
                        if !p.1 {
                            p.1 = true;
                            break;
                        }
                        let l = *at(p.0.left).0;
                        let r = *at(p.0.right).0;
                        let mut b = Node {
                            min: l.min,
                            max: l.max,
                            ..Default::default()
                        };
                        b.grow(r.min, r.max);
                        p.0.min = b.min;
                        p.0.max = b.max;
                        id = p.0.parent;
                    }
                }
            }
        });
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
}
