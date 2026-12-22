use super::tree::longest_axis;
use super::{Float, Index, Node, FAR};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

// TinyBVH radix-sorts normalized keys with three stable 11-bit passes.
// After the second pass the low 22 bits are sorted in the source array.
// If the root never splits, that intermediate permutation remains visible.
pub(super) fn radix(keys: &[u32], ids: &mut [Index], temp: &mut [Index]) {
    let mut buckets = [[0usize; 2048]; 3];
    for &k in keys {
        for (pass, hist) in buckets.iter_mut().enumerate() {
            hist[((k >> (pass * 11)) & 2047) as usize] += 1;
        }
    }
    for (pass, hist) in buckets.iter_mut().enumerate() {
        let mut sum = 0;
        for cell in hist.iter_mut() {
            let count = *cell;
            *cell = sum;
            sum += count;
        }
        let (from, to) = if pass == 1 {
            (&*temp, &mut *ids)
        } else {
            (&*ids, &mut *temp)
        };
        for &id in from {
            let bucket = ((keys[id as usize] >> (pass * 11)) & 2047) as usize;
            to[hist[bucket]] = id;
            hist[bucket] += 1;
        }
    }
}

fn sorted(frags: &[Node], root: Node, k: usize, ids: &mut [Index]) -> Vec<Index> {
    let bias = root.min[k] * 2.;
    let extent = (root.max[k] - root.min[k]) * 2.;
    let scale = if extent > 0. {
        u32::MAX as Float / extent
    } else {
        0.
    };
    let keys: Vec<_> = frags
        .iter()
        .map(|n| ((n.min[k] + n.max[k] - bias) * scale).clamp(0., 0xffffff00u32 as Float) as u32)
        .collect();
    let mut order = vec![0; ids.len()];
    radix(&keys, ids, &mut order);
    order
}

pub(super) fn build(
    frags: &mut Vec<Node>,
    root: Node,
    ids: &mut [Index],
    nodes: &mut Vec<Node>,
    force: bool,
    workers: usize,
    costs: crate::SahCosts,
) {
    if ids.len() < 2 {
        return;
    }
    let len = ids.len() as Index;
    let fresh = move |input: &[Node], k| sorted(input, root, k, &mut (0..len).collect::<Vec<_>>());
    // Bonsai can promote far fewer roots than the original build had fragments.
    let mut orders = if workers > 1 && len >= 5000 {
        // Pool jobs own their inputs. Share the allocation for the sort and
        // return it to the caller for the subsequent Bonsai graft.
        let shared = Arc::new(std::mem::take(frags));
        let axis = |k| {
            let input = Arc::clone(&shared);
            move || fresh(&input, k)
        };
        // X uses the original IDs so an unsplit root retains pass two's order.
        let x = || sorted(&shared, root, 0, ids);
        let orders = if workers >= 3 {
            crate::build_pool::join3(x, axis(1), axis(2))
        } else {
            let (x, y) = crate::build_pool::join2(x, axis(1));
            [x, y, fresh(&shared, 2)]
        };
        *frags = Arc::unwrap_or_clone(shared);
        orders
    } else {
        [
            sorted(frags, root, 0, ids),
            fresh(frags, 1),
            fresh(frags, 2),
        ]
    };

    let flags: Vec<_> = (0..ids.len()).map(|_| AtomicBool::new(false)).collect();
    Sweep {
        frags,
        root,
        force,
        // Upstream divides the two f32 fields before widening to Float.
        ratio: if costs.intersection > 0. {
            (costs.traversal / costs.intersection) as Float
        } else {
            0.
        },
        flags: &flags,
    }
    .run(
        nodes,
        0,
        ids,
        orders.each_mut().map(Vec::as_mut_slice),
        workers,
    );
}

struct Sweep<'a> {
    frags: &'a [Node],
    root: Node,
    force: bool,
    ratio: Float,
    // Siblings use disjoint primitive IDs, even when those IDs interleave.
    // Relaxed access lets each worker reuse the same allocation without locks.
    flags: &'a [AtomicBool],
}
impl Sweep<'_> {
    fn run(
        &self,
        nodes: &mut Vec<Node>,
        start: usize,
        ids: &mut [Index],
        mut orders: [&mut [Index]; 3],
        workers: usize,
    ) {
        let Self {
            frags,
            root,
            force,
            flags,
            ratio,
        } = *self;
        let base = nodes[start].left_first as usize;
        let mut right_cost = vec![0.; ids.len()];
        let mut temp = vec![0; ids.len()];
        let mut stack = vec![start];
        while let Some(i) = stack.pop() {
            let node = &mut nodes[i];
            let first = node.left_first as usize;
            let n = node.tri_count as usize;
            let range = first - base..first - base + n;
            node.min = [FAR; 3];
            node.max = [-FAR; 3];
            for &id in &orders[0][range.clone()] {
                let f = frags[id as usize];
                node.grow(f.min, f.max);
            }
            if n < 2 {
                continue;
            }
            let mut best = if force {
                FAR
            } else {
                (n as Float - ratio) * node.surface_area()
            };
            let mut axis = 0;
            let mut cut = 0;
            for (k, order) in orders.iter().enumerate() {
                if node.max[k] - node.min[k] <= (root.max[k] - root.min[k]) * (1e-20f32 as Float) {
                    continue;
                }
                let order = &order[range.clone()];
                let mut right = Node::empty();
                let mut begin = 0;
                for j in (0..n).rev() {
                    let cost = if j + 1 == n {
                        0.
                    } else {
                        (n - j - 1) as Float * right.surface_area()
                    };
                    right_cost[j] = cost;
                    let f = frags[order[j] as usize];
                    right.grow(f.min, f.max);
                    if cost >= best {
                        begin = j;
                        break;
                    }
                }
                let mut left = Node::empty();
                for j in 0..n - 1 {
                    let f = frags[order[j] as usize];
                    left.grow(f.min, f.max);
                    if j < begin {
                        continue;
                    }
                    let cost = (j + 1) as Float * left.surface_area();
                    let total = cost + right_cost[j];
                    if total < best {
                        axis = k;
                        best = total;
                        cut = j + 1
                    } else if cost >= best {
                        break;
                    }
                }
            }
            if cut == 0 {
                if !force {
                    continue;
                }
                axis = longest_axis(*node);
                cut = crate::partition::forced_cut(n, cut);
            }
            for (j, &id) in orders[axis][range.clone()].iter().enumerate() {
                flags[id as usize].store(j >= cut, Ordering::Relaxed);
            }
            for (k, order) in orders.iter_mut().enumerate() {
                if k == axis {
                    continue;
                }
                let span = &mut order[range.clone()];
                let (mut l, mut r) = (0, 0);
                for j in 0..n {
                    let id = span[j];
                    if flags[id as usize].load(Ordering::Relaxed) {
                        temp[r] = id;
                        r += 1
                    } else {
                        span[l] = id;
                        l += 1
                    }
                }
                span[l..].copy_from_slice(&temp[..r]);
            }
            ids[range.clone()].copy_from_slice(&orders[axis][range]);
            let child = nodes.len();
            nodes[i].left_first = child as Index;
            nodes[i].tri_count = 0;
            nodes.extend([
                Node {
                    left_first: first as Index,
                    tri_count: cut as Index,
                    ..Node::empty()
                },
                Node {
                    left_first: (first + cut) as Index,
                    tri_count: (n - cut) as Index,
                    ..Node::empty()
                },
            ]);

            if i == start && workers > 1 && n >= 5000 {
                drop(right_cost);
                drop(temp);
                let (a, b) = ids.split_at_mut(cut);
                let [(ax, bx), (ay, by), (az, bz)] = orders.map(|v| v.split_at_mut(cut));
                // TinyBVH visits the smaller child first, left first on ties.
                let (mut first, mut second) =
                    ((child, a, [ax, ay, az]), (child + 1, b, [bx, by, bz]));
                if cut > n - cut {
                    std::mem::swap(&mut first, &mut second);
                }
                let (w1, w2) = crate::partition::worker_split(workers);
                let (slot, span, other) = second;
                let mut part = vec![nodes[slot]];
                std::thread::scope(|s| {
                    let job = s.spawn(move || {
                        self.run(&mut part, 0, span, other, w2);
                        part
                    });
                    self.run(nodes, first.0, first.1, first.2, w1);
                    super::tree::merge_subtree(nodes, slot, job.join().unwrap());
                });
                return;
            }
            if cut > n - cut {
                stack.extend([child, child + 1])
            } else {
                stack.extend([child + 1, child])
            }
        }
    }
}
