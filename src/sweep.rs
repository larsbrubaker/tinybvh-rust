use super::tree::longest_axis;
use super::{Float, Index, Node, Vec3, FAR};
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

// GatherSweepBounds keeps each axis in sweep order. Store its ID with
// the bounds so a stable partition cannot separate them.
#[derive(Clone, Copy, Default)]
pub(crate) struct Entry {
    min: Vec3,
    max: Vec3,
    id: Index,
}

fn sort_ids(frags: &[Node], root: Node, k: usize, ids: &mut [Index]) -> Vec<Index> {
    let mut order = vec![0; ids.len()];
    sort_into(frags, root, k, ids, &mut order);
    order
}

fn sort_into(frags: &[Node], root: Node, k: usize, ids: &mut [Index], order: &mut [Index]) {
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
    radix(&keys, ids, order);
}

fn sorted(frags: &[Node], root: Node, k: usize, ids: &mut [Index]) -> Vec<Entry> {
    gather(frags, sort_ids(frags, root, k, ids))
}

fn gather(frags: &[Node], order: Vec<Index>) -> Vec<Entry> {
    order
        .into_iter()
        .map(|id| {
            let Node { min, max, .. } = frags[id as usize];
            Entry { min, max, id }
        })
        .collect()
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
        Scratch {
            costs: &mut vec![0.; len as usize],
            entries: &mut vec![Entry::default(); len as usize],
        },
        workers,
    );
}

// Both passes are finished before descending, so children can reuse
// disjoint parts of the same workspace without synchronization.
struct Scratch<'a> {
    costs: &'a mut [Float],
    entries: &'a mut [Entry],
}

impl Scratch<'_> {
    fn split(self, cut: usize) -> (Self, Self) {
        let (ac, bc) = self.costs.split_at_mut(cut);
        let (ae, be) = self.entries.split_at_mut(cut);
        (
            Self {
                costs: ac,
                entries: ae,
            },
            Self {
                costs: bc,
                entries: be,
            },
        )
    }
}

struct Sweep<'a> {
    root: Node,
    force: bool,
    ratio: Float,
    // Siblings use disjoint primitive IDs, even when those IDs interleave.
    // Relaxed access lets each worker reuse the same allocation without locks.
    flags: &'a [AtomicBool],
}
impl Sweep<'_> {
    #[inline]
    fn split(
        &self,
        node: &mut Node,
        range: std::ops::Range<usize>,
        ids: &mut [Index],
        orders: &mut [&mut [Entry]; 3],
        scratch: &mut Scratch<'_>,
    ) -> Option<[Node; 2]> {
        let Self {
            root,
            force,
            flags,
            ratio,
        } = *self;
        let n = range.len();
        let first = node.left_first as usize;
        let mut bounds = Node::empty();
        for f in &orders[0][range.clone()] {
            bounds.grow(f.min, f.max);
        }
        node.min = bounds.min;
        node.max = bounds.max;
        if n < 2 {
            return None;
        }
        let mut best = if force {
            FAR
        } else {
            (n as Float - ratio) * node.surface_area()
        };
        // A pair has only one possible cut. Every usable axis prices
        // the same two singleton areas, possibly in reverse order. Strict
        // comparisons retain the first such axis on a tie.
        if n == 2 {
            let start = range.start;
            let mut chosen = None;
            if best > 0. {
                for (k, order) in orders.iter().enumerate() {
                    if node.max[k] - node.min[k]
                        <= (root.max[k] - root.min[k]) * (1e-20f32 as Float)
                    {
                        continue;
                    }
                    let mut left = Node::empty();
                    let mut right = Node::empty();
                    let a = order[start];
                    let b = order[start + 1];
                    left.grow(a.min, a.max);
                    right.grow(b.min, b.max);
                    if left.surface_area() + right.surface_area() < best {
                        chosen = Some(k);
                    }
                    break;
                }
            }
            let axis = match chosen {
                Some(k) => k,
                None if force => longest_axis(*node),
                None => return None,
            };
            let mut children = [Node::empty(); 2];
            for (j, child) in children.iter_mut().enumerate() {
                let f = orders[axis][start + j];
                ids[start + j] = f.id;
                // Scheduled workers revisit leaves using only the X order.
                orders[0][start + j] = f;
                child.grow(f.min, f.max);
                child.left_first = (first + j) as Index;
                child.tri_count = 1;
            }
            return Some(children);
        }
        let mut axis = 0;
        let mut cut = 0;
        for (k, order) in orders.iter().enumerate() {
            // The reference checks the empty suffix (zero cost) first.
            // Once it reaches the threshold, no axis can improve it.
            if 0. >= best {
                break;
            }
            if node.max[k] - node.min[k] <= (root.max[k] - root.min[k]) * (1e-20f32 as Float) {
                continue;
            }
            let order = &order[range.clone()];
            let mut right = Node::empty();
            // The last slot has no right-hand primitives and is never
            // a candidate. Seed the suffix before pricing the first cut.
            let (last, candidates) = order.split_last().unwrap();
            right.grow(last.min, last.max);
            let costs = &mut scratch.costs[..n - 1];
            let mut begin = 0;
            for (i, (f, slot)) in candidates.iter().zip(costs.iter_mut()).rev().enumerate() {
                let cost = (i + 1) as Float * right.surface_area();
                *slot = cost;
                if cost >= best {
                    begin = n - i - 2;
                    break;
                }
                right.grow(f.min, f.max);
            }
            let mut left = Node::empty();
            for f in &order[..begin] {
                left.grow(f.min, f.max);
            }
            for (j, (f, &sar)) in candidates.iter().zip(costs.iter()).enumerate().skip(begin) {
                left.grow(f.min, f.max);
                let cost = (j + 1) as Float * left.surface_area();
                let total = cost + sar;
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
                return None;
            }
            axis = longest_axis(*node);
            cut = crate::partition::forced_cut(n, cut);
        }
        for (j, (id, f)) in ids[range.clone()]
            .iter_mut()
            .zip(&orders[axis][range.clone()])
            .enumerate()
        {
            *id = f.id;
            flags[f.id as usize].store(j >= cut, Ordering::Relaxed);
        }
        for (k, order) in orders.iter_mut().enumerate() {
            if k == axis {
                continue;
            }
            let span = &mut order[range.clone()];
            crate::sweep_partition::partition(span, scratch.entries, cut, |f| {
                flags[f.id as usize].load(Ordering::Relaxed)
            })
            .expect("inconsistent full sweep split");
        }
        Some([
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
        ])
    }
    fn run(
        &self,
        nodes: &mut Vec<Node>,
        start: usize,
        ids: &mut [Index],
        mut orders: [&mut [Entry]; 3],
        mut scratch: Scratch<'_>,
        workers: usize,
    ) {
        let base = nodes[start].left_first as usize;
        let mut stack = Vec::with_capacity(32);
        stack.push(start);
        while let Some(i) = stack.pop() {
            let node = &mut nodes[i];
            let first = node.left_first as usize;
            let n = node.tri_count as usize;
            let range = first - base..first - base + n;
            let Some(children) = self.split(node, range, ids, &mut orders, &mut scratch) else {
                continue;
            };
            let cut = children[0].tri_count as usize;
            let child = nodes.len();
            nodes[i].left_first = child as Index;
            nodes[i].tri_count = 0;
            nodes.extend(children);
            if n == 2 {
                continue;
            }
            if i == start && workers > 1 && n >= 5000 {
                let (left, right) = scratch.split(cut);
                let (a, b) = ids.split_at_mut(cut);
                let [(ax, bx), (ay, by), (az, bz)] = orders.map(|v| v.split_at_mut(cut));
                // TinyBVH visits the smaller child first, left first on ties.
                let (mut first, mut second) = (
                    (child, a, [ax, ay, az], left),
                    (child + 1, b, [bx, by, bz], right),
                );
                if cut > n - cut {
                    std::mem::swap(&mut first, &mut second);
                }
                // The smaller range runs first to preserve physical order.
                // Round its proportional share down before reserving one worker per side.
                let share = ((workers as u128 * first.1.len() as u128) / n as u128) as usize;
                let (w1, w2) = crate::partition::split_budget(workers, share);
                let (slot, span, other, workspace) = second;
                let mut part = Vec::with_capacity(2 * span.len());
                part.push(nodes[slot]);
                std::thread::scope(|s| {
                    let job = s.spawn(move || {
                        self.run(&mut part, 0, span, other, workspace, w2);
                        part
                    });
                    self.run(nodes, first.0, first.1, first.2, first.3, w1);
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

// Each submitted subtree owns the three sorted spans. Sibling jobs share
// flag storage but never address the same primitive after partitioning.
struct OwnedSweep {
    root: Node,
    force: bool,
    ratio: Float,
    flags: Arc<Vec<AtomicBool>>,
    returned: Option<workspace::Returned>,
    ids: Vec<Index>,
    orders: [Vec<Entry>; 3],
    costs: Vec<Float>,
    entries: Vec<Entry>,
}

impl super::scheduled::Work for OwnedSweep {
    const SMALL_FIRST: bool = true;

    fn split(
        &mut self,
        node: &mut Node,
        range: std::ops::Range<usize>,
        _: u32,
    ) -> Option<[Node; 2]> {
        if self.costs.len() < range.len() {
            self.costs.resize(range.len(), 0.);
            self.entries.resize(range.len(), Entry::default());
        }
        Sweep {
            root: self.root,
            force: self.force,
            ratio: self.ratio,
            flags: &self.flags,
        }
        .split(
            node,
            range,
            &mut self.ids,
            &mut self.orders.each_mut().map(Vec::as_mut_slice),
            &mut Scratch {
                costs: &mut self.costs,
                entries: &mut self.entries,
            },
        )
    }

    fn split_off(&mut self, cut: usize) -> Self {
        Self {
            root: self.root,
            force: self.force,
            ratio: self.ratio,
            flags: self.flags.clone(),
            returned: None,
            ids: self.ids.split_off(cut),
            orders: self.orders.each_mut().map(|order| order.split_off(cut)),
            costs: Vec::new(),
            entries: Vec::new(),
        }
    }

    fn into_ids(mut self) -> Vec<Index> {
        if let Some(returned) = self.returned.take() {
            let ids = std::mem::take(&mut self.ids);
            *returned.lock().unwrap() = Some(self);
            return ids;
        }
        self.ids
    }
}

pub(super) fn scheduled(
    root: Node,
    frags: Vec<Node>,
    force: bool,
    costs: crate::SahCosts,
    ctx: crate::BvhContext<'static>,
) -> (Vec<Node>, Vec<Index>) {
    // The two distinct loops are observable through parallel_for.
    let mut axes = [0, 1, 2].map(|k| {
        (
            k,
            (0..root.tri_count).collect::<Vec<_>>(),
            Vec::new(),
            Vec::new(),
        )
    });
    crate::context::dispatch(&mut axes, 1, Some(&ctx), |jobs| {
        for (k, ids, order, _) in jobs {
            *order = sort_ids(&frags, root, *k, ids);
            if *k != 0 {
                *ids = Vec::new();
            }
        }
    });
    crate::context::dispatch(&mut axes, 1, Some(&ctx), |jobs| {
        for (_, _, order, entries) in jobs {
            *entries = gather(&frags, std::mem::take(order));
        }
    });
    drop(frags);
    let ids = std::mem::take(&mut axes[0].1);
    let work = OwnedSweep {
        root,
        force,
        ratio: if costs.intersection > 0. {
            (costs.traversal / costs.intersection) as Float
        } else {
            0.
        },
        flags: Arc::new((0..ids.len()).map(|_| AtomicBool::new(false)).collect()),
        returned: None,
        ids,
        orders: axes.map(|(_, _, _, entries)| entries),
        costs: Vec::new(),
        entries: Vec::new(),
    };
    super::scheduled::run(root, work, ctx)
}

#[path = "sweep_workspace.rs"]
mod workspace;
pub(super) use workspace::Workspace;
