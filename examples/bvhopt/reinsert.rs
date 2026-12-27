//! OptimizeSerial from bvhopt. Both searches run against the tree as it
//! stands at that point in the move, including the first insertion.
use super::{
    treelets::{next, random, temperature},
    Stage,
};
use tinybvh_rust::{math::*, Node, VerboseNode, FAR};
#[path = "queue.rs"]
mod queue;

#[derive(Default)]
pub struct Stats {
    pub accepted: u32,
    pub annealed: u32,
    pub uphill: f32,
    pub repairs: u32,
}

#[derive(Clone, Copy, Default)]
struct Task {
    cost: f32,
    id: u32,
}

// Partial quicksort. The pivots and equal-key order determine which
// nodes are tried, even when they have exactly the same bounds.
fn rank(rows: &mut [Task], limit: usize) {
    let mut stack = vec![(0usize, rows.len() - 1)];
    while let Some((first, mut last)) = stack.pop() {
        while first < last {
            let mid = first + (last - first) / 2;
            for (a, b) in [(mid, first), (last, first), (last, mid)] {
                if rows[a].cost > rows[b].cost {
                    rows.swap(a, b);
                }
            }
            rows.swap(mid, first);
            let mut pivot = first;
            for j in first + 1..=last {
                if rows[j].cost > rows[first].cost {
                    pivot += 1;
                    rows.swap(j, pivot);
                }
            }
            rows.swap(pivot, first);
            if pivot + 1 < limit && stack.len() < 128 {
                stack.push((pivot + 1, last));
            }
            if pivot == 0 {
                break;
            }
            last = pivot - 1;
        }
    }
}

fn position(nodes: &[VerboseNode], id: u32) -> u32 {
    let leaf = nodes[id as usize];
    let area = leaf.surface_area();
    let mut best = FAR;
    let mut winner = 0;
    let mut heap = [Task::default(); 128];
    let mut len = 1;
    while len != 0 {
        let task = heap[0];
        len -= 1;
        heap[0] = heap[len];
        let mut i = 0;
        while i < len {
            let (l, r) = queue::children(i);
            let mut small = i;
            if l < len && heap[l].cost < heap[small].cost {
                small = l;
            }
            if r < len && heap[r].cost < heap[small].cost {
                small = r;
            }
            if small == i {
                break;
            }
            heap.swap(i, small);
            i = small;
        }
        if task.cost + area >= best {
            break;
        }
        let n = nodes[task.id as usize];
        let union = Node {
            min: min_components(leaf.min, n.min),
            max: max_components(leaf.max, n.max),
            ..Default::default()
        };
        let total = task.cost + union.surface_area();
        if total < best && task.id != 0 {
            best = total;
            winner = task.id;
        }
        let cost = total - n.surface_area();
        if cost + area >= best || n.is_leaf() || !queue::room(len) {
            continue;
        }
        for id in [n.left, n.right] {
            let mut i = len;
            heap[i] = Task { cost, id };
            len += 1;
            while i > 0 {
                let p = queue::parent(i);
                if heap[p].cost <= heap[i].cost {
                    break;
                }
                heap.swap(p, i);
                i = p;
            }
        }
    }
    winner
}

// Snapshot edits in execution order, including repeated touches of a
// shared ancestor. Reverse replay restores links and signed-zero bounds.
#[derive(Default)]
struct Journal {
    edits: Vec<(usize, VerboseNode)>,
    boxes: usize,
}
impl Journal {
    fn save(&mut self, nodes: &[VerboseNode], i: u32) {
        self.edits.push((i as usize, nodes[i as usize]));
    }
    fn replace(&mut self, nodes: &mut [VerboseNode], parent: u32, old: u32, new: u32) {
        self.save(nodes, parent);
        let p = &mut nodes[parent as usize];
        if p.left == old {
            p.left = new;
        } else {
            debug_assert_eq!(p.right, old);
            p.right = new;
        }
    }
    fn attach(&mut self, nodes: &mut [VerboseNode], id: u32, target: u32, child: u32) {
        let parent = nodes[target as usize].parent;
        self.replace(nodes, parent, target, id);
        for i in [id, target, child] {
            self.save(nodes, i);
        }
        let n = &mut nodes[id as usize];
        n.left = target;
        n.right = child;
        n.parent = parent;
        nodes[target as usize].parent = id;
        nodes[child as usize].parent = id;
    }
    fn refit(&mut self, nodes: &mut [VerboseNode], start: u32) -> f64 {
        let mut id = start;
        let mut delta = 0.;
        loop {
            let n = nodes[id as usize];
            if !n.is_leaf() {
                let (l, r) = (nodes[n.left as usize], nodes[n.right as usize]);
                let lo = min_components(l.min, r.min);
                let hi = max_components(l.max, r.max);
                if id != start && lo == n.min && hi == n.max {
                    break;
                }
                if self.boxes == 4096 {
                    return FAR as f64;
                }
                self.boxes += 1;
                self.save(nodes, id);
                let dst = &mut nodes[id as usize];
                dst.min = lo;
                dst.max = hi;
                delta += dst.surface_area() as f64 - n.surface_area() as f64;
            }
            if id == 0 {
                break;
            }
            id = n.parent;
        }
        delta
    }
    fn attempt(&mut self, nodes: &mut [VerboseNode], id: u32) -> Option<(u32, u32, f64)> {
        self.edits.clear();
        self.boxes = 0;
        let n = nodes[id as usize];
        if n.is_leaf() || n.parent == 0 || n.parent == u32::MAX {
            return None;
        }
        let p = nodes[n.parent as usize];
        let sibling = if p.left == id { p.right } else { p.left };
        self.replace(nodes, p.parent, n.parent, sibling);
        self.save(nodes, sibling);
        nodes[sibling as usize].parent = p.parent;
        let mut delta = self.refit(nodes, sibling);
        let a = position(nodes, n.left);
        if a == 0 {
            return None;
        }
        self.attach(nodes, id, a, n.left);
        delta += self.refit(nodes, id);
        let b = position(nodes, n.right);
        if b == 0 {
            return None;
        }
        self.attach(nodes, n.parent, b, n.right);
        delta += self.refit(nodes, n.parent);
        Some((a, b, delta))
    }
    fn rollback(&mut self, nodes: &mut [VerboseNode]) {
        while let Some((i, n)) = self.edits.pop() {
            nodes[i] = n;
        }
    }
}

impl Stage {
    pub fn reinsert(
        &mut self,
        iterations: u32,
        extreme: bool,
        stochastic: bool,
        mut seed: u32,
        start: f32,
        mut trace: impl FnMut(u32, u32, u32, f64, u32),
    ) -> Stats {
        let mut stats = Stats::default();
        let nodes = &mut self.nodes;
        if iterations == 0 || nodes.len() < 6 || nodes[0].is_leaf() {
            return stats;
        }
        let mut rows = Vec::with_capacity(nodes.len() / 2);
        let mut journal = Journal::default();
        let threshold = -1e-7f64 * nodes[0].surface_area() as f64;
        let mut annealed = 0f32;
        for i in 0..iterations {
            let t = temperature(start, i as usize, iterations as usize);
            rows.clear();
            for (j, n) in nodes.iter().enumerate().skip(2) {
                if n.is_leaf() || n.parent == 0 {
                    continue;
                }
                let a = n.surface_area();
                let l = nodes[n.left as usize].surface_area();
                let r = nodes[n.right as usize].surface_area();
                let m_min = a / max(1e-10, min(l, r));
                let m_sum = a / max(1e-10, 0.5 * (l + r));
                rows.push(Task {
                    id: j as u32,
                    cost: a * m_sum * m_min,
                });
            }
            if rows.is_empty() {
                break;
            }
            let portion = if stochastic {
                0.5
            } else if extreme {
                0.01 + 0.6 * i as f32 / iterations as f32
            } else {
                0.01
            };
            let limit = ((portion * rows.len() as f32) as usize).clamp(1, rows.len());
            let step = ((portion / 0.02) as usize).max(1);
            rank(&mut rows, limit);
            let mut j = if stochastic {
                (limit as f32 * max(0., random(&mut seed) * 1.2 - 0.3)) as usize
            } else {
                0
            };
            let before = stats.accepted;
            while j < limit {
                let id = rows[j].id;
                let mut action = 0;
                if let Some((a, b, delta)) = journal.attempt(nodes, id) {
                    if delta < threshold {
                        action = 1;
                    } else if t > 0.
                        && delta < 20. * t as f64
                        && random(&mut seed) < (-(delta as f32) / t).exp()
                    {
                        action = 2;
                        annealed += 1.;
                        stats.uphill += delta as f32;
                    }
                    trace(id, a, b, delta, action);
                }
                if action == 0 {
                    journal.rollback(nodes);
                } else {
                    stats.accepted += 1;
                }
                j += if stochastic {
                    (next(&mut seed) as usize & 63) + 1
                } else {
                    step
                };
            }
            if before == stats.accepted && !stochastic && !extreme {
                break;
            }
        }
        stats.annealed = annealed as u32;
        stats.repairs = self.enforce(true);
        self.recompute(false);
        stats
    }
}
