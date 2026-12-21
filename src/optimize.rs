// Sparse insertion-based optimization, Meister & Bittner (2018).
use super::{Bvh, Float, Index, Node, VerboseBvh, VerboseNode};

const NONE: Index = Index::MAX;

impl VerboseNode {
    fn other(&self, i: Index) -> Index {
        if self.left == i {
            self.right
        } else {
            self.left
        }
    }
    fn replace(&mut self, old: Index, new: Index) {
        if self.left == old {
            self.left = new;
        } else {
            debug_assert_eq!(self.right, old);
            self.right = new;
        }
    }
    fn merged_area(&self, min: super::Vec3, max: super::Vec3) -> Float {
        let mut n = Node {
            min: self.min,
            max: self.max,
            ..Node::default()
        };
        n.grow(min, max);
        n.surface_area()
    }
}

// Ascend via successive pivots and descend through each sibling subtree,
// accumulating the cost of growing the path to include the input.
fn search(nodes: &[VerboseNode], i: Index, min_gain: Float) -> (Float, Index) {
    let at = |j: Index| &nodes[j as usize];
    let input = at(i);
    let parent = input.parent;
    if i == 0 || parent == NONE || parent == 0 {
        return (0., 0);
    }
    let area = at(parent).surface_area();
    let bound = area - input.surface_area();
    let mut pivot_bounds = Node::empty();
    let mut pivot = parent;
    let mut out = at(parent).other(i);
    let mut best = min_gain;
    let mut target = 0;
    let mut down = true;
    let mut delta = 0.;
    loop {
        let o = at(out);
        let merged = input.merged_area(o.min, o.max);
        let change = o.surface_area() - merged;
        if down {
            let total = delta + (area - merged);
            if total > best {
                best = total;
                target = out;
            }
            delta += change;
            if delta + bound <= best || o.is_leaf() {
                down = false;
            } else {
                out = o.left;
                continue;
            }
        }
        delta -= change;
        if o.parent == pivot {
            pivot_bounds.grow(o.min, o.max);
            if pivot != parent {
                if pivot != 0 {
                    let total =
                        delta + (area - input.merged_area(pivot_bounds.min, pivot_bounds.max));
                    if total > best {
                        best = total;
                        target = pivot;
                    }
                }
                delta += at(pivot).surface_area() - pivot_bounds.surface_area();
            }
            if pivot == 0 {
                break;
            }
            let up = at(pivot).parent;
            if up == NONE {
                break;
            }
            out = at(up).other(pivot);
            pivot = up;
            down = true;
        } else {
            let p = at(o.parent);
            if p.left == out {
                out = p.right;
                down = true;
            } else {
                out = o.parent;
            }
        }
    }
    if target == 0 {
        (0., 0)
    } else {
        (best, target)
    }
}

fn touched(nodes: &[VerboseNode], i: Index, out: Index) -> Option<[Index; 6]> {
    let at = |j: Index| &nodes[j as usize];
    let parent = at(i).parent;
    if i == 0 || out == 0 || i == out || parent == NONE || parent == 0 {
        return None;
    }
    let grand = at(parent).parent;
    let sibling = at(parent).other(i);
    let dest = at(out).parent;
    if grand == NONE || dest == NONE || out == parent || out == sibling || dest == parent {
        return None;
    }
    let mut w = out;
    while w != NONE {
        if w == i {
            return None;
        }
        w = at(w).parent;
    }
    Some([i, sibling, parent, grand, out, dest])
}

fn reinsert(nodes: &mut [VerboseNode], [i, sibling, parent, grand, out, dest]: [Index; 6]) {
    nodes[grand as usize].replace(parent, sibling);
    nodes[sibling as usize].parent = grand;
    nodes[dest as usize].replace(out, parent);
    let p = &mut nodes[parent as usize];
    p.parent = dest;
    p.left = i;
    p.right = out;
    nodes[i as usize].parent = parent;
    nodes[out as usize].parent = parent;
}

// Follow moving ancestors of the destinations. Each cycle loses its
// lowest-gain move, then all jumps are recomputed on the reduced set.
fn remove_cycles(
    nodes: &[VerboseNode],
    moves: &[(Float, Index)],
    winners: &[usize],
    state: &mut [u8],
    jump: &mut [Index],
) {
    loop {
        for &i in winners {
            if state[i] == 0 {
                continue;
            }
            state[i] = 1;
            let mut w = nodes[moves[i].1 as usize].parent;
            while w != NONE && state[w as usize] == 0 {
                w = nodes[w as usize].parent;
            }
            jump[i] = w;
        }
        let mut dropped = false;
        for &i in winners {
            if state[i] != 1 {
                continue;
            }
            let mut x = i as Index;
            while x != NONE && state[x as usize] == 1 {
                state[x as usize] = 2;
                x = jump[x as usize];
            }
            let mut loser = NONE;
            if x != NONE && state[x as usize] == 2 {
                loser = x;
                let mut y = jump[x as usize];
                while y != x {
                    if moves[y as usize].0 < moves[loser as usize].0 {
                        loser = y;
                    }
                    y = jump[y as usize];
                }
            }
            let mut y = i as Index;
            while y != NONE && state[y as usize] == 2 {
                state[y as usize] = 3;
                y = jump[y as usize];
            }
            if loser != NONE {
                state[loser as usize] = 0;
                dropped = true;
            }
        }
        if !dropped {
            return;
        }
    }
}

impl VerboseBvh<'_> {
    pub fn optimize(&mut self, iterations: u32, mu: u32, epsilon: Float) {
        self.optimize_with_threads(iterations, mu, epsilon, 0);
    }
    pub fn optimize_with_threads(
        &mut self,
        iterations: u32,
        mu: u32,
        epsilon: Float,
        threads: usize,
    ) {
        // Optimize runs Compact only after its early returns. An already
        // compact pool skips relocation here but must still clear the flag.
        if iterations != 0 && self.nodes.len() >= 6 && !self.nodes[0].is_leaf() {
            self.holes = false;
        }
        Self::optimize_nodes(
            &mut self.nodes,
            self.costs,
            iterations,
            mu,
            epsilon,
            threads,
        );
    }
    // Reinsertion works on topology and bounds alone. The AABB builder
    // never has triangle vertices, even during optimization.
    fn optimize_nodes(
        pool: &mut Vec<VerboseNode>,
        costs: crate::SahCosts,
        iterations: u32,
        mut mu: u32,
        epsilon: Float,
        threads: usize,
    ) {
        if iterations == 0 || pool.len() < 6 || pool[0].is_leaf() {
            return;
        }
        // Most binary builders already allocate pairs in compact order.
        let mut next = 2;
        let mut pending = vec![0usize];
        while let Some(i) = pending.pop() {
            let a = &pool[i];
            if a.is_leaf() {
                continue;
            }
            if a.left as usize != next || a.right as usize != next + 1 {
                break;
            }
            pending.extend([next + 1, next]);
            next += 2;
        }
        if next != pool.len() {
            Self::compact_nodes(pool);
        }
        pool[1] = VerboseNode {
            parent: NONE,
            ..Default::default()
        };
        let n = pool.len();
        assert!(n <= u32::MAX as usize);
        let available = crate::parallel::workers(threads);
        let slices = if available == 1 {
            1
        } else {
            (n / 8192).clamp(1, 256)
        };
        let workers = available.min(slices);
        let mut partial = vec![0f64; slices];
        let boundary = |k: usize| ((n as u64 * k as u64) / slices as u64) as usize;
        let root = pool[0].surface_area();
        let min_gain = 1e-6 * root;
        mu = mu.max(1);
        let mut prev = 0.;
        let mut moves = vec![(0., 0); n];
        let mut claims = vec![0u64; n];
        let mut state = vec![0u8; n];
        let mut jump = vec![NONE; n];
        let mut candidates = Vec::new();
        let mut winners = Vec::new();
        let mut dirty = vec![true; n];
        let mut order = Vec::with_capacity(n / 2);
        for iter in 0..iterations {
            let nodes = pool.as_slice();
            let step = mu as usize;
            let first = (iter % mu) as usize;
            // Match SliceStart for the convergence sum regardless of how
            // many native workers execute the fixed slices.
            let find = |begin: usize, chunk: &mut [(Float, Index)], parts: &mut [f64]| {
                for (k, total) in parts.iter_mut().enumerate() {
                    let base = boundary(begin + k);
                    let end = boundary(begin + k + 1);
                    let mut sum = 0f64;
                    for a in &nodes[base..end] {
                        let weight = if a.is_leaf() {
                            costs.intersection as Float * a.tri_count as Float
                        } else {
                            costs.traversal as Float
                        };
                        sum += weight as f64 * a.surface_area() as f64;
                    }
                    *total = sum;
                }
                let base = boundary(begin);
                let start = if base % step <= first {
                    first - base % step
                } else {
                    step - (base % step - first)
                };
                for j in (start..chunk.len()).step_by(step) {
                    chunk[j] = search(nodes, (base + j) as Index, min_gain);
                }
            };
            if workers == 1 {
                find(0, &mut moves, &mut partial);
            } else {
                std::thread::scope(|scope| {
                    let mut rest = moves.as_mut_slice();
                    let mut start = 0;
                    let mut parts = partial.as_mut_slice();
                    for k in 1..workers {
                        let next = k * slices / workers;
                        let (input, tail) = rest.split_at_mut(boundary(next) - boundary(start));
                        let (sums, more) = parts.split_at_mut(next - start);
                        scope.spawn(move || find(start, input, sums));
                        rest = tail;
                        parts = more;
                        start = next;
                    }
                    find(start, rest, parts);
                });
            }
            let sum = partial.iter().fold(0., |total, &v| total + v);
            // The upstream atomic max is order independent. Reduce the claims
            // after parallel search, including claims from eventual losers.
            claims.fill(0);
            state.fill(0);
            candidates.clear();
            winners.clear();
            for i in (first..n).step_by(step) {
                let (gain, out) = moves[i];
                if gain <= 0. {
                    continue;
                }
                if let Some(ids) = touched(nodes, i as Index, out) {
                    #[allow(
                        clippy::unnecessary_cast,
                        reason = "The reference uses single-precision claims at both widths"
                    )]
                    let claim = crate::partition::move_claim((gain as f32).to_bits(), i as u32);
                    for k in ids {
                        claims[k as usize] = claims[k as usize].max(claim);
                    }
                    candidates.push(ids);
                }
            }
            for ids in &candidates {
                let i = ids[0] as usize;
                if ids.iter().all(|&j| claims[j as usize] as u32 == i as u32) {
                    state[i] = 1;
                    winners.push(i);
                }
            }
            remove_cycles(nodes, &moves, &winners, &mut state, &mut jump);
            for &ids in &candidates {
                if state[ids[0] as usize] != 0 {
                    reinsert(pool, ids);
                }
            }
            // Every modified child list belongs to either the recycled
            // parent, its old parent, or its new parent. Mark both paths
            // after all moves. First pass also covers previously loose boxes.
            if iter != 0 {
                for ids in &candidates {
                    if state[ids[0] as usize] == 0 {
                        continue;
                    }
                    for mut j in [ids[2], ids[3]] {
                        while j != NONE && !dirty[j as usize] {
                            dirty[j as usize] = true;
                            j = pool[j as usize].parent;
                        }
                    }
                }
            }
            pending.clear();
            order.clear();
            if dirty[0] {
                pending.push(0);
            }
            while let Some(i) = pending.pop() {
                let a = &pool[i];
                if a.is_leaf() {
                    continue;
                }
                order.push(i);
                for j in [a.left as usize, a.right as usize] {
                    if dirty[j] && !pool[j].is_leaf() {
                        pending.push(j);
                    }
                }
            }
            for &i in order.iter().rev() {
                dirty[i] = false;
                let a = &pool[i];
                let l = &pool[a.left as usize];
                let r = &pool[a.right as usize];
                let mut b = Node {
                    min: l.min,
                    max: l.max,
                    ..Node::default()
                };
                b.grow(r.min, r.max);
                pool[i].min = b.min;
                pool[i].max = b.max;
            }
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
}
impl Bvh<'_> {
    pub fn optimize(&mut self, iterations: u32, mu: u32, epsilon: Float) {
        self.optimize_with_threads(iterations, mu, epsilon, 0);
    }
    pub fn optimize_with_threads(
        &mut self,
        iterations: u32,
        mu: u32,
        epsilon: Float,
        threads: usize,
    ) {
        let mut tree = VerboseBvh::from_bvh(self);
        tree.optimize_with_threads(iterations, mu, epsilon, threads);
        tree.sort_indices();
        // CopyBasePropertiesFrom resets the leaf hint during conversion,
        // but configuration belongs to the destination.
        let settings = self.saved_settings.take();
        *self = tree.to_bvh();
        self.saved_settings = settings;
    }
}

impl VerboseBvh<'_> {
    pub(in super::super) fn optimize_bounds(
        source: &[Node],
        indices: &mut [Index],
        costs: crate::SahCosts,
        iterations: u32,
        mu: u32,
        epsilon: Float,
        threads: usize,
    ) -> Vec<Node> {
        let mut pool = Self::expand(source);
        Self::optimize_nodes(&mut pool, costs, iterations, mu, epsilon, threads);
        Self::sort_leaf_indices(&mut pool, indices);
        Self::collapse(&pool)
    }
}
