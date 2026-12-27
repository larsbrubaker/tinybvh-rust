//! OptExTreeletSweep. Keep the current sweep's preorder fixed, then
//! recompute bounds and costs in the new order for the next pass.
use super::Stage;
use tinybvh_rust::{math::*, Vec3, FAR};

#[derive(Clone, Copy, Default)]
struct Group {
    lo: Vec3,
    hi: Vec3,
    own: f32,
    cost: f32,
    height: u32,
}
impl Group {
    fn union(self, b: Self) -> Self {
        Self {
            lo: min_components(self.lo, b.lo),
            hi: max_components(self.hi, b.hi),
            own: self.own + b.own,
            cost: self.cost + b.cost,
            height: 1 + self.height.max(b.height),
        }
    }
}
pub(super) fn accept(proposed: f32, current: f32, t: f32, mut seed: u32) -> bool {
    if t <= 0. || t.is_nan() {
        return proposed < current - 1e-6 * min(proposed.abs(), current.abs());
    }
    if proposed < current {
        return true;
    }
    let delta = proposed - current;
    if delta.is_nan() || delta >= 20. * t {
        return false;
    }
    random(&mut seed) < (-delta / t).exp()
}
pub(super) fn next(state: &mut u32) -> u32 {
    let mut seed = *state;
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    *state = seed;
    seed
}
pub(super) fn random(seed: &mut u32) -> f32 {
    next(seed) as f32 * 2.328_306_4e-10
}
pub(super) fn temperature(start: f32, done: usize, total: usize) -> f32 {
    let cold = total - total / 3;
    if start > 0. && done < cold {
        start * (-3. * done as f32 / cold as f32).exp()
    } else {
        0.
    }
}
impl Stage {
    pub fn sweep(
        &mut self,
        tiny: usize,
        large: usize,
        agglom: usize,
        start: f32,
        seed: u32,
    ) -> [usize; 2] {
        let tiny = tiny.clamp(3, 12);
        let large = large.clamp(tiny, 12);
        let agglom = agglom.min(48);
        let threshold = (self.info[0].refs / 64).max(1);
        let mut wins = [0; 2];
        let mut groups = vec![Group::default(); 1 << large];
        let mut parts = vec![0usize; 1 << large];
        for j in (0..self.order.len()).rev() {
            let i = self.order[j] as usize;
            let t = temperature(start, self.order.len() - 1 - j, self.order.len());
            let size = if self.info[i].refs >= threshold {
                large
            } else {
                tiny
            };
            let salt = seed.wrapping_add((i as u32).wrapping_mul(2654435761));
            if self.exact(i, size, t, salt.wrapping_add(7), &mut groups, &mut parts) {
                wins[0] += 1;
            }
            if agglom > large
                && self.info[i].refs as usize >= agglom * 4
                && self.cluster(i, agglom, t, salt.wrapping_add(13))
            {
                wins[1] += 1;
            }
        }
        self.recompute(true);
        wins
    }
    fn frontier(&self, i: usize, size: usize) -> (Vec<usize>, Vec<usize>) {
        let root = self.nodes[i];
        let mut slots = Vec::with_capacity(size - 1);
        slots.push(i);
        let mut leaves = Vec::with_capacity(size);
        leaves.extend([root.left as usize, root.right as usize]);
        while leaves.len() < size {
            let mut best = None;
            let mut area = 0.;
            for (j, &id) in leaves.iter().enumerate() {
                let n = self.nodes[id];
                if n.is_leaf() {
                    continue;
                }
                let a = n.surface_area();
                if best.is_none() || a > area {
                    area = a;
                    best = Some(j);
                }
            }
            let Some(j) = best else { break };
            let id = leaves[j];
            slots.push(id);
            leaves[j] = self.nodes[id].left as usize;
            leaves.push(self.nodes[id].right as usize);
        }
        (leaves, slots)
    }
    fn group(&self, i: usize) -> Group {
        let n = self.nodes[i];
        let m = self.info[i];
        Group {
            lo: n.min,
            hi: n.max,
            own: m.own,
            cost: m.cost,
            height: m.height,
        }
    }
    fn allowed(&self, i: usize, g: Group, t: f32, seed: u32) -> bool {
        let m = self.info[i];
        (m.depth + g.height <= self.options.max_depth || g.height <= m.height)
            && accept(g.cost, m.cost, t, seed)
    }
    fn write(&mut self, slot: usize, left: usize, right: usize, g: Group) {
        let n = &mut self.nodes[slot];
        n.min = g.lo;
        n.max = g.hi;
        n.left = left as u32;
        n.right = right as u32;
        n.first_tri = 0;
        n.tri_count = 0;
        self.nodes[left].parent = slot as u32;
        self.nodes[right].parent = slot as u32;
        // Upstream refreshes owned areas at the next cost pass.
        self.info[slot].cost = g.cost;
    }
    fn propagate(&mut self, slots: &[usize]) {
        for &i in slots.iter().rev() {
            let n = self.nodes[i];
            let (l, r) = (self.info[n.left as usize], self.info[n.right as usize]);
            self.info[i].refs = l.refs + r.refs;
            self.info[i].height = 1 + l.height.max(r.height);
        }
        let mut p = self.nodes[slots[0]].parent;
        while p != u32::MAX {
            let n = self.nodes[p as usize];
            let h = 1 + self.info[n.left as usize]
                .height
                .max(self.info[n.right as usize].height);
            if h == self.info[p as usize].height {
                break;
            }
            self.info[p as usize].height = h;
            p = n.parent;
        }
    }
    fn exact(
        &mut self,
        i: usize,
        size: usize,
        t: f32,
        seed: u32,
        groups: &mut [Group],
        parts: &mut [usize],
    ) -> bool {
        let (leaves, slots) = self.frontier(i, size);
        if leaves.len() < 3 {
            return false;
        }
        let full = (1usize << leaves.len()) - 1;
        for set in 1..=full {
            if set.is_power_of_two() {
                groups[set] = self.group(leaves[set.trailing_zeros() as usize]);
                continue;
            }
            let low = set & set.wrapping_neg();
            let mut g = groups[low].union(groups[set ^ low]);
            let mut best = FAR;
            let mut part = 0;
            let mut p = super::window::next_part(set, set);
            // Descending submasks place the larger half first for every
            // unordered partition. A strict comparison keeps the first tie.
            while p > (set ^ p) {
                let a = groups[p];
                let b = groups[set ^ p];
                let cost = a.cost + b.cost;
                if cost < best {
                    best = cost;
                    part = p;
                    g.height = 1 + a.height.max(b.height);
                }
                p = super::window::next_part(set, p);
            }
            if part == 0 {
                return false;
            }
            g.cost = best + self.options.costs.traversal * self.effective(g.lo, g.hi, g.own);
            groups[set] = g;
            parts[set] = part;
        }
        if !self.allowed(i, groups[full], t, seed) {
            return false;
        }
        let mut next = 1;
        let mut stack = vec![(full, i)];
        while let Some((set, slot)) = stack.pop() {
            let p = parts[set];
            let [l, r] = [p, set ^ p].map(|s| {
                if s.is_power_of_two() {
                    leaves[s.trailing_zeros() as usize]
                } else {
                    let child = slots[next];
                    next += 1;
                    stack.push((s, child));
                    child
                }
            });
            self.write(slot, l, r, groups[set]);
        }
        self.propagate(&slots);
        true
    }

    fn cluster(&mut self, i: usize, size: usize, t: f32, seed: u32) -> bool {
        let (leaves, slots) = self.frontier(i, size);
        if leaves.len() < 4 {
            return false;
        }
        let mut live: Vec<_> = leaves
            .iter()
            .map(|&id| Some((id, self.group(id))))
            .collect();
        let mut merges = Vec::with_capacity(slots.len());
        for &slot in slots.iter().rev() {
            let mut best = FAR;
            let mut pair = None;
            for (a, entry) in live.iter().enumerate() {
                let Some((left, l)) = *entry else {
                    continue;
                };
                for (b, other) in live.iter().enumerate().skip(a + 1) {
                    let Some((right, r)) = *other else {
                        continue;
                    };
                    let g = l.union(r);
                    let d = self.effective(g.lo, g.hi, g.own);
                    if d < best {
                        best = d;
                        pair = Some((a, b, left, right, g));
                    }
                }
            }
            let Some((a, b, l, r, mut g)) = pair else {
                return false;
            };
            g.cost += self.options.costs.traversal * best;
            // Slot assignment is known in reverse order. Delay all node
            // writes until the complete clustering wins.
            merges.push((slot, l, r, g));
            live[a] = Some((slot, g));
            live[b] = None;
        }
        if !self.allowed(i, merges.last().unwrap().3, t, seed) {
            return false;
        }
        for (slot, l, r, g) in merges {
            self.write(slot, l, r, g);
        }
        self.propagate(&slots);
        true
    }
}
