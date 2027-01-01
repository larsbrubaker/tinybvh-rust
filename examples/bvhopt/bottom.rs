//! OptExExactBottom jointly selects a partition and leaf size for small subtrees.
use super::{window::next_part, Audit, Reference, Stage};
use tinybvh_rust::{math::*, Triangle, VerboseNode, FAR};

#[derive(Clone, Copy, Default)]
struct Row {
    bounds: VerboseNode,
    cost: f32,
    part: usize,
    height: u32,
}

impl Stage {
    pub fn exact_bottom(
        &mut self,
        refs: &mut Vec<Reference>,
        mesh: &[Triangle],
        filter: &Audit,
        size: usize,
        limit: u32,
    ) -> usize {
        let wins = self.partition_bottom(refs, size, limit);
        self.compute(refs, mesh, filter);
        wins
    }

    pub(super) fn partition_bottom(
        &mut self,
        refs: &mut Vec<Reference>,
        size: usize,
        limit: u32,
    ) -> usize {
        let size = size.clamp(2, 14);
        self.compact_refs(refs);
        let mut rows = vec![Row::default(); 1 << size];
        let mut work = vec![0usize];
        let mut holes = false;
        let mut wins = 0;
        while let Some(i) = work.pop() {
            let n = self.nodes[i];
            if n.is_leaf() {
                continue;
            }
            if self.info[i].refs as usize > size {
                work.extend([n.right as usize, n.left as usize]);
                continue;
            }
            let mut pool = Vec::with_capacity(size);
            let mut leaves = Vec::with_capacity(size);
            let mut walk = vec![i];
            while let Some(j) = walk.pop() {
                let v = self.nodes[j];
                if v.is_leaf() {
                    leaves.push(j)
                } else {
                    pool.push(j);
                    walk.extend([v.right as usize, v.left as usize]);
                }
            }
            if leaves.len() < 3 || leaves.len() != self.info[i].refs as usize {
                continue;
            }
            if self.solve_bottom(&pool, &leaves, &mut rows, limit) {
                wins += 1;
                holes |= self.write_bottom(&pool, &leaves, &rows, refs);
            }
        }
        if holes {
            self.compact_nodes()
        }
        self.compact_refs(refs);
        wins
    }

    fn solve_bottom(&self, pool: &[usize], leaves: &[usize], rows: &mut [Row], limit: u32) -> bool {
        let costs = self.options.costs;
        let mut current = 0.;
        for &i in pool {
            current += costs.traversal * self.nodes[i].surface_area()
        }
        for &i in leaves {
            current += costs.intersection * self.nodes[i].surface_area()
        }
        let full = (1usize << leaves.len()) - 1;
        for set in 1..=full {
            let bits = set.count_ones();
            if bits == 1 {
                let bounds = self.nodes[leaves[set.trailing_zeros() as usize]];
                rows[set] = Row {
                    bounds,
                    cost: costs.intersection * bounds.surface_area(),
                    ..Row::default()
                };
                continue;
            }
            let low = set.isolate_lowest_one();
            let a = rows[low].bounds;
            let b = rows[set ^ low].bounds;
            let mut bounds = VerboseNode::default();
            bounds.min = min_components(a.min, b.min);
            bounds.max = max_components(a.max, b.max);
            let area = bounds.surface_area();
            let mut best = FAR;
            let mut part = 0;
            let mut height = 65536;
            let mut p = next_part(set, set);
            while p > (set ^ p) {
                let q = set ^ p;
                let c = rows[p].cost + rows[q].cost;
                if c < best {
                    best = c;
                    part = p;
                    height = 1 + rows[p].height.max(rows[q].height)
                }
                p = next_part(set, p);
            }
            let leaf = if bits <= limit {
                costs.intersection * area * bits as f32
            } else {
                FAR
            };
            let split = costs.traversal * area + best;
            rows[set] = if leaf <= split + 1e-6 * split {
                Row {
                    bounds,
                    cost: leaf,
                    part: 0,
                    height: 0,
                }
            } else {
                Row {
                    bounds,
                    cost: split,
                    part,
                    height,
                }
            };
        }
        let old = self.info[pool[0]];
        let result = rows[full];
        result.cost < current - 1e-6 * current
            && (old.depth + result.height <= self.options.max_depth || result.height <= old.height)
    }

    fn write_bottom(
        &mut self,
        pool: &[usize],
        leaves: &[usize],
        rows: &[Row],
        refs: &mut [Reference],
    ) -> bool {
        let full = (1usize << leaves.len()) - 1;
        let start = self.nodes[leaves[0]].first_tri as usize;
        let mut cursor = start;
        // Keep each box with its triangle when the optimal partition changes order.
        let original = refs[start..start + leaves.len()].to_vec();
        let mut emit = |set: usize, parent| {
            let mut n = rows[set].bounds;
            n.parent = parent;
            n.left = 0;
            n.right = 0;
            n.first_tri = cursor as u32;
            n.tri_count = set.count_ones();
            for (bit, r) in original.iter().enumerate() {
                if set & (1 << bit) != 0 {
                    refs[cursor] = *r;
                    cursor += 1;
                }
            }
            n
        };
        let root = pool[0];
        let parent = self.nodes[root].parent;
        if rows[full].part == 0 {
            self.nodes[root] = emit(full, parent);
            return true;
        }
        let (mut slot, mut leaf) = (1, 0);
        let mut todo = vec![(full, root, parent)];
        while let Some((set, i, parent)) = todo.pop() {
            let mut n = rows[set].bounds;
            n.parent = parent;
            let p = rows[set].part;
            [n.left, n.right] = [p, set ^ p].map(|half| {
                if rows[half].part == 0 {
                    let j = leaves[leaf];
                    leaf += 1;
                    self.nodes[j] = emit(half, i as u32);
                    j as u32
                } else {
                    let j = pool[slot];
                    slot += 1;
                    todo.push((half, j, i as u32));
                    j as u32
                }
            });
            self.nodes[i] = n;
        }
        slot < pool.len() || leaf < leaves.len()
    }
}
