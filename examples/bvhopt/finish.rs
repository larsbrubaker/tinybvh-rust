//! Unsplit, depth-first reference compaction and bottom-up leaf sizing.
use super::{Audit, Reference, Stage};
use tinybvh_rust::{math::*, Node, Triangle, VerboseNode, FAR};

fn union(a: VerboseNode, b: Node) -> Node {
    Node {
        min: min_components(a.min, b.min),
        max: max_components(a.max, b.max),
        ..Default::default()
    }
}

impl Stage {
    fn up(&mut self, mut i: usize) {
        while self.nodes[i].parent != u32::MAX {
            i = self.nodes[i].parent as usize;
            let old = self.nodes[i];
            self.refit(i);
            let now = self.nodes[i];
            if old.min == now.min && old.max == now.max {
                self.nodes[i] = old;
                break;
            }
        }
    }
    fn merge_pair(&mut self, a: usize, b: usize) -> bool {
        let (x, y) = (self.nodes[a], self.nodes[b]);
        if x.tri_count != 1 || y.tri_count != 1 || x.parent == u32::MAX || y.parent == u32::MAX {
            return false;
        }
        let p = y.parent as usize;
        let parent = self.nodes[p];
        let trav = self.options.costs.traversal;
        let int = self.options.costs.intersection;
        let remove = if x.parent == y.parent {
            let gain =
                trav * parent.surface_area() + int * x.surface_area() + int * y.surface_area()
                    - int * parent.surface_area();
            if gain <= 0. || gain.is_nan() {
                return false;
            }
            let n = &mut self.nodes[p];
            n.tri_count = 1;
            n.first_tri = x.first_tri;
            n.left = 0;
            n.right = 0;
            a
        } else {
            let mut id = x.parent;
            while id != u32::MAX {
                if id == y.parent {
                    return false;
                }
                id = self.nodes[id as usize].parent;
            }
            let merged = union(
                x,
                Node {
                    min: y.min,
                    max: y.max,
                    ..Default::default()
                },
            );
            let mut delta = -(trav * parent.surface_area() + int * y.surface_area());
            delta += int * (merged.surface_area() - x.surface_area());
            id = x.parent;
            while id != u32::MAX {
                let n = self.nodes[id as usize];
                let before = n.surface_area();
                let after = union(n, merged).surface_area();
                if after <= before {
                    break;
                }
                delta += trav * (after - before);
                id = n.parent;
            }
            if delta >= 0. || delta.is_nan() {
                return false;
            }
            self.nodes[a].min = merged.min;
            self.nodes[a].max = merged.max;
            self.up(a);
            let sibling = if parent.left as usize == b {
                parent.right
            } else {
                parent.left
            } as usize;
            let s = self.nodes[sibling];
            self.nodes[p] = s;
            self.nodes[p].parent = parent.parent;
            if !s.is_leaf() {
                self.nodes[s.left as usize].parent = p as u32;
                self.nodes[s.right as usize].parent = p as u32;
            }
            self.up(p);
            sibling
        };
        for id in [remove, b] {
            self.nodes[id].tri_count = 0;
            self.nodes[id].parent = u32::MAX;
        }
        true
    }

    pub(super) fn compact_refs(&mut self, refs: &mut Vec<Reference>) {
        let mut out = Vec::with_capacity(refs.len());
        let mut stack = vec![0usize];
        while let Some(i) = stack.pop() {
            let n = &mut self.nodes[i];
            if n.is_leaf() {
                let start = n.first_tri as usize;
                n.first_tri = out.len() as u32;
                out.extend_from_slice(&refs[start..start + n.tri_count as usize]);
            } else {
                stack.extend([n.right as usize, n.left as usize]);
            }
        }
        *refs = out;
    }

    pub(super) fn compact_nodes(&mut self) {
        let mut out = vec![self.nodes[0], VerboseNode::default()];
        let mut stack = vec![0usize];
        while let Some(i) = stack.pop() {
            let n = out[i];
            if n.is_leaf() {
                continue;
            }
            let j = out.len();
            for child in [n.left, n.right] {
                let mut next = self.nodes[child as usize];
                next.parent = i as u32;
                out.push(next);
            }
            out[i].left = j as u32;
            out[i].right = (j + 1) as u32;
            stack.extend([j + 1, j]);
        }
        self.nodes = out;
        // Keep the slot scratch array intact until a gated round commits.
        // A rejected round restores the larger pre-merge tree.
    }

    pub fn unsplit(
        &mut self,
        refs: &mut Vec<Reference>,
        mesh: &[Triangle],
        filter: &Audit,
    ) -> usize {
        let merged = self.merge_refs(refs);
        if merged != 0 {
            self.compact_nodes();
        }
        self.compute(refs, mesh, filter);
        merged
    }

    pub(super) fn merge_refs(&mut self, refs: &mut Vec<Reference>) -> usize {
        let mut ids: Vec<_> = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.tri_count == 1)
            .map(|(i, n)| (refs[n.first_tri as usize].prim, i))
            .collect();
        ids.sort_unstable();
        let mut merged = 0;
        for group in ids.chunk_by(|a, b| a.0 == b.0) {
            for (j, &(_, a)) in group.iter().enumerate() {
                for &(_, b) in &group[j + 1..] {
                    merged += usize::from(self.merge_pair(a, b));
                }
            }
        }
        self.compact_refs(refs);
        merged
    }

    pub fn collapse(
        &mut self,
        refs: &mut Vec<Reference>,
        mesh: &[Triangle],
        filter: &Audit,
        limit: u32,
    ) {
        self.compact_refs(refs);
        if limit < 2 {
            return;
        }
        if self.mark_collapse(limit) {
            self.compact_nodes();
        }
        self.compute(refs, mesh, filter);
    }
    pub(super) fn mark_collapse(&mut self, limit: u32) -> bool {
        let costs = self.options.costs;
        let mut first = vec![0; self.nodes.len()];
        let mut collapse = vec![false; self.nodes.len()];
        for &id in self.order.iter().rev() {
            let i = id as usize;
            let n = self.nodes[i];
            let (l, r) = (n.left as usize, n.right as usize);
            first[i] = if self.nodes[l].is_leaf() {
                self.nodes[l].first_tri
            } else {
                first[l]
            };
            let area = n.surface_area();
            let split = costs.traversal * area + self.info[l].cost + self.info[r].cost;
            let count = self.info[i].refs;
            let leaf = if count <= limit {
                costs.intersection * area * count as f32
            } else {
                FAR
            };
            self.info[i].cost = min(split, leaf);
            collapse[i] = count <= limit && leaf <= split;
        }
        let mut stack = vec![0usize];
        let mut changed = false;
        while let Some(i) = stack.pop() {
            let n = &mut self.nodes[i];
            if n.is_leaf() {
                continue;
            }
            if collapse[i] {
                n.first_tri = first[i];
                n.tri_count = self.info[i].refs;
                n.left = 0;
                n.right = 0;
                changed = true;
            } else {
                stack.extend([n.right as usize, n.left as usize]);
            }
        }
        changed
    }
}
