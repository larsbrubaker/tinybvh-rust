//! EnforceDepth uses heap walks so an input that exceeds the depth
//! limit can still be inspected and repaired.
use super::Stage;

fn levels(n: u32) -> u32 {
    u32::BITS - (n - 1).leading_zeros()
}

impl Stage {
    pub(super) fn enforce(&mut self, refit: bool) -> u32 {
        let mut pre = Vec::new();
        let mut todo = vec![(0usize, 0u32)];
        let mut deepest = 0;
        while let Some((i, d)) = todo.pop() {
            self.info[i].depth = d;
            let n = self.nodes[i];
            if n.is_leaf() {
                deepest = deepest.max(d);
            } else {
                pre.push(i);
                todo.extend([(n.right as usize, d + 1), (n.left as usize, d + 1)]);
            }
        }
        if refit {
            for &i in pre.iter().rev() {
                self.refit(i);
            }
        }
        if deepest <= self.options.max_depth {
            return 0;
        }
        let mut leaves = vec![1u32; self.nodes.len()];
        let mut height = vec![0u32; self.nodes.len()];
        for &i in pre.iter().rev() {
            let n = self.nodes[i];
            let (l, r) = (n.left as usize, n.right as usize);
            leaves[i] = leaves[l] + leaves[r];
            height[i] = 1 + height[l].max(height[r]);
        }
        let limit = self.options.max_depth.max(levels(leaves[0]));
        if deepest <= limit {
            return 0;
        }
        // Descend only when every over-depth child can still fit. The
        // resulting roots are disjoint, so each keeps its original slots.
        let too_deep = |i: usize| self.info[i].depth + height[i] > limit;
        let fits = |i: usize| self.info[i].depth + levels(leaves[i]) <= limit;
        let mut stack = vec![0usize];
        let mut roots = Vec::new();
        while let Some(i) = stack.pop() {
            let n = self.nodes[i];
            let children = [n.left as usize, n.right as usize];
            if children.iter().any(|&j| too_deep(j) && !fits(j)) {
                roots.push(i);
            } else {
                stack.extend(children.into_iter().filter(|&j| too_deep(j)));
            }
        }
        for &root in &roots {
            let mut inputs = Vec::new();
            let mut slots = Vec::new();
            stack.push(root);
            while let Some(i) = stack.pop() {
                let n = self.nodes[i];
                if n.is_leaf() {
                    inputs.push(i);
                } else {
                    slots.push(i);
                    stack.extend([n.right as usize, n.left as usize]);
                }
            }
            let depth = self.info[root].depth;
            self.topology(&mut inputs, &slots, self.nodes[root].parent, limit - depth);
            // The next pass may need the new depth of each multi-ref leaf.
            todo.push((root, depth));
            while let Some((i, d)) = todo.pop() {
                self.info[i].depth = d;
                let n = self.nodes[i];
                if !n.is_leaf() {
                    todo.extend([(n.right as usize, d + 1), (n.left as usize, d + 1)]);
                }
            }
        }
        roots.len() as u32
    }
}
