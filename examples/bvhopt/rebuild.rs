//! OptExRebuildSubtrees ranks roots by current cost and tries a greedy
//! sweep followed by independently seeded, perturbed axis scores.
use super::{
    treelets::{accept, temperature},
    Stage, Trial,
};
use tinybvh_rust::FAR;

#[derive(Clone, Copy)]
pub struct Rebuild {
    pub limit: usize,
    pub min: u32,
    pub max: u32,
    pub attempts: u32,
    pub jitter: f32,
}
impl Default for Rebuild {
    fn default() -> Self {
        Self {
            limit: 0,
            min: 64,
            max: 8192,
            attempts: 8,
            jitter: 0.05,
        }
    }
}
impl Stage {
    pub fn rebuild(&mut self, settings: Rebuild, seed: u32, temp: f32) -> usize {
        if settings.limit == 0 {
            return 0;
        }
        let mut candidates: Vec<_> = self
            .order
            .iter()
            .map(|&i| i as usize)
            .filter(|&i| (settings.min..=settings.max).contains(&self.info[i].refs))
            .collect();
        candidates.sort_by(|&a, &b| self.info[b].cost.partial_cmp(&self.info[a].cost).unwrap());
        let mut taken = vec![false; self.nodes.len()];
        let mut done = 0;
        for (c, &root) in candidates.iter().enumerate() {
            if done == settings.limit {
                break;
            }
            if taken[root] {
                continue;
            }
            let mut stack = vec![root];
            let mut leaves = Vec::new();
            let mut slots = Vec::new();
            while let Some(i) = stack.pop() {
                taken[i] = true;
                let n = self.nodes[i];
                if n.is_leaf() {
                    leaves.push(i);
                } else {
                    slots.push(i);
                    stack.extend([n.right as usize, n.left as usize]);
                }
            }
            let budget = self.options.max_depth.saturating_sub(self.info[root].depth);
            if leaves.len() < 4 || budget < usize::BITS - (leaves.len() - 1).leading_zeros() {
                continue;
            }
            let backup: Vec<_> = slots.iter().map(|&i| self.nodes[i]).collect();
            let parent = self.nodes[root].parent;
            let original = backup
                .iter()
                .map(|n| self.options.costs.traversal * n.surface_area())
                .sum::<f32>();
            let mut best = original;
            let mut winner = None;
            let mut any = FAR;
            let mut fallback = None;
            let salt = seed.wrapping_add((root as u32).wrapping_mul(2654435761));
            let mut input = leaves.clone();
            let mut run = |tree: &mut Stage, attempt: u32| {
                input.copy_from_slice(&leaves);
                let mut trial = Trial {
                    seed: salt
                        .wrapping_add(attempt.wrapping_mul(40503))
                        .wrapping_add(1),
                    jitter: if attempt == 0 { 0. } else { settings.jitter },
                    cost: 0.,
                };
                tree.build_topology(&mut input, &slots, parent, budget, &mut trial);
                trial.cost
            };
            for attempt in 0..settings.attempts.max(1) {
                let cost = run(self, attempt);
                if cost < best - 1e-6 * best {
                    best = cost;
                    winner = Some(attempt);
                }
                if cost < any {
                    any = cost;
                    fallback = Some(attempt);
                }
            }
            if winner.is_none() && fallback.is_some() {
                let t = temperature(temp, candidates.len() - 1 - c, candidates.len());
                if accept(any, original, t, salt.wrapping_add(29)) {
                    winner = fallback;
                }
            }
            if let Some(attempt) = winner {
                run(self, attempt);
                done += 1;
            } else {
                for (&id, n) in slots.iter().zip(&backup) {
                    self.nodes[id] = *n;
                }
                for (&id, n) in slots.iter().zip(backup) {
                    self.nodes[n.left as usize].parent = id as u32;
                    self.nodes[n.right as usize].parent = id as u32;
                }
            }
        }
        self.recompute(false);
        done
    }
}
