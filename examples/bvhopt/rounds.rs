//! Optimizer::Run. Gated retries restore the complete node and reference
//! state. The density grid is immutable and shared across all rounds.
use super::{kernel, triangle, Audit, Rebuild, Reference, Stage};
use tinybvh_rust::{Node, Triangle};
#[path = "patience.rs"]
mod patience;

#[derive(Clone, Copy)]
pub struct Schedule<'a> {
    pub gate: Option<super::Gate<'a>>,
    pub rounds: u32,
    pub epsilon: f32,
    pub seed: u32,
    pub reinsert: u32,
    pub fast_mu: Option<u32>,
    pub threads: usize,
    pub sizes: (usize, usize),
    pub sweeps: u32,
    pub agglom: usize,
    pub anneal: f32,
    pub rebuild: Rebuild,
    pub unsplit: bool,
    pub exact: usize,
    pub leaf: u32,
    pub epo_gate: bool,
    pub patience: u32,
}
impl Default for Schedule<'_> {
    fn default() -> Self {
        Self {
            gate: None,
            rounds: 16,
            epsilon: 1e-4,
            seed: 0x12345678,
            reinsert: 100,
            fast_mu: None,
            threads: 0,
            sizes: (7, 10),
            sweeps: 2,
            agglom: 0,
            anneal: 0.,
            rebuild: Rebuild::default(),
            unsplit: true,
            exact: 10,
            leaf: 4,
            epo_gate: false,
            patience: 3,
        }
    }
}
pub struct Report {
    pub entry: f64,
    pub score: f32,
    pub rounds: u32,
    pub undone: u32,
    pub bottom_wins: usize,
}
impl Stage {
    pub fn sah(&self) -> f32 {
        // Walk live links independently of the previous sweep order.
        self.sah_at(0)
    }
    fn sah_at(&self, i: usize) -> f32 {
        let c = self.options.costs;
        let n = self.nodes[i];
        let area = n.surface_area();
        if n.is_leaf() {
            return c.intersection * area * n.tri_count as f32;
        }
        let total =
            c.traversal * area + self.sah_at(n.left as usize) + self.sah_at(n.right as usize);
        if i == 0 {
            total / area
        } else {
            total
        }
    }

    fn foreign(
        &self,
        target: usize,
        i: usize,
        refs: &[Reference],
        mesh: &[Triangle],
        filter: &Audit,
    ) -> f32 {
        if i == target {
            return 0.;
        }
        let bounds = self.nodes[target];
        let n = self.nodes[i];
        let mut area = 0.;
        if n.is_leaf() {
            let b = Node {
                min: bounds.min,
                max: bounds.max,
                ..Default::default()
            };
            for r in &refs[n.first_tri as usize..(n.first_tri + n.tri_count) as usize] {
                area += kernel::clipped_area(triangle(mesh, filter, r.prim), b);
            }
        } else {
            for child in [n.left, n.right] {
                let x = self.nodes[child as usize];
                if (0..3).all(|k| x.min[k] <= bounds.max[k] && x.max[k] >= bounds.min[k]) {
                    area += self.foreign(target, child as usize, refs, mesh, filter);
                }
            }
        }
        area
    }

    // The optimizer uses a serial preorder reduction in f64. The library's
    // parallel EPO evaluator groups its additions differently.
    fn combined(&self, refs: &[Reference], mesh: &[Triangle], filter: &Audit) -> f32 {
        let c = self.options.costs;
        let (mut sah, mut epo) = (0f64, 0f64);
        let mut stack = vec![0usize];
        while let Some(i) = stack.pop() {
            let n = self.nodes[i];
            let weight = if n.is_leaf() {
                c.intersection as f64 * n.tri_count as f64
            } else {
                stack.extend([n.right as usize, n.left as usize]);
                c.traversal as f64
            };
            sah += weight * n.surface_area() as f64;
            epo += weight * self.foreign(i, 0, refs, mesh, filter) as f64;
        }
        let root = self.nodes[0].surface_area();
        let part = if root > 0. {
            (sah / root as f64) as f32
        } else {
            0.
        };
        let w = 0.71f32;
        if self.prim_area > 0. {
            (1. - w) * part + w * (epo / self.prim_area as f64) as f32
        } else {
            part
        }
    }

    pub fn run(
        &mut self,
        refs: &mut Vec<Reference>,
        mesh: &[Triangle],
        filter: &Audit,
        s: Schedule,
        mut trace: impl FnMut(u32, u32, bool, f64),
        before_collapse: impl FnOnce(&Self),
    ) -> Result<Report, &'static str> {
        let gated = s.epo_gate || s.gate.is_some();
        // Traversal metrics index their triangle soup directly. Preserve the
        // dense primitive IDs the filtered builder wrote into the tree.
        let retained = s.gate.filter(|_| !filter.keep.is_empty()).map(|_| {
            filter
                .keep
                .iter()
                .map(|&i| mesh[i as usize])
                .collect::<Vec<_>>()
        });
        let score = |tree: &mut Self, refs: &[Reference]| {
            if let Some(gate) = s.gate {
                tree.gate_score(gate, refs, retained.as_deref().unwrap_or(mesh), s.leaf)
            } else if s.epo_gate {
                Ok(tree.combined(refs, mesh, filter) as f64)
            } else {
                Ok(tree.sah() as f64)
            }
        };
        let skip = self.nodes.len() < 6 || refs.is_empty() || self.nodes[0].is_leaf();
        let entry = if skip {
            self.sah() as f64
        } else {
            score(self, refs)?
        };
        let mut result = Report {
            entry,
            score: entry as f32,
            rounds: 0,
            undone: 0,
            bottom_wins: 0,
        };
        if skip {
            return Ok(result);
        }
        let mut seed = s.seed.max(1);
        let mut stale = 0;
        let mut stochastic = false;
        let temp = |tree: &Self| {
            if s.anneal > 0. {
                s.anneal * tree.nodes[0].surface_area()
            } else {
                0.
            }
        };
        for round in 0..s.rounds {
            if round != 0 {
                // Fast reinsertion compacts the node pool. Updating interior
                // scratch here changes what a relocated leaf reads afterwards.
                if s.fast_mu.is_some() && s.reinsert != 0 {
                    self.refresh_own(refs, mesh, filter);
                } else {
                    self.compute(refs, mesh, filter);
                }
            }
            let before = result.score;
            let saved = gated.then(|| (self.nodes.clone(), refs.clone()));
            if let Some(mu) = s.fast_mu.filter(|_| s.reinsert != 0) {
                tinybvh_rust::VerboseNode::optimize(
                    &mut self.nodes,
                    self.options.costs,
                    s.reinsert,
                    mu,
                    0.1,
                    s.threads,
                )
                .expect("connected optimizer tree");
                self.info.resize(self.nodes.len(), Default::default());
                self.enforce(false);
                self.recompute(false);
            } else if s.reinsert != 0 {
                self.reinsert(
                    s.reinsert,
                    true,
                    stochastic,
                    seed,
                    temp(self),
                    |_, _, _, _, _| {},
                );
            }
            let start = temp(self);
            for k in 0..s.sweeps {
                self.sweep(
                    s.sizes.0,
                    s.sizes.1,
                    s.agglom,
                    if k + 1 == s.sweeps { 0. } else { start },
                    seed,
                );
            }
            self.rebuild(s.rebuild, seed, start);
            let merged = s.unsplit && self.merge_refs(refs) != 0;
            self.enforce(false);
            let measured = score(self, refs)?;
            trace(round, seed, stochastic, measured);
            let cost = measured as f32;
            if merged && (!gated || cost < before) {
                self.compact_nodes();
            }
            result.rounds += 1;
            if let Some((nodes, old_refs)) = saved {
                if cost < before {
                    result.score = cost;
                    stale = 0;
                } else {
                    self.nodes = nodes;
                    *refs = old_refs;

                    result.undone += 1;
                    let retry;
                    (stale, retry) = patience::reject(stale, s.patience);
                    if !retry {
                        break;
                    }
                    seed = patience::retry_seed(seed);
                    stochastic = true;
                }
            } else {
                result.score = cost;
                if (before - cost).partial_cmp(&(s.epsilon * before))
                    != Some(std::cmp::Ordering::Greater)
                {
                    break;
                }
            }
        }
        // Run refreshes leaf ownership at round entry only. The final
        // collapse reads the previous per-slot estimates after repartition.
        // The standalone stage diagnostics explicitly refresh between passes.
        self.info.truncate(self.nodes.len());
        self.recompute(false);
        if s.exact > 1 {
            result.bottom_wins = self.partition_bottom(refs, s.exact, s.leaf);
            self.enforce(false);
            self.recompute(false);
        }
        before_collapse(self);
        self.collapse(refs, mesh, filter, s.leaf);
        if self.enforce(false) > 0 {
            self.compact_refs(refs);
            self.compute(refs, mesh, filter);
        }
        Ok(result)
    }
}
