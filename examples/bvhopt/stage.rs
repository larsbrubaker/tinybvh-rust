//! Prepare the parent-linked tree for bvhopt's first round.
use super::super::density::Density;
use super::{kernel, triangle, Audit, Reference};
use tinybvh_rust::{math::*, Node, SahCosts, Triangle, Vec3, VerboseNode, FAR};
mod bottom;
mod gate;
pub use gate::Gate;
mod effort;
mod ladder;
pub use effort::{Effort, Profile};
pub use ladder::{Ladder, Metric};
mod rounds;
pub use rounds::Schedule;
#[path = "depth.rs"]
mod depth;
#[path = "finish.rs"]
mod finish;
#[path = "rebuild.rs"]
mod rebuild;
#[path = "reinsert.rs"]
mod reinsert;
pub use rebuild::Rebuild;
#[derive(Default)]
struct Trial {
    seed: u32,
    jitter: f32,
    cost: f32,
}
#[path = "treelets.rs"]
mod treelets;
#[path = "window.rs"]
mod window;

#[derive(Clone, Copy)]
pub struct Options {
    pub guide: f32,
    pub resolution: u32,
    pub max_depth: u32,
    pub explode: bool,
    pub costs: SahCosts,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            guide: 0.5,
            resolution: 128,
            max_depth: 128,
            explode: true,
            costs: SahCosts::default(),
        }
    }
}
#[derive(Clone, Copy, Default)]
pub struct Info {
    pub cost: f32,
    pub own: f32,
    pub refs: u32,
    pub height: u32,
    pub depth: u32,
}
pub struct Stage {
    pub repairs: [u32; 2],
    pub nodes: Vec<VerboseNode>,
    pub info: Vec<Info>,
    pub order: Vec<u32>,
    pub prim_area: f32,
    pub lambda: f32,
    field: Option<Density>,
    options: Options,
}

impl Stage {
    // Optimizer::Run returns before exploding or repairing tiny inputs.
    pub fn prepare_run(
        nodes: &[Node],
        refs: &[Reference],
        mesh: &[Triangle],
        filter: &Audit,
        mut options: Options,
    ) -> Result<Self, &'static str> {
        if nodes.len() < 6 || refs.is_empty() || nodes[0].is_leaf() {
            options.explode = false;
            options.guide = 0.;
        }
        Self::prepare(nodes, refs, mesh, filter, options)
    }
    pub fn prepare(
        nodes: &[Node],
        refs: &[Reference],
        mesh: &[Triangle],
        filter: &Audit,
        mut options: Options,
    ) -> Result<Self, &'static str> {
        options.max_depth = options.max_depth.clamp(16, 128);
        let count = if filter.keep.is_empty() {
            mesh.len()
        } else {
            filter.keep.len()
        };
        let triangles = (0..count).map(|i| triangle(mesh, filter, i as u32));
        let prim_area = triangles
            .clone()
            .map(|t| kernel::area(t) as f64)
            .sum::<f64>() as f32;
        let root = nodes[0];
        let (field, lambda) = if options.guide > 0. {
            let grid = Density::build(triangles, root.min, root.max, options.resolution)?;
            let w = 0.71f32;
            (
                Some(grid),
                options.guide * (w * root.surface_area()) / ((1. - w) * prim_area),
            )
        } else {
            (None, 0.)
        };
        let mut tree = Self {
            repairs: [0; 2],
            nodes: vec![VerboseNode::default(); nodes.len()],
            info: vec![Info::default(); nodes.len()],
            order: Vec::new(),
            prim_area,
            lambda,
            field,
            options,
        };
        // Walk reachable nodes only. A regular BVH has a reserved slot,
        // whereas RebuildSubtrees can place a live child in that slot.
        let mut stack = vec![(0u32, u32::MAX, 0u32)];
        while let Some((id, parent, depth)) = stack.pop() {
            let i = id as usize;
            let n = nodes[i];
            let out = &mut tree.nodes[i];
            out.min = n.min;
            out.max = n.max;
            out.parent = parent;
            tree.info[i].depth = depth;
            if n.is_leaf() {
                out.first_tri = n.left_first;
                out.tri_count = n.tri_count;
            } else {
                out.left = n.left_first;
                out.right = n.left_first + 1;
                stack.extend([(out.right, id, depth + 1), (out.left, id, depth + 1)]);
            }
        }
        tree.repairs[0] = tree.enforce(false);
        if options.explode {
            tree.explode(refs)?;
            tree.repairs[1] = tree.enforce(true);
        }
        tree.compute(refs, mesh, filter);
        Ok(tree)
    }

    fn effective(&self, lo: Vec3, hi: Vec3, own: f32) -> f32 {
        let e = sub(hi, lo);
        let [x, y, z] = e;
        let area = x * y + y * z + z * x;
        let Some(field) = &self.field else {
            return area;
        };
        if self.lambda <= 0. || dot(e, e) < field.diagonal * field.diagonal {
            return area;
        }
        area + self.lambda * max(0., field.inside(lo, hi) - own)
    }

    fn compute(&mut self, refs: &[Reference], mesh: &[Triangle], filter: &Audit) {
        self.refresh_own(refs, mesh, filter);
        self.recompute(false);
    }
    fn refresh_own(&mut self, refs: &[Reference], mesh: &[Triangle], filter: &Audit) {
        self.info.resize(self.nodes.len(), Default::default());
        if self.lambda > 0. {
            for (i, n) in self.nodes.iter().enumerate().filter(|(_, n)| n.is_leaf()) {
                let bounds = Node {
                    min: n.min,
                    max: n.max,
                    ..Default::default()
                };
                let mut own = 0.;
                for r in &refs[n.first_tri as usize..(n.first_tri + n.tri_count) as usize] {
                    own += kernel::clipped_area(triangle(mesh, filter, r.prim), bounds);
                }
                self.info[i].own = own;
            }
        }
    }
    fn recompute(&mut self, refit: bool) {
        self.order.clear();
        let mut stack = vec![(0u32, 0u32)];
        while let Some((id, depth)) = stack.pop() {
            let i = id as usize;
            let n = self.nodes[i];
            self.info[i].depth = depth;
            if n.is_leaf() {
                let own = self.info[i].own;
                let cost = self.options.costs.intersection
                    * self.effective(n.min, n.max, own)
                    * n.tri_count as f32;
                self.info[i] = Info {
                    own,
                    cost,
                    refs: n.tri_count,
                    height: 0,
                    depth,
                };
            } else {
                self.order.push(id);
                stack.extend([(n.right, depth + 1), (n.left, depth + 1)]);
            }
        }
        for j in (0..self.order.len()).rev() {
            let i = self.order[j] as usize;
            if refit {
                self.refit(i);
            }
            let n = self.nodes[i];
            let (l, r) = (n.left as usize, n.right as usize);
            let (a, b) = (self.info[l], self.info[r]);
            let own = a.own + b.own;
            let cost =
                self.options.costs.traversal * self.effective(n.min, n.max, own) + a.cost + b.cost;
            self.info[i] = Info {
                cost,
                own,
                refs: a.refs + b.refs,
                height: 1 + a.height.max(b.height),
                depth: self.info[i].depth,
            };
        }
    }

    fn refit(&mut self, i: usize) {
        let n = self.nodes[i];
        let l = self.nodes[n.left as usize];
        let r = self.nodes[n.right as usize];
        self.nodes[i].min = min_components(l.min, r.min);
        self.nodes[i].max = max_components(l.max, r.max);
    }

    fn explode(&mut self, refs: &[Reference]) -> Result<(), &'static str> {
        for i in 0..self.nodes.len() {
            let n = self.nodes[i];
            if !n.is_leaf() {
                continue;
            }
            let m = n.tri_count as usize;
            if m == 1 {
                let r = refs[n.first_tri as usize];
                self.nodes[i].min = r.min;
                self.nodes[i].max = r.max;
                continue;
            }
            // Preserve the original root slot. The other leaves are
            // allocated first, then the interior pool, then leaf zero.
            let start = self.nodes.len();
            let end = start
                .checked_add((m - 1).checked_mul(2).ok_or("leaf too large")?)
                .ok_or("tree too large")?;
            if end > u32::MAX as usize {
                return Err("tree exceeds 32-bit node indices");
            }
            self.nodes.resize(end, VerboseNode::default());
            self.info.resize(end, Info::default());
            let mut leaves: Vec<_> = std::iter::once(end - 1)
                .chain(start..start + m - 1)
                .collect();
            let slots: Vec<_> = std::iter::once(i).chain(start + m - 1..end - 1).collect();
            for (j, &id) in leaves.iter().enumerate() {
                let leaf = &mut self.nodes[id];
                leaf.first_tri = n.first_tri + j as u32;
                leaf.tri_count = 1;
                let r = refs[leaf.first_tri as usize];
                leaf.min = r.min;
                leaf.max = r.max;
            }
            let budget = self.options.max_depth.saturating_sub(self.info[i].depth);
            self.topology(&mut leaves, &slots, n.parent, budget);
        }
        Ok(())
    }

    // Initial splits precede RefreshOwnArea. Later repairs also price
    // the clipped area of each multi-reference leaf.
    fn topology(&mut self, leaves: &mut [usize], slots: &[usize], parent: u32, budget: u32) -> u32 {
        self.build_topology(leaves, slots, parent, budget, &mut Trial::default())
    }
    fn build_topology(
        &mut self,
        leaves: &mut [usize],
        slots: &[usize],
        parent: u32,
        budget: u32,
        trial: &mut Trial,
    ) -> u32 {
        let count = leaves.len();
        if count == 1 {
            self.nodes[leaves[0]].parent = parent;
            return leaves[0] as u32;
        }
        let id = slots[0] as u32;
        let levels = budget.max(usize::BITS - (count - 1).leading_zeros());
        let side = if levels <= 32 {
            1usize << (levels - 1)
        } else {
            count
        };
        let (lo, hi) = window::window(count, side);
        let k = if count == 2 {
            1
        } else {
            self.split(leaves, lo, hi, trial)
        };
        let (a, b) = leaves.split_at_mut(k);
        let left = self.build_topology(a, &slots[1..k], id, levels - 1, trial);
        let right = self.build_topology(b, &slots[k..], id, levels - 1, trial);
        let n = &mut self.nodes[id as usize];
        n.parent = parent;
        n.left = left;
        n.right = right;
        n.first_tri = 0;
        n.tri_count = 0;
        self.refit(id as usize);
        let own = self.info[left as usize].own + self.info[right as usize].own;
        self.info[id as usize].own = own;
        let n = self.nodes[id as usize];
        trial.cost += self.options.costs.traversal * self.effective(n.min, n.max, own);
        id
    }

    fn split(&self, leaves: &mut [usize], lo: usize, hi: usize, trial: &mut Trial) -> usize {
        let count = leaves.len();
        let sort = |ids: &mut [usize], axis: usize| {
            let center = |i: usize| self.nodes[i].min[axis] + self.nodes[i].max[axis];
            ids.sort_unstable_by(|&p, &q| {
                center(p).partial_cmp(&center(q)).unwrap().then(p.cmp(&q))
            });
        };
        let mut suffix = vec![0.; count];
        let mut best = FAR;
        let mut axis = 3;
        let mut split = count / 2;
        for dim in 0..3 {
            sort(leaves, dim);
            let (mut low, mut high) = ([FAR; 3], [-FAR; 3]);
            let mut refs = 0u32;
            let mut own = 0.;
            for k in (lo..count).rev() {
                let n = self.nodes[leaves[k]];
                low = min_components(low, n.min);
                high = max_components(high, n.max);
                refs += n.tri_count;
                own += self.info[leaves[k]].own;
                if k <= hi {
                    suffix[k] = self.effective(low, high, own) * refs as f32;
                }
            }
            low = [FAR; 3];
            high = [-FAR; 3];
            refs = 0;
            own = 0.;
            let mut axis_best = FAR;
            let mut axis_k = 0;
            for k in 1..=hi {
                let n = self.nodes[leaves[k - 1]];
                low = min_components(low, n.min);
                high = max_components(high, n.max);
                refs += n.tri_count;
                own += self.info[leaves[k - 1]].own;
                if k < lo {
                    continue;
                }
                let score = self.effective(low, high, own) * refs as f32 + suffix[k];
                if score < axis_best {
                    axis_best = score;
                    axis_k = k;
                }
            }
            if trial.jitter > 0. {
                axis_best *= 1. + trial.jitter * treelets::random(&mut trial.seed);
            }
            if axis_k != 0 && axis_best < best {
                best = axis_best;
                axis = dim;
                split = axis_k;
            }
        }
        if axis < 2 {
            sort(leaves, axis);
        }
        split
    }
}
