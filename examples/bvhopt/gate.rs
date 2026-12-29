//! RoundGate measures a collapsed copy against fit rays. Never feed the
//! validation rays used for candidate selection into this measurement.
use super::super::super::{
    calibration::{self, Candidate, Target},
    geometry, work, Sample,
};
use super::{Reference, Stage};
use tinybvh_rust::{Bvh, CpuBvh, CwFormat, DynamicMbvh, Gpu4Bvh, Mbvh, Node, SahCosts, Triangle};

#[path = "pairs.rs"]
mod pairs;

#[derive(Clone, Copy)]
pub struct Gate<'a> {
    pub rays: &'a [Sample],
    pub target: Target,
    pub timing_runs: u32,
}

impl Stage {
    // ConvertFrom writes pairs in depth-first order, ignoring abandoned slots.
    pub(super) fn binary<'a>(
        &self,
        mesh: &'a [Triangle],
        refs: &[Reference],
    ) -> Result<Bvh<'a>, &'static str> {
        ordered(mesh, refs, self.options.costs, self.nodes.len(), |i| {
            let n = self.nodes[i];
            (
                Node {
                    min: n.min,
                    max: n.max,
                    left_first: if n.is_leaf() { n.first_tri } else { n.left },
                    tri_count: n.tri_count,
                },
                n.right,
            )
        })
    }

    pub(super) fn gate_score(
        &mut self,
        gate: Gate<'_>,
        refs: &[Reference],
        mesh: &[Triangle],
        limit: u32,
    ) -> Result<f64, &'static str> {
        let original = self.nodes.clone();
        let mut compact = refs.to_vec();
        self.compact_refs(&mut compact);
        if limit >= 2 {
            self.recompute(false);
            self.mark_collapse(limit);
            self.compact_refs(&mut compact);
        }
        let binary = self.binary(mesh, &compact);
        self.nodes = original;
        gate.score(binary?, mesh, self.options.costs)
    }
}

// The prepass can place a child at slot one. Convert reachable nodes
// directly, without running the optimizer's depth repair or leaf explosion.
fn ordered<'a>(
    mesh: &'a [Triangle],
    refs: &[Reference],
    costs: SahCosts,
    capacity: usize,
    read: impl Fn(usize) -> (Node, u32),
) -> Result<Bvh<'a>, &'static str> {
    let mut nodes = Vec::with_capacity(capacity);
    nodes.resize(2, Node::default());
    let mut ids = Vec::with_capacity(refs.len());
    let mut stack = vec![(0usize, 0usize)];
    while let Some((i, j)) = stack.pop() {
        let (mut node, right) = read(i);
        if node.is_leaf() {
            // Prepass emission visits right before left. Pack references in
            // the checked constructor's order without permuting any leaf.
            let first = node.left_first as usize;
            let span = refs
                .get(first..first + node.tri_count as usize)
                .ok_or("invalid gate leaf interval")?;
            node.left_first = u32::try_from(ids.len()).map_err(|_| "gate reference overflow")?;
            ids.extend(span.iter().map(|r| r.prim));
        } else {
            let pair = pairs::child_pair(nodes.len(), refs.len())
                .ok_or("binary gate exceeds reference capacity")?;
            nodes.extend([Node::default(); 2]);
            stack.extend([
                (right as usize, pair as usize + 1),
                (node.left_first as usize, pair as usize),
            ]);
            node.left_first = pair;
        }
        nodes[j] = node;
    }
    Bvh::from_ordered_spatial_nodes(mesh, nodes, ids, costs)
        .map_err(|_| "invalid spatial reference tree at round gate")
}

impl Gate<'_> {
    pub(in super::super) fn built(
        self,
        mesh: &[Triangle],
        t: &super::super::Prepared,
    ) -> Result<f64, &'static str> {
        let costs = SahCosts::default();
        let tree = ordered(mesh, &t.refs, costs, t.nodes.len(), |i| {
            let n = t.nodes[i];
            (n, if n.is_leaf() { 0 } else { n.left_first + 1 })
        })?;
        self.score(tree, mesh, costs)
    }

    pub(super) fn score(
        self,
        mut tree: Bvh<'_>,
        mesh: &[Triangle],
        costs: SahCosts,
    ) -> Result<f64, &'static str> {
        use Target::*;
        if self.rays.is_empty() {
            return Err("empty fit ray set");
        }
        let limit = geometry::budget(self.target);
        if limit != 0 {
            tree.split_leaves(limit);
        }
        let timed = self.timing_runs > 0;
        let quads = matches!(self.target, Cpu4 | Cpu8 | Gpu4);
        let (nodes, pay, layout) = match self.target {
            Binary | BinaryGpu => {
                let [_, prims, nodes] = work::steps(&tree, mesh, self.rays, self.target == Binary);
                (
                    nodes,
                    prims,
                    timed.then(|| Candidate::Binary(Box::new(tree))),
                )
            }
            Cpu4 | Cpu8 => {
                macro_rules! cpu {
                    ($m:literal,$name:ident) => {{
                        let mut source = DynamicMbvh::<$m>::from_bvh(tree, 4, true, 0);
                        let layout = CpuBvh::from_mbvh(&mut source, Default::default());
                        let [_, _, nodes, pay] =
                            work::count_wide(source.binary(), source.wide(), mesh, self.rays, true);
                        (
                            nodes,
                            pay,
                            timed.then(|| Candidate::$name(Box::new(layout))),
                        )
                    }};
                }
                if self.target == Cpu4 {
                    cpu!(4, Cpu4)
                } else {
                    cpu!(8, Cpu8)
                }
            }
            Gpu4 | Amd4 => {
                let wide = Mbvh::<4>::from_bvh(&tree, 0);
                let [_, _, nodes, pay] = work::count_wide(&tree, &wide, mesh, self.rays, quads);
                let layout = (timed && self.target == Gpu4)
                    .then(|| Candidate::Gpu4(Box::new(Gpu4Bvh::from_wide(&tree, &wide))));
                (nodes, pay, layout)
            }
            Compressed | Amd8 => {
                let wide = Mbvh::<8>::from_bvh(&tree, limit);
                let [_, _, nodes, pay] = work::count_wide(&tree, &wide, mesh, self.rays, false);
                let layout = (timed && self.target == Compressed).then(|| {
                    Candidate::Compressed(Box::new(CwFormat::default().from_wide(&tree, &wide, 0)))
                });
                (nodes, pay, layout)
            }
        };
        if let Some(layout) = layout {
            let best = (0..self.timing_runs)
                .map(|_| calibration::measure(&layout, self.rays))
                .fold(1e30, f64::min);
            if best > 0. {
                return Ok(best);
            }
        }
        Ok(nodes * costs.traversal as f64 + pay * costs.intersection as f64)
    }
}
