//! PrepareCandidate restores the unoptimized build at each rung. Its recovered
//! references must also restart from that build, including any duplicate IDs.
use super::{super::Prepared, Audit, Effort, Options, Profile, Schedule, Stage};
use tinybvh_rust::{Node, Triangle};

#[derive(Clone, Copy, PartialEq)]
pub enum Metric {
    Sah,
    Epo,
    RayCost,
}

pub struct Ladder<'a> {
    pub top: Profile,
    pub metric: Metric,
    pub options: Options,
    pub schedule: Schedule<'a>,
    pub user: Effort,
}

pub struct Winner {
    pub scores: Vec<f32>,
    pub best: usize,
    pub nodes: Vec<Node>,
    pub ids: Vec<u32>,
    pub depth: u32,
    pub sah: f32,
    pub epo: f32,
}

impl Ladder<'_> {
    pub fn run(
        &self,
        input: &Prepared,
        mesh: &[Triangle],
        filter: &Audit,
    ) -> Result<Winner, &'static str> {
        let retained = (!filter.keep.is_empty()).then(|| {
            filter
                .keep
                .iter()
                .map(|&i| mesh[i as usize])
                .collect::<Vec<_>>()
        });
        let mut schedule = self.schedule;
        let mut scores = Vec::new();
        let mut best = 0;
        let mut winner = None;
        for rung in [Profile::Fast, Profile::Hq, Profile::Extreme]
            .into_iter()
            .take(self.top as usize + 1)
        {
            self.user.apply(&mut schedule, Some(rung));
            let mut tree =
                Stage::prepare_run(&input.nodes, &input.refs, mesh, filter, self.options)?;
            let mut refs = input.refs.clone();
            tree.run(&mut refs, mesh, filter, schedule, |_, _, _, _| {}, |_| {})?;
            let geometry = retained.as_deref().unwrap_or(mesh);
            let binary = tree.binary(geometry, &refs)?;
            let cost = match self.metric {
                Metric::Epo => binary.subtree_epo_cost(0, schedule.threads),
                Metric::Sah => binary.sah_cost(),
                Metric::RayCost => schedule.gate.ok_or("ray cost needs a gate")?.score(
                    tree.binary(geometry, &refs)?,
                    geometry,
                    self.options.costs,
                )? as f32,
            };
            if winner.is_none() || cost < scores[best] {
                best = scores.len();
                winner = Some(binary);
            }
            scores.push(cost);
        }
        let mut tree = winner.ok_or("no optimizer rung")?;
        tree.compact_with_threads(schedule.threads);
        if schedule.leaf != u32::MAX {
            tree.split_leaves(schedule.leaf);
        }
        let depth = tree.depth();
        if depth > self.options.max_depth {
            return Err("optimized tree exceeds depth limit");
        }
        let sah = tree.sah_cost();
        let epo = tree.subtree_epo_cost(0, schedule.threads);
        let mut ids = tree.primitive_indices().to_vec();
        if retained.is_some() {
            for id in &mut ids {
                *id = filter.keep[*id as usize];
            }
        }
        Ok(Winner {
            scores,
            best,
            nodes: tree.nodes().to_vec(),
            ids,
            depth,
            sah,
            epo,
        })
    }
}
