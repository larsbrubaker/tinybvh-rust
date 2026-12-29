//! Initial trees for the offline optimizer. Preserve candidate order even
//! when the larger sweeps are spread across independent workers.
use super::geometry::Audit;
use std::{
    sync::atomic::{AtomicUsize, Ordering},
    thread,
};
use tinybvh_rust::{math::*, BonsaiTopTree, BuildSettings, Bvh, BvhSlot, Node, Triangle, Vec3};
#[path = "prepass.rs"]
mod prepass;
#[path = "stage.rs"]
pub mod stage;
#[path = "../../src/task_slices.rs"]
mod task_slices;
use task_slices::{metric_slice, primitive_slice};
use tinybvh_rust::{BvhContext, EpoWeight};
type Float = f32;
type Index = u32;
#[path = "../../src/epo_kernel.rs"]
mod kernel;

#[derive(Clone, Copy)]
pub struct Search {
    pub count: usize,
    pub threads: usize,
    pub prepass: bool,
    pub no_splits: bool,
    pub explode: bool,
}
impl Default for Search {
    fn default() -> Self {
        Self {
            count: 2,
            threads: 0,
            prepass: false,
            no_splits: false,
            explode: true,
        }
    }
}

struct Recipe {
    name: String,
    bins: u32,
    odd: bool,
    bonsai: Option<f32>,
}
fn recipes() -> Vec<Recipe> {
    let sbvh = |bins, odd| Recipe {
        name: format!("sbvh b{bins}{}", if odd { "oe" } else { "" }),
        bins,
        odd,
        bonsai: None,
    };
    let bonsai = |name: &str, prune| Recipe {
        name: name.into(),
        bins: 8,
        odd: false,
        bonsai: Some(prune),
    };
    let mut list = vec![
        sbvh(8, false),
        bonsai("bonsai-hq", 0.1),
        sbvh(4, false),
        sbvh(16, false),
        sbvh(32, false),
        bonsai("bonsai np", 0.),
    ];
    list.extend((9..32).filter(|&b| b != 16).map(|b| sbvh(b, false)));
    list.extend((8..=32).map(|b| sbvh(b, true)));
    list
}

#[derive(Clone, Copy, Default)]
pub struct Reference {
    pub min: Vec3,
    pub max: Vec3,
    pub prim: u32,
    pub clipped: bool,
}
pub struct Prepared {
    pub top_costs: Option<[f64; 3]>,
    pub name: String,
    pub sah: f32,
    pub epo: f32,
    pub gain: f64,
    pub final_sah: f32,
    pub final_epo: f32,
    pub nodes: Vec<Node>,
    pub refs: Vec<Reference>,
}

// After a splice the first pair starts at slot one, which a library
// Bvh reserves for padding. Keep the tool's own representation here.
struct Tree {
    nodes: Vec<Node>,
    ids: Vec<u32>,
}
impl Tree {
    fn copy(tree: &Bvh<'_>) -> Self {
        Self {
            nodes: tree.nodes().to_vec(),
            ids: tree.primitive_indices().to_vec(),
        }
    }
    fn scores(&self, mesh: &[Triangle], filter: &Audit, serial: bool) -> (f32, f32) {
        let mut sum = 0.;
        let mut order = Vec::with_capacity(self.nodes.len());
        let mut stack = vec![0u32];
        while let Some(i) = stack.pop() {
            order.push(i);
            let n = self.nodes[i as usize];
            sum += n.surface_area() as f64 * n.tri_count.max(1) as f64;
            if !n.is_leaf() {
                stack.extend([n.left_first + 1, n.left_first]);
            }
        }
        let area = self.nodes[0].surface_area();
        let sah = if area > 0. {
            (sum / area as f64) as f32
        } else {
            0.
        };
        let tri_count = if filter.keep.is_empty() {
            mesh.len()
        } else {
            filter.keep.len()
        };
        let view = kernel::View {
            nodes: &self.nodes,
            indices: &self.ids,
            tri_count: tri_count as u32,
            triangle: |p| triangle(mesh, filter, p),
            node_weight: |n: u32| n.max(1) as f64,
        };
        let workers = || {
            if serial || cfg!(target_family = "wasm") {
                1
            } else {
                thread::available_parallelism().map_or(1, usize::from)
            }
        };
        (sah, view.score(&order, workers, None, EpoWeight::default()))
    }
    fn recover(&self, mesh: &[Triangle], filter: &Audit) -> Vec<Reference> {
        let mut refs = vec![Reference::default(); self.ids.len()];
        for n in self.nodes.iter().filter(|n| n.is_leaf()) {
            for i in n.left_first..n.left_first + n.tri_count {
                let prim = self.ids[i as usize];
                let [a, b, c] = triangle(mesh, filter, prim);
                let mut min = max_components(min_components(a, min_components(b, c)), n.min);
                let mut max = min_components(max_components(a, max_components(b, c)), n.max);
                if !(0..3).all(|k| max[k] >= min[k]) {
                    min = n.min;
                    max = n.max;
                }
                refs[i as usize] = Reference {
                    min,
                    max,
                    prim,
                    clipped: true,
                };
            }
        }
        debug_assert!(refs.iter().zip(&self.ids).all(|(r, id)| {
            !r.clipped || (r.prim == *id && (0..3).all(|k| r.min[k] <= r.max[k]))
        }));
        refs
    }
}
fn triangle(mesh: &[Triangle], filter: &Audit, id: u32) -> Triangle {
    let source = if filter.keep.is_empty() {
        id
    } else {
        filter.keep[id as usize]
    };
    mesh[source as usize]
}

fn prepare(
    mesh: &[Triangle],
    filter: &Audit,
    limit: u32,
    search: Search,
    r: &Recipe,
    serial: bool,
    top: BonsaiTopTree,
) -> Prepared {
    let mut cfg = BuildSettings {
        simd: None,
        use_spatial_splits: !search.no_splits,
        binned_bvh: r.bonsai.is_none(),
        hq_bins: r.bins,
        hq_odd_even: r.odd,
        hq_leaf_prims: limit,
        keep_splitting: search.explode,
        threads: usize::from(serial),
        ..Default::default()
    };
    cfg.bonsai.prune_factor = r.bonsai.unwrap_or(0.1);
    cfg.bonsai.top_tree = top;
    let mut slot = BvhSlot::default();
    slot.set_leaf_quads(limit == 4);
    if filter.faces.is_empty() {
        slot.rebuild(mesh, cfg)
    } else {
        slot.rebuild_indexed(mesh.as_flattened(), &filter.faces, cfg);
    }
    let mut built = slot.into_tree().unwrap();
    let sah = built.sah_cost();
    let epo = built.subtree_epo_cost(0, cfg.threads);
    if search.prepass && !built.has_ordered_nodes() {
        built.compact_with_threads(cfg.threads);
    }
    let capacity = built.allocated_nodes();
    let mut tree = Tree::copy(&built);
    drop(built);
    let gain = if search.prepass {
        prepass::rebuild(&mut tree, mesh, filter, cfg, capacity)
    } else {
        0.
    };
    let (final_sah, final_epo) = if gain == 0. {
        (sah, epo)
    } else {
        tree.scores(mesh, filter, serial)
    };
    let refs = tree.recover(mesh, filter);
    Prepared {
        top_costs: None,
        name: r.name.clone(),
        sah,
        epo,
        gain,
        final_sah,
        final_epo,
        nodes: tree.nodes,
        refs,
    }
}

pub fn run<R: Send>(
    mesh: &[Triangle],
    filter: &Audit,
    limit: u32,
    search: Search,
    map: impl Fn(Prepared) -> R + Sync,
) -> Vec<R> {
    parallel(search, |r, serial| {
        map(prepare(
            mesh,
            filter,
            limit,
            search,
            r,
            serial,
            BonsaiTopTree::Cheapest,
        ))
    })
}

// The top tree is selected by unrounded doubles. Retain the earliest
// winner directly rather than asking the winning builder to repeat its work.
pub fn run_scored<R: Send>(
    mesh: &[Triangle],
    filter: &Audit,
    limit: u32,
    search: Search,
    gate: Option<stage::Gate<'_>>,
    map: impl Fn(Prepared) -> Result<R, &'static str> + Sync,
) -> Vec<Result<R, &'static str>> {
    let Some(gate) = gate else {
        return run(mesh, filter, limit, search, map);
    };
    parallel(search, |r, serial| {
        let build = |top| prepare(mesh, filter, limit, search, r, serial, top);
        if !filter.keep.is_empty() {
            return Err("ray cost requires dense unfiltered geometry");
        }
        if r.bonsai.is_none() {
            return map(build(BonsaiTopTree::Cheapest));
        }
        let (mut t, costs) = choose_top(|top| {
            let t = build(top);
            Ok((gate.built(mesh, &t)?, t))
        })?;
        t.top_costs = Some(costs);
        map(t)
    })
}

fn choose_top<T>(
    mut evaluate: impl FnMut(BonsaiTopTree) -> Result<(f64, T), &'static str>,
) -> Result<(T, [f64; 3]), &'static str> {
    let mut costs = [0.; 3];
    let mut winner = None;
    let mut best = 0;
    for (i, top) in [
        BonsaiTopTree::Binned,
        BonsaiTopTree::FullSweep,
        BonsaiTopTree::Hploc,
    ]
    .into_iter()
    .enumerate()
    {
        let (cost, t) = evaluate(top)?;
        costs[i] = cost;
        if i == 0 || costs[i] < costs[best] {
            best = i;
            winner = Some(t);
        }
    }
    Ok((winner.ok_or("missing Bonsai top tree")?, costs))
}

#[test]
fn measured_top_uses_unrounded_cost_and_first_minimum() {
    use BonsaiTopTree::*;
    for (costs, expected) in [
        ([1., 1., 1.], Binned),
        ([1., 1. - f64::EPSILON, 1.], FullSweep),
        ([3., 2., 2.], FullSweep),
        ([3., 2., 1.], Hploc),
    ] {
        let mut it = costs.into_iter();
        let (top, actual) = choose_top(|t| Ok((it.next().unwrap(), t))).unwrap();
        assert_eq!(actual, costs);
        assert_eq!(top, expected);
    }
}

fn parallel<R: Send>(search: Search, map: impl Fn(&Recipe, bool) -> R + Sync) -> Vec<R> {
    let recipes = recipes();
    let list = &recipes[..search.count];
    let workers = if list.len() <= 2 || cfg!(target_arch = "wasm32") {
        1
    } else if search.threads == 0 {
        thread::available_parallelism().map_or(1, usize::from)
    } else {
        search.threads
    }
    .min(list.len());
    let score = |r: &Recipe| map(r, workers > 1);
    if workers == 1 {
        return list.iter().map(score).collect();
    }
    let next = AtomicUsize::new(0);
    let mut rows = thread::scope(|scope| {
        let jobs: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut out = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(r) = list.get(i) else { break };
                        out.push((i, score(r)));
                    }
                    out
                })
            })
            .collect();
        jobs.into_iter()
            .flat_map(|job| job.join().unwrap())
            .collect::<Vec<_>>()
    });
    rows.sort_unstable_by_key(|row| row.0);
    rows.into_iter().map(|(_, r)| r).collect()
}
