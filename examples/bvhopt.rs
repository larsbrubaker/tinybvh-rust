//! Binary workload analysis from tools/bvhopt.cpp.
//! cargo run --release --example bvhopt -- cpp-reference/testdata/suzanne.bin -camera
#[path = "bvhopt/calibration.rs"]
pub mod calibration;
#[path = "bvhopt/candidates.rs"]
pub mod candidates;
#[path = "bvhopt/density.rs"]
pub mod density;
#[path = "bvhopt/geometry.rs"]
pub mod geometry;
#[path = "bvhopt/work.rs"]
pub mod work;
use std::{array::from_fn, io};
use tinybvh_rust::{math::*, BonsaiTopTree, BuildSettings, Bvh, Ray, Triangle, Vec3, FAR};

pub fn load(bytes: &[u8]) -> io::Result<Vec<Triangle>> {
    let invalid = || {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "expected triangle count and three float4 records per triangle",
        )
    };
    let (header, data) = bytes.split_first_chunk::<4>().ok_or_else(invalid)?;
    let n = u32::from_le_bytes(*header) as usize;
    let records = data.as_chunks::<48>().0;
    if n == 0 || n > records.len() || n > u32::MAX as usize / 3 {
        return Err(invalid());
    }
    Ok(records[..n]
        .iter()
        .map(|row| {
            from_fn(|i| {
                from_fn(|k| {
                    let pos = i * 16 + k * 4;
                    f32::from_le_bytes(row[pos..pos + 4].try_into().unwrap())
                })
            })
        })
        .collect())
}

pub fn build(mesh: &[Triangle]) -> Bvh<'_> {
    let mut settings = BuildSettings {
        simd: None,
        ..Default::default()
    };
    settings.bonsai.top_tree = BonsaiTopTree::Cheapest;
    Bvh::build_configured(mesh, settings)
}

struct Rng {
    state: u32,
    reverse: bool,
}
impl Rng {
    fn unit(&mut self) -> f32 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 17;
        self.state ^= self.state << 5;
        (self.state >> 8) as f32 * (1. / 16777216.)
    }
    fn point(&mut self, lo: Vec3, hi: Vec3) -> Vec3 {
        let mut u: Vec3 = from_fn(|_| self.unit());
        if self.reverse {
            u.reverse()
        }
        add(lo, mul(sub(hi, lo), u))
    }
    fn dir(&mut self) -> Vec3 {
        loop {
            let v = self.point([-1.; 3], [1.; 3]);
            let l = length(v);
            if l > 1e-3 && l <= 1. {
                return scale(v, 1. / l);
            }
        }
    }
}

pub type Sample = (Vec3, Vec3);
pub fn generate(
    tree: &Bvh<'_>,
    count: u32,
    seed: u32,
    camera: bool,
    reverse: bool,
    fused: bool,
    mut emit: impl FnMut(Sample, f32, i32),
) -> f64 {
    let mut rng = Rng {
        state: seed.max(1),
        reverse,
    };
    let root = tree.nodes()[0];
    let (lo, hi) = (root.min, root.max);
    let mid = scale(add(lo, hi), 0.5);
    let radius = 0.5 * length(sub(hi, lo));
    let eye = add(mid, scale([0.72, 0.28, 0.63], radius * 1.6));
    let (mut total, mut n) = (0., 0u64);
    let mut sample = |o, d, start| {
        let mut ray = Ray::new(start, d, FAR);
        let cost = tree.intersect_mesh_with_fma(&mut ray, fused);
        total += cost as f64;
        n += 1;
        emit((o, d), ray.hit.t, cost);
        ray.hit.t
    };
    for _ in 0..count {
        let o = if camera {
            eye
        } else {
            add(mid, scale(rng.dir(), radius * 1.5))
        };
        let d = sub(rng.point(lo, hi), o);
        let l = length(d);
        if l <= 0. || l.is_nan() {
            continue;
        }
        let d = scale(d, 1. / l);
        let t = sample(o, d, o);
        if t >= FAR {
            continue;
        }
        let p = add(o, scale(d, t));
        let bounce = rng.dir();
        // ForEachSampleRay traces from the offset but reports the surface point.
        sample(p, bounce, add(p, scale(bounce, radius * 1e-4)));
    }
    total / n.max(1) as f64
}

#[allow(dead_code)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("expected a .bin mesh")?;
    let (mut seed, mut count, mut threshold) = (0x12345678u32, 100000u32, 8u32);
    let (mut camera, mut reverse, mut hot) = (false, false, false);
    let (mut calibrate, mut detail, mut runs) = (false, false, 3u32);
    let (mut audit, mut fix, mut baseline, mut no_splits) = (false, false, false, false);
    let mut search = candidates::Search::default();
    let mut candidates = false;
    let mut density = false;
    use candidates::stage::{Effort, Metric, Profile};
    let mut rung = None;
    let mut top = Profile::Hq;
    let mut ladder = None;
    let mut stage_zero = false;
    let (mut fast, mut fast_mu) = (false, None);
    let (mut rounds, mut epo_gate, mut patience) = (None, false, None);
    let (mut gate, mut gate_time) = (false, false);
    let mut guide = None;
    let (mut sweeps, mut sizes, mut agglom, mut anneal) = (None, None, None, None);
    let mut depth = None;
    let mut reinsert = None;
    let mut exact = None;
    let (mut rebuild, mut attempts, mut leaf, mut unsplit) = (None, None, None, true);
    let mut resolution = None;
    let mut search_options = false;
    let mut targets = [false; calibration::TARGETS.len()];
    while let Some(opt) = args.next() {
        let mut value = || args.next().ok_or("missing argument");
        match opt.as_str() {
            "-camera" => camera = true,
            "-audit" => audit = true,
            "-fix" => fix = true,
            "-nosplits" => no_splits = true,
            "--baseline" => baseline = true,
            "--candidates" => candidates = true,
            "--density" => density = true,
            "--stage-zero" => {
                candidates = true;
                stage_zero = true;
            }
            "--ladder" => {
                candidates = true;
                stage_zero = true;
                let metric = match value()?.as_str() {
                    "sah" => Metric::Sah,
                    "epo" => Metric::Epo,
                    "raycost" => Metric::RayCost,
                    _ => return Err("expected sah, epo or raycost".into()),
                };
                ladder = Some(metric);
                epo_gate = metric == Metric::Epo;
                guide = Some(match metric {
                    Metric::Sah => 0.,
                    Metric::Epo => 1.,
                    Metric::RayCost => 0.5,
                });
                gate = metric == Metric::RayCost;
                gate_time = false;
            }
            "--rung" => {
                rung = Some(match value()?.as_str() {
                    "fast" => Profile::Fast,
                    "hq" => Profile::Hq,
                    "extreme" => Profile::Extreme,
                    _ => return Err("expected fast, hq or extreme".into()),
                });
            }
            "-fast" => fast = true,
            "-fastmu" => fast_mu = Some(value()?.parse::<u32>()?),
            "-rounds" => rounds = Some(value()?.parse::<u32>()?),
            "-gate" => gate = true,
            "-gatetime" => {
                gate = true;
                gate_time = true;
            }
            "-epogate" => epo_gate = true,
            "-gatepatience" => patience = Some(value()?.parse::<u32>()?),
            "-rebuild" => rebuild = Some(value()?.parse::<usize>()?),
            "-attempts" => attempts = Some(value()?.parse::<std::num::NonZeroU32>()?.get()),
            "-exact" => exact = Some(value()?.parse::<usize>()?),
            "-leaf" => leaf = Some(value()?.parse::<std::num::NonZeroU32>()?.get()),
            "-nounsplit" => unsplit = false,
            "-reinsert" => reinsert = Some(value()?.parse::<u32>()?),
            "-sweeps" => sweeps = Some(value()?.parse::<u32>()?),
            "-agglom" => agglom = Some(value()?.parse::<usize>()?),
            "-anneal" => anneal = Some(value()?.parse::<f32>()?),
            "-treelet" => {
                let v = value()?;
                let (a, b) = v.split_once(',').unwrap_or((&v, &v));
                sizes = Some((a.parse::<usize>()?, b.parse::<usize>()?));
            }
            "-epoguide" => guide = Some(value()?.parse::<f32>()?),
            "-maxdepth" => depth = Some(value()?.parse::<u32>()?),
            "-epores" => resolution = Some(value()?.parse::<u32>()?),
            "-sweep" | "-prepass" | "-profile" | "-noexplode" | "-threads" => {
                search_options = true;
                match opt.as_str() {
                    "-sweep" => search.count = 6,
                    "-prepass" => search.prepass = true,
                    "-noexplode" => search.explode = false,
                    "-threads" => search.threads = value()?.parse()?,
                    _ => {
                        (search.count, search.prepass, top) = match value()?.as_str() {
                            "fast" => (1, false, Profile::Fast),
                            "hq" => (2, true, Profile::Hq),
                            "extreme" => (53, true, Profile::Extreme),
                            _ => return Err("expected fast, hq or extreme".into()),
                        }
                    }
                }
            }
            "-calibrate" => calibrate = true,
            "-fitdetail" => detail = true,
            "-timingruns" => runs = value()?.parse()?,
            "--target" | "-target" => {
                for name in value()?.split(',') {
                    if name == "all" {
                        targets.fill(true);
                    } else if let Some(i) = calibration::TARGETS
                        .iter()
                        .position(|&(key, _)| name == key)
                    {
                        targets[i] = true;
                    } else {
                        return Err(format!("unknown target {name}").into());
                    }
                }
            }
            "-hotorder" => hot = true,
            "-seed" => seed = value()?.parse()?,
            "-visitmin" => threshold = value()?.parse()?,
            "-rays" => count = value()?.parse()?,
            "--reverse-rng" => reverse = true,
            _ => return Err(format!("unknown option {opt}").into()),
        }
    }
    let modes = [calibrate, baseline, candidates]
        .into_iter()
        .filter(|&x| x)
        .count();
    if density && modes != 0 {
        return Err("use --density independently of the other analysis modes".into());
    }
    if ladder.is_some() && (rung.is_some() || leaf.is_some()) {
        return Err("--ladder selects its own rungs and leaf budget".into());
    }
    let scheduled = rounds.is_some() || rung.is_some() || ladder.is_some();
    if (fast && !scheduled) || (fast_mu.is_some() && !fast) {
        return Err("-fast requires -rounds or --rung and -fastmu requires -fast".into());
    }
    if ((gate || epo_gate) && !scheduled) || (patience.is_some() && !epo_gate && !gate) {
        return Err("gates require -rounds or --rung and -gatepatience requires a gate".into());
    }
    if ((!unsplit || exact.is_some()) && leaf.is_none() && !scheduled)
        || (attempts.is_some() && rebuild.is_none() && rung.is_none() && ladder.is_none())
    {
        return Err("-exact and -nounsplit require -leaf and -attempts requires -rebuild".into());
    }
    if (scheduled
        || rebuild.is_some()
        || leaf.is_some()
        || reinsert.is_some()
        || sweeps.is_some()
        || sizes.is_some()
        || agglom.is_some()
        || anneal.is_some())
        && !stage_zero
    {
        return Err("optimizer stage options require --stage-zero".into());
    }
    if (guide.is_some() || depth.is_some()) && !stage_zero {
        return Err("-epoguide and -maxdepth require --stage-zero".into());
    }
    if resolution.is_some() && !density && !stage_zero {
        return Err("-epores requires --density or --stage-zero".into());
    }
    if modes > 1 {
        return Err("choose one of -calibrate, --baseline or --candidates".into());
    }
    if (modes == 1) != targets.contains(&true) {
        return Err("use --target with -calibrate, --baseline or --candidates".into());
    }
    if search_options && !candidates {
        return Err("candidate options require --candidates".into());
    }
    if ((fix && !density) || no_splits) && !baseline && !candidates {
        return Err(
            "use -fix with --density, --baseline or --candidates and -nosplits with the latter two"
                .into(),
        );
    }
    if count == 0 {
        return Err("expected positive ray count".into());
    }
    let mesh = load(&std::fs::read(path)?)?;
    let filter = if audit || fix {
        let f = geometry::audit(&mesh, fix);
        f.report(mesh.len());
        if fix && f.dropped() as usize == mesh.len() {
            return Err("no triangles remain after filtering".into());
        }
        if !fix && f.non_finite > 0 {
            return Err("non-finite geometry, use --baseline with -fix to exclude it".into());
        }
        f
    } else {
        geometry::Audit::default()
    };
    if density {
        let res = resolution.unwrap_or(128);
        let count = if filter.keep.is_empty() {
            mesh.len()
        } else {
            filter.keep.len()
        };
        let tris =
            (0..count).map(|i| mesh[filter.keep.get(i).copied().unwrap_or(i as u32) as usize]);
        let (lo, hi) = density::bounds(tris.clone());
        let field = density::Density::build(tris, lo, hi, res)?;
        println!("triangles,resolution,cell_diagonal,total_area,area_in_mesh_bounds");
        println!(
            "{count},{res},{},{},{}",
            field.diagonal,
            field.table.last().unwrap(),
            field.inside(lo, hi)
        );
        return Ok(());
    }
    if candidates {
        search.no_splits = no_splits;
        if gate && !filter.keep.is_empty() {
            if ladder == Some(Metric::RayCost) {
                return Err("ray cost requires unfiltered geometry".into());
            }
            eprintln!("Round gate disabled for indexed geometry after -fix");
            gate = false;
            gate_time = false;
        }
        let mut fit = Vec::new();
        if gate {
            let tree = build(&mesh);
            generate(
                &tree,
                count,
                seed ^ 0x9e3779b9,
                camera,
                reverse,
                cfg!(any(target_arch = "aarch64", target_feature = "fma")),
                |r, _, _| fit.push(r),
            );
            if fit.is_empty() {
                return Err("scene generated no fit rays".into());
            }
        }
        let mut scores = [const { None }; 5];
        if ladder.is_some() {
            println!("target,leaf_limit,candidate,gate_target,metric,fast,hq,extreme,winner,final_sah,final_epo,refs,node_slots,depth");
        } else if scheduled {
            println!("target,leaf_limit,candidate,gate_target,metric,entry_score,round_score,rounds,undone,bottom_wins,final_sah,refs,height");
        } else if stage_zero {
            println!("target,leaf_limit,candidate,interiors,refs,height,primitive_area,lambda,owned_area,initial_cost,reinsert_accepted,annealed,uphill_area,exact_wins,cluster_wins,rebuilt,merged,bottom_wins,subtree_cost");
        } else {
            println!("target,leaf_limit,candidate,build_sah,build_epo,prepass_gain,final_sah,final_epo,node_slots,refs");
        }
        // Target order puts CPU-traversable formats first in every group.
        // All layouts with the same budget share the first enabled gate.
        for (enabled, (name, target)) in targets.into_iter().zip(calibration::TARGETS) {
            if !enabled {
                continue;
            }
            let limit = geometry::budget(target);
            let rows = scores[limit as usize].get_or_insert_with(|| {
                let timing_runs = if gate_time
                    && !matches!(
                        target,
                        calibration::Target::Amd4 | calibration::Target::Amd8
                    ) {
                    runs.max(1)
                } else {
                    0
                };
                let measure = candidates::stage::Gate {
                    rays: &fit,
                    target,
                    timing_runs,
                };
                candidates::run_scored(
                    &mesh,
                    &filter,
                    limit,
                    search,
                    (ladder == Some(Metric::RayCost)).then_some(measure),
                    |mut t| {
                        if stage_zero {
                            use candidates::stage::{Options, Rebuild, Stage};
                            let opts = Options {
                                guide: guide.unwrap_or(0.5),
                                resolution: resolution.unwrap_or(128),
                                max_depth: depth.unwrap_or(128),
                                explode: search.explode,
                                ..Default::default()
                            };

                            if scheduled {
                                use candidates::stage::Schedule;
                                let defaults = Schedule::default();
                                let mut schedule = Schedule {
                                    gate: gate.then_some(measure),
                                    fast_mu: fast.then_some(fast_mu.unwrap_or(8)),
                                    threads: search.threads,
                                    seed,
                                    epo_gate,
                                    unsplit,
                                    patience: patience.unwrap_or(defaults.patience),
                                    leaf: leaf.unwrap_or(if limit == 0 { u32::MAX } else { limit }),
                                    ..defaults
                                };
                                let user = Effort {
                                    rounds,
                                    reinsert,
                                    sizes,
                                    sweeps,
                                    agglom,
                                    anneal,
                                    rebuild,
                                    attempts,
                                    exact,
                                };
                                if let Some(metric) = ladder {
                                    let climb = candidates::stage::Ladder {
                                        top,
                                        metric,
                                        options: opts,
                                        schedule,
                                        user,
                                    };
                                    let w = climb.run(&t, &mesh, &filter)?;
                                    let score = |i: usize| {
                                        w.scores.get(i).map_or(String::new(), f32::to_string)
                                    };
                                    return Ok(format!(
                                        "{},{},{},{},{},{},{},{},{},{},{},{}",
                                        t.name,
                                        if gate { name } else { "-" },
                                        match metric {
                                            Metric::Sah => "sah",
                                            Metric::Epo => "epo",
                                            Metric::RayCost if timing_runs > 0 => "ns",
                                            Metric::RayCost => "work",
                                        },
                                        score(0),
                                        score(1),
                                        score(2),
                                        ["fast", "hq", "extreme"][w.best],
                                        w.sah,
                                        w.epo,
                                        w.ids.len(),
                                        w.nodes.len(),
                                        w.depth
                                    ));
                                }
                                user.apply(&mut schedule, rung);
                                let mut tree =
                                    Stage::prepare_run(&t.nodes, &t.refs, &mesh, &filter, opts)?;
                                let report = tree.run(
                                    &mut t.refs,
                                    &mesh,
                                    &filter,
                                    schedule,
                                    |_, _, _, _| {},
                                    |_| {},
                                )?;
                                return Ok(format!(
                                    "{},{},{},{},{},{},{},{},{},{},{}",
                                    t.name,
                                    if gate { name } else { "-" },
                                    if timing_runs > 0 {
                                        "ns"
                                    } else if gate {
                                        "work"
                                    } else if epo_gate {
                                        "epo"
                                    } else {
                                        "sah"
                                    },
                                    report.entry,
                                    report.score,
                                    report.rounds,
                                    report.undone,
                                    report.bottom_wins,
                                    tree.sah(),
                                    t.refs.len(),
                                    tree.info[0].height
                                ));
                            }
                            let mut tree = Stage::prepare(&t.nodes, &t.refs, &mesh, &filter, opts)?;
                            let initial = tree.info[0].cost;
                            let (tiny, large) = sizes.unwrap_or((7, 10));
                            let passes = sweeps.unwrap_or(0);
                            let factor = anneal.unwrap_or(0.);
                            let stats = tree.reinsert(
                                reinsert.unwrap_or(0),
                                true,
                                false,
                                seed.max(1),
                                factor * tree.nodes[0].surface_area(),
                                |_, _, _, _, _| {},
                            );
                            let temp = factor * tree.nodes[0].surface_area();
                            let mut wins = [0; 2];
                            for k in 0..passes {
                                let start = if k + 1 == passes { 0. } else { temp };
                                let [dp, cluster] = tree.sweep(
                                    tiny,
                                    large,
                                    agglom.unwrap_or(0),
                                    start,
                                    seed.max(1),
                                );
                                wins[0] += dp;
                                wins[1] += cluster;
                            }
                            let settings = Rebuild::default();
                            let rebuilt = tree.rebuild(
                                Rebuild {
                                    limit: rebuild.unwrap_or(0),
                                    attempts: attempts.unwrap_or(settings.attempts),
                                    ..settings
                                },
                                seed.max(1),
                                0.,
                            );
                            let mut merged = 0;
                            let mut bottoms = 0;
                            if let Some(max) = leaf {
                                if unsplit {
                                    merged = tree.unsplit(&mut t.refs, &mesh, &filter);
                                }
                                if let Some(size) = exact.filter(|&n| n > 1) {
                                    bottoms =
                                        tree.exact_bottom(&mut t.refs, &mesh, &filter, size, max);
                                }
                                tree.collapse(&mut t.refs, &mesh, &filter, max);
                            }
                            let root = tree.info[0];
                            return Ok::<_, &'static str>(format!(
                                "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
                                t.name,
                                tree.order.len(),
                                root.refs,
                                root.height,
                                tree.prim_area,
                                tree.lambda,
                                root.own,
                                initial,
                                stats.accepted,
                                stats.annealed,
                                stats.uphill,
                                wins[0],
                                wins[1],
                                rebuilt,
                                merged,
                                bottoms,
                                root.cost
                            ));
                        }
                        Ok(format!(
                            "{},{:.6},{:.6},{:.9},{:.6},{:.6},{},{}",
                            t.name,
                            t.sah,
                            t.epo,
                            t.gain,
                            t.final_sah,
                            t.final_epo,
                            t.nodes.len(),
                            t.refs.len()
                        ))
                    },
                )
            });
            for row in rows {
                println!("{name},{limit},{}", row.as_ref().map_err(|e| *e)?);
            }
        }
        return Ok(());
    }
    if baseline {
        let mut scores = [None; 5];
        println!("target,leaf_limit,sah,epo");
        for (enabled, (name, target)) in targets.into_iter().zip(calibration::TARGETS) {
            if !enabled {
                continue;
            }
            let limit = geometry::budget(target);
            let [sah, epo] = *scores[limit as usize]
                .get_or_insert_with(|| geometry::baseline(&mesh, &filter, target, no_splits));
            println!("{name},{limit},{sah:.6},{epo:.6}");
        }
        return Ok(());
    }
    let tree = build(&mesh);
    println!(
        "{} triangles, {} nodes, depth {}",
        mesh.len(),
        tree.node_count(),
        tree.depth()
    );
    let fused = cfg!(any(target_arch = "aarch64", target_feature = "fma"));
    let sample = |name: &str, salt: u32| -> Result<Vec<Sample>, &'static str> {
        let mut rays = Vec::new();
        let cost = generate(
            &tree,
            count,
            seed ^ salt,
            camera,
            reverse,
            fused,
            |r, _, _| rays.push(r),
        );
        if rays.is_empty() {
            return Err("scene generated no rays");
        }
        println!("{name}  {} rays, mean traversal cost {cost:.6}", rays.len());
        Ok(rays)
    };
    let fit = sample("fit", 0x9e3779b9)?;
    let score = sample("score", 0x85ebca6b)?;
    if calibrate {
        let buckets = calibration::split(&tree, &fit, fused, 4000);
        if detail {
            println!(
                "ray buckets {:?}",
                buckets.iter().map(Vec::len).collect::<Vec<_>>()
            );
        }
        println!("target,ns/node,ns/prim,c_int,r2,r2+MB,corr,residual,noise,verdict");
        for (enabled, (target, layout)) in targets.into_iter().zip(calibration::TARGETS) {
            if !enabled {
                continue;
            }
            let f = calibration::calibrate(
                &mesh,
                &buckets,
                layout,
                tinybvh_rust::CpuKernel::native(),
                runs.max(5),
                |points| {
                    if detail {
                        calibration::report(points, buckets.len())
                    }
                },
                calibration::measure,
            );
            if detail {
                eprintln!("{target} fit on {} samples over {} populations, pooled r2 {:.3}, footprint slope {:+.2} ns/MB",f.points,f.groups,f.pooled,f.per_mb);
            }
            let cost = if f.reason.is_none() {
                format!("{:.3}", f.intersection)
            } else {
                "-".into()
            };
            println!(
                "{target},{:.3},{:.3},{cost},{:.3},{:.3},{:+.3},{:.1},{:.1},\"{}\"",
                f.per_node,
                f.per_prim,
                f.r2,
                f.with_size,
                f.corr,
                f.residual,
                f.noise,
                f.reason.unwrap_or("ok")
            );
        }
        return Ok(());
    }
    println!("layout,collapse,boxes,triangles,node_tests,charged_primitives");
    for (layout, root) in [("bvh", true), ("bvhgpu", false)] {
        let [boxes, prims, nodes] = work::steps(&tree, &mesh, &score, root);
        println!("{layout},binary,{boxes:.6},{prims:.6},{nodes:.6},{prims:.6}");
    }
    let mut tree = tree;
    tree.split_leaves(4);
    tree.compact();
    let mut visits = work::visits(&tree, &mesh, &fit);
    if hot {
        let (ordered, [swaps, ties, pairs]) = work::hot_order(&tree, &mesh, &visits)?;
        tree = ordered;
        eprintln!("hot-child order  {swaps} of {pairs} pairs swapped, {ties} tied");
        visits = work::visits(&tree, &mesh, &fit);
    }
    let field = work::probabilities(&tree, &visits, threshold);
    for (label, weights) in [("plain", None), ("weighted", Some(field.as_slice()))] {
        for (width, [boxes, prims, nodes, pay]) in [
            (
                4,
                work::wide_steps::<4>(&tree, &mesh, &score, weights, true),
            ),
            (
                8,
                work::wide_steps::<8>(&tree, &mesh, &score, weights, true),
            ),
        ] {
            println!("bvh{width}cpu,{label},{boxes:.6},{prims:.6},{nodes:.6},{pay:.6}");
        }
    }
    Ok(())
}
