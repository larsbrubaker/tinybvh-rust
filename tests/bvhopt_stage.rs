use std::{fs, process::Command};
const SUZANNE: &str = "cpp-reference/testdata/suzanne.bin";
fn oracle() -> Vec<u8> {
    let src = fs::read_to_string("cpp-reference/tools/bvhopt.cpp").unwrap();
    let part = |a: &str, b: &str| {
        let tail = &src[src.find(a).unwrap()..];
        &tail[..tail.find(b).unwrap()]
    };
    // Probe decisions after the reference has selected each branch.
    let serial = part(
        "void Optimizer::OptimizeSerial(",
        "void Optimizer::OptExTreeletSweep(",
    )
    .replace(
        "{ accepted++; continue; }",
        "{ traceMove(Nid,Xbest1,Xbest2,deltaArea,1); accepted++; continue; }",
    )
    .replace(
        "accepted++, annealed++",
        "traceMove(Nid,Xbest1,Xbest2,deltaArea,2); accepted++, annealed++",
    )
    .replace(
        "// undo change, mind the order.",
        "traceMove(Nid,Xbest1,Xbest2,deltaArea,0);",
    );
    assert_eq!(serial.matches("traceMove(").count(), 3);
    // Observe the final per-slot ownership scratch before collapse. Run
    // deliberately refreshes these values only on entry to each round.
    let before_collapse = r#"
        emit(UINT32_MAX);
        emit(b.SAHCost());
        for(uint32_t i=0;i<b.usedNodes;i++) if(b.bvhNode[i].isLeaf()) {
            emit(i);
            emit(st.ownArea[i]);
        }
        emit(UINT32_MAX);
        const Clock::time_point tc = Clock::now();
    "#;
    let run = part("void Optimizer::Run(", "void DensityField::BeginBuild(")
        .replace(
            "const Clock::time_point tc = Clock::now();",
            before_collapse,
        )
        .replace("float best = cost;", "emit(cost); if (gate) emit(gateCost); float best = cost;")
        .replace(
            "if (gated)\n\t\t{\n\t\t\tif (cost < best)",
            "traceRound(round,st.seed,stochastic,cost); if (gate) emit(gateCost); if (gated) { if (cost < best)",
        );
    assert_eq!(run.matches("traceRound(").count(), 1);
    let exe = format!("target/bvhopt-stage-{}", std::process::id());
    let path = format!("{exe}.inc");
    fs::write(
        &path,
        [
            part("static const uint32_t MAX_TREELET", "// PropagateHeight:"),
            part("void Optimizer::PropagateHeight(", "// reinsertion\n"),
            &serial,
            part("void Optimizer::OptExTreeletSweep(", "void Optimizer::Run("),
            &run,
            part("void DensityField::BeginBuild(", "// reference recovery"),
            part("static Optimizer::Ref RecoverRef(", "// ray sampling"),
            part("struct GeometryIssues", "static void ReportGeometry("),
            part("struct PrePass", "struct WideSettings"),
            part("struct SampleRNG", "// TreeDepth:"),
            part("struct RaySet", "// CountPassTests:"),
            part(
                "template <typename M> static void CountWideSteps(",
                "// per-layout plumbing",
            ),
            part(
                "static const tinybvh::MBVH<4>* WideBuild(",
                "// Every layout now has a cache",
            ),
            part("enum WideTargetId", "// Which effort settings"),
        ]
        .concat(),
    )
    .unwrap();
    let input = format!("{exe}.bin");
    fs::write(&input, mesh::corpus()).unwrap();
    let out = format!("{exe}.out");
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .arg(format!(
                "-DFIELD=\"{}\"",
                fs::canonicalize(&path).unwrap().display()
            ))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/bvhopt_stage.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    assert!(Command::new(&exe)
        .args([&input, SUZANNE, &out])
        .status()
        .unwrap()
        .success());
    let result = fs::read(&out).unwrap();
    for file in [input, path, out, exe] {
        fs::remove_file(file).unwrap();
    }
    result
}
#[path = "common/bvhopt_mesh.rs"]
mod mesh;
#[path = "../examples/bvhopt.rs"]
mod tool;
use tinybvh_rust::{Node, SahCosts};
use tool::candidates::{
    stage::{Options, Stage},
    Reference,
};
struct Reader<'a>(&'a [u8]);
impl Reader<'_> {
    fn word(&mut self) -> u32 {
        let (head, rest) = self.0.split_first_chunk().unwrap();
        self.0 = rest;
        u32::from_ne_bytes(*head)
    }
    fn score(&mut self, measured: bool) -> u64 {
        let rounded = self.word();
        if !measured {
            return (f32::from_bits(rounded) as f64).to_bits();
        }
        let (head, rest) = self.0.split_first_chunk().unwrap();
        self.0 = rest;
        let full = f64::from_ne_bytes(*head);
        assert_eq!((full as f32).to_bits(), rounded);
        full.to_bits()
    }
    fn vec(&mut self) -> [f32; 3] {
        std::array::from_fn(|_| f32::from_bits(self.word()))
    }
}
#[test]
fn stage() {
    let data = oracle();
    let mut input = Reader(&data);
    let small = tool::load(&mesh::corpus()).unwrap();
    let real = tool::load(&fs::read(SUZANNE).unwrap()).unwrap();
    let mut wins = [0; 2];
    let mut actions = [0; 3];
    let mut changes = [0; 4];
    let mut stale = 0;
    for (case, (mesh, filtered, guide, explode)) in [
        (&small, false, 0., true),
        (&small, false, 1., true),
        (&small, true, 0.5, false),
        (&small, true, 0.5, true),
        (&small, false, 1., true),
        (&real, false, 0.5, true),
        (&small, false, 0.5, false),
        (&small, false, 0.5, true),
    ]
    .into_iter()
    .enumerate()
    {
        let filter = tool::geometry::audit(mesh, filtered);
        let count = input.word();
        let slots = input.word();
        let nodes: Vec<_> = (0..count)
            .map(|_| Node {
                min: input.vec(),
                max: input.vec(),
                left_first: input.word(),
                tri_count: input.word(),
            })
            .collect();
        let mut refs: Vec<_> = (0..slots)
            .map(|_| Reference {
                min: input.vec(),
                max: input.vec(),
                prim: input.word(),
                clipped: true,
            })
            .collect();
        // 0 serial SAH, 1 exact EPO, 2 tied EPO with retries, 3 parallel reinsertion.
        // Replay the actual C++ fit rays to isolate gate arithmetic from
        // compiler-dependent argument evaluation in the sampler.
        let fit: Vec<_> = (0..input.word())
            .map(|_| (input.vec(), input.vec()))
            .collect();
        let modes = match case {
            0 | 1 => 1,
            _ => 12,
        };
        for mode in 0..modes {
            if case == 5 && (mode == 1 || mode == 2) {
                continue;
            }
            use tool::candidates::stage::{Rebuild, Schedule};
            let mut boxes = refs.clone();
            let mut trial = Stage::prepare_run(
                &nodes,
                &boxes,
                mesh,
                &filter,
                Options {
                    guide,
                    resolution: 12,
                    max_depth: 16,
                    explode,
                    costs: SahCosts {
                        intersection: 1.75,
                        traversal: 0.875,
                    },
                },
            )
            .unwrap();
            let gate = (mode >= 4).then(|| tool::candidates::stage::Gate {
                rays: &fit,
                target: tool::calibration::TARGETS[mode - 4].1,
                timing_runs: 0,
            });
            let s = Schedule {
                gate,
                leaf: gate.map_or(4, |g| match tool::geometry::budget(g.target) {
                    0 => 4,
                    n => n,
                }),
                seed: if mode == 1 { 0 } else { 0x12345678 },
                rounds: if mode == 0 || mode >= 3 { 3 } else { 6 },
                epo_gate: mode == 1 || mode == 2,
                fast_mu: (mode == 3 || (mode >= 4 && mode % 2 == 1)).then_some(3),
                patience: 2,
                anneal: if mode == 2 { 0. } else { 0.0125 },
                reinsert: if mode == 2 { 0 } else { 4 },
                sweeps: if mode == 2 { 0 } else { 2 },
                sizes: if case == 5 { (4, 5) } else { (6, 8) },
                agglom: if case == 5 { 0 } else { 12 },
                rebuild: Rebuild {
                    min: 8,
                    max: 80,
                    attempts: 3,
                    limit: if mode == 2 { 0 } else { 6 },
                    ..Default::default()
                },
                unsplit: mode != 2,
                exact: 7,
                ..Default::default()
            };
            let entry = input.score(gate.is_some());
            let context = format!("case {case} mode {mode}");
            let mut proposed = Vec::new();
            loop {
                let r = input.word();
                if r == u32::MAX {
                    break;
                }
                proposed.push((r, input.word(), input.word(), input.score(gate.is_some())));
            }
            let mut events = proposed.iter();
            let report = trial
                .run(
                    &mut boxes,
                    mesh,
                    &filter,
                    s,
                    |round, seed, random, cost| {
                        let &(r, key, stride, expected) = events.next().unwrap();
                        assert_eq!(
                            (round, seed, random as u32),
                            (r, key, stride),
                            "{context} round state"
                        );
                        assert_eq!(
                            cost.to_bits(),
                            expected,
                            "{context} round {round} score {cost} vs {}",
                            f64::from_bits(expected)
                        );
                    },
                    |tree| {
                        assert_eq!(tree.sah().to_bits(), input.word(), "{context} exact SAH");
                        for (i, n) in tree.nodes.iter().enumerate() {
                            if n.is_leaf() {
                                assert_eq!(i, input.word() as usize);
                                assert_eq!(
                                    tree.info[i].own.to_bits(),
                                    input.word(),
                                    "{context} own before collapse slot {i}"
                                );
                            }
                        }
                        assert_eq!(input.word(), u32::MAX);
                    },
                )
                .unwrap_or_else(|e| panic!("{context}: {e}"));
            assert_eq!(events.len(), 0);
            assert_eq!(report.entry.to_bits(), entry, "{context} entry");
            assert_eq!(
                input.word(),
                u32::MAX,
                "{context} end after {}",
                report.rounds
            );
            if mode == 2 {
                assert_eq!((report.rounds, report.undone), (3, 3));
            }
            assert_eq!(report.rounds as usize, proposed.len(), "{context} rounds");
            if s.epo_gate || s.gate.is_some() {
                let mut best = f64::from_bits(entry) as f32;
                let mut undone = 0;
                for &(_, _, _, bits) in &proposed {
                    let cost = f64::from_bits(bits) as f32;
                    if cost < best {
                        best = cost;
                    } else {
                        undone += 1;
                    }
                }
                assert_eq!(
                    (report.undone, report.score.to_bits()),
                    (undone, best.to_bits()),
                    "{context} rollback"
                );
            }
            assert_eq!(trial.sah().to_bits(), input.word(), "{context} final SAH");
            assert_eq!(boxes.len(), input.word() as usize, "{context} refs");
            for (j, r) in boxes.iter().enumerate() {
                assert_eq!(r.prim, input.word(), "{context} prim {j}");
            }
            assert_eq!(trial.nodes.len(), input.word() as usize, "{context} nodes");
            let mut walk = vec![0usize];
            let mut cursor = 0u32;
            while let Some(j) = walk.pop() {
                let n = trial.nodes[j];
                assert_eq!(j, input.word() as usize, "{context} order");
                assert_eq!(
                    n.min.map(f32::to_bits),
                    input.vec().map(f32::to_bits),
                    "{context} min {j}"
                );
                assert_eq!(
                    n.max.map(f32::to_bits),
                    input.vec().map(f32::to_bits),
                    "{context} max {j}"
                );
                assert_eq!(
                    [n.parent, n.left, n.right, n.first_tri, n.tri_count],
                    std::array::from_fn(|_| input.word()),
                    "{context} node {j}"
                );
                if n.is_leaf() {
                    assert_eq!(cursor, n.first_tri);
                    cursor += n.tri_count;
                } else {
                    walk.extend([n.right as usize, n.left as usize]);
                }
            }
            assert_eq!(cursor as usize, boxes.len());
            eprintln!(
                "{context} rounds {} undone {} exact {}",
                report.rounds, report.undone, report.bottom_wins
            );
        }
        let mut tree = Stage::prepare(
            &nodes,
            &refs,
            mesh,
            &filter,
            Options {
                guide,
                resolution: 12,
                max_depth: 16,
                explode,
                costs: SahCosts {
                    intersection: 1.75,
                    traversal: 0.875,
                },
            },
        )
        .unwrap();
        assert_eq!(tree.prim_area.to_bits(), input.word(), "case {case} area");
        assert_eq!(tree.lambda.to_bits(), input.word(), "case {case} lambda");
        assert_eq!(
            tree.repairs,
            [input.word(), input.word()],
            "case {case} repairs"
        );
        if case >= 6 {
            assert!(tree.repairs[0] > 0);
        }
        if case == 7 {
            assert!(tree.repairs[1] > 0);
        }
        for pass in 0..11 {
            if pass >= 8 {
                if pass == 8 {
                    changes[1] += tree.unsplit(&mut refs, mesh, &filter);
                } else if pass == 9 {
                    changes[3] += tree.exact_bottom(&mut refs, mesh, &filter, 8, 4);
                } else {
                    let before = tree.nodes.len();
                    tree.collapse(&mut refs, mesh, &filter, 4);
                    changes[2] += before - tree.nodes.len();
                }
                assert_eq!(
                    refs.len(),
                    input.word() as usize,
                    "case {case} pass {pass} compact"
                );
                // OptExExactBottom rewrites primIdx but leaves the auxiliary boxes
                // in their old slots. Compare the live order and the full multiset
                // of (original ID, box) pairs independently after this pass.
                let mut expected = Vec::new();
                let mut actual = Vec::new();
                for r in &refs {
                    assert_eq!(r.prim, input.word(), "case {case} pass {pass} primitive");
                    let id = input.word();
                    stale += usize::from(pass == 9 && r.prim != id);
                    expected.push((
                        id,
                        input.vec().map(f32::to_bits),
                        input.vec().map(f32::to_bits),
                    ));
                    actual.push((r.prim, r.min.map(f32::to_bits), r.max.map(f32::to_bits)));
                }
                if pass >= 9 {
                    expected.sort_unstable();
                    actual.sort_unstable();
                }
                assert!(
                    actual == expected,
                    "case {case} pass {pass} reference pairs"
                );
            } else if pass >= 6 {
                use tool::candidates::stage::Rebuild;
                changes[0] += tree.rebuild(
                    Rebuild {
                        min: 8,
                        max: 80,
                        attempts: 4,
                        limit: 12,
                        ..Default::default()
                    },
                    0x12345678,
                    if pass == 6 { 2. } else { 0. },
                );
            } else if pass >= 3 {
                let mut moves = 0u32;
                let stats = tree.reinsert(
                    if pass == 3 { 5 } else { 8 },
                    pass != 5,
                    pass == 4,
                    0x315acbf1,
                    if pass == 4 { 1.5 } else { 0. },
                    |id, a, b, delta, action| {
                        assert_eq!(
                            [id, a, b],
                            [input.word(), input.word(), input.word()],
                            "case {case} pass {pass} move {moves}"
                        );
                        let (bytes, tail) = input.0.split_first_chunk().unwrap();
                        input.0 = tail;
                        assert_eq!(
                            delta.to_bits(),
                            u64::from_ne_bytes(*bytes),
                            "case {case} pass {pass} move {moves} area"
                        );
                        assert_eq!(
                            action,
                            input.word(),
                            "case {case} pass {pass} move {moves} decision"
                        );
                        actions[action as usize] += 1;
                        moves += 1;
                    },
                );
                assert_eq!(input.word(), u32::MAX);
                assert_eq!(stats.annealed, input.word());
                assert_eq!(stats.uphill.to_bits(), input.word());
                assert_eq!(stats.repairs, input.word());
            } else if pass != 0 {
                let (tiny, large, agglom) = if case == 5 { (4, 5, 0) } else { (6, 8, 12) };
                let [dp, cluster] = tree.sweep(
                    tiny,
                    large,
                    agglom,
                    if pass == 1 { 2. } else { 0. },
                    0x12345678,
                );
                wins[0] += dp;
                wins[1] += cluster;
            }
            assert_eq!(tree.nodes.len(), input.word() as usize, "case {case} slots");
            assert_eq!(tree.order.len(), input.word() as usize);
            for (i, &id) in tree.order.iter().enumerate() {
                assert_eq!(id, input.word(), "case {case} pass {pass} order {i}");
            }
            for (i, (n, m)) in tree.nodes.iter().zip(&tree.info).enumerate() {
                // Compact copies the old second slot even when it becomes padding.
                if i == 1
                    && pass >= 8
                    && !tree.order.iter().any(|&p| {
                        let n = tree.nodes[p as usize];
                        n.left == 1 || n.right == 1
                    })
                {
                    input.0 = &input.0[64..];
                    continue;
                }
                assert_eq!(
                    n.min.map(f32::to_bits),
                    input.vec().map(f32::to_bits),
                    "case {case} min {i}"
                );
                assert_eq!(
                    n.max.map(f32::to_bits),
                    input.vec().map(f32::to_bits),
                    "case {case} max {i}"
                );
                for (name, value) in [
                    ("parent", n.parent),
                    ("left", n.left),
                    ("right", n.right),
                    ("first", n.first_tri),
                    ("count", n.tri_count),
                    ("cost", m.cost.to_bits()),
                    ("own", m.own.to_bits()),
                    ("refs", m.refs),
                    ("height", m.height),
                    ("depth", m.depth),
                ] {
                    assert_eq!(
                        value,
                        input.word(),
                        "case {case} pass {pass} node {i} {name}"
                    );
                }
                if n.is_leaf() && explode && pass < 9 {
                    assert_eq!(n.tri_count, 1);
                }
            }
            let mut seen = vec![false; tree.nodes.len()];
            let mut stack = vec![0usize];
            while let Some(i) = stack.pop() {
                assert!(!std::mem::replace(&mut seen[i], true));
                let n = tree.nodes[i];
                if !n.is_leaf() {
                    for child in [n.left as usize, n.right as usize] {
                        assert_eq!(tree.nodes[child].parent, i as u32);
                        assert_eq!(tree.info[child].depth, tree.info[i].depth + 1);
                        stack.push(child);
                    }
                }
            }
            assert_eq!(tree.info[0].refs, refs.len() as u32);
            if case <= 1 || case >= 6 {
                assert!(tree.info[0].height <= 16);
            }
            if case == 4 && pass < 8 {
                assert!(seen[1]);
            }
        }
    }
    eprintln!("reinsert outcomes {actions:?}");
    assert_eq!(stale, 9276);
    eprintln!("changes {changes:?}");
    assert!(changes.iter().all(|&n| n > 0));
    assert!(actions.iter().all(|&n| n > 0));
    assert!(wins.iter().all(|&n| n > 0), "{wins:?}");
    assert!(input.0.is_empty());
}
