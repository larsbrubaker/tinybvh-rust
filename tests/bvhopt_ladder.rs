use std::{fs, process::Command};

fn oracle() -> Vec<u8> {
    let src = fs::read_to_string("cpp-reference/tools/bvhopt.cpp").unwrap();
    let part = |a: &str, b: &str| {
        let tail = &src[src.find(a).unwrap()..];
        &tail[..tail.find(b).unwrap()]
    };
    let ladder = part("struct CandidateStats", "// The baseline every result").replace(
        "if (r == 0 || score < bestScore)",
        "emit(score); if (r == 0 || score < bestScore)",
    );
    let ladder = ladder.replace(
        "cost[k] = gate->Score( verbose );",
        "cost[k] = gate->Score( verbose ); emit(cost[k]);",
    );
    // BuildHQ can reuse a previous splice's live slot one as padding.
    // RebuildSubtrees scans every slot, including this now detached slot.
    // Initialize only the reserved slot between Build and the prepass.
    let ladder = ladder.replace(
        "if (pre.on) RebuildSubtrees( bvh, pre );",
        "if (pre.on) { bvh.bvhNode[1] = {}; RebuildSubtrees( bvh, pre ); }",
    );
    assert_eq!(ladder.matches("bvh.bvhNode[1] = {};").count(), 1);
    // The prepass may use slot one. Allow Compact's extra reserved node.
    let ladder = ladder.replace(
        "tinybvh::BVH_Verbose verbose;",
        r#"tinybvh::BVH_Verbose verbose;
           verbose.context.malloc=[](size_t n,void*) {
               return tinybvh::malloc64(n+sizeof(tinybvh::BVH_Verbose::BVHNode));
           };"#,
    );
    assert_eq!(ladder.matches("verbose.context.malloc").count(), 2);
    assert_eq!(ladder.matches("emit(cost[k])").count(), 1);
    assert_eq!(ladder.matches("emit(score)").count(), 1);
    let exe = format!("target/bvhopt-ladder-{}", std::process::id());
    let path = format!("{exe}.inc");
    fs::write(
        &path,
        [
            part("static const uint32_t MAX_TREELET", "// reference recovery"),
            part("static Optimizer::Ref RecoverRef(", "// ray sampling"),
            part("struct GeometryIssues", "static void ReportGeometry("),
            part("struct CandidateInfo", "struct WideSettings"),
            part("struct SampleRNG", "static double MeasureTraversal("),
            part("struct RaySet", "// CountPassTests:"),
            part(
                "template <typename M> static void CountWideSteps(",
                "// per-layout plumbing",
            ),
            part(
                "static const tinybvh::MBVH<4>* WideBuild(",
                "// Every layout now has a cache",
            ),
            part("enum WideTargetId", "// cost model calibration"),
            &ladder,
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
                "tests/bvhopt_ladder.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    assert!(Command::new(&exe)
        .args([&input, &out, "cpp-reference/testdata/suzanne.bin"])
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
use tool::candidates::{
    self,
    stage::{Effort, Gate, Ladder, Metric, Options, Profile, Schedule},
    Search,
};
#[test]
fn climb() {
    let bytes = oracle();
    let mut words = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| u32::from_ne_bytes(*v));
    let mut word = || words.next().unwrap();
    for real in [false, true] {
        let tris = tool::load(&if real {
            fs::read("cpp-reference/testdata/suzanne.bin").unwrap()
        } else {
            mesh::corpus()
        })
        .unwrap();
        let fit: Vec<_> = (0..word())
            .map(|_| {
                let mut vec = || std::array::from_fn(|_| f32::from_bits(word()));
                (vec(), vec())
            })
            .collect();
        for index in [0, 2, 5, 6, 7] {
            if real && index > 2 {
                continue;
            }
            let target = tool::calibration::TARGETS[index].1;
            let limit = tool::geometry::budget(target);
            for guided in [false, true] {
                for metric in [Metric::Sah, Metric::Epo, Metric::RayCost] {
                    let epo = metric == Metric::Epo;
                    let ray = metric == Metric::RayCost;
                    if (guided && ray) || (real && !ray) {
                        continue;
                    }
                    let gate = ray.then_some(Gate {
                        rays: &fit,
                        target,
                        timing_runs: 0,
                    });
                    let filter = tool::geometry::audit(&tris, epo);
                    let search = Search {
                        prepass: real,
                        ..Default::default()
                    };
                    for (i, t) in candidates::run_scored(&tris, &filter, limit, search, gate, Ok)
                        .into_iter()
                        .enumerate()
                    {
                        if real && i == 0 {
                            continue;
                        }
                        let t = t.unwrap();
                        if ray && i == 1 {
                            if real {
                                assert!(t.gain > 0.);
                            }
                            for value in t.top_costs.unwrap() {
                                assert_eq!(
                                    value.to_bits(),
                                    u64::from(word()) | (u64::from(word()) << 32),
                                    "target {index} top"
                                );
                            }
                        }
                        let msg = format!(
                            "{} limit {limit} epo {epo} ray {ray} guided {guided}",
                            t.name
                        );
                        let climb = Ladder {
                            top: if real {
                                Profile::Fast
                            } else {
                                Profile::Extreme
                            },
                            metric,
                            options: Options {
                                guide: if guided {
                                    if epo {
                                        1.
                                    } else {
                                        0.
                                    }
                                } else {
                                    0.5
                                },
                                resolution: 12,
                                ..Default::default()
                            },
                            schedule: Schedule {
                                gate,
                                epo_gate: guided && epo,
                                leaf: if limit == 0 { u32::MAX } else { limit },
                                ..Default::default()
                            },
                            user: Effort {
                                rounds: Some(if real { 0 } else { 2 }),
                                reinsert: Some(4),
                                sizes: Some((5, 6)),
                                exact: Some(if real { 0 } else { 7 }),
                                ..Default::default()
                            },
                        };
                        let result = climb.run(&t, &tris, &filter).unwrap();
                        for (i, cost) in result.scores.iter().enumerate() {
                            assert_eq!(cost.to_bits(), word(), "{msg} rung {i}");
                        }
                        assert_eq!(result.best as u32, word(), "{msg} winner");
                        assert_eq!(result.sah.to_bits(), word(), "{msg} SAH");
                        assert_eq!(result.epo.to_bits(), word(), "{msg} EPO");
                        assert_eq!(result.depth, word(), "{msg} depth");
                        assert_eq!(result.nodes.len(), word() as usize, "{msg} count");
                        assert_eq!(result.ids.len(), word() as usize, "{msg} refs");
                        for (i, n) in result.nodes.iter().enumerate() {
                            if i == 1 {
                                continue;
                            }
                            for v in n.min.into_iter().chain(n.max) {
                                assert_eq!(v.to_bits(), word(), "{msg} bounds {i}");
                            }
                            assert_eq!(
                                (n.left_first, n.tri_count),
                                (word(), word()),
                                "{msg} link {i}"
                            );
                        }
                        for id in result.ids {
                            assert_eq!(id, word(), "{msg} id");
                        }
                    }
                }
            }
        }
    }
    assert_eq!(words.len(), 0);
}

// A tie across three identical searches must preserve the earliest tree.
#[test]
fn equal_scores_keep_fast() {
    let tris = tool::load(&mesh::corpus()).unwrap();
    let filter = Default::default();
    let t = candidates::run(
        &tris,
        &filter,
        4,
        Search {
            count: 1,
            ..Default::default()
        },
        |t| t,
    )
    .pop()
    .unwrap();
    let mut climb = Ladder {
        top: Profile::Fast,
        metric: Metric::Sah,
        options: Options {
            guide: 0.,
            ..Default::default()
        },
        schedule: Schedule::default(),
        user: Effort {
            rounds: Some(0),
            exact: Some(0),
            ..Default::default()
        },
    };
    let fast = climb.run(&t, &tris, &filter).unwrap();
    for (top, count) in [(Profile::Hq, 2), (Profile::Extreme, 3)] {
        climb.top = top;
        let result = climb.run(&t, &tris, &filter).unwrap();
        assert_eq!(result.scores, vec![fast.scores[0]; count]);
        assert_eq!(result.best, 0);
        assert_eq!(result.ids, fast.ids);
        assert_eq!(result.nodes, fast.nodes);
    }
}
