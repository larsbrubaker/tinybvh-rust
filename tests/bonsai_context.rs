use std::{cell::RefCell, collections::VecDeque, process::Command};
use tinybvh_rust::{
    BonsaiOptions, BonsaiTopTree, BuildSettings, Bvh, BvhContext, SahCosts, SimdBuilder, Triangle,
};

type Job = Box<dyn FnOnce() + Send>;
thread_local! {
    static PENDING: RefCell<VecDeque<Job>> = const { RefCell::new(VecDeque::new()) };
    static EVENTS: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
}

fn inline(job: Job) {
    EVENTS.with_borrow_mut(|events| events.push(-1));
    job();
}
fn defer(job: Job) {
    EVENTS.with_borrow_mut(|events| events.push(-1));
    PENDING.with_borrow_mut(|jobs| jobs.push_back(job));
}
fn barrier() {
    EVENTS.with_borrow_mut(|events| events.push(-2));
    while let Some(job) = PENDING.with_borrow_mut(VecDeque::pop_front) {
        job();
    }
}

fn read<const N: usize>(bytes: &mut &[u8]) -> [u8; N] {
    let (value, rest) = bytes.split_first_chunk().unwrap();
    *bytes = rest;
    *value
}

fn reverse(n: u32, body: &(dyn Fn(u32) + Sync)) {
    EVENTS.with_borrow_mut(|events| events.push(n as i32));
    (0..n).rev().for_each(body);
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Below,
    Inline,
    Fifo,
    Disabled,
    NoSpawn,
    NoBarrier,
    NoLoop,
    Single,
    Presplit,
    Capped,
    Sweep,
    Hploc,
    Cheapest,
    ShortInline,
    ShortFifo,
    EqualPriority,
    HQInline,
    HQFifo,
    HQDisabled,
    HQFallback,
    HQNoLoop,
}

#[test]
fn native_bonsai_follows_the_callers_subtree_order() {
    check_bonsai(None, None);
}

#[test]
fn custom_slicing_reaches_bonsai_top_and_fallback() {
    check_bonsai(Some(tinybvh_rust::SimdSlicing::new(11, 0)), None);
}

#[test]
fn custom_preparation_reaches_small_partitions_and_final_remap() {
    for prep in [(1024, 7), (10200, 12), (1000, 1)] {
        check_bonsai(None, Some(prep));
    }
}

fn check_bonsai(slicing: Option<tinybvh_rust::SimdSlicing>, prep: Option<(u32, u32)>) {
    use Mode::*;
    let Some(builder) = SimdBuilder::native() else {
        return;
    };
    let mut compiler = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()));
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return;
        }
        compiler.args(["-mavx2", "-mfma"]);
    }
    if slicing.is_some() {
        compiler.args(["-DMT_SIMD_MAX_SLICES=11", "-DMT_SIMD_SLICE_THRESHOLD=0"]);
    }
    if let Some((size, cap)) = prep {
        compiler
            .arg(format!("-DMT_PREP_TASK_PRIMS={size}"))
            .arg(format!("-DMT_PREP_MAX_TASKS={cap}"));
    }
    let exe = format!(
        "target/bonsai-context-{}-{}-{}",
        std::process::id(),
        slicing.is_some(),
        prep.map_or(0, |p| p.0)
    );
    assert!(compiler
        .args([
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-pthread",
            "-Icpp-reference",
            "tests/bonsai_context.cpp",
            "-o",
            &exe
        ])
        .status()
        .unwrap()
        .success());
    let out = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut oracle = out.stdout.as_slice();
    let mut errors = Vec::new();

    let mut mesh: Vec<Triangle> = (0..110013)
        .map(|i| {
            let source = (i * 7919) % 10000;
            let j = if i % 3 != 0 {
                source
            } else {
                94 + source % 28 + 125 * (58 + source / 28 % 21)
            };
            let x = (j % 125) as f32 * 2.;
            let y = (j / 125) as f32 * 2.;
            let z = (j % 7) as f32 / 8.;
            [
                [x, y, z],
                [x + if i % 200 == 0 { 128. } else { 1. }, y, z],
                [x, y + 1., z],
            ]
        })
        .collect();
    for mode in [
        Below,
        Inline,
        Fifo,
        Disabled,
        NoSpawn,
        NoBarrier,
        NoLoop,
        Single,
        Presplit,
        Capped,
        Sweep,
        Hploc,
        Cheapest,
        HQInline,
        HQFifo,
        HQDisabled,
        HQNoLoop,
        ShortInline,
        ShortFifo,
        EqualPriority,
        HQFallback,
    ] {
        if mode == ShortInline {
            for tri in mesh.iter_mut().step_by(200) {
                tri[1][0] = tri[0][0] + 1.;
            }
        }
        if mode == HQFallback {
            let first = mesh[0];
            mesh.fill(first);
        }
        let n = match mode {
            Below => 49999,
            Inline | ShortInline => 50000,
            Fifo | ShortFifo | HQInline | HQFifo => 110013,
            _ => 50011,
        };
        let ctx = BvhContext {
            spawn: match mode {
                NoSpawn => None,
                Fifo | ShortFifo | NoLoop | HQFifo | HQNoLoop => Some(&defer),
                _ => Some(&inline),
            },
            barrier: if mode == NoBarrier {
                None
            } else {
                Some(&barrier)
            },
            parallel_for: match mode {
                NoLoop | HQNoLoop => None,
                _ => Some(&reverse),
            },
        };
        let settings = BuildSettings {
            costs: SahCosts {
                traversal: 1.25,
                intersection: 1.75,
            },
            simd: Some(builder),
            binned_bvh: false,
            use_spatial_splits: matches!(
                mode,
                HQInline | HQFifo | HQDisabled | HQNoLoop | HQFallback
            ),
            bonsai: BonsaiOptions {
                grid_prims: match mode {
                    Single => n as u32,
                    Capped => 128,
                    _ => (n / 10) as u32,
                },
                prune_factor: if matches!(mode, Inline | ShortInline) {
                    0.
                } else {
                    0.1
                },
                top_tree: match mode {
                    Sweep => BonsaiTopTree::FullSweep,
                    Hploc => BonsaiTopTree::Hploc,
                    Cheapest => BonsaiTopTree::Cheapest,
                    _ => BonsaiTopTree::Binned,
                },
            },
            presplit_factor: matches!(mode, Presplit | EqualPriority).then_some(0.03),
            presplit_post_pass: false,
            keep_splitting: matches!(mode, Fifo | ShortFifo),
            threads: usize::from(matches!(mode, Disabled | HQDisabled)),
            ..BuildSettings::default()
        };
        let slicing = prep
            .map(|(size, cap)| tinybvh_rust::SimdSlicing::default().with_preparation(size, cap))
            .or(slicing);
        let build = |ctx: &BvhContext<'static>| match slicing {
            Some(policy) => policy.build(&mesh[..n], settings, Some(ctx)),
            None => Bvh::build_configured_with_context(&mesh[..n], settings, ctx),
        };
        let mut tree = build(&ctx);
        assert!(PENDING.with_borrow(VecDeque::is_empty));
        let label = format!("{builder:?} {mode:?}");
        let events = EVENTS.take();
        let expected: Vec<_> = std::iter::from_fn(|| {
            let event = i32::from_ne_bytes(read(&mut oracle));
            (event != 0).then_some(event)
        })
        .collect();
        // Independent checks ensure the fixture actually reaches the intended
        // branch of the C++ scheduler. Negative events are spawn and barrier.
        if let Some((size, cap)) = prep {
            let jobs = (n as u32 / size).clamp(1, cap) as i32;
            match mode {
                Below | Disabled | HQDisabled | NoSpawn | NoBarrier => assert!(expected.is_empty()),
                NoLoop | HQNoLoop => assert!(expected.iter().all(|&v| v < 0)),
                HQFifo | HQInline if jobs > 1 => {
                    assert!(expected.starts_with(&[jobs, jobs, jobs, jobs, jobs, -1]));
                    assert!(expected.ends_with(&[-2, -2, jobs]));
                }
                Single if jobs == 1 => assert_eq!(expected[0], 24),
                _ if jobs > 1 => assert_eq!(expected[0], jobs),
                _ => {}
            }
        } else if slicing.is_some() {
            match mode {
                Single => assert!(expected.starts_with(&[3, 11])),
                HQFallback => assert!(expected.starts_with(&[3, 3, -2, 11])),
                Capped => assert!(expected.starts_with(&[3, 3, 3, 128, 128, 128, 11])),
                Below | Disabled | HQDisabled | NoSpawn | NoBarrier => assert!(expected.is_empty()),
                _ => {}
            }
        } else {
            match mode {
                HQInline | HQFifo => {
                    assert!(expected.starts_with(&[6, 6, 6, 6, 6, -1]));
                    assert!(expected.ends_with(&[6, 128, 128, 128, -2, -2, 6]));
                    // The larger child runs either immediately or inside the barrier.
                    assert_eq!(expected.windows(2).any(|w| w == [-2, 4]), mode == HQFifo);
                }
                HQFallback => {
                    assert!(expected.starts_with(&[3, 3, -2, 24]));
                    assert!(expected.ends_with(&[-2, 3]));
                }
                Below | Disabled | HQDisabled | NoSpawn | NoBarrier => assert!(expected.is_empty()),
                Capped => assert_eq!(expected, [3, 3, 3, 128, 128, 128, -2, -2]),
                Single => assert!(expected.starts_with(&[3, 24])),
                NoLoop | HQNoLoop => {
                    assert!(expected.iter().all(|&v| v < 0) && expected.contains(&-1))
                }
                Fifo | ShortFifo => {
                    assert!(expected.starts_with(&[6, 6, 6, -1]));
                    assert!(expected.windows(2).any(|w| w == [-2, -1]));
                }
                Sweep | Hploc => assert!(expected.ends_with(&[9, 9, -2])),
                _ => {
                    assert!(expected.starts_with(&[3, 3, 3, -1]));
                    assert!(expected.ends_with(&[-2, -2]));
                }
            }
        }
        if events != expected {
            errors.push(format!("{label}: Rust {events:?}, C++ {expected:?}"));
        }
        let mut word = || u32::from_ne_bytes(read(&mut oracle));
        assert_eq!(tree.nodes().len(), word() as usize, "{label}");
        let ids = tree.primitive_indices();
        assert_eq!(ids.len(), word() as usize, "{label}");
        // The presplit budget is an upper bound. Equal priorities round down
        // to zero shares, while the sparse long triangles get extra pieces.
        if settings.use_spatial_splits && mode != HQFallback {
            assert!(ids.len() > n && ids.len() <= n + n / 2);
        } else if mode == Presplit {
            assert!(n < ids.len() && ids.len() <= n + n * 3 / 100);
        } else {
            assert_eq!(ids.len(), n, "{label}");
        }
        let mut image = Vec::new();
        tree.save(&mut image, false).unwrap();
        for flag in [
            tree.is_refittable(),
            tree.has_ordered_nodes(),
            tree.may_have_holes(),
            tree.is_over_indices(),
            tree.is_over_aabbs(),
            image[20] != 0, // header + count + BVHBase::threadedBuild
        ] {
            assert_eq!(flag as u32, word(), "{label}");
        }
        // File prefix (8 bytes), then the two native BVH build counters.
        for (field, at) in [("newNodePtr", 272), ("nextFrag", 276)] {
            let actual = u32::from_ne_bytes(image[at..at + 4].try_into().unwrap());
            assert_eq!(actual, word(), "{label} {field}");
        }
        let mut mismatch = false;
        for (i, node) in tree.nodes().iter().enumerate() {
            if i == 1 {
                continue;
            }
            let actual = [
                node.min[0].to_bits(),
                node.min[1].to_bits(),
                node.min[2].to_bits(),
                node.max[0].to_bits(),
                node.max[1].to_bits(),
                node.max[2].to_bits(),
                node.left_first,
                node.tri_count,
            ];
            let expected = std::array::from_fn(|_| word());
            if !mismatch && actual != expected {
                errors.push(format!(
                    "{label} node={i}: Rust {actual:?}, C++ {expected:?}"
                ));
                mismatch = true;
            }
        }
        let mut seen = vec![false; n];
        for (i, &id) in ids.iter().enumerate() {
            assert_eq!(id, word(), "{label} primitive={i}");
            seen[id as usize] = true;
        }
        assert!(seen.into_iter().all(|v| v), "{label} lost a triangle");
        if matches!(mode, Fifo | Capped | HQFifo) {
            // Parallel cell claims can assign different physical sibling pairs.
            // The primitive order and compacted tree must still agree exactly.
            let mut builds = vec![build(&BvhContext::default())];
            if let Some(policy) = slicing {
                builds.push(policy.build(
                    &mesh[..n],
                    BuildSettings {
                        threads: 4,
                        ..settings
                    },
                    None,
                ));
            }
            for other in &builds {
                assert_eq!(other.primitive_indices(), ids);
            }
            tree.compact_with_threads(1);
            for mut pooled in builds {
                pooled.compact_with_threads(1);
                assert_eq!(pooled.primitive_indices(), tree.primitive_indices());
                assert_eq!(pooled.nodes().len(), tree.nodes().len());
                for (i, (a, b)) in pooled.nodes().iter().zip(tree.nodes()).enumerate() {
                    if i == 1 {
                        continue;
                    }
                    assert_eq!(
                        a.min.map(f32::to_bits),
                        b.min.map(f32::to_bits),
                        "{label} {i}"
                    );
                    assert_eq!(
                        a.max.map(f32::to_bits),
                        b.max.map(f32::to_bits),
                        "{label} {i}"
                    );
                    assert_eq!(
                        (a.left_first, a.tri_count),
                        (b.left_first, b.tri_count),
                        "{label} {i}"
                    );
                }
            }
        }
    }
    assert!(oracle.is_empty());
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}
