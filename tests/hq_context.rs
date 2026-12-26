use std::{cell::RefCell, collections::VecDeque, process::Command};
use tinybvh_rust::{BuildSettings, BvhContext, SahCosts};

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
    Wide,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Profile {
    Default,
    Custom,
    Indexed,
}

macro_rules! cases {
    ($api:path, $f:ty, $i:ty, $oracle:ident, $errors:ident, $profile:ident) => {{
        use $api as b;
        use Mode::*;
        let mesh: Vec<b::Triangle> = (0..50011)
            .map(|i| {
                let j = (i * 7919) % 10000;
                let x = (j % 125) as $f * 2.;
                let (x, end) = if i % 193 == 0 {
                    (0., 250.)
                } else {
                    (x, x + 1.)
                };
                let y = (j / 125) as $f * 2.;
                let z = (j % 7) as $f / 8.;
                [[x, y, z], [end, y, z], [x, y + 1., z]]
            })
            .collect();
        for mode in [Below, Inline, Fifo, Disabled, NoSpawn, NoBarrier, NoLoop, Wide] {
            let n = match mode {
                Below => 49999,
                Inline => 50000,
                _ => 50011,
            };
            let ctx = BvhContext {
                spawn: match mode {
                    NoSpawn => None,
                    Fifo | NoLoop => Some(&defer),
                    _ => Some(&inline),
                },
                barrier: if mode == NoBarrier {
                    None
                } else {
                    Some(&barrier)
                },
                parallel_for: if mode == NoLoop { None } else { Some(&reverse) },
            };
            let settings = BuildSettings {
                simd: None,
                costs: SahCosts {
                    traversal: 1.25,
                    intersection: 1.75,
                },
                use_spatial_splits: true,
                keep_splitting: mode == Fifo,
                min_spatial_overlap: if mode == Fifo { -1. } else { 1e-3 },
                hq_bins: if mode == Wide { 256 } else { 13 },
                hq_odd_even: true,
                hq_leaf_prims: 4,
                threads: usize::from(mode == Disabled),
                ..BuildSettings::default()
            };
            let mut faces: Vec<[$i; 3]> = Vec::new();
            let mut records = Vec::new();
            if $profile == Profile::Indexed {
                faces.extend((0..n).map(|i| std::array::from_fn(|j| (3*n-1-3*i-j) as $i)));
                for &[x,y,z] in mesh[..n].as_flattened() {
                    for v in [x,y,z,123.] { records.extend(v.to_ne_bytes()); }
                }
            }
            let build = |ctx: &BvhContext<'static>| match $profile {
                Profile::Default => b::Bvh::build_scalar_with_context(&mesh[..n], settings, ctx),
                Profile::Custom => {
                    let slicing = tinybvh_rust::HqSlicing::new(12000, 5000, 9).with_preparation(7000, 5);
                    b::Bvh::build_hq_with_context(&mesh[..n], settings, slicing, ctx)
                }
                Profile::Indexed => {
                    let slicing = tinybvh_rust::HqSlicing::new(50000, 1200, 41).with_preparation(7000, 1);
                    if matches!(mode, Inline | Wide | NoLoop) {
                        let view = b::VertexSlice::new(&records, n*3, 4*size_of::<$f>()).unwrap();
                        b::Bvh::build_hq_strided_with_context(view, Some(&faces), settings, slicing, ctx)
                    } else {
                        b::Bvh::build_hq_indexed_with_context(mesh[..n].as_flattened(), &faces, settings, slicing, ctx)
                    }
                }
            };
            let tree = build(&ctx);
            assert!(PENDING.with_borrow(VecDeque::is_empty));
            let label = format!("{} {mode:?}", stringify!($f));
            let events = EVENTS.take();
            let expected: Vec<_> = std::iter::from_fn(|| {
                let event = i32::from_ne_bytes(read(&mut $oracle));
                (event != 0).then_some(event)
            })
            .collect();
            if mode == Fifo {
                let prefix: &[i32] = match $profile {
                    Profile::Default => &[3,6,18],
                    Profile::Custom => &[5,9,27],
                    Profile::Indexed => &[41,123],
                };
                assert!(expected.starts_with(prefix));
                let deferred: &[i32] = if $profile == Profile::Custom { &[-2, 5, 15, -1] } else { &[-2, -1] };
                assert!(expected.windows(deferred.len()).any(|v| v == deferred));
            }
            if events != expected {
                $errors.push(format!("{label}: Rust {events:?}, C++ {expected:?}"));
            }
            let mut word = || <$i>::from_ne_bytes(read(&mut $oracle));
            assert_eq!(tree.nodes().len(), word() as usize, "{label}");
            let ids = tree.primitive_indices();
            assert_eq!(ids.len(), word() as usize, "{label}");
            assert!(ids.len() > n, "{label} requires fragment duplication");
            for flag in [
                tree.is_refittable(),
                tree.has_ordered_nodes(),
                tree.may_have_holes(),
                tree.is_over_indices(),
                tree.is_over_aabbs(),
            ] {
                assert_eq!(flag as $i, word(), "{label}");
            }
            let mut image = Vec::new();
            tree.save(&mut image, false).unwrap();
            let width = size_of::<$i>();
            let start = 4 + width + if width == 4 { 264 } else { 320 };
            for (field, at) in [("newNodePtr", start), ("nextFrag", start + width)] {
                let actual = <$i>::from_ne_bytes(image[at..at + width].try_into().unwrap());
                assert_eq!(actual, word(), "{label} {field}");
            }
            for (i, node) in tree.nodes().iter().enumerate() {
                if i == 1 {
                    continue;
                }
                for (k, v) in node.min.into_iter().chain(node.max).enumerate() {
                    assert_eq!(v.to_bits(), word(), "{label} node={i} bound={k}");
                }
                assert_eq!(node.left_first, word(), "{label} node={i} link");
                assert_eq!(node.tri_count, word(), "{label} node={i} count");
            }
            let mut seen = vec![false; n];
            for (i, &id) in ids.iter().enumerate() {
                assert_eq!(id, word(), "{label} primitive={i}");
                seen[id as usize] = true;
            }
            assert!(seen.into_iter().all(|v| v), "{label} lost a triangle");
            if matches!(mode, Fifo | Wide) {
                // The built-in pool can finish siblings in a different order.
                // After compaction its physical output must still match.
                let pooled = build(&BvhContext::default());
                assert_eq!(pooled.primitive_indices(), ids);
                assert_eq!(pooled.nodes().len(), tree.nodes().len());
                for (i, (a, b)) in pooled.nodes().iter().zip(tree.nodes()).enumerate() {
                    if i == 1 { continue; }
                    assert_eq!(a.min.map(<$f>::to_bits), b.min.map(<$f>::to_bits), "{label} {i}");
                    assert_eq!(a.max.map(<$f>::to_bits), b.max.map(<$f>::to_bits), "{label} {i}");
                    assert_eq!((a.left_first, a.tri_count), (b.left_first, b.tri_count));
                }
            }
        }
    }};
}

#[test]
fn spatial_splits_follow_context_through_compaction() {
    compare(Profile::Default);
}

#[test]
fn custom_preparation_and_spatial_slices() {
    compare(Profile::Custom);
}

#[test]
fn indexed_single_preparation_and_large_slice_budget() {
    compare(Profile::Indexed);
}

fn compare(profile: Profile) {
    let flags = match profile {
        Profile::Default => vec![],
        Profile::Indexed => vec![
            "-DTEST_HQ_INDEXED",
            "-DMT_PREP_TASK_PRIMS=7000",
            "-DMT_PREP_MAX_TASKS=1",
            "-DMT_HQ_BIN_THRESHOLD=50000",
            "-DMT_HQ_SLICE_PRIMS=1200",
            "-DMT_HQ_MAX_SLICES=41",
        ],
        Profile::Custom => vec![
            "-DMT_PREP_TASK_PRIMS=7000",
            "-DMT_PREP_MAX_TASKS=5",
            "-DMT_HQ_BIN_THRESHOLD=12000",
            "-DMT_HQ_SLICE_PRIMS=5000",
            "-DMT_HQ_MAX_SLICES=9",
        ],
    };
    let exe = format!("target/hq-context-{}-{profile:?}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args(flags)
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/hq_context.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let out = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut oracle = out.stdout.as_slice();
    let mut errors = Vec::new();
    cases!(tinybvh_rust, f32, u32, oracle, errors, profile);
    cases!(tinybvh_rust::double, f64, u64, oracle, errors, profile);
    assert!(oracle.is_empty());
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}
