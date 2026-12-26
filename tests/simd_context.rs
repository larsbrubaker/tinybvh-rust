use std::{cell::RefCell, collections::VecDeque, process::Command};
use tinybvh_rust::{BuildSettings, Bvh, BvhContext, SahCosts, SimdBuilder, Triangle};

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

// The FIFO controls subtree allocation. Indexed loops have separate output
// slots and can run concurrently without changing node or primitive order.
fn concurrent(n: u32, body: &(dyn Fn(u32) + Sync)) {
    EVENTS.with_borrow_mut(|events| events.push(n as i32));
    std::thread::scope(|scope| {
        for i in (0..n).rev() {
            scope.spawn(move || body(i));
        }
    });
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
}

#[test]
fn native_binned_simd_follows_the_callers_subtree_order() {
    check_slicing(24, 50000, None);
}

#[test]
fn custom_simd_slices_follow_depth_and_strict_threshold() {
    check_slicing(7, 12500, None);
    check_slicing(257, 50000, None);
}

#[test]
fn custom_preparation_is_independent_of_subtree_slicing() {
    check_slicing(7, 12500, Some((10_000, 9)));
}

fn check_slicing(max_slices: u32, threshold: u32, prep: Option<(u32, u32)>) {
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
    let exe = format!(
        "target/simd-context-{}-{max_slices}-{}",
        std::process::id(),
        prep.is_some()
    );
    if let Some((size, cap)) = prep {
        compiler
            .arg(format!("-DMT_PREP_TASK_PRIMS={size}"))
            .arg(format!("-DMT_PREP_MAX_TASKS={cap}"));
    }
    if max_slices != 24 {
        compiler
            .arg(format!("-DMT_SIMD_MAX_SLICES={max_slices}"))
            .arg(format!("-DMT_SIMD_SLICE_THRESHOLD={threshold}"));
    }
    assert!(compiler
        .args([
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-pthread",
            "-Icpp-reference",
            "tests/simd_context.cpp",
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

    let mesh: Vec<Triangle> = (0..110013)
        .map(|i| {
            let j = (i * 7919) % 10000;
            let x = (j % 125) as f32 * 2.;
            let y = (j / 125) as f32 * 2.;
            let z = (j % 7) as f32 / 8.;
            [[x, y, z], [x + 1., y, z], [x, y + 1., z]]
        })
        .collect();
    for mode in [Below, Inline, Fifo, Disabled, NoSpawn, NoBarrier, NoLoop] {
        let n = match mode {
            Below => 49999,
            Inline => 50000,
            Fifo => 110013,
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
            parallel_for: match mode {
                NoLoop => None,
                Fifo if max_slices <= 24 => Some(&concurrent),
                _ => Some(&reverse),
            },
        };
        let settings = BuildSettings {
            costs: SahCosts {
                traversal: 1.25,
                intersection: 1.75,
            },
            simd: Some(builder),
            binned_bvh: true,
            keep_splitting: mode == Fifo,
            threads: usize::from(mode == Disabled),
            ..BuildSettings::default()
        };
        let tree = if max_slices == 24 {
            Bvh::build_configured_with_context(&mesh[..n], settings, &ctx)
        } else {
            let policy = tinybvh_rust::SimdSlicing::new(max_slices, threshold);
            let policy = if let Some((size, cap)) = prep {
                policy.with_preparation(size, cap)
            } else {
                policy
            };
            policy.build(&mesh[..n], settings, Some(&ctx))
        };
        assert!(PENDING.with_borrow(VecDeque::is_empty));
        let label = format!("{builder:?} {mode:?}");
        let events = EVENTS.take();
        let expected: Vec<_> = std::iter::from_fn(|| {
            let event = i32::from_ne_bytes(read(&mut oracle));
            (event != 0).then_some(event)
        })
        .collect();
        let (small, large) = if prep.is_some() { (5, 9) } else { (3, 6) };
        match mode {
            Below | Disabled | NoSpawn | NoBarrier => assert!(expected.is_empty()),
            Inline if threshold == 50000 => assert!(expected.starts_with(&[3, -1])),
            Inline => assert!(expected.starts_with(&[small, max_slices as i32])),
            Fifo => {
                assert!(expected.starts_with(&[large, max_slices as i32]));
                // A queued child bins its 50k+ primitives during the barrier.
                assert!(expected
                    .windows(2)
                    .any(|w| w == [-2, max_slices as i32 - 2]));
            }
            NoLoop => assert!(expected.windows(2).any(|w| w == [-2, -1])),
        }
        if events != expected {
            errors.push(format!("{label}: Rust {events:?}, C++ {expected:?}"));
        }
        let mut word = || u32::from_ne_bytes(read(&mut oracle));
        assert_eq!(tree.nodes().len(), word() as usize, "{label}");
        let ids = tree.primitive_indices();
        assert_eq!(ids.len(), word() as usize, "{label}");
        assert_eq!(ids.len(), n, "{label}");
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
    }
    assert!(oracle.is_empty());
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}

// Exercise the portable AVX implementation even on ARM. The reference path
// uses separate local scratch, the handle uses one caller allocation.
#[test]
fn avx_supplied_storage_matches_owned_spans_under_deferred_jobs() {
    use std::sync::{Arc, Mutex};
    use tinybvh_rust::{c_api::*, CpuKernel};
    #[derive(Default)]
    struct Pool(Mutex<Vec<HandlePart>>);
    impl HandleAllocator for Pool {
        fn allocate<T>(&self, part: HandlePart) -> Option<Vec<T>> {
            Some(Vec::with_capacity(part.count()))
        }
        fn release<T>(&self, part: HandlePart, drop_vec: Vec<T>) {
            assert_eq!(drop_vec.capacity(), part.count());
            self.0.lock().unwrap().push(part);
        }
    }
    let mesh: Vec<Triangle> = (0..110014)
        .map(|i| {
            let z = ((i * 7937) % 110014) as f32;
            [[-0., 0., z], [1., 0., z], [0., 1., z]]
        })
        .collect();
    let ctx = BvhContext {
        spawn: Some(&defer),
        barrier: Some(&barrier),
        parallel_for: Some(&concurrent),
    };
    let pool = Arc::new(Pool::default());
    let mut h = SingleHandle::new_with_allocator(Layout::Bvh as i32, &ctx, pool.clone()).unwrap();
    h.set_kernel(CpuKernel::Avx2);
    for (n, extra) in [(110014, 0), (50000, 12500), (49999, 0)] {
        let flags = BUILD_USE_SIMD
            | BUILD_THREADED
            | BUILD_BINNED
            | if extra == 0 { 0 } else { BUILD_PRESPLIT };
        let settings = Settings {
            flags,
            presplit_factor: 0.25,
            ..Default::default()
        };
        let mut options = settings.to_build_settings().unwrap();
        options.simd = Some(SimdBuilder::Avx);
        let tree = Bvh::build_configured_with_context(&mesh[..n], options, &ctx);
        let expected = EVENTS.take();
        if n == 110014 {
            assert!(expected.iter().filter(|&&v| v == 22).count() >= 6);
        }
        h.set_settings(settings).unwrap();
        h.build(&mesh[..n], Quality::Default).unwrap();
        assert!(PENDING.with_borrow(VecDeque::is_empty));
        assert_eq!(EVENTS.take(), expected);
        let SingleBuffer::Nodes(nodes) = h.buffer(Buffer::Nodes).unwrap() else {
            panic!()
        };
        let SingleBuffer::PrimIndices(ids) = h.buffer(Buffer::PrimIndices).unwrap() else {
            panic!()
        };
        assert_eq!(ids, tree.primitive_indices());
        assert_eq!(nodes.len(), tree.nodes().len());
        for (a, b) in nodes.iter().zip(tree.nodes()) {
            assert_eq!((a.left_first, a.tri_count), (b.left_first, b.tri_count));
            assert_eq!(a.min.map(f32::to_bits), b.min.map(f32::to_bits));
            assert_eq!(a.max.map(f32::to_bits), b.max.map(f32::to_bits));
        }
        let mut released = Vec::new();
        if extra != 0 {
            released.extend([
                HandlePart::PresplitPriorities(n),
                HandlePart::PresplitCounts(n + extra),
            ]);
        }
        if n >= 50000 {
            released.extend([HandlePart::NodeCounter, HandlePart::AvxScratch(n + extra)]);
        }
        assert_eq!(std::mem::take(&mut *pool.0.lock().unwrap()), released);
    }
}
