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
    let exe = format!("target/simd-context-{}", std::process::id());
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
                Fifo => Some(&concurrent),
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
        let tree = Bvh::build_configured_with_context(&mesh[..n], settings, &ctx);
        assert!(PENDING.with_borrow(VecDeque::is_empty));
        let label = format!("{builder:?} {mode:?}");
        let events = EVENTS.take();
        let expected: Vec<_> = std::iter::from_fn(|| {
            let event = i32::from_ne_bytes(read(&mut oracle));
            (event != 0).then_some(event)
        })
        .collect();
        match mode {
            Below | Disabled | NoSpawn | NoBarrier => assert!(expected.is_empty()),
            Inline => assert!(expected.starts_with(&[3, -1])),
            Fifo => {
                assert!(expected.starts_with(&[6, 24]));
                // A queued child bins its 50k+ primitives during the barrier.
                assert!(expected.windows(2).any(|w| w == [-2, 22]));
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
