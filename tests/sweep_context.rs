use std::{cell::RefCell, collections::VecDeque, process::Command};
use tinybvh_rust::{BvhContext, SahCosts};

type Job = Box<dyn FnOnce() + Send>;

// Each deterministic scheduler runs on the calling thread. Release every
// borrow before invoking a task, since it can submit further tasks.
thread_local! {
    static FIFO: RefCell<VecDeque<Job>> = const { RefCell::new(VecDeque::new()) };
    static EVENTS: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

fn event(value: u32) {
    EVENTS.with_borrow_mut(|log| log.push(value));
}
fn inline(job: Job) {
    event(101);
    job();
}
fn enqueue(job: Job) {
    event(101);
    FIFO.with_borrow_mut(|jobs| jobs.push_back(job));
}
fn barrier() {
    event(102);
    while let Some(job) = FIFO.with_borrow_mut(VecDeque::pop_front) {
        job();
    }
}
fn reverse(n: u32, body: &(dyn Fn(u32) + Sync)) {
    event(n);
    for i in (0..n).rev() {
        event(i);
        body(i);
    }
}

fn read<const N: usize>(bytes: &mut &[u8]) -> [u8; N] {
    let (word, rest) = bytes.split_first_chunk().unwrap();
    *bytes = rest;
    *word
}

macro_rules! cases {
    ($input:expr, $api:path, $f:ty, $i:ty) => {{
        use $api as b;
        for mode in 0..12 {
            let case = format!("{} mode={mode}", stringify!($f));
            let n: usize = match mode {
                0 => 49_999,
                9 => 80_000,
                10 => 80_016,
                _ => 50_000,
            };
            let groups = if mode >= 9 { 16 } else { 100 };
            let mesh: Vec<b::Triangle> = (0..n)
                .map(|i| {
                    if mode == 7 {
                        return [[0.; 3]; 3];
                    }
                    let x = (i * 37 % groups * 4) as $f;
                    let x = if mode == 11 && x >= 48. { x + 1024. } else { x };
                    [[x, 0., 0.], [x + 1., 0., 0.], [x, 1., 0.]]
                })
                .collect();
            let ctx = BvhContext {
                spawn: match mode {
                    2 => None,
                    6 | 7 | 11 => Some(&enqueue),
                    _ => Some(&inline),
                },
                barrier: (mode != 3).then_some(&barrier),
                parallel_for: (mode != 4).then_some(&reverse),
            };
            let costs = SahCosts {
                traversal: if mode == 8 { 100000. } else { 1.25 },
                intersection: 0.75,
            };
            let tree =
                b::Bvh::build_full_sweep_with_context(&mesh, mode == 7, costs, mode != 1, &ctx);
            assert!(FIFO.with_borrow(VecDeque::is_empty), "{case}");
            let events = EVENTS.take();
            let count = u32::from_ne_bytes(read($input));
            let expected: Vec<_> = (0..count)
                .map(|_| u32::from_ne_bytes(read($input)))
                .collect();
            assert_eq!(events, expected, "{case}");
            let spawns = match mode {
                0..=3 | 8 => 0,
                10 => 15,
                11 => 9,
                _ => 7,
            };
            assert_eq!(
                events.iter().filter(|&&x| x == 101).count(),
                spawns,
                "{case}"
            );
            assert_eq!(
                events.iter().filter(|&&x| x == 102).count(),
                usize::from(mode >= 4),
                "{case}"
            );
            if matches!(mode, 6 | 7 | 11) {
                assert_eq!(
                    events.last(),
                    Some(&101),
                    "{case} must spawn within barrier"
                );
            }
            let mut word = || <$i>::from_ne_bytes(read($input));
            assert_eq!(tree.nodes().len(), word() as usize, "{case}");
            if mode == 7 {
                assert_eq!(tree.nodes().len(), 2 * n);
            }
            if mode == 8 {
                assert_eq!(tree.nodes().len(), 2);
            }
            for (i, node) in tree.nodes().iter().enumerate() {
                for (k, v) in node.min.into_iter().chain(node.max).enumerate() {
                    assert_eq!(v.to_bits(), word(), "{case} node {i} bound {k}");
                }
                assert_eq!(node.left_first, word(), "{case} node {i} offset");
                assert_eq!(node.tri_count, word(), "{case} node {i} count");
            }
            assert_eq!(tree.primitive_indices().len(), n);
            let mut seen = vec![false; n];
            for (slot, &id) in tree.primitive_indices().iter().enumerate() {
                assert_eq!(id, word(), "{case} primitive {slot}");
                assert!(
                    !std::mem::replace(&mut seen[id as usize], true),
                    "{case} duplicate {id}"
                );
            }
        }
    }};
}
#[test]
fn full_sweep_hook_order_and_physical_storage() {
    let exe = format!("target/sweep-context-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/sweep_context.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let output = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(output.status.success());
    let mut input = output.stdout.as_slice();
    cases!(&mut input, tinybvh_rust, f32, u32);
    cases!(&mut input, tinybvh_rust::double, f64, u64);
    assert!(input.is_empty());
}
