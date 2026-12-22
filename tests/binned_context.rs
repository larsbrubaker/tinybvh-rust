use std::{cell::RefCell, collections::VecDeque, process::Command};
use tinybvh_rust::{BvhContext, SahCosts};

type Job = Box<dyn FnOnce() + Send>;
thread_local! {
    static PENDING: RefCell<VecDeque<Job>> = const { RefCell::new(VecDeque::new()) };
    static EVENTS: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn inline(job: Job) {
    EVENTS.with_borrow_mut(|events| events.push(1));
    job();
}
fn defer(job: Job) {
    EVENTS.with_borrow_mut(|events| events.push(1));
    PENDING.with_borrow_mut(|jobs| jobs.push_back(job));
}
fn barrier() {
    EVENTS.with_borrow_mut(|events| events.push(2));
    while let Some(job) = PENDING.with_borrow_mut(VecDeque::pop_front) {
        job();
    }
}

fn read<const N: usize>(bytes: &mut &[u8]) -> [u8; N] {
    let (value, rest) = bytes.split_first_chunk().unwrap();
    *bytes = rest;
    *value
}

macro_rules! cases {
    ($api:path, $f:ty, $i:ty, $bins:ident, $oracle:ident) => {{
        use $api as b;
        let n = if $bins == 8 { 50000 } else { 50011 };
        let mesh: Vec<b::Triangle> = (0..n)
            .map(|i| {
                let j = (i * 7919) % 10000;
                let x = (j % 125) as $f * 2.;
                let y = (j / 125) as $f * 2.;
                let z = (j % 7) as $f / 8.;
                [[x, y, z], [x + 1., y, z], [x, y + 1., z]]
            })
            .collect();
        for mode in [0, 1, 2] {
            let ctx = BvhContext {
                spawn: if mode == 1 {
                    Some(&defer)
                } else {
                    Some(&inline)
                },
                barrier: Some(&barrier),
                parallel_for: None,
            };
            let costs = SahCosts {
                traversal: 1.25,
                intersection: 1.75,
            };
            let tree =
                b::Bvh::build_binned_with_context(&mesh, mode == 1, costs, $bins, mode != 2, &ctx);
            assert!(PENDING.with_borrow(VecDeque::is_empty));
            let events = EVENTS.take();
            let stop = $oracle.iter().position(|&byte| byte == 0).unwrap();
            assert_eq!(events, &$oracle[..stop]);
            if mode == 1 {
                assert!(
                    events.windows(2).any(|v| v == [2, 1]),
                    "missing nested jobs"
                );
            }
            $oracle = &$oracle[stop + 1..];
            let mut word = || <$i>::from_ne_bytes(read(&mut $oracle));
            assert_eq!(tree.nodes().len(), word() as usize);
            assert_eq!(tree.nodes().len(), if mode == 1 { 2 * n } else { 20000 });
            for (i, node) in tree.nodes().iter().enumerate() {
                if i == 1 {
                    continue;
                }
                for (k, v) in node.min.into_iter().chain(node.max).enumerate() {
                    assert_eq!(
                        v.to_bits(),
                        word(),
                        "bins={} mode={mode} node={i} bound={k}",
                        $bins
                    );
                }
                assert_eq!(
                    node.left_first,
                    word(),
                    "bins={} mode={mode} node={i} link",
                    $bins
                );
                assert_eq!(
                    node.tri_count,
                    word(),
                    "bins={} mode={mode} node={i} count",
                    $bins
                );
            }
            assert_eq!(tree.primitive_indices().len(), n);
            for (i, &id) in tree.primitive_indices().iter().enumerate() {
                assert_eq!(id, word(), "bins={} mode={mode} primitive={i}", $bins);
            }
        }
    }};
}

#[test]
fn binned_subtrees_follow_context_allocation_order() {
    for bins in [8, 13] {
        let exe = format!("target/binned-context-{}-{bins}", std::process::id());
        assert!(
            Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
                .args([
                    "-std=c++17",
                    "-O2",
                    "-ffp-contract=off",
                    "-pthread",
                    "-Icpp-reference",
                    &format!("-DBVHBINS={bins}"),
                    "tests/binned_context.cpp",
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
        cases!(tinybvh_rust, f32, u32, bins, oracle);
        cases!(tinybvh_rust::double, f64, u64, bins, oracle);
        assert!(oracle.is_empty());
    }
}
