use std::{cell::RefCell, process::Command};
use tinybvh_rust::{BuildSettings, BvhContext, SahCosts};

thread_local! {
    static EVENTS: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

fn event(n: u32) {
    EVENTS.with_borrow_mut(|events| events.push(n));
}

fn inline(job: Box<dyn FnOnce() + Send>) {
    event(101);
    job();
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
        let mesh: Vec<b::Triangle> = (0..25_000)
            .map(|i| {
                let x = (i % 2) as $f;
                let z = ((i * 37) % 5000) as $f * 4.;
                [[x, 0., z], [x + 3., 0., z], [x, 1., z]]
            })
            .collect();
        let ctx = BvhContext {
            spawn: Some(&inline),
            barrier: Some(&|| event(102)),
            parallel_for: Some(&reverse),
        };
        for sweep in [false, true] {
            for post in [false, true] {
                let case = format!("{} sweep={sweep} post={post}", stringify!($f));
                let settings = BuildSettings {
                    use_full_sweep: sweep,
                    simd: None,
                    presplit_factor: Some(1.25),
                    presplit_post_pass: post,
                    costs: SahCosts {
                        traversal: 32.,
                        intersection: 1.,
                    },
                    threads: 0,
                    ..Default::default()
                };
                let tree = b::Bvh::build_scalar_with_context(&mesh, settings, &ctx);
                let expected: Vec<_> = std::iter::from_fn(|| {
                    let e = u32::from_ne_bytes(read($input));
                    (e != 103).then_some(e)
                })
                .collect();
                assert_eq!(EVENTS.take(), expected, "{case}");
                assert_eq!(expected.iter().filter(|&&x| x == 101).count(), 7, "{case}");
                assert_eq!(expected.last(), Some(&102), "{case}");
                let mut word = || <$i>::from_ne_bytes(read($input));
                let fragments = word();
                assert_eq!(tree.source_count(), 25_000);
                assert_eq!(fragments, 50_000, "{case}");
                let ids = tree.primitive_indices();
                assert_eq!(ids.len(), word() as usize, "{case}");
                assert_eq!(ids.len(), fragments as usize, "{case}");
                assert_eq!(tree.allocated_nodes(), word() as usize, "{case}");
                assert_eq!(tree.nodes().len(), word() as usize, "{case}");
                for (i, node) in tree.nodes().iter().enumerate() {
                    if i == 1 {
                        continue;
                    }
                    for (k, v) in node.min.into_iter().chain(node.max).enumerate() {
                        assert_eq!(v.to_bits(), word(), "{case} node {i} bound {k}");
                    }
                    assert_eq!(node.left_first, word(), "{case} node {i} offset");
                    assert_eq!(node.tri_count, word(), "{case} node {i} count");
                }
                // The post pass shortens leaves without compacting the index buffer.
                assert_eq!(
                    tree.primitive_count(),
                    if post { 25_000 } else { 50_000 },
                    "{case}"
                );
                for (slot, &id) in ids.iter().enumerate() {
                    assert_eq!(id, word(), "{case} primitive {slot}");
                }
            }
        }
    }};
}

#[test]
fn presplit_fragment_count_enables_the_scheduler() {
    let exe = format!("target/scheduled-presplit-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/scheduled_presplit.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let output = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut input = output.stdout.as_slice();
    cases!(&mut input, tinybvh_rust, f32, u32);
    cases!(&mut input, tinybvh_rust::double, f64, u64);
    assert!(input.is_empty());
}
