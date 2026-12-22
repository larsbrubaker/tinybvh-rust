use std::{process::Command, sync::Mutex};
use tinybvh_rust::BvhContext;

fn word<const N: usize>(input: &mut &[u8]) -> [u8; N] {
    let (b, tail) = input.split_first_chunk().unwrap();
    *input = tail;
    *b
}

macro_rules! cases {
    ($api:path,$f:ty,$i:ty,$input:ident) => {{
        use $api as b;
        for mode in 0..8 {
            let n = match mode {
                0 => 8191,
                1 => 8192,
                _ => 16387,
            };
            let mut seed = 289u32;
            let mut sample = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 16) as $f / 65536.
            };
            let mesh: Vec<b::Triangle> = (0..n)
                .map(|i| {
                    let x = (i % 257) as $f + sample();
                    let y = (i / 257) as $f + sample();
                    let z = (i % 13) as $f + sample();
                    if mode <= 1 || mode == 3 {
                        let a = (i * 2) as $f;
                        [[a, 0., 0.], [a + 1., 0., 0.], [a, 1., 0.]]
                    } else {
                        std::array::from_fn(|_| [x + sample(), y + sample(), z + sample()])
                    }
                })
                .collect();
            let events = Mutex::new(Vec::new());
            let reverse = |n: u32, body: &(dyn Fn(u32) + Sync)| {
                events.lock().unwrap().push(n);
                // Compare reverse issue order with the C++ oracle. The
                // random verbose scene also executes these jobs concurrently.
                std::thread::scope(|scope| {
                    for i in (0..n).rev() {
                        events.lock().unwrap().push(i);
                        if mode == 2 {
                            scope.spawn(move || body(i));
                        } else {
                            body(i);
                        }
                    }
                });
            };
            let ctx = BvhContext {
                parallel_for: (mode != 5).then_some(&reverse),
                ..BvhContext::serial()
            };
            let mut record = Vec::new();
            let mut binary = |nodes: &[b::Node], ids: &[$i]| {
                record.extend((nodes.len() as $i).to_ne_bytes());
                for (i, node) in nodes.iter().enumerate() {
                    if i == 1 {
                        continue;
                    }
                    for x in node.min.into_iter().chain(node.max) {
                        record.extend(x.to_ne_bytes());
                    }
                    record.extend(node.left_first.to_ne_bytes());
                    record.extend(node.tri_count.to_ne_bytes());
                }
                for id in ids {
                    record.extend(id.to_ne_bytes());
                }
            };
            if mode == 7 {
                let boxes: Vec<_> = (0..n)
                    .map(|i| {
                        std::array::from_fn(|j| {
                            [
                                (i % 257 + j) as $f,
                                (i / 257 + j) as $f,
                                (i % 13) as $f,
                            ]
                        })
                    })
                    .collect();
                let mut t = b::Bvh::build_aabb_with_threads(&boxes, 1);
                t.optimize_with_context(3, 0, 0., &ctx);
                binary(t.nodes(), t.primitive_indices());
            } else {
                let mut t = b::Bvh::build_quick_with_threads(&mesh, 1);
                if mode <= 2 {
                    let mut v = b::VerboseBvh::from_bvh(&t);
                    v.optimize_with_context(4, 3, 1000000., true, &ctx);
                    record.extend((v.nodes().len() as $i).to_ne_bytes());
                    for node in v.nodes() {
                        for x in node.min.into_iter().chain(node.max) {
                            record.extend(x.to_ne_bytes());
                        }
                        for x in [
                            node.left,
                            node.right,
                            node.tri_count,
                            node.first_tri,
                            node.parent,
                        ] {
                            record.extend(x.to_ne_bytes());
                        }
                    }
                    for id in v.primitive_indices() {
                        record.extend(id.to_ne_bytes());
                    }
                } else {
                    t.optimize_with_context(if mode == 6 { 0 } else { 3 }, 0, 0., mode != 4, &ctx);
                    binary(t.nodes(), t.primitive_indices());
                }
            }
            let events = events.into_inner().unwrap();
            for event in events.into_iter().chain([0]) {
                assert_eq!(
                    event,
                    u32::from_ne_bytes(word(&mut $input)),
                    "mode={mode}"
                );
            }
            let (expected, tail) = $input.split_at(record.len());
            if let Some(at) = record.iter().zip(expected).position(|(x, y)| x != y) {
                panic!(
                    "mode={mode} width={} mismatch at {at}",
                    stringify!($f)
                );
            }
            $input = tail;
        }
    }};
}
#[test]
fn optimization_loops_and_tree_state() {
    let exe = format!("target/opt-context-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/optimize_context.cpp",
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
    cases!(tinybvh_rust, f32, u32, input);
    cases!(tinybvh_rust::double, f64, u64, input);
    assert!(input.is_empty());
}
