use std::{process::Command, sync::Mutex};
use tinybvh_rust::BvhContext;

macro_rules! cases {
    ($path:path, $f:ty, $i:ty, $oracle:ident, $cache:expr) => {{
        use $path as b;
        for groups in [4095, 4096, 6145, 67585] {
            let n = groups + 13;
            let x = |i| if i < groups { i as $f * 4. } else { 0. };
            let mesh: Vec<b::Triangle> = (0..n)
                .map(|i| [[x(i), 0., 0.], [x(i) + 1., 0., 0.], [x(i), 1., 0.]])
                .collect();
            for mode in 0..=4 {
                if mode == 4 && groups != 4096 { continue; }
                if groups != 6145 && mode != 0 && mode != 4 {
                    continue;
                }
                let log = Mutex::new(Vec::new());
                let reverse = |n: u32, body: &(dyn Fn(u32) + Sync)| {
                    log.lock().unwrap().push(n);
                    for i in (0..n).rev() {
                        log.lock().unwrap().push(i);
                        body(i);
                    }
                };
                let ctx = BvhContext {
                    parallel_for: (mode != 1).then_some(&reverse),
                    ..BvhContext::serial()
                };
                let mut check = |limit, nodes: &[b::Node], ids: &[$i]| {
                    let mut bytes = Vec::new();
                    let calls = std::mem::take(&mut *log.lock().unwrap());
                    if groups == 67585 {
                        assert_eq!(calls.len(), if limit == 3 { 66 } else { 33 });
                    }
                    for x in calls {
                        bytes.extend(x.to_ne_bytes());
                    }
                    assert_eq!(nodes.len(), groups * 2 + 8);
                    bytes.extend((nodes.len() as $i).to_ne_bytes());
                    for (i, node) in nodes.iter().enumerate() {
                        if i == 1 {
                            continue;
                        }
                        for v in node.min.into_iter().chain(node.max) {
                            bytes.extend(v.to_ne_bytes());
                        }
                        bytes.extend(node.left_first.to_ne_bytes());
                        bytes.extend(node.tri_count.to_ne_bytes());
                    }
                    for id in ids {
                        bytes.extend(id.to_ne_bytes());
                    }
                    let (expected, rest) = $oracle.split_at(bytes.len());
                    $oracle = rest;
                    if let Some(at) = bytes.iter().zip(expected).position(|(a, b)| a != b) {
                        panic!(
                            "{} groups={groups} mode={mode} limit={limit} byte {at}: {} != {}",
                            stringify!($f),
                            bytes[at],
                            expected[at]
                        );
                    }
                };
                if mode == 4 {
                    let mut tree = b::Bvh::load($cache).unwrap();
                    assert_eq!(tree.nodes().len(), 8192);
                    assert!(tree.nodes()[2..4096].iter().all(|n| !n.is_leaf()));
                    assert!(tree.nodes()[4096..].iter().all(|n| n.is_leaf()));
                    let mut serial = b::Bvh::load($cache).unwrap();
                    let mut parallel = b::Bvh::load($cache).unwrap();
                    for limit in [3, 7] {
                        tree.fit_leaves_with_context(limit, true, &ctx);
                        check(limit, tree.nodes(), tree.primitive_indices());
                        serial.fit_leaves_with_threads(limit, 1);
                        parallel.fit_leaves_with_threads(limit, 4);
                        for other in [&serial, &parallel] {
                            assert_eq!(other.nodes(),tree.nodes());
                            assert_eq!(other.primitive_indices(), tree.primitive_indices());
                        }
                    }
                } else if mode == 3 {
                    let boxes: Vec<_> = (0..n)
                        .map(|i| [[x(i), 0., 0.], [x(i) + 1., 1., 0.]])
                        .collect();
                    let mut tree = b::Bvh::build_aabb(&boxes);
                    for limit in [3, 7] {
                        tree.fit_leaves_with_context(limit, true, &ctx);
                        check(limit, tree.nodes(), tree.primitive_indices());
                    }
                } else {
                    let mut tree = b::Bvh::build_quick_with_threads(&mesh, 1);
                    for limit in [3, 7] {
                        tree.fit_leaves_with_context(limit, mode != 2, &ctx);
                        check(limit, tree.nodes(), tree.primitive_indices());
                    }
                }
            }
        }
    }};
}

#[test]
fn fit_dispatch_and_physical_nodes() {
    let exe = format!("target/fit-context-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/fit_context.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let paths = [format!("{exe}.single"), format!("{exe}.double")];
    let out = Command::new(&exe).args(&paths).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut oracle = out.stdout.as_slice();
    let [single, double] = paths.map(|p| {
        let cache = std::fs::read(&p).unwrap();
        std::fs::remove_file(p).unwrap();
        cache
    });
    cases!(tinybvh_rust, f32, u32, oracle, &single);
    cases!(tinybvh_rust::double, f64, u64, oracle, &double);
    assert!(oracle.is_empty());
}
