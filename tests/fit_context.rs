use std::{process::Command, sync::Mutex};
use tinybvh_rust::BvhContext;

macro_rules! cases {
    ($path:path, $f:ty, $i:ty, $oracle:ident, $cache:expr, $profile:ident) => {{
        use $path as b;
        for groups in [4095, 4096, 6145, 67585, 12289] {
            let dense = groups == 12289;
            let n = if dense { groups * 8 } else { groups + 13 };
            let fitted_nodes = if dense { groups * 6 } else { groups * 2 + 8 };
            let x = |i: usize| {
                let group = if dense { i / 8 } else if i < groups { i } else { 0 };
                group as $f * 4.
            };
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
                    if let Some((minimum,per,cap,_)) = $profile {
                        if limit != 0 {
                            let n = if limit == 3 { 2 * groups } else { fitted_nodes };
                            let tasks = (n as u32 / per).clamp(1,cap);
                            let expected = if mode == 1 || mode == 2 || (n as u32) < minimum || tasks == 1 {
                                0
                            } else { (tasks as usize + 1) * if limit == 3 {2} else {1} };
                            assert_eq!(calls.len(),expected);
                        }
                    } else if groups == 67585 {
                        assert_eq!(calls.len(), if limit == 3 { 66 } else { 33 });
                    }
                    for x in calls {
                        bytes.extend(x.to_ne_bytes());
                    }
                    if limit != 0 {
                        assert_eq!(nodes.len(), fitted_nodes);
                    } else {
                        assert!(nodes.len() < fitted_nodes);
                    }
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
                let slicing = $profile.map(|(minimum,per,cap,pending)|
                    tinybvh_rust::MaintenanceSlicing::new(minimum,per,cap).with_pending(pending));
                let threads = usize::from(mode == 2);
                macro_rules! fit {
                    ($tree:ident, $limit:ident) => {{
                        if let Some(policy) = slicing {
                            $tree.fit_leaves_with_slicing($limit,policy,threads,Some(&ctx));
                        } else {
                            $tree.fit_leaves_with_context($limit,mode != 2,&ctx);
                        }
                        check($limit,$tree.nodes(),$tree.primitive_indices());
                    }};
                }
                macro_rules! compact {
                    ($tree:ident) => {
                        if let Some(policy) = slicing {
                            $tree.compact_with_slicing(policy,threads,Some(&ctx));
                            check(0,$tree.nodes(),$tree.primitive_indices());
                        }
                    };
                }
                if mode == 4 {
                    let mut tree = b::Bvh::load($cache).unwrap();
                    assert_eq!(tree.nodes().len(), 8192);
                    assert!(tree.nodes()[2..4096].iter().all(|n| !n.is_leaf()));
                    assert!(tree.nodes()[4096..].iter().all(|n| n.is_leaf()));
                    let mut serial = b::Bvh::load($cache).unwrap();
                    let mut parallel = b::Bvh::load($cache).unwrap();
                    for limit in [3, 7] {
                        fit!(tree, limit);
                        serial.fit_leaves_with_threads(limit, 1);
                        if let Some(policy) = slicing {
                            parallel.fit_leaves_with_slicing(limit,policy,4,None);
                        } else {
                            parallel.fit_leaves_with_threads(limit, 4);
                        }
                        for other in [&serial, &parallel] {
                            assert_eq!(other.nodes(),tree.nodes());
                            assert_eq!(other.primitive_indices(), tree.primitive_indices());
                        }
                    }
                    compact!(tree);
                    if let Some(policy) = slicing {
                        parallel.compact_with_slicing(policy,4,None);
                        assert_eq!(parallel.nodes(),tree.nodes());
                        assert_eq!(parallel.primitive_indices(), tree.primitive_indices());
                    }
                } else if mode == 3 {
                    let boxes: Vec<_> = (0..n)
                        .map(|i| [[x(i), 0., 0.], [x(i) + 1., 1., 0.]])
                        .collect();
                    let mut tree = b::Bvh::build_aabb(&boxes);
                    for limit in [3, 7] { fit!(tree, limit); }
                    compact!(tree);
                } else {
                    let mut tree = b::Bvh::build_quick_with_threads(&mesh, 1);
                    // Compare native worker grouping with the C++-checked tree.
                    // One fixture has a single split chain, the other has 12,289.
                    let mut native = Vec::new();
                    if $profile.is_none() && (groups == 67585 || dense) {
                        for threads in [1, 2, 4, 10, 0] {
                            native.push((threads, b::Bvh::build_quick_with_threads(&mesh, 1)));
                        }
                    }
                    for limit in [3, 7] {
                        fit!(tree, limit);
                        for (threads, other) in &mut native {
                            other.fit_leaves_with_threads(limit, *threads);
                            assert_eq!(other.primitive_indices(), tree.primitive_indices());
                            assert_eq!(other.nodes().len(), tree.nodes().len());
                            for (a, b) in other.nodes().iter().zip(tree.nodes()) {
                                assert_eq!(a.min.map(<$f>::to_bits), b.min.map(<$f>::to_bits));
                                assert_eq!(a.max.map(<$f>::to_bits), b.max.map(<$f>::to_bits));
                                assert_eq!((a.left_first, a.tri_count), (b.left_first, b.tri_count));
                            }
                        }
                    }
                    compact!(tree);
                }
            }
        }
    }};
}

#[test]
fn fit_dispatch_and_physical_nodes() {
    compare(None);
}

#[test]
fn configured_fit_and_compact() {
    for profile in [
        (8192, 1200, 7, 1),
        (0, 256, 257, 7),
        (16384, 4096, 4, 4096),
        // The first slice in the breadth-first cache defers 4095 nodes.
        (8192, 4096, 2, 4094),
        (8192, 4096, 2, 4095),
    ] {
        compare(Some(profile));
    }
}

fn compare(profile: Option<(u32, u32, u32, u32)>) {
    let exe = format!(
        "target/fit-context-{}-{}",
        std::process::id(),
        profile.is_some()
    );
    let mut flags = Vec::new();
    if let Some((min, per, cap, pending)) = profile {
        flags = vec![
            "-DCHECK_CUSTOM_SLICING".to_owned(),
            format!("-DMT_CONVERT_MIN_NODES={min}"),
            format!("-DMT_CONVERT_TASK_NODES={per}"),
            format!("-DMT_CONVERT_MAX_TASKS={cap}"),
            format!("-DMT_FIT_PENDING={pending}"),
        ];
    }
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args(flags)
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
    cases!(tinybvh_rust, f32, u32, oracle, &single, profile);
    cases!(tinybvh_rust::double, f64, u64, oracle, &double, profile);
    assert!(oracle.is_empty());
}
