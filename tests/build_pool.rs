use std::{
    fs,
    process::Command,
    sync::{
        atomic::{AtomicU32, Ordering::SeqCst},
        Arc,
    },
};
use tinybvh_rust::{
    builtin_barrier, builtin_parallel_for, builtin_spawn, c_api, shutdown_builtin_pool,
    BuildSettings,
};

fn visit(counts: Arc<Vec<AtomicU32>>, id: usize) {
    counts[id].fetch_add(1, SeqCst);
    if id < 63 {
        for child in [2 * id + 1, 2 * id + 2] {
            let counts = counts.clone();
            builtin_spawn(move || visit(counts, child));
        }
    }
}

fn work(bytes: &mut Vec<u8>) {
    let counts = Arc::new((0..257).map(|_| AtomicU32::new(0)).collect::<Vec<_>>());
    let root = counts.clone();
    builtin_spawn(move || visit(root, 0));
    builtin_barrier();
    for (i, x) in counts.iter().enumerate() {
        let value = x.load(SeqCst);
        assert_eq!(value, u32::from(i < 127), "descendant {i}");
        bytes.extend(value.to_ne_bytes());
    }
    builtin_barrier();
    for n in [0, 1, 3, 257] {
        let tasks = counts.clone();
        builtin_parallel_for(n, move |i| {
            tasks[i as usize].fetch_add(i + 1, SeqCst);
        });
        for x in counts.iter() {
            bytes.extend(x.load(SeqCst).to_ne_bytes());
        }
    }
}

// Preorder removes scheduling-dependent branch addresses only. The full
// primitive permutation and the position of each leaf remain observable.
macro_rules! sweep {
    ($api:path, $f:ty, $i:ty, $threads:expr, $bytes:ident) => {{
        use $api as b;
        let mesh: Vec<b::Triangle> = (0..50_003)
            .map(|i| {
                let j = i * 7919 % 50_003;
                std::array::from_fn(|k| {
                    [
                        (j % 257) as $f + (k == 1) as u8 as $f / 2.,
                        (j / 257) as $f + (k == 2) as u8 as $f / 2.,
                        (j % 13) as $f / 16.,
                    ]
                })
            })
            .collect();
        let tree = b::Bvh::build_configured(
            &mesh,
            BuildSettings {
                use_full_sweep: true,
                simd: None,
                threads: $threads,
                ..Default::default()
            },
        );
        $bytes.extend((tree.nodes().len() as $i).to_ne_bytes());
        for id in tree.primitive_indices() {
            $bytes.extend(id.to_ne_bytes());
        }
        let mut stack = vec![0usize];
        while let Some(i) = stack.pop() {
            let node = &tree.nodes()[i];
            for v in node.min.into_iter().chain(node.max) {
                $bytes.extend(v.to_ne_bytes());
            }
            $bytes.extend(node.tri_count.to_ne_bytes());
            if node.tri_count == 0 {
                let left = node.left_first as usize;
                stack.extend([left + 1, left]);
            } else {
                $bytes.extend(node.left_first.to_ne_bytes());
            }
        }
    }};
}

fn compare(actual: &[u8], expected: &[u8], stage: &str) {
    assert_eq!(actual.len(), expected.len(), "{stage}");
    if let Some(i) = actual.iter().zip(expected).position(|(a, b)| a != b) {
        panic!(
            "{stage} byte {i}: got {}, expected {}",
            actual[i], expected[i]
        );
    }
}

#[test]
fn task_groups_and_full_sweep_survive_pool_restart() {
    let exe = format!("target/build-pool-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/build_pool.cpp",
                "-o",
                &exe,
            ])
            .status()
            .unwrap()
            .success()
    );
    let out = Command::new(&exe).output().unwrap();
    fs::remove_file(exe).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let (serial, threaded) = out.stdout.split_at(out.stdout.len() / 2);
    compare(threaded, serial, "C++ threaded vs serial");
    shutdown_builtin_pool();
    for threads in [1, 3, 2] {
        let mut bytes = Vec::with_capacity(serial.len());
        work(&mut bytes);
        sweep!(tinybvh_rust, f32, u32, threads, bytes);
        sweep!(tinybvh_rust::double, f64, u64, threads, bytes);
        compare(&bytes, serial, &format!("Rust with {threads} threads"));
        if threads == 3 {
            c_api::shutdown_thread_pool();
            c_api::shutdown_thread_pool();
        } else {
            shutdown_builtin_pool();
            shutdown_builtin_pool();
        }
    }
}
