use std::{
    fs,
    process::Command,
    sync::{
        atomic::{AtomicU32, Ordering::SeqCst},
        Arc, Mutex,
    },
};
use tinybvh_rust::BvhContext;

fn reference() -> Vec<u8> {
    let exe = format!("target/context-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/context.cpp",
                "-o",
                &exe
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
    out.stdout
}

macro_rules! metric {
    ($ctx:expr, $check:expr, $api:path, $f:ty, $i:ty) => {{
        use $api as b;
        for n in [1, 13, 301] {
            let mesh: Vec<b::Triangle> = (0..n)
                .map(|i| {
                    std::array::from_fn(|k| {
                        [
                            (i % 19) as $f + (k == 1) as u8 as $f * 1.25,
                            (i / 19) as $f + (k == 2) as u8 as $f * 1.5,
                            (i % 3) as $f / 8. + (k == 1) as u8 as $f / 4.,
                        ]
                    })
                })
                .collect();
            let bvh = b::Bvh::build_quick(&mesh);
            $check(&(bvh.nodes().len() as $i).to_ne_bytes());
            if n == 301 {
                assert!(bvh.collect_nodes(0).len() > 256);
            }
            for enabled in [false, true] {
                let score = |id| bvh.subtree_epo_cost_with_context(id, enabled, $ctx);
                $check(&score(0).to_ne_bytes());
                if n > 1 {
                    $check(&score(bvh.nodes()[0].left_first).to_ne_bytes());
                }
            }
        }
    }};
}

#[test]
fn context_hooks_and_epo_reductions() {
    let oracle = reference();
    let offset = Mutex::new(0usize);
    for mask in 0..=8 {
        let check = |bytes: &[u8]| {
            let mut i = offset.lock().unwrap();
            assert_eq!(bytes, &oracle[*i..*i + bytes.len()], "mask {mask} byte {i}");
            *i += bytes.len();
        };
        let launches = AtomicU32::new(0);
        let waits = AtomicU32::new(0);
        let spawn = |job: Box<dyn FnOnce() + Send>| {
            launches.fetch_add(1, SeqCst);
            job();
        };
        let barrier = || {
            waits.fetch_add(1, SeqCst);
        };
        let reverse = |n: u32, body: &(dyn Fn(u32) + Sync)| {
            check(&n.to_ne_bytes());
            for i in (0..n).rev() {
                check(&i.to_ne_bytes());
                body(i);
            }
        };
        let ctx = match mask {
            0 => BvhContext::serial(),
            8 => BvhContext::default(),
            _ => BvhContext {
                spawn: (mask & 1 != 0).then_some(&spawn),
                barrier: (mask & 2 != 0).then_some(&barrier),
                parallel_for: (mask & 4 != 0).then_some(&reverse),
            },
        };
        let value = Arc::new(AtomicU32::new(0));
        for _ in 0..3 {
            let value = value.clone();
            ctx.spawn(move || {
                value.fetch_add(1, SeqCst);
            });
        }
        ctx.barrier();
        ctx.barrier();
        for counter in [&launches, &waits, &*value] {
            check(&counter.load(SeqCst).to_ne_bytes());
        }
        for n in [0, 1, 7] {
            ctx.parallel_for(n, |i| {
                if mask != 8 {
                    check(&i.to_ne_bytes());
                }
                value.fetch_add(1 << i, SeqCst);
            });
            check(&value.load(SeqCst).to_ne_bytes());
        }
        metric!(&ctx, check, tinybvh_rust, f32, u32);
        metric!(&ctx, check, tinybvh_rust::double, f64, u64);
    }
    assert_eq!(offset.into_inner().unwrap(), oracle.len());
    tinybvh_rust::shutdown_builtin_pool();
}

#[test]
fn invalid_metric_schedules_cannot_silently_change_scores() {
    let mesh = [
        [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
        [[3., 0., 0.], [4., 0., 0.], [3., 1., 0.]],
    ];
    let tree = tinybvh_rust::Bvh::build_quick(&mesh);
    for duplicate in [false, true] {
        let bad = |n: u32, body: &(dyn Fn(u32) + Sync)| {
            (1..n).for_each(body);
            if duplicate {
                body(1);
            }
        };
        let ctx = BvhContext {
            parallel_for: Some(&bad),
            ..BvhContext::serial()
        };
        let score = || tree.subtree_epo_cost_with_context(0, true, &ctx);
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(score)).is_err());
    }
}
