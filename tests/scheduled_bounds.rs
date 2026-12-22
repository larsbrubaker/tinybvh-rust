use std::{
    cell::RefCell,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};
use tinybvh_rust::{BuildSettings, BvhContext, SahCosts};

thread_local! {
    static EVENTS: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn inline(job: Box<dyn FnOnce() + Send>) {
    EVENTS.with_borrow_mut(|events| events.push(1));
    job();
}

fn barrier() {
    EVENTS.with_borrow_mut(|events| events.push(2));
}

fn read<const N: usize>(bytes: &mut &[u8]) -> [u8; N] {
    let (value, rest) = bytes.split_first_chunk().unwrap();
    *bytes = rest;
    *value
}

macro_rules! cases {
    ($api:path, $f:ty, $i:ty, $oracle:ident) => {{
        use $api as b;
        #[derive(Debug)]
        struct Custom<'a> {
            boxes: &'a [[b::Vec3; 2]],
            next: AtomicUsize,
        }
        impl b::CustomGeometry for Custom<'_> {
            fn primitive_count(&self) -> usize {
                self.boxes.len()
            }
            fn bounds(&self, id: $i) -> (b::Vec3, b::Vec3) {
                assert_eq!(self.next.fetch_add(1, Relaxed), id as usize);
                let [lo, hi] = self.boxes[id as usize];
                (lo, hi)
            }
            fn intersect(&self, _: &b::Ray, _: $i) -> Option<b::Hit> {
                unreachable!("construction only reads bounds")
            }
        }
        let ctx = BvhContext {
            spawn: Some(&inline),
            barrier: Some(&barrier),
            parallel_for: Some(&|_, _| panic!("unexpected triangle builder loop")),
        };
        for mode in 0..6 {
            let n = if mode == 4 { 49999 } else { 50000 };
            let boxes: Vec<_> = (0..n)
                .map(|i| {
                    let x = (i % 47) as $f * 2.;
                    let y = (i % 23) as $f * 2.;
                    let z = (i % 3) as $f / 8.;
                    [[x, y, z], [x + 1., y + 1., z]]
                })
                .collect();
            let settings = BuildSettings {
                costs: SahCosts {
                    traversal: 1.75,
                    intersection: 0.75,
                },
                threads: if mode == 5 { 1 } else { 0 },
                keep_splitting: mode == 1,
                use_full_sweep: true,
                use_hploc: true,
                use_spatial_splits: true,
                presplit_factor: Some(0.5),
                post_optimize: Some(3),
                ..Default::default()
            };
            let case = format!("{} mode={mode}", stringify!($f));
            let mut check = |nodes: &[b::Node], ids: &[$i]| {
                let events = EVENTS.take();
                let end = $oracle.iter().position(|&x| x == 0).unwrap();
                assert_eq!(events, &$oracle[..end], "{case}");
                assert_eq!(events.is_empty(), mode >= 4, "{case}");
                $oracle = &$oracle[end + 1..];
                let mut word = || <$i>::from_ne_bytes(read(&mut $oracle));
                assert_eq!(nodes.len(), word() as usize, "{case}");
                if mode == 1 {
                    assert_eq!(nodes.len(), 2 * n);
                }
                for (i, node) in nodes.iter().enumerate() {
                    if i == 1 {
                        continue;
                    }
                    for (k, v) in node.min.into_iter().chain(node.max).enumerate() {
                        assert_eq!(v.to_bits(), word(), "{case} node={i} bound={k}");
                    }
                    assert_eq!(node.left_first, word(), "{case} node={i} offset");
                    assert_eq!(node.tri_count, word(), "{case} node={i} count");
                }
                assert_eq!(ids.len(), n);
                let mut seen = vec![false; n];
                for (i, &id) in ids.iter().enumerate() {
                    assert_eq!(id, word(), "{case} id={i}");
                    assert!(!std::mem::replace(&mut seen[id as usize], true));
                }
            };
            match mode {
                1 | 4 => {
                    let custom = Custom {
                        boxes: &boxes,
                        next: AtomicUsize::new(0),
                    };
                    let tree = b::Bvh::build_custom_with_context(&custom, settings, &ctx);
                    assert!(tree.has_custom_geometry());
                    assert_eq!(custom.next.load(Relaxed), n);
                    check(tree.nodes(), tree.primitive_indices());
                }
                2 | 3 => {
                    let blas = b::Bvh::build_quick(&[[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]]);
                    let instances: Vec<_> = boxes
                        .iter()
                        .map(|&[[x, y, z], _]| {
                            b::Instance::new(
                                &blas,
                                [1., 0., 0., x, 0., 1., 0., y, 0., 0., 1., z, 0., 0., 0., 1.],
                            )
                        })
                        .collect();
                    let tree = if mode == 2 {
                        b::Bvh::build_instances_with_context(&instances, settings, &ctx)
                    } else {
                        b::Bvh::build_owned_instances_with_context(instances, settings, &ctx)
                    };
                    assert!(tree.is_tlas());
                    check(tree.nodes(), tree.primitive_indices());
                }
                _ => {
                    let tree = b::Bvh::build_aabb_with_context(&boxes, settings, &ctx);
                    check(tree.nodes(), tree.primitive_indices());
                }
            }
        }
    }};
}

#[test]
fn bounds_builds_use_binned_tasks_and_ignore_triangle_flags() {
    let exe = format!("target/scheduled-bounds-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/scheduled_bounds.cpp",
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
    cases!(tinybvh_rust, f32, u32, oracle);
    cases!(tinybvh_rust::double, f64, u64, oracle);
    assert!(oracle.is_empty());
}
