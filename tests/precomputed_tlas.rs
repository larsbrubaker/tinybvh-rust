use std::process::Command;
use tinybvh_rust::{BuildSettings, SahCosts};

macro_rules! compare {
    ($path:path, $f:ty, $i:ty, $bytes:ident) => {{
        use b::{Bvh, CpuBvh, Instance};
        use $path as b;
        let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
        let binary = Bvh::build(&mesh);
        let four = CpuBvh::<4>::build(&mesh, 1);
        let eight = CpuBvh::<8>::build(&mesh, 1);
        let identity = std::array::from_fn(|j| if j % 5 == 0 { 1. } else { 0. });
        let cpu4 = Instance::from_cpu4(&four, identity);
        let cpu8 = Instance::from_cpu8(&eight, identity);
        // The Rust TLAS retains real references, so an updated placement
        // must also use the new inverse when descending into each layout.
        let mut transform = identity;
        transform[3] = 3.;
        let mut inverse = identity;
        inverse[3] = -3.;
        let bounds = ([2., -1., -1.], [5., 2., 1.]);
        for item in [
            Instance::from_precomputed(&binary, transform, inverse, bounds),
            cpu4.with_precomputed(transform, inverse, bounds),
            cpu8.with_precomputed(transform, inverse, bounds),
        ] {
            let items = [item];
            let tree = Bvh::build_instances(&items);
            let mut ray = b::Ray::new([3.25, 0.25, 2.], [0., 0., -1.], 10.);
            assert!(tree.is_occluded(&ray));
            tree.intersect(&mut ray);
            assert_eq!(ray.hit.t, 2.);
            assert_eq!(ray.hit.prim, 0);
            assert_eq!(ray.hit.inst, 0);
        }

        for mode in 0..3 {
            for n in [1, 2, 17, 4099] {
                let items: Vec<_> = (0..n)
                    .map(|i| {
                        let [x, y, z] = [(i % 29) as $f, (i % 11) as $f, (i % 5) as $f];
                        let mut transform = identity;
                        let mut inverse = identity;
                        for (j, t) in [(3, x), (7, y), (11, z)] {
                            transform[j] = t;
                            inverse[j] = -t;
                        }
                        // Keep supplied signed zeros and conservative padding bit for bit.
                        inverse[1] = -0.;
                        let bounds = (
                            [x - (i % 3) as $f, y - 0.5, z - 0.25],
                            [x + 2. + (1. / 274877906944.), y + 1., z + 1.],
                        );
                        let mask = 0x8000_0001 + i;
                        if i % 3 == 0 || mode == 1 {
                            let mut value =
                                Instance::from_precomputed(&binary, transform, inverse, bounds);
                            assert_eq!(value.mask, 0xffff);
                            value.mask = mask;
                            value
                        } else {
                            let mut value = if i % 3 == 1 { cpu4 } else { cpu8 };
                            value.mask = mask;
                            value.with_precomputed(transform, inverse, bounds)
                        }
                    })
                    .collect();
                let settings = BuildSettings {
                    threads: if mode == 2 { 3 } else { 1 },
                    keep_splitting: mode == 2,
                    costs: if mode == 0 {
                        SahCosts::default()
                    } else {
                        SahCosts {
                            intersection: 0.75,
                            traversal: 3.25,
                        }
                    },
                    ..Default::default()
                };
                let tree = Bvh::build_instances_configured(&items, settings);
                let mut check = |got: &[u8], field: &str| {
                    let (expected, rest) = $bytes.split_at(got.len());
                    assert_eq!(got, expected, "{} {mode} {n} {field}", stringify!($f));
                    $bytes = rest;
                };
                check(
                    &[
                        tree.is_tlas(),
                        tree.is_blas(),
                        tree.is_indexed(),
                        tree.has_custom_geometry(),
                        tree.is_over_aabbs(),
                        tree.is_over_indices(),
                        tree.is_refittable(),
                        tree.is_rebuildable(),
                        tree.may_have_holes(),
                        tree.has_ordered_nodes(),
                        tree.has_opacity_micro_maps(),
                    ]
                    .map(u8::from),
                    "flags",
                );
                check(&tree.sah_cost().to_ne_bytes(), "sah");
                check(&tree.depth().to_ne_bytes(), "depth");
                for count in [
                    tree.node_count(),
                    tree.leaf_count(),
                    tree.primitive_count(),
                    tree.nodes().len() as $i,
                    tree.primitive_indices().len() as $i,
                ] {
                    check(&count.to_ne_bytes(), "count");
                }
                for node in tree.nodes() {
                    for value in node.min {
                        check(&value.to_ne_bytes(), "min");
                    }
                    check(&node.left_first.to_ne_bytes(), "first");
                    for value in node.max {
                        check(&value.to_ne_bytes(), "max");
                    }
                    check(&node.tri_count.to_ne_bytes(), "size");
                }
                for id in tree.primitive_indices() {
                    check(&id.to_ne_bytes(), "primitive");
                }
                for (i, item) in items.iter().enumerate() {
                    let record = item.to_ne_bytes((i % 3) as $i);
                    check(&record[..39 * size_of::<$f>() + 4], "instance");
                }
            }
        }
    }};
}

#[test]
fn precomputed_instance_bounds() {
    let exe = format!("target/precomputed-tlas-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/precomputed_tlas.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let result = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(result.status.success());
    let mut bytes = result.stdout.as_slice();
    compare!(tinybvh_rust::double, f64, u64, bytes);
    compare!(tinybvh_rust, f32, u32, bytes);
    assert!(bytes.is_empty());
}
