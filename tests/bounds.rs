use std::process::Command;

macro_rules! compare {
    ($path:path,$float:ty,$index:ty,$input:ident,$gpu:expr) => {{
        use tinybvh_rust::{BuildSettings, SahCosts};
        use $path as b;
        #[derive(Debug)]
        struct Faces<'a>(&'a [[b::Vec3; 2]]);
        impl b::CustomGeometry for Faces<'_> {
            fn primitive_count(&self) -> usize {
                self.0.len()
            }
            fn bounds(&self, id: $index) -> (b::Vec3, b::Vec3) {
                let [lo, hi] = self.0[id as usize];
                (lo, hi)
            }
            fn intersect(&self, r: &b::Ray, id: $index) -> Option<b::Hit> {
                let [lo, hi] = self.0[id as usize];
                let t = (hi[2] - r.origin[2]) / r.direction[2];
                let u = r.origin[0] + t * r.direction[0] - lo[0];
                let v = r.origin[1] + t * r.direction[1] - lo[1];
                (t > 0.
                    && t < r.hit.t
                    && u >= 0.
                    && v >= 0.
                    && u <= hi[0] - lo[0]
                    && v <= hi[1] - lo[1])
                    .then_some(b::Hit {
                        t,
                        u,
                        v,
                        prim: id,
                        ..r.hit
                    })
            }
        }
        for mode in 0..3 {
            let settings = if mode == 0 {
                BuildSettings::default()
            } else {
                BuildSettings {
                    costs: SahCosts {
                        traversal: 2.75,
                        intersection: 0.625,
                    },
                    threads: 4,
                    keep_splitting: mode == 2,
                    use_full_sweep: true,
                    use_spatial_splits: true,
                    use_hploc: true,
                    post_optimize: Some(25),
                    ..Default::default()
                }
            };
            for n in [1, 2, 7, 50001] {
                let boxes: Vec<_> = (0..n)
                    .map(|i| {
                        let lo = [(i % 97) as $float, (i % 59) as $float, (i % 41) as $float];
                        let hi = [
                            lo[0] + (i % 3) as $float,
                            lo[1] + (i % 5) as $float,
                            lo[2] + (i % 7) as $float,
                        ];
                        [lo, hi]
                    })
                    .collect();
                let tree = if mode == 0 {
                    b::Bvh::build_aabb(&boxes)
                } else {
                    b::Bvh::build_aabb_configured(&boxes, settings)
                };
                let serial = b::Bvh::build_aabb_configured(
                    &boxes,
                    BuildSettings {
                        threads: 1,
                        ..settings
                    },
                );
                assert_eq!(tree.costs(), settings.costs);
                if mode == 2 {
                    assert_eq!(tree.leaf_count(), n as $index);
                }
                assert!(tree.nodes() == serial.nodes());
                assert!(tree.primitive_indices() == serial.primitive_indices());
                let mut bytes = Vec::new();
                macro_rules! dump {
                    ($tree:ident) => {{
                        let tree = &$tree;
                        bytes.extend(tree.sah_cost().to_ne_bytes());
                        bytes.extend((tree.depth() as $index).to_ne_bytes());
                        bytes.extend(tree.leaf_count().to_ne_bytes());
                        bytes.extend(tree.node_count().to_ne_bytes());
                        bytes.extend(tree.primitive_count().to_ne_bytes());
                        bytes.extend((tree.nodes().len() as $index).to_ne_bytes());
                        for (i, node) in tree.nodes().iter().enumerate() {
                            if i == 1 {
                                continue;
                            }
                            for v in node.min {
                                bytes.extend(v.to_ne_bytes());
                            }
                            bytes.extend(node.left_first.to_ne_bytes());
                            for v in node.max {
                                bytes.extend(v.to_ne_bytes());
                            }
                            bytes.extend(node.tri_count.to_ne_bytes());
                        }
                        for id in tree.primitive_indices() {
                            bytes.extend(id.to_ne_bytes());
                        }
                    }};
                }
                dump!(tree);
                ($gpu)(&tree, &mut bytes);
                let faces = Faces(&boxes);
                let custom = if mode == 0 {
                    b::Bvh::build_custom(&faces)
                } else {
                    b::Bvh::build_custom_configured(&faces, settings)
                };
                assert_eq!(tree.nodes(), custom.nodes());
                assert_eq!(tree.primitive_indices(), custom.primitive_indices());
                assert_eq!(tree.collect_nodes(0), custom.collect_nodes(0));
                dump!(custom);
                for flag in [
                    custom.is_over_aabbs(),
                    custom.is_over_indices(),
                    custom.is_refittable(),
                    custom.has_ordered_nodes(),
                ] {
                    bytes.extend((flag as $index).to_ne_bytes());
                }
                let nodes = tree.nodes().as_ptr();
                let order = tree.primitive_indices().as_ptr();
                let attached = tree.with_custom_geometry(&faces);
                assert_eq!(attached.nodes().as_ptr(), nodes);
                assert_eq!(attached.primitive_indices().as_ptr(), order);
                assert_eq!(attached.costs(), settings.costs);
                for query in [&custom, &attached] {
                    let mut rays: Vec<_> = (0..512)
                        .map(|i| {
                            b::Ray::new(
                                [(i % 101) as $float, (i % 61) as $float, 64.],
                                [0., 0., -1.],
                                if i % 3 == 1 { 35. } else { 80. },
                            )
                        })
                        .collect();
                    let shadows = query.occluded_batch(&rays, 4);
                    let costs = query.intersect_batch(&mut rays, 4);
                    for ((r, shadow), cost) in rays.iter().zip(shadows).zip(costs) {
                        bytes.push(u8::from(shadow));
                        bytes.extend(cost.to_ne_bytes());
                        bytes.extend(r.hit.t.to_ne_bytes());
                        bytes.extend(r.hit.u.to_ne_bytes());
                        bytes.extend(r.hit.v.to_ne_bytes());
                        bytes.extend(r.hit.prim.to_ne_bytes());
                        bytes.extend(r.hit.inst.to_ne_bytes());
                    }
                }
                let (expected, rest) = $input.split_at(bytes.len());
                if let Some(i) = expected.iter().zip(&bytes).position(|(a, b)| a != b) {
                    panic!(
                        "{} mode={mode} n={n} byte {i}: cpp={} rust={}",
                        stringify!($float),
                        expected[i],
                        bytes[i]
                    );
                }
                $input = rest;
            }
        }
    }};
}
#[test]
fn aabb_build() {
    let exe = format!("target/boxes-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/bounds.cpp",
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
    let mut input = result.stdout.as_slice();
    compare!(
        tinybvh_rust,
        f32,
        u32,
        input,
        |tree: &tinybvh_rust::BoundsBvh, out: &mut Vec<u8>| {
            let nodes = tree.gpu_nodes();
            out.extend((nodes.len() as u32).to_ne_bytes());
            for n in nodes {
                out.extend(n.to_ne_bytes());
            }
        }
    );
    compare!(tinybvh_rust::double, f64, u64, input, |_, _| {});
    assert!(input.is_empty());
}

#[derive(Debug)]
struct Preboxed(usize);

impl tinybvh_rust::CustomGeometry for Preboxed {
    fn primitive_count(&self) -> usize {
        self.0
    }
    fn bounds(&self, _: u32) -> (tinybvh_rust::Vec3, tinybvh_rust::Vec3) {
        panic!("bounds already supplied")
    }
    fn intersect(&self, ray: &tinybvh_rust::Ray, id: u32) -> Option<tinybvh_rust::Hit> {
        Some(tinybvh_rust::Hit {
            prim: id,
            t: 1.,
            ..ray.hit
        })
    }
}

#[test]
fn reuse_supplied_boxes() {
    use tinybvh_rust::{Bvh, Ray};
    let tree = Bvh::build_aabb(&[[[0.; 3], [1.; 3]]]).with_custom_geometry(&Preboxed(1));
    let mut ray = Ray::new([0.5, 0.5, 2.], [0., 0., -1.], 5.);
    tree.intersect(&mut ray);
    assert_eq!(ray.hit.t, 1.);
}

#[test]
#[should_panic(expected = "left == right")]
fn reject_mismatched_count() {
    tinybvh_rust::Bvh::build_aabb(&[[[0.; 3], [1.; 3]]]).with_custom_geometry(&Preboxed(2));
}
