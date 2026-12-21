// Port of cpp-reference/tests/tiny_bvh_axis_ray_test.cpp. The expected
// distance is analytic, independent of every BVH layout and triangle kernel.
fn plates() -> Vec<[[f32; 3]; 3]> {
    let mut tris = Vec::new();
    for axis in 0..3 {
        for side in [-2., 2.] {
            for i in 0..16 {
                for j in 0..16 {
                    let corner = |k: i32| {
                        let mut p = [0.; 3];
                        p[axis] = side;
                        p[(axis + 1) % 3] = -4. + 0.5 * (i + (k & 1)) as f32;
                        p[(axis + 2) % 3] = -4. + 0.5 * (j + (k >> 1)) as f32;
                        p
                    };
                    tris.push([corner(0), corner(1), corner(2)]);
                    tris.push([corner(1), corner(3), corner(2)]);
                }
            }
        }
    }
    tris
}

fn rays(instances: usize, mut trace: impl FnMut([f32; 3], [f32; 3], f32)) {
    for inst in 0..instances {
        for origin in [[0.1, 0.2, 0.35], [-0.3, 0.25, -0.15], [0., 0., 0.]] {
            for i in 0..64usize {
                let d: [f32; 3] = std::array::from_fn(|k| [-1., -0., 0., 1.][(i >> (2 * k)) & 3]);
                let len = d.map(|x| x * x).iter().sum::<f32>();
                if len == 0. || len == 3. {
                    continue;
                }
                let dir = d.map(|x| x * (1. / len.sqrt()));
                // All origins lie inside the cube. The nearest forward plane
                // intersection is inside that plate's larger [-4,4] extent.
                let distance = (0..3)
                    .filter(|&k| dir[k] != 0.)
                    .map(|k| (2f32.copysign(dir[k]) - origin[k]) / dir[k])
                    .fold(f32::INFINITY, f32::min);
                let mut o = origin;
                o[2] += 20. * inst as f32;
                trace(o, dir, distance);
            }
        }
    }
}

fn transform(i: usize) -> [f32; 16] {
    let mut m = [0.; 16];
    for k in 0..4 {
        m[k * 5] = 1.;
    }
    if i > 0 {
        let u = i % 3;
        let v = (i + 1) % 3;
        m[u * 5] = 0.;
        m[v * 5] = 0.;
        m[u * 4 + v] = -1.;
        m[v * 4 + u] = 1.;
    }
    m[11] = i as f32 * 20.;
    m
}

macro_rules! check {
    ($acc:expr,$n:expr) => {{
        let acc = &$acc;
        rays($n, |o, d, t| {
            let ray = Ray::new(o.map(Float::from), d.map(Float::from), FAR);
            let mut hit = ray;
            acc.intersect(&mut hit);
            let expected = Float::from(t);
            assert!(
                (hit.hit.t - expected).abs() <= expected * 1e-4,
                "{o:?} {d:?} expected {t}, got {:?}",
                hit.hit
            );
            assert!(acc.is_occluded(&ray), "{o:?} {d:?}");
            assert!(
                !acc.is_occluded(&Ray::new(ray.origin, ray.direction, Float::from(t * 0.99))),
                "{o:?} {d:?}"
            );
        });
    }};
}
macro_rules! check_instances {
    ($tree:expr,$new:ident) => {{
        let tree = $tree;
        check!(tree, 1);
        let instances: [_; 4] =
            std::array::from_fn(|i| Instance::$new(&tree, transform(i).map(Float::from)));
        check!(Bvh::build_instances(&instances), 4);
    }};
}

#[test]
fn double_axis_rays() {
    use tinybvh_rust::double::*;
    type Float = f64;
    let tris: Vec<_> = plates()
        .into_iter()
        .map(|t| t.map(|v| v.map(f64::from)))
        .collect();
    check_instances!(Bvh::build(&tris), new);
    check_instances!(CpuBvh::<4>::build(&tris, 1), from_cpu4);
    check!(Bvh::build_hq(&tris), 1);
    check!(CpuBvh::<4>::build_hq(&tris, 1), 1);
}

#[test]
fn single_axis_rays() {
    use tinybvh_rust::*;
    type Float = f32;
    let tris = plates();
    check_instances!(Bvh::build(&tris), new);
    check_instances!(CpuBvh::<4>::build(&tris, 1), from_cpu4);
    check_instances!(CpuBvh::<8>::build(&tris, 1), from_cpu8);
    check!(Bvh::build_neon(&tris, 1, false), 1);
    check!(Bvh::build_quick(&tris), 1);
    check!(
        Bvh::build_with_options(
            &tris,
            BuildOptions {
                method: BuildMethod::FullSweep,
                threads: 1,
                keep_splitting: false
            }
        ),
        1
    );
    check!(CpuBvh::<4>::build_hq(&tris, 1), 1);
    check!(CpuBvh::<8>::build_hq(&tris, 1), 1);
    for mut tree in [Bvh::build(&tris), Bvh::build_hq(&tris)] {
        check!(tree, 1);
        check!(GpuBvh::from_bvh(&tree), 1);
        check!(Gpu4Bvh::from_bvh(&tree), 1);
        check!(CwBvh::from_bvh(&mut tree, 1), 1);
    }
}

#[test]
fn simd_bonsai_axis_rays() {
    use tinybvh_rust::*;
    type Float = f32;
    let tris = plates();
    for builder in [SimdBuilder::Avx, SimdBuilder::Neon] {
        for spatial_splits in [false, true] {
            let mut options = SimdBuildOptions::new(builder);
            options.spatial_splits = spatial_splits;
            let mut tree = Bvh::build_simd(&tris, options);
            check!(tree, 1);
            check!(GpuBvh::from_bvh(&tree), 1);
            check!(Gpu4Bvh::from_bvh(&tree), 1);
            check!(CwBvh::from_bvh(&mut tree, 1), 1);
            let mut four = CpuBvh::<4>::from_bvh(&mut tree, 1);
            for kernel in [CpuKernel::Neon, CpuKernel::Sse42, CpuKernel::Avx2] {
                four.set_kernel(kernel);
                check!(four, 1);
                let instances: [_; 4] =
                    std::array::from_fn(|i| Instance::from_cpu4(&four, transform(i)));
                let tlas = Bvh::build_instances(&instances);
                check!(tlas, 4);
                if kernel == CpuKernel::Avx2 {
                    rays(4, |o, d, t| {
                        let mut bundle = [Ray::new(o, d, FAR); 64];
                        let mut occluded = [false; 64];
                        for r in bundle.iter_mut().step_by(2) {
                            r.hit.t = t * 0.99;
                        }
                        tlas.is_occluded_bundle_avx2(&bundle, &mut occluded);
                        tlas.intersect_bundle_avx2(&mut bundle);
                        for (i, r) in bundle.iter().enumerate() {
                            assert_eq!(occluded[i], i % 2 == 1, "{o:?} {d:?}");
                            if i % 2 == 0 {
                                assert_eq!(r.hit.t, t * 0.99)
                            } else {
                                assert!((r.hit.t - t).abs() <= t * 1e-4, "{o:?} {d:?} {:?}", r.hit)
                            }
                        }
                    });
                }
            }
            let mut eight = CpuBvh::<8>::from_bvh(&mut tree, 1);
            eight.set_kernel(CpuKernel::Avx2);
            check_instances!(eight, from_cpu8);
        }
    }
}

#[test]
fn double_packed_axis_rays() {
    use tinybvh_rust::{double::*, CpuKernel};
    type Float = f64;
    let tris: Vec<_> = plates()
        .into_iter()
        .map(|t| t.map(|v| v.map(f64::from)))
        .collect();
    for kernel in [CpuKernel::Neon, CpuKernel::Avx2] {
        let mut tree = CpuBvh::<4>::build_hq(&tris, 1);
        tree.set_kernel(kernel);
        check_instances!(tree, from_cpu4);
    }
}
