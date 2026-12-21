use std::process::Command;
use tinybvh_rust::CpuKernel;

macro_rules! compare {
    ($module:path, $f:ty, $input:ident, $kernel:ident, $top:ident, $rays:ident, $flags:ident, $trace:expr) => {{
        use $module as api;
        let mesh: [api::Triangle; 12] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                [
                    (i % 4 * 2 + usize::from(j == 1)) as $f,
                    (i / 4 * 2 + usize::from(j == 2)) as $f,
                    0.,
                ]
            })
        });
        let mut cpu = api::CpuBvh::<4>::build(&mesh, 1);
        cpu.set_kernel($kernel);
        let items: [_; 3] = std::array::from_fn(|i| {
            let mut transform = std::array::from_fn(|k| if k % 5 == 0 { 1. } else { 0. });
            transform[3] = (i * 8) as $f;
            api::Instance::from_cpu4(&cpu, transform)
        });
        let $top = api::Bvh::build_instances(&items);
        for translated in [false, true] {
            for batch in 0..16 {
                let mut $rays: [_; N] = std::array::from_fn(|i| {
                    let oct = match batch {
                        0..8 => batch,
                        8 => i % 8,
                        _ => (i / 8 + batch) % 8,
                    };
                    let dx = if oct & 1 != 0 { 0.0625 } else { -0.0625 };
                    let dy = if oct & 2 != 0 { 0.03125 } else { -0.03125 };
                    let dz = if oct & 4 != 0 { 1. } else { -1. };
                    let mut x = (i % 4 * 2) as $f + 0.25;
                    if translated {
                        x += (i / 8 % 3 * 8) as $f;
                    }
                    if batch >= 10 && i < N - 8 {
                        x += 100.;
                    }
                    let y = (i / 4 % 3 * 2) as $f + 0.25;
                    let mut r =
                        api::Ray::new([x, y, -dz], [dx, dy, dz], if i % 7 != 0 { 8. } else { 0.5 });
                    r.hit.u = 0.75;
                    r.hit.v = 0.125;
                    r.hit.prim = 111;
                    r.hit.inst = 222;
                    r
                });
                let mut $flags = [true; N];
                let (shadow, cost) = if translated {
                    $trace
                } else {
                    (
                        cpu.is_occluded_bundle_sized(&$rays, &mut $flags),
                        cpu.intersect_bundle_sized(&mut $rays),
                    )
                };
                let mut check = |data: &[u8], lane: usize, field: &str| {
                    let (expected, rest) = $input.split_at(data.len());
                    $input = rest;
                    assert_eq!(
                        data,
                        expected,
                        "{} {:?} N={N} TLAS={translated} batch={batch} lane={lane} {field}",
                        stringify!($f),
                        $kernel
                    );
                };
                check(&shadow.to_ne_bytes(), 0, "shadow cost");
                check(&cost.to_ne_bytes(), 0, "cost");
                for (i, r) in $rays.iter().enumerate() {
                    check(&[$flags[i] as u8], i, "occlusion");
                    check(&r.hit.t.to_ne_bytes(), i, "t");
                    check(&r.hit.u.to_ne_bytes(), i, "u");
                    check(&r.hit.v.to_ne_bytes(), i, "v");
                    check(&r.hit.prim.to_ne_bytes(), i, "primitive");
                    check(&r.hit.inst.to_ne_bytes(), i, "instance");
                }
            }
        }
    }};
}
fn run<const N: usize>(kernel: CpuKernel) {
    let exe = format!("target/bundle-{}-{N}-{kernel:?}", std::process::id());
    let mut cmd = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()));
    if kernel == CpuKernel::Avx2 {
        cmd.args(["-mavx2", "-mfma"]);
    } else {
        cmd.arg("-DTINYBVH_NO_SIMD");
    }
    assert!(cmd
        .arg(format!("-DTINYBVH_BUNDLE_RAYS={N}"))
        .args([
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-pthread",
            "-Icpp-reference",
            "tests/bundle_sizes.cpp",
            "-o",
            &exe
        ])
        .status()
        .unwrap()
        .success());
    let result = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(result.status.success());
    let mut input = result.stdout.as_slice();
    compare!(
        tinybvh_rust,
        f32,
        input,
        kernel,
        top,
        rays,
        flags,
        if kernel == CpuKernel::Avx2 {
            (
                top.is_occluded_bundle_avx2_sized(&rays, &mut flags),
                top.intersect_bundle_avx2_sized(&mut rays),
            )
        } else {
            (
                top.is_occluded_bundle_sized(&rays, &mut flags),
                top.intersect_bundle_sized(&mut rays),
            )
        }
    );
    if kernel == CpuKernel::Scalar {
        compare!(
            tinybvh_rust::double,
            f64,
            input,
            kernel,
            top,
            rays,
            flags,
            (
                top.is_occluded_bundle_sized(&rays, &mut flags),
                top.intersect_bundle_sized(&mut rays)
            )
        );
    }
    assert!(input.is_empty());
}
#[test]
fn alternate_widths() {
    let check = |kernel| {
        run::<8>(kernel);
        run::<24>(kernel);
        run::<72>(kernel);
        run::<256>(kernel);
    };
    check(CpuKernel::Scalar);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        check(CpuKernel::Avx2);
    }
}

#[test]
fn last_packet_completes_through_an_instance() {
    // Exercise the highest bit on hosts without an x86 C++ reference too.
    use tinybvh_rust::{Bvh, CpuBvh, Instance, Ray};
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
    let mut tree = CpuBvh::<4>::build(&mesh, 1);
    tree.set_kernel(CpuKernel::Avx2);
    let objects: [_; 2] = std::array::from_fn(|i| {
        let mut transform = std::array::from_fn(|j| if j % 5 == 0 { 1. } else { 0. });
        transform[3] = 2. * i as f32;
        Instance::from_cpu4(&tree, transform)
    });
    let top = Bvh::build_instances(&objects);
    let mut rays = std::array::from_fn(|i| {
        Ray::new(
            [if i >= 248 { 2.25 } else { 8. }, 0.25, 1.],
            [0.0625, -0.0625, -1.],
            10.,
        )
    });
    let mut flags = [true; 256];
    top.is_occluded_bundle_avx2_sized(&rays, &mut flags);
    top.intersect_bundle_avx2_sized(&mut rays);
    for (i, ray) in rays.iter().enumerate() {
        assert_eq!(flags[i], i >= 248);
        if i >= 248 {
            assert_eq!(ray.hit.inst, 1);
            assert_eq!(ray.hit.t, 1.);
        } else {
            assert_eq!(ray.hit.t, 10.);
        }
    }
}

#[test]
fn unsupported_counts_do_not_write_shadow_flags() {
    use tinybvh_rust::{CpuBvh, Ray};
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
    let tree = CpuBvh::<4>::build(&mesh, 1);
    fn reject<const N: usize>(tree: &CpuBvh<'_, 4>) {
        let rays = [Ray::new([2., 2., 1.], [0., 0., -1.], 8.); N];
        let mut flags = [true; N];
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            tree.is_occluded_bundle_sized(&rays, &mut flags);
        }))
        .is_err());
        assert!(flags.iter().all(|&v| v));
    }
    reject::<0>(&tree);
    reject::<7>(&tree);
    reject::<12>(&tree);
    reject::<264>(&tree);
}
