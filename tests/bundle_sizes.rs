#[path = "support/kernels.rs"]
mod kernels;
use std::process::Command;
use tinybvh_rust::CpuKernel;

macro_rules! compare {
    ($module:path, $f:ty, $input:ident, $kernel:ident, $top:ident, $rays:ident, $flags:ident, $closest:ident, $debug:literal, $trace:expr) => {{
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
        let maps: [u32; 12] = std::array::from_fn(|i| if i % 3 == 0 { 0 } else { 0xffff });
        let mut cpu = api::CpuBvh::<4>::build(&mesh, 1);
        cpu.set_kernel($kernel);
        for translated in [false, true] {
            for batch in 0..16 {
                if $debug && batch >= 12 {
                    cpu.set_opacity_micro_maps(&maps, 4);
                } else {
                    cpu.set_opacity_micro_maps(&[], 0);
                }
                let items: [_; 3] = std::array::from_fn(|i| {
                    let mut transform = std::array::from_fn(|k| if k % 5 == 0 { 1. } else { 0. });
                    transform[3] = (i * 8) as $f;
                    api::Instance::from_cpu4(&cpu, transform)
                });
                let $top = api::Bvh::build_instances(&items);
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
                        cpu.$closest(&mut $rays),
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
fn oracle<const N: usize>(kernel: CpuKernel, debug: bool) -> Vec<u8> {
    let exe = format!(
        "target/bundle-{}-{N}-{kernel:?}-{debug}",
        std::process::id()
    );
    let mut cmd = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()));
    cmd.args(kernels::flags(kernel))
        .args(debug.then_some("-D_DEBUG"));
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
    result.stdout
}
macro_rules! check {
    ($kernel:ident, $debug:literal, $closest:ident, $avx:ident) => {{
        let bytes = oracle::<N>($kernel, $debug);
        let mut input = bytes.as_slice();
        compare!(
            tinybvh_rust,
            f32,
            input,
            $kernel,
            top,
            rays,
            flags,
            $closest,
            $debug,
            if $kernel == CpuKernel::Avx2 {
                (
                    top.is_occluded_bundle_avx2_sized(&rays, &mut flags),
                    top.$avx(&mut rays),
                )
            } else {
                (
                    top.is_occluded_bundle_sized(&rays, &mut flags),
                    top.$closest(&mut rays),
                )
            }
        );
        compare!(
            tinybvh_rust::double,
            f64,
            input,
            $kernel,
            top,
            rays,
            flags,
            $closest,
            $debug,
            (
                top.is_occluded_bundle_sized(&rays, &mut flags),
                top.$closest(&mut rays)
            )
        );
        assert!(input.is_empty());
    }};
}
fn run<const N: usize>(kernel: CpuKernel) {
    check!(
        kernel,
        false,
        intersect_bundle_sized,
        intersect_bundle_avx2_sized
    );
}

#[cfg(feature = "diagnostics")]
#[test]
fn debug_bundle_costs() {
    const N: usize = 64;
    let run = |kernel| {
        check!(
            kernel,
            true,
            intersect_bundle_debug,
            intersect_bundle_avx2_debug
        );
    };
    run(CpuKernel::Scalar);
    #[cfg(target_arch = "aarch64")]
    run(CpuKernel::Neon);
    #[cfg(target_arch = "x86_64")]
    kernels::x86(run);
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

#[cfg(feature = "diagnostics")]
#[test]
fn avx2_fallback_counts_each_ray_once() {
    use tinybvh_rust::{Bvh, CpuBvh, Instance, Ray};
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
    let mut cpu = CpuBvh::<4>::build(&mesh, 1);
    cpu.set_kernel(CpuKernel::Avx2);
    for map in &[[0], [0xffff]] {
        cpu.set_opacity_micro_maps(map, 4);
        let identity = std::array::from_fn(|k| if k % 5 == 0 { 1. } else { 0. });
        let items = [Instance::from_cpu4(&cpu, identity)];
        let top = Bvh::build_instances(&items);
        for mixed in [false, true] {
            let input: [_; 8] = std::array::from_fn(|i| {
                let dx = if mixed && i % 2 == 1 { -0.0625 } else { 0.0625 };
                Ray::new([0.25, 0.25, 1.], [dx, 0.03125, -1.], 8.)
            });
            let mut direct = input;
            let mut normal = input;
            let mut counted = input;
            assert_eq!(cpu.intersect_bundle_debug(&mut direct), 8);
            let visits = if mixed { 8 } else { 1 };
            assert_eq!(top.intersect_bundle_avx2_sized(&mut normal), visits);
            assert_eq!(top.intersect_bundle_avx2_debug(&mut counted), visits + 8);
            for i in 0..8 {
                assert_eq!(counted[i].hit.t, if map[0] == 0 { 8. } else { 1. });
                assert_eq!(counted[i].hit, normal[i].hit);
                assert_eq!(counted[i].hit, direct[i].hit);
            }
        }
    }
}
