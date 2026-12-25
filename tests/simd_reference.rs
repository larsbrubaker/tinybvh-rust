#[path = "support/kernels.rs"]
mod kernels;
#[path = "support/packets.rs"]
mod packets;
#[path = "support/simd_build.rs"]
mod simd_build;
#[path = "support/simd_opacity.rs"]
mod simd_opacity;
use tinybvh_rust::CpuKernel;
// The original SIMD regression compares different layouts with tolerances.
// Compare each Rust layout against the same C++ layout, bit for bit.
use std::process::Command;
use tinybvh_rust::{self as single, double};

struct Records<'a>(&'a [u8]);
impl Records<'_> {
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let (head, tail) = self.0.split_at(N);
        self.0 = tail;
        head.try_into().unwrap()
    }
    fn count(&mut self) -> usize {
        u32::from_ne_bytes(self.take()) as usize
    }
    fn component(&mut self) -> f32 {
        f32::from_ne_bytes(self.take())
    }
}

macro_rules! compare {
    ($input:ident,$kernel:ident,$module:ident,$f:ty,$i:ty,$lanes:literal,$constructor:ident,$scene:ident,$verts:ident,$indices:ident,$maps:ident) => {{
        use $module::{Bvh, CpuBvh, Instance, Ray, FAR};
        let vertices: Vec<_> = $verts.iter().map(|v| v.map(|x| x as $f)).collect();
        let mut tree = if $indices.is_empty() {
            CpuBvh::<$lanes>::build(vertices.as_chunks::<3>().0, 1)
        } else {
            let faces: Vec<_> = $indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|face| face.map(|i| i as $i))
                .collect();
            CpuBvh::<$lanes>::build_indexed(&vertices, &faces, 1)
        };
        tree.set_kernel($kernel);
        if !$maps.is_empty() {
            tree.set_opacity_micro_maps(&$maps, 4);
        }
        macro_rules! check {
            ($tree:ident) => {{
                let mut hit_octants = [false; 8];
                for j in 0..20000 {
                    let origin = std::array::from_fn(|_| $input.component() as $f);
                    let dir = std::array::from_fn(|_| $input.component() as $f);
                    let mut ray = Ray::new(origin, dir, FAR);
                    let shadow = ray;
                    let cost = $tree.intersect(&mut ray);
                    let label = || {
                        format!(
                            "{} BVH{} {} scene {} ray {j}",
                            stringify!($f),
                            $lanes,
                            stringify!($tree),
                            $scene
                        )
                    };
                    assert_eq!(cost, i32::from_ne_bytes($input.take()), "{} cost", label());
                    let h = ray.hit;
                    assert_eq!(h.t.to_ne_bytes(), $input.take(), "{} distance", label());
                    if h.t < 1e30f32 as $f {
                        let [x, y, z] = dir.map(|v| usize::from(v.is_sign_positive()));
                        hit_octants[x + 2 * y + 4 * z] = true;
                        assert_eq!(h.u.to_ne_bytes(), $input.take(), "{} u", label());
                        assert_eq!(h.v.to_ne_bytes(), $input.take(), "{} v", label());
                        assert_eq!(
                            h.prim as u64,
                            u64::from_ne_bytes($input.take()),
                            "{} primitive",
                            label()
                        );
                        assert_eq!(
                            h.inst as u64,
                            u64::from_ne_bytes($input.take()),
                            "{} instance",
                            label()
                        );
                        let short = Ray::new(origin, dir, h.t * 0.99f32 as $f);
                        assert_eq!(
                            $tree.is_occluded(&short) as u8,
                            $input.take::<1>()[0],
                            "{} short",
                            label()
                        );
                    }
                    assert_eq!(
                        $tree.is_occluded(&shadow) as u8,
                        $input.take::<1>()[0],
                        "{} shadow",
                        label()
                    );
                }
                assert_eq!(
                    hit_octants, [true; 8],
                    "scene {} needs hits in every octant",
                    $scene
                );
            }};
        }
        check!(tree);
        if $scene == 0 {
            let group: [_; 4] = std::array::from_fn(|_| {
                Instance::$constructor(&tree, std::array::from_fn(|_| $input.component() as $f))
            });
            let tlas = Bvh::build_instances(&group);
            check!(tlas);
        }
    }};
}

#[test]
fn upstream_simd_scenes() {
    run(CpuKernel::Scalar);
    if cfg!(target_arch = "aarch64") {
        run(CpuKernel::Neon);
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn x86_packed_kernels() {
    kernels::x86(run);
}
fn run(kernel: tinybvh_rust::CpuKernel) {
    let exe = format!("target/simd-reference-{}-{kernel:?}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args(kernels::flags(kernel))
            .args([
                "-std=c++17",
                "-O2",
                "-pthread",
                "-ffp-contract=off",
                "-Icpp-reference",
                "tests/simd_reference.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let out = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(out.status.success());
    let mut input = Records(&out.stdout);
    simd_opacity::compare(&mut input, kernel);
    if kernel == CpuKernel::Avx2 {
        for (shadow, cost, hit) in [1., 2f32.powi(-65)].into_iter().flat_map(tiny_determinant) {
            assert_eq!(input.count(), usize::from(shadow));
            assert_eq!(input.count(), cost as usize);
            for v in [hit.t, hit.u, hit.v] {
                assert_eq!(input.take(), v.to_ne_bytes());
            }
            assert_eq!(input.count(), hit.prim as usize);
        }
    }
    for scene in 0..3 {
        let verts: Vec<[f32; 3]> = (0..input.count())
            .map(|_| std::array::from_fn(|_| input.component()))
            .collect();
        let indices: Vec<_> = (0..input.count())
            .map(|_| u32::from_ne_bytes(input.take()))
            .collect();
        let maps: Vec<_> = (0..input.count())
            .map(|_| u32::from_ne_bytes(input.take()))
            .collect();
        compare!(input, kernel, single, f32, u32, 4, from_cpu4, scene, verts, indices, maps);
        compare!(input, kernel, single, f32, u32, 8, from_cpu8, scene, verts, indices, maps);
        compare!(input, kernel, double, f64, u64, 4, from_cpu4, scene, verts, indices, maps);
        if kernel == CpuKernel::Avx2 {
            packets::compare(&mut input, &verts, &indices, &maps);
        }
        if matches!(kernel, CpuKernel::Avx2 | CpuKernel::Neon) {
            if scene == 2 {
                let ties: Vec<_> = (0..8192 * 3)
                    .map(|_| std::array::from_fn(|_| input.component()))
                    .collect();
                simd_build::compare(&mut input, kernel, &ties, &[]);
            } else {
                simd_build::compare(&mut input, kernel, &verts, &indices);
            }
        }
    }
    if matches!(kernel, CpuKernel::Avx2 | CpuKernel::Neon) {
        simd_build::bunny(&mut input, kernel);
    }
    assert!(input.0.is_empty());
}

#[test]
fn cached_cpu_maps_can_be_changed_and_disabled() {
    let mesh = [[[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]]; 8];
    let tree = double::CpuBvh::<4>::build(&mesh, 1);
    let mut cache = Vec::new();
    tree.save(&mut cache).unwrap();
    let opaque = vec![u32::MAX; mesh.len()];
    let transparent = vec![0u32; mesh.len()];
    let mut loaded = double::CpuBvh::<4>::load(&cache).unwrap();
    let ray = double::Ray::new([0.1, 0.2, 0.], [0., 0., 1.], double::FAR);
    for (maps, n, expected) in [
        (&transparent[..], 4, false),
        (&opaque[..], 4, true),
        (&transparent[..], 4, false),
        (&[][..], 0, true),
    ] {
        loaded.set_opacity_micro_maps(maps, n);
        assert_eq!(loaded.is_occluded(&ray), expected);
        let mut r = ray;
        loaded.intersect(&mut r);
        assert_eq!(r.hit.t < double::FAR, expected);
    }
}

// Exercise each portable implementation even on builders with no x86 ISA.
#[test]
fn packed_kernel_ties_endpoints_and_fallbacks() {
    use tinybvh_rust::{CpuBvh, Ray};
    let mesh = [[[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]]; 3];
    let mut four = CpuBvh::<4>::build(&mesh, 1);
    let mut eight = CpuBvh::<8>::build(&mesh, 1);
    let mut double = double::CpuBvh::<4>::build(&mesh.map(|t| t.map(|p| p.map(f64::from))), 1);
    for kernel in [
        CpuKernel::Scalar,
        CpuKernel::Sse42,
        CpuKernel::Neon,
        CpuKernel::Avx2,
    ] {
        four.set_kernel(kernel);
        eight.set_kernel(kernel);
        double.set_kernel(kernel);
        for limit in [1., 2.] {
            let mut r = Ray::new([0.25, 0.25, 0.], [-0., 0., 1.], limit);
            let mut s = r;
            let mut d = double::Ray::new(
                r.origin.map(f64::from),
                r.direction.map(f64::from),
                limit.into(),
            );
            assert_eq!(four.is_occluded(&r), limit > 1.);
            assert_eq!(eight.is_occluded(&s), limit > 1.);
            assert_eq!(double.is_occluded(&d), limit > 1.);
            let c4 = four.intersect(&mut r);
            let c8 = eight.intersect(&mut s);
            let cd = double.intersect(&mut d);
            let four_simd = kernel != CpuKernel::Scalar;
            let eight_simd = kernel == CpuKernel::Avx2;
            let double_simd = matches!(kernel, CpuKernel::Neon | CpuKernel::Avx2);
            assert_eq!(
                (c4 == 0, c8 == 0, cd == 0),
                (four_simd, eight_simd, double_simd)
            );
            if limit > 1. {
                assert_eq!(r.hit.prim, if four_simd { 2 } else { 0 });
                assert_eq!(s.hit.prim, if eight_simd { 2 } else { 0 });
                assert_eq!(d.hit.prim, if double_simd { 2 } else { 0 });
            }
        }
    }
}

fn tiny_determinant(w: f32) -> [(bool, i32, single::Hit); 2] {
    let h = f32::from_bits(1 << 19) / w; // determinant 2^-130
    let mut tree = single::CpuBvh::<8>::build(&[[[0., 0., 0.], [w, 0., 0.], [0., h, 0.]]], 1);
    tree.set_kernel(CpuKernel::Avx2);
    [1., 2.].map(|limit| {
        let mut r = single::Ray::new([w * 0.25, h * 0.25, 1.], [0., 0., -1.], limit);
        (tree.is_occluded(&r), tree.intersect(&mut r), r.hit)
    })
}

#[test]
fn avx2_tests_numerators_before_reciprocal_overflow() {
    // A capped reciprocal for the parallel y slab rejects the narrow
    // triangle before reaching its leaf. Equal sides reach the same determinant.
    assert!(!tiny_determinant(1.)[1].0);
    let [endpoint, inside] = tiny_determinant(2f32.powi(-65));
    assert!(!endpoint.0);
    assert!(inside.0);
    assert_eq!(inside.2.t, f32::INFINITY);
}

#[test]
fn avx2_opacity_reciprocal_overflow_skips_missing_words() {
    // The determinant survives the numerator tests but its reciprocal
    // overflows. On x86 the SIMD opacity index for these lanes is 2^31.
    let w = 2f32.powi(-65);
    let mut tree = single::CpuBvh::<8>::build(&[[[0., 0., 0.], [w, 0., 0.], [0., w, 0.]]], 1);
    tree.set_kernel(CpuKernel::Avx2);
    tree.set_opacity_micro_maps(&[u32::MAX], 1);
    for q in [0.25, 0.] {
        let mut ray = single::Ray::new([w * q, w * q, 1.], [0., 0., -1.], 2.);
        let original = ray.hit;
        assert!(!tree.is_occluded(&ray), "shadow q={q}");
        tree.intersect(&mut ray);
        assert_eq!(ray.hit, original, "closest q={q}");
    }
}
