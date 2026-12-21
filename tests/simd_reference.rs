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
    ($input:ident,$arm:ident,$module:ident,$f:ty,$i:ty,$lanes:literal,$constructor:ident,$scene:ident,$verts:ident,$indices:ident,$maps:ident) => {{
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
        tree.set_arm_kernel($arm);
        if !$maps.is_empty() {
            tree.set_opacity_micro_maps(&$maps, 4);
        }
        macro_rules! check {
            ($tree:ident) => {{
                let mut hits = 0;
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
                        hits += 1;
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
                assert!(hits > 0);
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
    run(false);
    if cfg!(target_arch = "aarch64") {
        run(true);
    }
}

fn run(arm: bool) {
    let exe = format!("target/simd-reference-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args((!arm).then_some("-DTINYBVH_NO_SIMD"))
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
        compare!(input, arm, single, f32, u32, 4, from_cpu4, scene, verts, indices, maps);
        compare!(input, arm, single, f32, u32, 8, from_cpu8, scene, verts, indices, maps);
        compare!(input, arm, double, f64, u64, 4, from_cpu4, scene, verts, indices, maps);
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
