#[path = "support/kernels.rs"]
mod kernels;
use std::{fs, process::Command};
use tinybvh_rust::{self as single, double, CpuKernel};

fn take<const N: usize>(bytes: &mut &[u8]) -> [u8; N] {
    let (head, tail) = bytes.split_at(N);
    *bytes = tail;
    head.try_into().unwrap()
}

macro_rules! check {
    ($input:ident,$kernel:ident,$api:ident,$f:ty,$idx:ty,$trace:ident,$octant:ident,$batch:ident) => {{
        use $api::{CpuBvh, Ray, Triangle};
        let mesh: Vec<Triangle> = fs::read("cpp-reference/testdata/suzanne.bin").unwrap()[4..]
            .as_chunks::<48>()
            .0
            .iter()
            .map(|tri| {
                std::array::from_fn(|v| {
                    std::array::from_fn(|k| {
                        let at = v * 16 + k * 4;
                        f32::from_le_bytes(tri[at..at + 4].try_into().unwrap()) as $f
                    })
                })
            })
            .collect();
        let mut four = CpuBvh::<4>::build(&mesh, 1);
        let mut eight = CpuBvh::<8>::build(&mesh, 1);
        four.set_kernel($kernel);
        eight.set_kernel($kernel);
        let mut hits = [0u8; 2];
        let mut distinct = [0u32; 2];
        let mut rays = Vec::new();
        let mut expected = Vec::new();
        let bits = |h: $api::Hit| {
            (h.t.to_bits(), h.u.to_bits(), h.v.to_bits(), h.prim, h.inst)
        };
        for i in 0..1064 {
            let mut read = || <$f>::from_ne_bytes(take(&mut $input));
            let od: [[$f; 2]; 3] = std::array::from_fn(|_| [read(), read()]);
            let limit = read();
            let mut ray = Ray::new(od.map(|v| v[0]), od.map(|v| v[1]), limit);
            ray.inst_idx = <$idx>::from_ne_bytes(take(&mut $input));
            ray.hit.inst = (42 + i) as _;

            let [x, y, z] = ray.reciprocal().map(|v| v >= 0.);
            let runtime = x as usize + 2 * y as usize + 4 * z as usize;
            macro_rules! query {
                ($tree:ident, $a:literal, $b:literal, $c:literal) => {{
                    let mut r = ray;
                    let shadow = $tree.is_occluded_octant::<$a, $b, $c>(&r);
                    let cost = $tree.$octant::<$a, $b, $c>(&mut r);
                    (shadow, cost, r.hit)
                }};
            }
            macro_rules! dispatch {
                ($tree:ident, $hint:ident) => {
                    match $hint {
                        0 => query!($tree,  false, false, false),
                        1 => query!($tree,  true, false, false),
                        2 => query!($tree,  false, true, false),
                        3 => query!($tree,  true, true, false),
                        4 => query!($tree,  false, false, true),
                        5 => query!($tree,  true, false, true),
                        6 => query!($tree,  false, true, true),
                        7 => query!($tree,  true, true, true),
                        _ => unreachable!(),
                    }
                };
            }
            macro_rules! normal {
                ($tree:ident) => {{
                    let mut r = ray;
                    let shadow = $tree.is_occluded(&r);
                    let cost = $tree.$trace(&mut r);
                    (shadow, cost, r.hit)
                }};
            }
            let ordinary = [normal!(four), normal!(eight)];
            for hint in 0..8 {
                let direct = [dispatch!(four, hint), dispatch!(eight, hint)];
                for (j, (shadow, cost, h)) in direct.into_iter().enumerate() {
                    let width = 4 << j;
                    macro_rules! field {
                        ($value:expr) => {{
                            let bytes = ($value).to_ne_bytes();
                            assert_eq!(
                                bytes,
                                take(&mut $input),
                                "{:?} {} CPU{width} ray {i} hint {hint} {}",
                                $kernel,
                                stringify!($f),
                                stringify!($value)
                            );
                        }};
                    }
                    field!(shadow as u8);
                    field!(cost);
                    field!(h.t);
                    field!(h.u);
                    field!(h.v);
                    field!(h.prim);
                    field!(h.inst);
                    if hint == runtime {
                        let (blocked, steps, hit) = ordinary[j];
                        assert_eq!((blocked, steps, bits(hit)), (shadow, cost, bits(h)));
                        if h.t < limit {
                            hits[j] |= 1 << hint;
                        }
                    } else if direct[j] != ordinary[j] {
                        distinct[j] += 1;
                    }
                }
            }
            rays.push(ray);
            expected.push(ordinary);
            let before = ray;
            ray.set_hit_prim(!((i * 17) as $idx));
            assert_eq!(ray.hit.prim, <$idx>::from_ne_bytes(take(&mut $input)));
            assert_eq!(ray.hit.inst, <$idx>::from_ne_bytes(take(&mut $input)));
            assert_eq!(Ray { hit: before.hit, ..ray }, before);
            assert_eq!((ray.hit.t,ray.hit.u,ray.hit.v), (limit,0.,0.));
        }
        // Replay the same rays with a shared traversal stack per worker.
        for threads in [1, 3] {
            let shadows = [four.occluded_batch(&rays, threads), eight.occluded_batch(&rays, threads)];
            let mut a = rays.clone();
            let mut b = rays.clone();
            let costs = [four.$batch(&mut a, threads), eight.$batch(&mut b, threads)];
            for (j, batch) in [a, b].iter().enumerate() {
                for (i, r) in batch.iter().enumerate() {
                    let (shadow, cost, h) = expected[i][j];
                    assert_eq!((shadows[j][i], costs[j][i], bits(r.hit)), (shadow, cost, bits(h)));
                }
            }
        }
        let maps: Vec<_> = (0..2 * mesh.len() + 1)
            .map(|j| 0x5a3c9741 ^ (j as u32).wrapping_mul(0x9e3779b9))
            .collect();
        let clear = vec![0; maps.len()];
        for batch in 0..10 {
            let mut rays = Vec::with_capacity(1025);
            let mut expected: [Vec<bool>; 4] = std::array::from_fn(|_| Vec::with_capacity(1025));
            let mut closest: [Vec<_>; 4] = std::array::from_fn(|_| Vec::with_capacity(1025));
            for i in 0..1025 {
                let mut read = || <$f>::from_ne_bytes(take(&mut $input));
                let od: [[$f; 2]; 3] = std::array::from_fn(|_| [read(), read()]);
                let mut ray = Ray::new(od.map(|v| v[0]), od.map(|v| v[1]), read());
                ray.inst_idx = (i + 1) as $idx;
                ray.hit.u = -0.5;
                ray.hit.v = 0.25;
                ray.hit.prim = 37;
                ray.hit.inst = 42;
                rays.push(ray);
                for (flags, hits) in expected.iter_mut().zip(&mut closest) {
                    flags.push(take::<1>(&mut $input)[0] != 0);
                    let cost = i32::from_ne_bytes(take(&mut $input));
                    let words: [$idx; 5] = std::array::from_fn(|_| <$idx>::from_ne_bytes(take(&mut $input)));
                    hits.push((cost, words));
                }
            }
            let flags = &expected[0];
            assert!(flags.contains(&true) && flags.contains(&false));
            if batch >= 8 {
                assert_eq!(flags[1024], batch == 8, "last ray must distinguish mixed directions");
            }
            assert!(expected[3].iter().all(|&hit| !hit));
            for (i, (map, n)) in [(&maps, 0), (&maps, 7), (&maps, 8), (&clear, 8)].into_iter().enumerate() {
                four.set_opacity_micro_maps(map, n);
                for threads in [1, 3] {
                    assert_eq!(four.occluded_batch(&rays, threads), expected[i], "batch {batch}, map {i}, {threads} workers");
                    let mut traced = rays.clone();
                    let costs = four.$batch(&mut traced, threads);
                    for (j, ray) in traced.iter().enumerate() {
                        let (t, u, v, prim, inst) = bits(ray.hit);
                        assert_eq!((costs[j], [t, u, v, prim, inst]), closest[i][j],
                            "{:?} {} batch {batch}, map {i}, {threads} workers, ray {j}", $kernel, stringify!($f));
                        assert_eq!(Ray { hit: rays[j].hit, ..*ray }, rays[j]);
                    }
                }
            }
        }
        assert_eq!(hits, [255; 2]);
        assert!(distinct.into_iter().all(|count| count > 0));
    }};
}
fn oracle(kernel: CpuKernel, debug: bool) -> Vec<u8> {
    let exe = format!(
        "target/direct-octants-{}-{kernel:?}-{debug}",
        std::process::id()
    );
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args(kernels::flags(kernel))
            .args(debug.then_some("-D_DEBUG"))
            .args([
                "-std=c++17",
                "-ffp-contract=off",
                "-O2",
                "-Icpp-reference",
                "-pthread",
                "tests/direct_octants.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let out = Command::new(&exe).output().unwrap();
    fs::remove_file(exe).unwrap();
    assert!(out.status.success());
    out.stdout
}

macro_rules! compare {
    ($debug:literal, $trace:ident, $octant:ident, $batch:ident) => {{
        let run = |kernel| {
            let bytes = oracle(kernel, $debug);
            let mut input = bytes.as_slice();
            check!(input, kernel, double, f64, u64, $trace, $octant, $batch);
            check!(input, kernel, single, f32, u32, $trace, $octant, $batch);
            assert!(input.is_empty());
        };
        run(CpuKernel::Scalar);
        #[cfg(target_arch = "aarch64")]
        run(CpuKernel::Neon);
        #[cfg(target_arch = "x86_64")]
        kernels::x86(run);
    }};
}

#[test]
fn direct_octants() {
    compare!(false, intersect, intersect_octant, intersect_batch);
}

#[cfg(feature = "diagnostics")]
#[test]
fn upstream_debug_steps() {
    compare!(
        true,
        intersect_debug,
        intersect_octant_debug,
        intersect_batch_debug
    );
}

#[cfg(feature = "diagnostics")]
#[test]
fn coincident_passes() {
    use single::{CpuBvh, Ray};
    // The first hit sets the limit to exactly the deferred distance.
    // All 16 leaves survive pruning, even when opacity rejects every hit.
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]; 64];
    let clear = [0; 64];
    let mut four = CpuBvh::<4>::build(&mesh, 1);
    let mut eight = CpuBvh::<8>::build(&mesh, 1);
    let ray = Ray::new([0.25, 0.25, 1.], [0., 0., -1.], 2.);
    eight.set_kernel(CpuKernel::Scalar);
    let interiors = eight.intersect(&mut { ray });
    assert!(interiors > 1 && interiors < 16);
    eight.set_kernel(CpuKernel::Avx2);
    for transparent in [false, true] {
        if transparent {
            four.set_opacity_micro_maps(&clear, 4);
            eight.set_opacity_micro_maps(&clear, 4);
        }
        for kernel in [CpuKernel::Sse42, CpuKernel::Neon, CpuKernel::Avx2] {
            four.set_kernel(kernel);
            let mut counted = ray;
            let mut ordinary = ray;
            assert_eq!(four.intersect_debug(&mut counted), 16);
            assert_eq!(four.intersect(&mut ordinary), 0);
            assert_eq!(counted, ordinary);
            assert_eq!(counted.hit.t, if transparent { 2. } else { 1. });
            let mut miss = Ray::new([2., 2., 1.], ray.direction, 2.);
            assert_eq!(four.intersect_debug(&mut miss), 1);
        }
        let mut counted = ray;
        let mut ordinary = ray;
        assert_eq!(eight.intersect_debug(&mut counted), interiors);
        assert_eq!(eight.intersect(&mut ordinary), 0);
        assert_eq!(counted, ordinary);
    }
}
