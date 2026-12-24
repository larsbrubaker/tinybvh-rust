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
    ($input:ident,$kernel:ident,$api:ident,$f:ty,$idx:ty) => {{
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
                    let cost = $tree.intersect_octant::<$a, $b, $c>(&mut r);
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
                    let cost = $tree.intersect(&mut r);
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
            let costs = [four.intersect_batch(&mut a, threads), eight.intersect_batch(&mut b, threads)];
            for (j, batch) in [a, b].iter().enumerate() {
                for (i, r) in batch.iter().enumerate() {
                    let (shadow, cost, h) = expected[i][j];
                    assert_eq!((shadows[j][i], costs[j][i], bits(r.hit)), (shadow, cost, bits(h)));
                }
            }
        }
        for batch in 0..10 {
            let mut rays = Vec::with_capacity(1025);
            let mut flags = Vec::with_capacity(1025);
            for _ in 0..1025 {
                let mut read = || <$f>::from_ne_bytes(take(&mut $input));
                let od: [[$f; 2]; 3] = std::array::from_fn(|_| [read(), read()]);
                rays.push(Ray::new(od.map(|v| v[0]), od.map(|v| v[1]), read()));
                flags.push(take::<1>(&mut $input)[0] != 0);
            }
            assert!(flags.contains(&true) && flags.contains(&false));
            if batch >= 8 {
                assert_eq!(flags[1024], batch == 8, "last ray must distinguish mixed directions");
            }
            for threads in [1, 3] {
                assert_eq!(four.occluded_batch(&rays, threads), flags, "batch {batch}, {threads} workers");
            }
        }
        assert_eq!(hits, [255; 2]);
        assert!(distinct.into_iter().all(|count| count > 0));
    }};
}
fn compare(kernel: CpuKernel) {
    let exe = format!("target/direct-octants-{}-{kernel:?}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args(kernels::flags(kernel))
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
    let mut input = out.stdout.as_slice();
    check!(input, kernel, double, f64, u64);
    check!(input, kernel, single, f32, u32);
    assert!(input.is_empty());
}
#[test]
fn direct_octants() {
    compare(CpuKernel::Scalar);
    #[cfg(target_arch = "aarch64")]
    compare(CpuKernel::Neon);
    #[cfg(target_arch = "x86_64")]
    kernels::x86(compare);
}
