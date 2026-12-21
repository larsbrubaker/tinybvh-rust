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
    ($input:ident,$kernel:ident,$api:ident,$f:ty) => {{
        use $api::{Bvh, CpuBvh, Ray, Triangle};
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
        let binary = Bvh::build_with_threads(&mesh, 1);
        let mut four = CpuBvh::<4>::build(&mesh, 1);
        four.set_kernel($kernel);
        let mut octants = 0u8;
        for i in 0..4104 {
            let [o, d] = std::array::from_fn(|_| {
                std::array::from_fn(|_| <$f>::from_ne_bytes(take(&mut $input)))
            });
            let limit = <$f>::from_ne_bytes(take(&mut $input));
            let mask = u32::from_ne_bytes(take(&mut $input));
            let ray = if i % 2 == 0 {
                Ray::new_normalized(o, d, limit)
            } else {
                Ray::normalized_with_mask(o, d, limit, mask)
            };
            for value in ray.direction.into_iter().chain(ray.reciprocal()) {
                assert_eq!(
                    value.to_ne_bytes(),
                    take(&mut $input),
                    "direction or reciprocal {i}"
                );
            }
            assert_eq!(ray.mask.to_ne_bytes(), take(&mut $input));
            macro_rules! trace {
                ($tree:ident) => {{
                    let mut r = ray;
                    let shadow = $tree.is_occluded(&r);
                    assert_eq!(shadow as u8, take::<1>(&mut $input)[0], "shadow {i}");
                    let cost = $tree.intersect(&mut r);
                    assert_eq!(cost.to_ne_bytes(), take(&mut $input), "cost {i}");
                    for v in [r.hit.t, r.hit.u, r.hit.v] {
                        assert_eq!(
                            v.to_ne_bytes(),
                            take(&mut $input),
                            "{} ray {i} {:?}",
                            stringify!($tree),
                            ray
                        );
                    }
                    assert_eq!(r.hit.prim.to_ne_bytes(), take(&mut $input));
                    assert_eq!(r.hit.inst.to_ne_bytes(), take(&mut $input));
                    if i >= 8 && r.hit.t < limit {
                        octants |= 1 << ((i - 8) % 8);
                    }
                }};
            }
            trace!(binary);
            trace!(four);
        }
        assert_eq!(octants, 255);
    }};
}
fn compare(kernel: CpuKernel) {
    let exe = format!("target/normalize-{}-{kernel:?}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args(kernels::flags(kernel))
            .args([
                "-std=c++17",
                "-ffp-contract=off",
                "-O2",
                "-Icpp-reference",
                "-pthread",
                "tests/normalize.cpp",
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
    check!(input, kernel, double, f64);
    check!(input, kernel, single, f32);
    assert!(input.is_empty());
}
#[test]
fn normalized_constructor() {
    compare(CpuKernel::Scalar);
    #[cfg(target_arch = "aarch64")]
    compare(CpuKernel::Neon);
    #[cfg(target_arch = "x86_64")]
    kernels::x86(compare);
}
