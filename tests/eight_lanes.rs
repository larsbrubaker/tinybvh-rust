// Exercise exact and nearly tied BVH8 children plus individual nonfinite faces.
#[path = "support/kernels.rs"]
mod kernels;
use std::{fs, process::Command};
use tinybvh_rust::{self as single, double, CpuKernel};

fn take<'a>(data: &mut &'a [u8], n: usize) -> &'a [u8] {
    let (value, rest) = data.split_at(n);
    *data = rest;
    value
}
macro_rules! check {
    ($data:ident, $api:ident, $f:ty, $idx:ty, $kernel:ident) => {{
        use $api::{CpuBvh, Ray};
        macro_rules! read {
            ($t:ty) => {
                <$t>::from_ne_bytes(
                    take(&mut $data, std::mem::size_of::<$t>())
                        .try_into()
                        .unwrap(),
                )
            };
        }
        let n = read!(u32) as usize;
        let payload = read!(u32) as usize;
        let mut cache = take(&mut $data, n).to_vec();

        let maps: [[u32; 64]; 8] = std::array::from_fn(|lane| {
            let mut bits = [0; 64];
            bits[8 * lane..8 * lane + 8].fill(u32::MAX);
            bits
        });
        let root = n - payload;
        let end = root + 48 * std::mem::size_of::<$f>();
        for mode in 0..14 {
            for mask in 0u32..256 {
                cache[root..end].copy_from_slice(take(&mut $data, end - root));
                let mut tree = CpuBvh::<8>::load(&cache).unwrap();
                tree.set_kernel($kernel);
                let avx = $kernel == CpuKernel::Avx2 && std::mem::size_of::<$f>() == 4;
                for oct in 0..8 {
                    let d = std::array::from_fn(|i| {
                        let magnitude = [0.125, 0.25, 1.][i];
                        if oct & (1 << i) == 0 {
                            -magnitude
                        } else {
                            magnitude
                        }
                    });
                    for limit in [4., 8.] {
                        let mut ray = Ray::new(d.map(|x| -4. * x), d, limit);
                        ray.inst_idx = 73;
                        ray.hit.prim = 81;
                        ray.hit.inst = 42;
                        ray.hit.u = -0.5;
                        ray.hit.v = 0.25;
                        let expected = (
                            read!(u8) != 0,
                            read!(i32),
                            read!($f).to_bits(),
                            read!($f).to_bits(),
                            read!($f).to_bits(),
                            read!($idx),
                            read!($idx),
                        );

                        let mut actual = ray;
                        let shadow = tree.is_occluded(&ray);
                        let cost = tree.intersect(&mut actual);
                        let h = actual.hit;
                        assert_eq!(
                            (
                                shadow,
                                cost,
                                h.t.to_bits(),
                                h.u.to_bits(),
                                h.v.to_bits(),
                                h.prim,
                                h.inst
                            ),
                            expected,
                            "width={} mode={mode} mask={mask} oct={oct} kernel={:?}",
                            stringify!($f),
                            $kernel
                        );
                        if limit == 8. {
                            // One shadow bit cannot distinguish lost candidates
                            // when other overlapping leaves are opaque.
                            let mut probe = |kernel| {
                                tree.set_kernel(kernel);
                                let mut admitted = 0u8;
                                for (lane, map) in maps.iter().enumerate() {
                                    tree.set_opacity_micro_maps(map, 8);
                                    admitted |= u8::from(tree.is_occluded(&ray)) << lane;
                                }
                                tree.set_opacity_micro_maps(&[], 0);
                                tree.set_kernel($kernel);
                                admitted
                            };
                            let admitted = probe($kernel);
                            assert_eq!(admitted, read!(u8), "mode={mode} mask={mask} oct={oct}");
                            if mode < 2 {
                                assert_eq!(admitted, mask as u8);
                                if !avx {
                                    assert_eq!(probe(CpuKernel::Avx2), admitted);
                                }
                            }
                        }
                        if mode < 2 {
                            // Scalar order uses the exact entry distance. With
                            // three or more children AVX2 folds the lowest three
                            // float bits into a lane key. Ties visit low lanes first.
                            let winner = |simd: bool| {
                                if mask == 0 || limit == 4. {
                                    return 81;
                                }
                                let quantized = simd && mask.count_ones() > 2;
                                let lane = if mode == 1 && !quantized {
                                    31 - mask.leading_zeros()
                                } else {
                                    mask.trailing_zeros()
                                };
                                4 * lane + if simd { 3 } else { 0 }
                            };
                            assert_eq!(h.prim, winner(avx) as $idx);
                            assert_eq!(shadow, winner(avx) != 81);
                            if !avx && std::mem::size_of::<$f>() == 4 {
                                // Also exercise the safe AVX2 path on ARM.
                                tree.set_kernel(CpuKernel::Avx2);
                                let mut simd = ray;
                                tree.intersect(&mut simd);
                                assert_eq!(simd.hit.prim, winner(true) as $idx);
                                assert_eq!(tree.is_occluded(&ray), shadow);
                                tree.set_kernel($kernel);
                            }
                        }
                    }
                }
            }
        }
    }};
}

fn compare(kernel: CpuKernel) {
    let exe = format!("target/eight-lanes-{}", std::process::id());
    let cache = format!("{exe}.bin");
    let mut cmd = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()));
    cmd.args(kernels::flags(kernel));
    assert!(cmd
        .args([
            "-std=c++17",
            "-ffp-contract=off",
            "-O2",
            "-Icpp-reference",
            "-pthread",
            "tests/eight_lanes.cpp",
            "-o",
            &exe
        ])
        .status()
        .unwrap()
        .success());
    let out = Command::new(&exe).arg(&cache).output().unwrap();
    fs::remove_file(exe).unwrap();
    fs::remove_file(cache).unwrap();
    assert!(out.status.success());
    let mut data = out.stdout.as_slice();
    check!(data, single, f32, u32, kernel);
    check!(data, double, f64, u64, kernel);
    assert!(data.is_empty());
}

#[test]
fn eight_lanes() {
    compare(CpuKernel::Scalar);
    #[cfg(target_arch = "x86_64")]
    kernels::x86(|kernel| {
        if kernel == CpuKernel::Avx2 {
            compare(kernel)
        }
    });
}
