// Verify the packed child mask for every permutation and ray octant.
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
        let maps: [[u32; 32]; 16] = std::array::from_fn(|prim| {
            let mut map = [0; 32];
            map[prim * 2..prim * 2 + 2].fill(u32::MAX);
            map
        });
        let mut orders = [const { std::collections::BTreeSet::new() }; 8];
        // First permutation with leaf masks, ordinary bounds, six NaN cases and six
        // open intervals, followed by the other 23 ordinary permutations.
        for plane in (-2..12).chain(std::iter::repeat_n(-1, 23)) {
            for mask in 0u32..16 {
                for varied in [false, true] {
                    let bytes = take(&mut $data, payload);
                    cache[n - payload..].copy_from_slice(bytes);
                    let mut tree = CpuBvh::<4>::load(&cache).unwrap();
                    for (oct, seen) in orders.iter_mut().enumerate() {
                        let lanes: [u32; 4] = std::array::from_fn(|i| {
                            let at = 24 * std::mem::size_of::<$f>() + 16 + 4 * i;
                            let perm = u32::from_ne_bytes(bytes[at..at + 4].try_into().unwrap());
                            (perm >> (2 * oct)) & 3
                        });
                        seen.insert(lanes);
                        let d = std::array::from_fn(|i| {
                            let magnitude = [0.125, 0.25, 1.][i];
                            if oct & (1 << i) == 0 {
                                -magnitude
                            } else {
                                magnitude
                            }
                        });
                        for limit in [4., 8., <$f>::NAN] {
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
                            tree.set_kernel($kernel);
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
                                "width={} plane={plane} mask={mask} oct={oct} order={lanes:?}",
                                stringify!($f)
                            );
                            if limit == 8. {
                                // Isolate every triangle, including deferred siblings.
                                let expected = (read!(u16), read!(u16));
                                let mut probe = |kernel| {
                                    tree.set_kernel(kernel);
                                    let (mut shadows, mut hits) = (0u16, 0u16);
                                    for (prim, map) in maps.iter().enumerate() {
                                        tree.set_opacity_micro_maps(map, 8);
                                        let mut candidate = ray;
                                        shadows |= u16::from(tree.is_occluded(&candidate)) << prim;
                                        tree.intersect(&mut candidate);
                                        if candidate.hit.t < limit {
                                            assert_eq!(candidate.hit.prim, prim as $idx);
                                            hits |= 1 << prim;
                                        }
                                    }
                                    tree.set_opacity_micro_maps(&[], 0);
                                    (shadows, hits)
                                };
                                assert_eq!(probe($kernel), expected);
                                if plane < 0 {
                                    assert_eq!(probe(CpuKernel::Avx2), expected);
                                }
                                if plane == -2 {
                                    for visible in 0u32..16 {
                                        let map: [u32; 32] = std::array::from_fn(|w| {
                                            if visible & (1 << ((w / 2) % 4)) != 0 {
                                                u32::MAX
                                            } else {
                                                0
                                            }
                                        });
                                        let mut mapped = CpuBvh::<4>::load(&cache).unwrap();
                                        mapped.set_kernel($kernel);
                                        mapped.set_opacity_micro_maps(&map, 8);
                                        let mut candidate = ray;
                                        let cost = mapped.intersect(&mut candidate);
                                        assert_eq!(
                                            (cost, candidate.hit.t.to_bits(), candidate.hit.prim),
                                            (read!(i32), read!($f).to_bits(), read!($idx)),
                                            "octant {oct}, hit mask {mask}, opacity mask {visible}"
                                        );
                                    }
                                }
                            }
                            // Exercise the safe ARM implementation on other hosts too.
                            // Strict limits retain the first equal-distance child.
                            // Within that leaf the highest tied primitive wins.
                            let mut winner = 81;
                            let mut distance = limit;
                            for lane in lanes.into_iter().rev() {
                                let z = if varied { lane as $f / 4. } else { 0. };
                                let t = 4. + z * d[2];
                                let triangles = if plane == -2 {
                                    mask
                                } else if mask & (1 << lane) != 0 {
                                    15
                                } else {
                                    0
                                };
                                if triangles != 0 && t < distance {
                                    distance = t;
                                    winner = 4 * lane + triangles.ilog2();
                                }
                            }
                            // Finite planes agree on both fused kernels.
                            // With NaNs, x86 min/max select their second operand.
                            if plane < 0 {
                                tree.set_kernel(CpuKernel::Avx2);
                                let mut avx = ray;
                                assert_eq!(tree.is_occluded(&avx), winner != 81);
                                tree.intersect(&mut avx);
                                assert_eq!(avx.hit.prim, winner as $idx);
                                assert_eq!(avx.hit.t.to_bits(), distance.to_bits());
                            }
                            tree.set_kernel(CpuKernel::Neon);
                            assert_eq!(tree.is_occluded(&ray), winner != 81);
                            tree.intersect(&mut ray);
                            assert_eq!(ray.hit.prim, winner as $idx);
                            assert_eq!(ray.hit.t.to_bits(), distance.to_bits());
                        }
                    }
                }
            }
        }
        for lane in 0..4 {
            cache[n - payload..].copy_from_slice(take(&mut $data, payload));
            loop {
                let resolution = read!(u32);
                if resolution == 0 {
                    break;
                }
                let count = read!(u32);
                let points: Vec<_> = (0..count).map(|_| (read!($f), read!($f))).collect();
                let stride = (resolution * resolution).div_ceil(32) as usize;
                for bit in 0..17 {
                    let mut map = vec![0u32; 16 * stride];
                    for i in 0..=(resolution + 1).pow(2) {
                        if (i + 1) & (1 << bit) != 0 {
                            map[lane * stride + i as usize / 32] |= 1 << (i % 32);
                        }
                    }
                    let mut tree = CpuBvh::<4>::load(&cache).unwrap();
                    tree.set_kernel($kernel);
                    tree.set_opacity_micro_maps(&map, resolution);
                    for &(u, v) in &points {
                        let mut ray = Ray::new([u, v, 1.], [0., 0., -1.], 2.);
                        ray.hit.prim = 81;
                        ray.hit.u = -1.;
                        ray.hit.v = -2.;
                        let shadow = tree.is_occluded(&ray);
                        let cost = tree.intersect(&mut ray);
                        let h = ray.hit;
                        assert_eq!(
                            (
                                shadow,
                                cost,
                                h.t.to_bits(),
                                h.u.to_bits(),
                                h.v.to_bits(),
                                h.prim
                            ),
                            (
                                read!(u8) != 0,
                                read!(i32),
                                read!($f).to_bits(),
                                read!($f).to_bits(),
                                read!($f).to_bits(),
                                read!($idx)
                            ),
                            "{} lane={lane} resolution={resolution} bit={bit} u={u} v={v}",
                            stringify!($f)
                        );
                    }
                }
            }
            let mut tree = CpuBvh::<4>::load(&cache).unwrap();
            tree.set_kernel($kernel);
            tree.set_opacity_micro_maps(&maps[lane], 8);
            for _ in 0..6 {
                let z = read!($f);
                let limit = read!($f);
                let mut ray = Ray::new([0.25, 0.25, z], [0., 0., -1.], limit);
                ray.hit.prim = 81;
                ray.hit.u = -1.;
                ray.hit.v = -2.;
                let cost = tree.intersect(&mut ray);
                let h = ray.hit;
                assert_eq!(
                    (cost, h.t.to_bits(), h.u.to_bits(), h.v.to_bits(), h.prim),
                    (
                        read!(i32),
                        read!($f).to_bits(),
                        read!($f).to_bits(),
                        read!($f).to_bits(),
                        read!($idx)
                    ),
                    "{} sentinel probe lane={lane} z={z} limit={limit}",
                    stringify!($f)
                );
            }
        }
        assert!(orders.iter().all(|seen| seen.len() == 24));
    }};
}

fn compare(kernel: CpuKernel) {
    let exe = format!("target/arm-lanes-{}", std::process::id());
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
            "tests/arm_lanes.cpp",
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
fn masks_and_permutations() {
    compare(if cfg!(target_arch = "aarch64") {
        CpuKernel::Neon
    } else {
        CpuKernel::Scalar
    });
    #[cfg(target_arch = "x86_64")]
    kernels::x86(|kernel| {
        if kernel == CpuKernel::Avx2 {
            compare(kernel);
        }
    });
}
