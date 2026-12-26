#![cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[path = "support/kernels.rs"]
mod kernels;
use std::process::Command;
use tinybvh_rust::{CpuBvh, CpuKernel, Ray};

fn check<const M: usize>(kernel: CpuKernel, bits: u32, expected: &mut &[u8]) {
    let mesh: [_; 8] = std::array::from_fn(|j| {
        let y = (2 * j) as f32;
        [[0., y, 0.], [1., y, 0.], [0., y + 1., 0.]]
    });
    let maps = [0, 0, 0, 0, 0xffff, 0xffff, 0xffff, 0xffff];
    let mut tree = CpuBvh::<M>::build(&mesh, 1);
    tree.set_kernel(kernel);
    for n in [0, 4] {
        tree.set_opacity_micro_maps(&maps, n);
        for inst in [0, 1, 0x55555555, u32::MAX] {
            for j in 0..8 {
                let mut ray = Ray::new([0.25, (2 * j) as f32 + 0.125, 2.], [0., -0., -1.], 16.);
                ray.hit.u = -0.;
                ray.hit.v = -0.25;
                ray.set_hit_prim(37);
                ray.inst_idx = inst;
                let shadow = tree.is_occluded(&ray);
                let cost = tree.intersect(&mut ray);
                assert_eq!(shadow, n == 0 || j >= 4);
                assert_eq!(ray.hit.t == 2., shadow);
                let packed = if ray.hit.t < 16. {
                    assert_eq!((ray.hit.inst, ray.hit.prim), (inst, j));
                    ray.hit.pack_simd_leaf(bits)
                } else {
                    ray.hit.pack(bits)
                };
                let (record, rest) = expected.split_at(24);
                *expected = rest;
                assert_eq!(record[..4], i32::from(shadow).to_ne_bytes());
                assert_eq!(record[4..8], cost.to_ne_bytes());
                assert_eq!(
                    record[8..],
                    packed.to_ne_bytes(),
                    "{kernel:?} BVH{M} bits={bits} n={n} inst={inst} j={j}"
                );
            }
        }
    }
}

fn compare(kernel: CpuKernel) {
    for bits in [4, 29, 30, 31] {
        let exe = format!(
            "target/packed-simd-{}-{kernel:?}-{bits}",
            std::process::id()
        );
        assert!(
            Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
                .args(kernels::flags(kernel))
                .args([
                    "-std=c++17",
                    "-O2",
                    "-ffp-contract=off",
                    "-pthread",
                    "-Icpp-reference"
                ])
                .arg(format!("-DINST_IDX_BITS={bits}"))
                .args(["tests/packed_simd.cpp", "-o", &exe])
                .status()
                .unwrap()
                .success()
        );
        let cpp = Command::new(&exe).output().unwrap();
        std::fs::remove_file(exe).unwrap();
        assert!(
            cpp.status.success(),
            "{}",
            String::from_utf8_lossy(&cpp.stderr)
        );
        let mut expected = cpp.stdout.as_slice();
        check::<4>(kernel, bits, &mut expected);
        if kernel == CpuKernel::Avx2 {
            check::<8>(kernel, bits, &mut expected);
        }
        assert!(expected.is_empty());
    }
}

#[test]
fn native_wide_hit_ids() {
    #[cfg(target_arch = "aarch64")]
    compare(CpuKernel::Neon);
    #[cfg(target_arch = "x86_64")]
    kernels::x86(compare);
}
