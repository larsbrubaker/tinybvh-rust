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
        let mut tree = CpuBvh::<4>::load(take(&mut $data, n)).unwrap();
        let mut rays = Vec::new();
        let mut expected = Vec::new();
        let record = |ray: Ray| {
            let h = ray.hit;
            (h.t.to_bits(), h.u.to_bits(), h.v.to_bits(), h.prim, h.inst)
        };
        tree.set_kernel($kernel);
        for oct in 0..8 {
            let d = std::array::from_fn(|i| {
                let magnitude = [0.125, 0.25, 1.][i];
                if oct & (1 << i) == 0 {
                    -magnitude
                } else {
                    magnitude
                }
            });
            for row in [0, 1, 3] {
                let overlap = usize::from(row == 1);
                for x in overlap..=256 - overlap {
                    let mut ray = Ray::new(
                        [
                            x as $f + 0.25 - 4. * d[0],
                            (4 * row) as $f + 0.25 - 4. * d[1],
                            -4. * d[2],
                        ],
                        d,
                        8.,
                    );
                    ray.inst_idx = 73;
                    ray.hit.prim = 2048;
                    ray.hit.inst = 42;
                    ray.hit.u = -0.5;
                    ray.hit.v = 0.25;
                    rays.push(ray);
                    let shadow = read!(u8) != 0;
                    let cost = read!(i32);
                    let hit = (
                        read!($f).to_bits(),
                        read!($f).to_bits(),
                        read!($f).to_bits(),
                        read!($idx),
                        read!($idx),
                    );
                    let mut actual = ray;
                    assert_eq!(tree.is_occluded(&ray), shadow);
                    assert_eq!(tree.intersect(&mut actual), cost);
                    assert_eq!(record(actual), hit, "oct={oct} row={row} x={x}");

                    // Independently derive the first hit in pop order. Row zero
                    // hits leaf x alone, row one hits x-1 and x at the same t.
                    // Row three skips the last node and its four leaves.
                    let found = x < 256 && (row != 3 || x >= 4);
                    if found {
                        ray.hit.t = 4.;
                        ray.hit.u = if row == 1 { 0.625 } else { 0.25 };
                        ray.hit.v = 0.125;
                        ray.hit.prim = (4 * (x - overlap) + row) as $idx;
                        ray.hit.inst = 73;
                    }
                    expected.push((found, record(ray)));
                }
            }
        }
        for kernel in [CpuKernel::Neon, CpuKernel::Avx2] {
            // Exercise both kernels on every host. Batch workers must reset the stack
            // after early shadow exits, including exits with 255 pending children.
            tree.set_kernel(kernel);
            let shadows = tree.occluded_batch(&rays, 1);
            // One direction per 769-ray group. Each worker alternates between
            // a deep early exit, a full drain, and hits around the inline limit.
            for group in rays.as_chunks::<769>().0 {
                let order = [0, 256, 238, 239, 240, 241, 255, 256, 515, 516, 767, 768];
                let input: Vec<_> = order.iter().cycle().take(1024).map(|&i| group[i]).collect();
                for workers in [1, 4] {
                    let actual = tree.occluded_batch(&input, workers);
                    assert_eq!(actual.len(), input.len());
                    for (i, hit) in actual.into_iter().enumerate() {
                        assert_eq!(hit, shadows[order[i % order.len()]]);
                    }
                }
            }
            let mut traced = rays.clone();
            let costs = tree.intersect_batch(&mut traced, 1);
            for (i, result) in expected.iter().copied().enumerate() {
                assert_eq!((shadows[i], record(traced[i])), result, "query={i}");
                assert_eq!(costs[i], 0);
            }
        }
    }};
}

fn compare(kernel: CpuKernel) {
    let exe = format!("target/arm-stack-{}", std::process::id());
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
            "tests/arm_stack.cpp",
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
fn deferred_siblings() {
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
