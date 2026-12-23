#[path = "support/kernels.rs"]
mod kernels;
use std::{fs, process::Command};
use tinybvh_rust::c_api::*;
use tinybvh_rust::{BuildSettings, CpuKernel, SimdBuilder};

fn read<const N: usize>(bytes: &mut &[u8]) -> [u8; N] {
    let (word, rest) = bytes.split_first_chunk().unwrap();
    *bytes = rest;
    *word
}

macro_rules! cases {
    ($input:expr, $api:path, $f:ty, $i:ty, $settings:expr, $kernel:expr, $handle:ident, $layout:ident) => {{
        use $api as b;
        for n in [3, 8, 9, 20, 65, 50003] {
            let mut options = $settings;
            if n >= 65 {
                options.hq_bins = 13;
            }
            // Cross the parallel bin threshold with an uneven final slice.
            if n > 50000 {
                options.threads = 3;
            }
            let faces: Vec<[$i; 3]> = (0..n)
                .rev()
                .map(|i| std::array::from_fn(|k| (3 * i + k) as $i))
                .collect();
            for flat in 0..3 {
                if n > 50000 && flat != 2 {
                    continue;
                }
                for flip in [false, true] {
                    let mesh: Vec<b::Triangle> = (0..n)
                        .map(|_| {
                            std::array::from_fn(|_| {
                                std::array::from_fn(|_| <$f>::from_ne_bytes(read($input)))
                            })
                        })
                        .collect();
                    for indexed in [false, true] {
                        let label = format!(
                            "{:?} {} n={n} flat={flat} flip={flip} indexed={indexed}",
                            $settings.simd,
                            stringify!($f)
                        );
                        let tree = if indexed {
                            b::Bvh::build_indexed_configured(mesh.as_flattened(), &faces, options)
                        } else {
                            b::Bvh::build_configured(&mesh, options)
                        };
                        assert_eq!(tree.nodes().len(), 4, "{label}");
                        // The C flags can disable SIMD dispatch without
                        // changing the target-specific BinBox helpers.
                        if n <= 65 {
                            let mut h = $handle::new(Layout::$layout as i32).unwrap();
                            h.set_kernel($kernel);
                            let config = Settings {
                                flags: BUILD_SPATIAL_SKIP_SMALLEST,
                                hq_bins: options.hq_bins,
                                ..Default::default()
                            };
                            h.set_settings(config).unwrap();
                            if indexed {
                                h.build_indexed(mesh.as_flattened(), &faces, Quality::High)
                                    .unwrap();
                            } else {
                                h.build(&mesh, Quality::High).unwrap();
                            }
                            assert_eq!(h.settings().flags, config.flags);
                            let bytes = h.save_bytes().unwrap();
                            let loaded = b::Bvh::load(&bytes).unwrap();
                            assert_eq!(
                                loaded.primitive_indices(),
                                tree.primitive_indices(),
                                "{label}"
                            );
                            for i in [0, 2, 3] {
                                let a = loaded.nodes()[i];
                                let b = tree.nodes()[i];
                                assert_eq!(
                                    a.min.map(<$f>::to_bits),
                                    b.min.map(<$f>::to_bits),
                                    "{label} handle min {i}"
                                );
                                assert_eq!(
                                    a.max.map(<$f>::to_bits),
                                    b.max.map(<$f>::to_bits),
                                    "{label} handle max {i}"
                                );
                                assert_eq!(
                                    (a.left_first, a.tri_count),
                                    (b.left_first, b.tri_count)
                                );
                            }
                        }
                        let mut word = || <$i>::from_ne_bytes(read($input));
                        for i in [0, 2, 3] {
                            let node = tree.nodes()[i];
                            for (j, v) in node.min.into_iter().chain(node.max).enumerate() {
                                assert_eq!(v.to_bits(), word(), "{label} node {i} bound {j}");
                            }
                            assert_eq!(node.left_first, word(), "{label} node {i} offset");
                            assert_eq!(node.tri_count, word(), "{label} node {i} count");
                        }
                        assert_eq!(tree.primitive_indices().len(), n, "{label}");
                        for (i, &id) in tree.primitive_indices().iter().enumerate() {
                            assert_eq!(id, word(), "{label} primitive {i}");
                        }
                    }
                }
            }
        }
    }};
}

fn compare(kernel: CpuKernel) {
    let exe = format!("target/hq-zero-{}-{kernel:?}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args(kernels::flags(kernel))
            .args([
                "-std=c++17",
                "-ffp-contract=off",
                "-O2",
                "-Icpp-reference",
                "-pthread",
                "tests/hq_zero.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let out = Command::new(&exe).output().unwrap();
    fs::remove_file(exe).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let settings = BuildSettings {
        use_spatial_splits: true,
        binned_bvh: true,
        threads: 1,
        simd: match kernel {
            CpuKernel::Scalar => None,
            CpuKernel::Neon => Some(SimdBuilder::Neon),
            CpuKernel::Avx2 | CpuKernel::Sse42 => Some(SimdBuilder::Avx),
        },
        ..Default::default()
    };
    let mut input = out.stdout.as_slice();
    cases!(
        &mut input,
        tinybvh_rust::double,
        f64,
        u64,
        settings,
        kernel,
        DoubleHandle,
        Double
    );
    cases!(
        &mut input,
        tinybvh_rust,
        f32,
        u32,
        settings,
        kernel,
        SingleHandle,
        Bvh
    );
    assert!(input.is_empty());
}

#[test]
fn spatial_bin_signed_zero_bounds() {
    compare(CpuKernel::Scalar);
    #[cfg(target_arch = "aarch64")]
    compare(CpuKernel::Neon);
    #[cfg(target_arch = "x86_64")]
    kernels::x86(compare);
}
