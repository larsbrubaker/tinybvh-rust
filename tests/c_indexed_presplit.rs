use std::process::Command;
use tinybvh_rust::{c_api::*, CpuKernel};

#[path = "support/kernels.rs"]
#[allow(dead_code)]
mod kernels;

fn oracle(kernel: CpuKernel, dir: &std::path::Path) -> Vec<u8> {
    let exe = format!("target/c-indexed-presplit-{}", std::process::id());
    let obj = format!("{exe}.o");
    assert!(
        Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
            .args([
                "-std=c11",
                "-O2",
                "-ffp-contract=off",
                "-Icpp-reference",
                "-c",
                "tests/c_indexed_presplit.c",
                "-o",
                &obj
            ])
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args(kernels::flags(kernel))
            .args([
                "-std=c++17",
                "-O2",
                "-pthread",
                "-ffp-contract=off",
                "-Icpp-reference",
                "cpp-reference/tiny_bvh_c.cpp",
                &obj,
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let out = Command::new(std::fs::canonicalize(&exe).unwrap())
        .current_dir(dir)
        .output()
        .unwrap();

    std::fs::remove_file(obj).unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

fn take<const N: usize>(input: &mut &[u8]) -> [u8; N] {
    let (a, b) = input.split_first_chunk().unwrap();
    *input = b;
    *a
}
fn info(input: &mut &[u8], actual: Info) {
    for v in [actual.layout, actual.flags] {
        assert_eq!(v, u32::from_ne_bytes(take(input)));
    }
    for v in [actual.prim_count, actual.index_count, actual.node_count] {
        assert_eq!(v, u64::from_ne_bytes(take(input)));
    }
    for v in actual.aabb_min.into_iter().chain(actual.aabb_max) {
        assert_eq!(v.to_ne_bytes(), take(input));
    }
}
#[repr(align(16))]
struct Aligned([u8; V * 24]);
const N: usize = 19;
const V: usize = 3 * N;
const F: usize = 3 * N;

macro_rules! cases {
    ($input:expr,$handle:ident,$geometry:ident,$layout:ident,$ray:path,$float:ty,$index:ty,$stride:expr) => {{
        let input = &mut $input;
        let mut data = Aligned([0; V * 24]);
        let w = size_of::<$index>();
        for (i, buf) in data.0.chunks_exact_mut($stride).take(V).enumerate() {
            let p: [$float; 3] = [
                (2 * (i / 3)) as $float + if i % 3 == 1 { 1.5 } else { 0. },
                if i % 3 == 2 { 1. } else { 0. },
                0.,
            ];
            for (v, x) in buf.chunks_mut(w).zip(p) {
                v.copy_from_slice(&x.to_ne_bytes())
            }
        }
        let faces: [[$index; 3]; F] = std::array::from_fn(|i| {
            let face = if i < N { i } else { N - 1 - i % N };
            std::array::from_fn(|j| (face * 3 + j) as $index)
        });
        let mut invalid = faces;
        invalid[N + 1][2] = <$index>::MAX;
        let geometry = $geometry {
            vertices: Some(&data.0),
            vertex_count: V,
            indices: Some(&faces),
            prim_count: N,
            ..Default::default()
        };
        for sweep in [false, true] {
            let mut h = $handle::new(Layout::$layout as i32).unwrap();
            h.set_kernel(CpuKernel::Scalar);
            h.set_settings(Settings {
                flags: BUILD_PRESPLIT | if sweep { BUILD_FULL_SWEEP } else { 0 },
                presplit_factor: 1.5,
                ..Default::default()
            })
            .unwrap();
            h.build_strided(geometry, Quality::Default).unwrap();
            let original = h.settings();
            for stage in 0..5 {
                if stage == 2 {
                    h.set_settings(Settings {
                        flags: original.flags & !BUILD_PRESPLIT,
                        ..original
                    })
                    .unwrap();
                }
                if stage == 4 {
                    // The loaded index buffer includes the spare faces saved by C++.
                    let before = h.info().unwrap();
                    if sweep {
                        assert_eq!(h.refit_strided(geometry), Err(Code::InvalidArgument));
                        assert_eq!(h.info().unwrap(), before);
                    }
                    let result = h.refit_strided($geometry {
                        prim_count: before.prim_count as usize,
                        ..geometry
                    });
                    let status = result.err().unwrap_or(Code::Success);
                    assert_eq!(status as i32, i32::from_ne_bytes(take(input)));
                    assert_eq!(status == Code::Success, sweep);
                }
                let state = h.info().unwrap();
                info(input, state);
                let label = format!("{} sweep={sweep} stage={stage}", stringify!($layout));
                let n = u32::from_ne_bytes(take(input)) as usize;
                let (image, rest) = input.split_at(n);
                *input = rest;
                let count = <$index>::from_ne_bytes(image[4..4 + w].try_into().unwrap()) as usize;
                assert!(count > N && count <= F, "{count}");
                assert_eq!(state.prim_count, count as u64, "{label}");
                let saved = h.save_bytes().unwrap();
                assert_eq!(saved[..4 + w], image[..4 + w], "{label}");
                let flag = 4 + w + 12 + w;
                assert_eq!(image[flag], u8::from(stage < 2), "{label}");
                assert_eq!(saved[flag], image[flag], "{label}");
                assert_eq!(h.settings().flags & BUILD_PRESPLIT != 0, stage < 2);
                let used = 4 + w + 120 + 2 * w;
                assert_eq!(
                    saved[used..used + 3 * w],
                    image[used..used + 3 * w],
                    "{label}"
                );
                assert_eq!(saved.len(), n);
                let mut trailer = &saved[n - count * 3 * w..];
                for index in faces[..count].iter().flatten() {
                    assert_eq!(index.to_ne_bytes(), take(&mut trailer));
                }
                // Skip process pointers in the object and the unused node 1.
                let start = 4 + w + if w == 4 { 400 } else { 464 };
                assert_eq!(saved[start..start + 8 * w], image[start..start + 8 * w]);
                if let Some(offset) = (start + 16 * w..n).find(|&i| saved[i] != image[i]) {
                    panic!(
                        "{label} cache byte {offset} differs, Rust {} C++ {}",
                        saved[offset], image[offset]
                    );
                }
                for i in 0..N {
                    let mut ray =
                        <$ray>::new([(2 * i) as $float + 0.25, 0.25, -1.], [0., 0., 1.], 10.);
                    assert_eq!(
                        h.intersect(&mut ray).unwrap(),
                        i32::from_ne_bytes(take(input))
                    );
                    for v in [ray.hit.t, ray.hit.u, ray.hit.v] {
                        assert_eq!(v.to_ne_bytes(), take(input));
                    }
                    assert_eq!(ray.hit.prim.to_ne_bytes(), take(input));
                }
                if stage == 2 {
                    let mut copy = $handle::new(Layout::$layout as i32).unwrap();
                    copy.load_bytes("rust", &saved, None).unwrap();
                    assert_eq!(copy.info().unwrap(), state);
                    // A spare suffix can coexist with a repeated live ID. Dropping
                    // an interior face or referencing past the array remains invalid.
                    let first = start + state.node_count as usize * 8 * w;
                    let end = first + state.index_count as usize * w;
                    for replacement in [0 as $index, count as $index] {
                        let mut bad = saved.clone();
                        for slot in bad[first..end].chunks_exact_mut(w) {
                            if slot == (1 as $index).to_ne_bytes() {
                                slot.copy_from_slice(&replacement.to_ne_bytes());
                            }
                        }
                        assert_ne!(bad, saved);
                        let mut receiver = $handle::new(Layout::$layout as i32).unwrap();
                        assert_eq!(receiver.load_bytes("bad", &bad, None), Err(Code::Io));
                    }
                }
                if matches!(stage, 0 | 2) {
                    h.load_bytes("image", image, None).unwrap();
                }
            }
            h.set_settings(original).unwrap();
            // Rust-only safety cases. Upstream Save requires enough valid faces.
            for indices in [&faces[..N], &invalid[..]] {
                h.build_strided(
                    $geometry {
                        indices: Some(indices),
                        ..geometry
                    },
                    Quality::Default,
                )
                .unwrap();
                assert!(h.info().unwrap().prim_count > N as u64);
                let saved = h.save_bytes().unwrap();
                assert_eq!(
                    saved[4..4 + w],
                    (N as $index).to_ne_bytes(),
                    "sweep={sweep} supplied={}",
                    indices.len()
                );
                let mut trailer = &saved[saved.len() - N * 3 * w..];
                for index in faces[..N].iter().flatten() {
                    assert_eq!(index.to_ne_bytes(), take(&mut trailer));
                }
            }
        }
    }};
}

#[test]
fn indexed_presplit_cache_includes_spare_faces() {
    let dir = std::env::temp_dir().join(format!("indexed-presplit-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let data = oracle(CpuKernel::Scalar, &dir);
    std::fs::remove_dir_all(dir).unwrap();
    let mut bytes = &data[..];
    cases!(
        bytes,
        SingleHandle,
        SingleGeometry,
        Bvh,
        tinybvh_rust::Ray,
        f32,
        u32,
        16
    );
    cases!(
        bytes,
        DoubleHandle,
        DoubleGeometry,
        Double,
        tinybvh_rust::double::Ray,
        f64,
        u64,
        24
    );
    assert!(bytes.is_empty());
}
