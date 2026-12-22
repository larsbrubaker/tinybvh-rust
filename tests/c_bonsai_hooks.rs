use std::{cell::RefCell, fmt::Write, process::Command};
use tinybvh_rust::{c_api::*, BvhContext, CpuKernel};

#[path = "support/kernels.rs"]
#[allow(dead_code)]
mod kernels;

fn oracle(kernel: CpuKernel) -> Vec<u8> {
    let exe = format!("target/c-bonsai-hooks-{}", std::process::id());
    let obj = format!("{exe}.o");
    assert!(
        Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
            .args([
                "-std=c11",
                "-O2",
                "-ffp-contract=off",
                "-Icpp-reference",
                "-c",
                "tests/c_bonsai_hooks.c",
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
    let out = Command::new(&exe).output().unwrap();
    std::fs::remove_file(obj).unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

thread_local! {
    static TRACE: RefCell<String> = const { RefCell::new(String::new()) };
}
fn reverse(n: u32, body: &(dyn Fn(u32) + Sync)) {
    TRACE.with_borrow_mut(|s| write!(s, " P{n}").unwrap());
    (0..n).rev().for_each(body);
}

#[allow(dead_code)]
#[path = "support/c_inspect.rs"]
mod inspect;

#[allow(dead_code)]
#[path = "support"]
mod cpu {
    #[path = "c_single_inspect.rs"]
    pub mod single;
}

fn read<const N: usize>(input: &mut &[u8]) -> [u8; N] {
    let (value, rest) = input.split_first_chunk().unwrap();
    *input = rest;
    *value
}

fn message(input: &mut &[u8], expected: &str) {
    let end = input.iter().position(|x| *x == 0).unwrap();
    assert_eq!(std::str::from_utf8(&input[..end]).unwrap(), expected);
    *input = &input[end + 1..];
}

fn inline(job: Box<dyn FnOnce() + Send>) {
    TRACE.with_borrow_mut(|s| s.push_str(" S"));
    job();
}
fn barrier() {
    TRACE.with_borrow_mut(|s| s.push_str(" B"));
}

fn compare(kernel: CpuKernel) {
    let bytes = oracle(kernel);
    let mut input = bytes.as_slice();
    let mut diffs = Vec::new();
    const N: usize = 50_013;
    let mut records = Vec::with_capacity(3 * N * 32);
    for i in 0..N {
        let width = if i % 101 == 0 { 64 } else { 1 + i % 5 };
        for k in 0..3 {
            let p = [
                ((i % 251) * 4 + if k == 1 { width } else { 0 }) as f32,
                ((i / 251) * 4 + if k == 2 { 2 } else { 0 }) as f32,
                (i % 17) as f32 * 0.125 + if k == 2 { 0.25 } else { 0. },
            ];
            records.extend(p.into_iter().flat_map(f32::to_ne_bytes));
            records.resize(records.len() + 20, 0);
        }
    }
    // The coarse grid creates cells large enough to spawn nested subtrees.
    for (layout, n, extra_flags, loops, grid, top) in [
        (Layout::Bvh, 49_999, 0, true, 256, BONSAI_TOP_BINNED),
        (Layout::Bvh, 50_000, 0, true, 256, BONSAI_TOP_BINNED),
        (
            Layout::Bvh,
            N,
            BUILD_PRESPLIT,
            true,
            20_000,
            BONSAI_TOP_FULLSWEEP,
        ),
        (Layout::Bvh, N, 0, false, 20_000, BONSAI_TOP_BINNED),
        (Layout::Cpu4, N, 0, true, 512, BONSAI_TOP_HPLOC),
        (
            Layout::Cpu8,
            N,
            BUILD_PRESPLIT,
            true,
            512,
            BONSAI_TOP_CHEAPEST,
        ),
        (
            Layout::Bvh,
            N,
            BUILD_SPATIAL_SPLITS,
            true,
            256,
            BONSAI_TOP_BINNED,
        ),
        (
            Layout::Bvh,
            50_000,
            BUILD_SPATIAL_SPLITS,
            false,
            256,
            BONSAI_TOP_FULLSWEEP,
        ),
        (
            Layout::Cpu4,
            N,
            BUILD_SPATIAL_SPLITS,
            false,
            256,
            BONSAI_TOP_HPLOC,
        ),
        (
            Layout::Cpu8,
            N,
            BUILD_SPATIAL_SPLITS,
            true,
            256,
            BONSAI_TOP_CHEAPEST,
        ),
    ] {
        let faces: Vec<[u32; 3]> = (0..n)
            .map(|i| std::array::from_fn(|k| (3 * n - 1 - 3 * i - k) as u32))
            .collect();
        let ctx = BvhContext {
            spawn: Some(&inline),
            barrier: Some(&barrier),
            parallel_for: if loops { Some(&reverse) } else { None },
        };
        let mut h = SingleHandle::new_with_context(layout as i32, &ctx).unwrap();
        h.set_kernel(kernel);
        h.set_settings(Settings {
            bonsai_grid_prims: grid,
            bonsai_top_tree: top,
            flags: BUILD_USE_SIMD | BUILD_THREADED | extra_flags,
            presplit_factor: 0.25,
            ..Default::default()
        })
        .unwrap();
        h.build_strided(
            SingleGeometry {
                vertices: Some(&records),
                vertex_count: 3 * n,
                vertex_stride: 32,
                indices: Some(&faces),
                prim_count: n,
            },
            Quality::Default,
        )
        .unwrap();
        let end = input.iter().position(|x| *x == b'\n').unwrap();
        let expected = std::str::from_utf8(&input[..end]).unwrap();
        let actual = format!(
            "trace {} {n} {}{}",
            layout as i32,
            extra_flags,
            TRACE.take()
        );
        if actual != expected {
            let diff = format!("{kernel:?} {layout:?} Rust {actual}, C {expected}");
            eprintln!("{diff}");
            diffs.push(diff);
        }
        input = &input[end + 1..];
        assert_eq!(
            h.sah_cost().unwrap().to_bits(),
            u64::from_ne_bytes(read(&mut input)),
            "{kernel:?} {layout:?} {n} extra_flags={extra_flags}"
        );
        if extra_flags == BUILD_PRESPLIT && layout == Layout::Bvh {
            assert!(h.info().unwrap().index_count > n as u64);
        }
        cpu::single::check(&mut input, &h);
    }
    assert!(input.is_empty());
    assert!(diffs.is_empty(), "{}", diffs.join("\n"));
}

#[test]
fn indexed_strided_bonsai_scheduler() {
    let native = CpuKernel::native();
    compare(native);
    #[cfg(target_arch = "x86_64")]
    if native == CpuKernel::Avx2 && is_x86_feature_detected!("sse4.2") {
        // SSE-only C++ falls back to the scalar builder with the SIMD flag set.
        compare(CpuKernel::Sse42);
    }
}
