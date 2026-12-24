// The callback trace includes both the binary build and each packed layout's
// conversion. Check the C handle's entire info record and physical buffers in the C protocol suite's format.
use std::{cell::RefCell, fmt::Write, process::Command};
use tinybvh_rust::{c_api::*, BvhContext, CpuKernel};

#[path = "support/kernels.rs"]
#[allow(dead_code)]
mod kernels;

#[path = "support/c_gpu_alloc.rs"]
mod gpu_alloc;
fn oracle() -> (Vec<u8>, String) {
    let exe = format!("target/c-layout-hooks-{}", std::process::id());
    let obj = format!("{exe}.o");
    assert!(
        Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
            .args([
                "-std=c11",
                "-O2",
                "-ffp-contract=off",
                "-Icpp-reference",
                "-c",
                "tests/c_layout_hooks.c",
                "-o",
                &obj
            ])
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args(kernels::flags(CpuKernel::native()))
            .args([
                "-std=c++17",
                "-O2",
                "-pthread",
                "-ffp-contract=off",
                "-Icpp-reference",
                "cpp-reference/tiny_bvh_c.cpp",
                "tests/support/c_pool_failure.cpp",
                &obj,
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let out = Command::new(&exe).output().unwrap();
    let pool = Command::new(&exe).arg("pool").output().unwrap();
    assert_eq!(pool.status.code(), Some(42), "{pool:?}");
    std::fs::remove_file(obj).unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    (out.stdout, String::from_utf8(pool.stderr).unwrap())
}

thread_local! {
    static TRACE: RefCell<String> = const { RefCell::new(String::new()) };
}
fn inline(job: Box<dyn FnOnce() + Send>) {
    TRACE.with_borrow_mut(|s| s.push_str(" S"));
    job();
}
fn barrier() {
    TRACE.with_borrow_mut(|s| s.push_str(" B"));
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
fn trace(input: &mut &[u8], layout: i32, sweep: i32) {
    let end = input.iter().position(|x| *x == b'\n').unwrap();
    let expected = std::str::from_utf8(&input[..end]).unwrap();
    assert_eq!(format!("{layout} {sweep}{}", TRACE.take()), expected);
    *input = &input[end + 1..];
}

fn buffers(input: &mut &[u8], h: &SingleHandle<'_>) {
    inspect::check_info(input, h.info().unwrap(), false);
    let layout = h.layout();
    for which in [Buffer::Nodes, Buffer::Triangles, Buffer::PrimIndices] {
        let code = i32::from_ne_bytes(read(input));
        let len = u64::from_ne_bytes(read(input));
        let data = match h.buffer(which) {
            Err(err) => {
                assert_eq!(code, err as i32, "{layout:?} {which:?}");
                assert_eq!(len, 0);
                message(input, &last_error());
                continue;
            }
            Ok(data) => data,
        };
        assert_eq!(code, 0, "{layout:?} {which:?}");
        assert_eq!(len, data.byte_len() as u64, "{layout:?} {which:?}");
        match data {
            SingleBuffer::GpuNodes(nodes) => {
                for (i, n) in nodes.iter().enumerate() {
                    assert_eq!(read(input), n.to_ne_bytes(), "GPU node {i}");
                }
            }
            SingleBuffer::DobbNodes(nodes) => {
                for (i, n) in nodes.iter().enumerate() {
                    assert_eq!(read(input), n.to_ne_bytes(), "DOBB node {i}");
                }
            }
            SingleBuffer::Blocks(blocks) => {
                for (i, b) in blocks.iter().enumerate() {
                    let words = std::array::from_fn(|_| u32::from_ne_bytes(read(input)));
                    assert_eq!(&words, b, "{layout:?} {which:?} block {i}");
                }
            }
            SingleBuffer::Vertices(vertices) => {
                for (i, v) in vertices.iter().enumerate() {
                    let words = std::array::from_fn(|_| u32::from_ne_bytes(read(input)));
                    assert_eq!(words, v.map(f32::to_bits), "ordered vertex {i}");
                }
            }
            SingleBuffer::PrimIndices(ids) => {
                for &id in ids {
                    assert_eq!(u32::from_ne_bytes(read(input)), id, "{layout:?} index");
                }
            }
            _ => panic!("unexpected {layout:?} {which:?} buffer"),
        }
    }
}

#[test]
fn packed_and_gpu_conversions_use_the_handle_scheduler() {
    let (oracle, diagnostic) = oracle();
    builtin_conversion(&diagnostic);
    let mut input = oracle.as_slice();
    let mesh: Vec<_> = (0..50_000)
        .map(|i| {
            let x = ((i % 500) * 4) as f32;
            let y = ((i / 500) * 4) as f32;
            [[x, y, 0.], [x + 1., y, 0.], [x, y + 1., 0.]]
        })
        .collect();
    let doubles: Vec<_> = mesh.iter().map(|t| t.map(|v| v.map(f64::from))).collect();
    let ctx = BvhContext {
        spawn: Some(&inline),
        barrier: Some(&barrier),
        parallel_for: Some(&reverse),
    };
    for layout in (2..=9).chain([102]) {
        for sweep in [0, 1] {
            let settings = Settings {
                flags: BUILD_THREADED | if sweep == 1 { BUILD_FULL_SWEEP } else { 0 },
                ..Default::default()
            };
            if layout == Layout::Cpu4Double as i32 {
                let mut h = DoubleHandle::new_with_context(layout, &ctx).unwrap();
                h.set_settings(settings).unwrap();
                h.build(&doubles, Quality::Default).unwrap();
                trace(&mut input, layout, sweep);
                inspect::check(&mut input, &h);
            } else {
                let mut h = SingleHandle::new_with_context(layout, &ctx).unwrap();
                h.set_settings(settings).unwrap();
                h.build(&mesh, Quality::Default).unwrap();
                trace(&mut input, layout, sweep);
                if matches!(h.layout(), Layout::Cpu4 | Layout::Cpu8) {
                    cpu::single::check(&mut input, &h);
                } else {
                    buffers(&mut input, &h);
                    if sweep == 0 && h.layout() != Layout::Dobb {
                        h.optimize(1).unwrap();
                        trace(&mut input, layout, 2);
                        buffers(&mut input, &h);
                    }
                }
            }
        }
    }
    gpu_alloc::compare(&mut input, &mesh);
    deep_conversion(&mut input, &ctx);
    assert!(input.is_empty());
}

fn deep_mesh() -> Vec<tinybvh_rust::Triangle> {
    (0..50_000)
        .map(|i| {
            let x = ((i % 100) * 4) as f32;
            [[x, 0., 0.], [x + 1., 0., 0.], [x, 1., 0.]]
        })
        .collect()
}

fn deep_conversion(input: &mut &[u8], ctx: &BvhContext<'static>) {
    let mesh = deep_mesh();
    let mut h = SingleHandle::new_with_context(Layout::Cpu4 as i32, ctx).unwrap();
    h.set_settings(Settings {
        flags: BUILD_THREADED | BUILD_FULL_SWEEP,
        ..Default::default()
    })
    .unwrap();
    let code = h.build(&mesh, Quality::Default).unwrap_err();
    assert_eq!(code, Code::Fatal);
    message(
        input,
        &format!("deep{}\n{} {}", TRACE.take(), code as i32, last_error()),
    );
    assert_eq!(h.layout_id(), 0);
    let code = h.info().unwrap_err();
    assert_eq!(code, Code::InvalidHandle);
    message(
        input,
        &format!("{} {} {}", h.layout_id(), code as i32, last_error()),
    );
    let code = h.build(&mesh, Quality::Default).unwrap_err();
    assert_eq!(code, Code::InvalidHandle);
    message(input, &format!("{} {}", code as i32, last_error()));
    assert!(TRACE.take().is_empty());
}

fn builtin_conversion(diagnostic: &str) {
    let mesh = deep_mesh();
    let mut builtin = SingleHandle::new(Layout::Cpu4 as i32).unwrap();
    builtin
        .set_settings(Settings {
            flags: BUILD_THREADED | BUILD_FULL_SWEEP,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(builtin.build(&mesh, Quality::Default), Err(Code::Fatal));
    assert_eq!(last_error(), diagnostic);
    assert_eq!(builtin.layout_id(), 0);
}
