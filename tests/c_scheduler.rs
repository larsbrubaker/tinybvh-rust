use std::{cell::RefCell, process::Command};
use tinybvh_rust::{c_api::*, BvhContext};

#[path = "support/c_packed.rs"]
mod cpu;
#[path = "support/c_load_schedule.rs"]
mod load;

fn oracle(paths: &[std::path::PathBuf]) -> Vec<u8> {
    let exe = format!("target/c-scheduler-{}", std::process::id());
    let obj = format!("{exe}.o");
    assert!(
        Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
            .args([
                "-std=c11",
                "-O2",
                "-ffp-contract=off",
                "-Icpp-reference",
                "-c",
                "tests/c_scheduler.c",
                "-o",
                &obj
            ])
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-DTINYBVH_NO_SIMD",
                "-std=c++17",
                "-O2",
                "-pthread",
                "-ffp-contract=off",
                "-Icpp-reference",
                "tests/c_scheduler.cpp",
                &obj,
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let output = Command::new(&exe).args(paths).output().unwrap();
    std::fs::remove_file(obj).unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

thread_local! {
    static EVENTS: RefCell<Vec<u32>> = const {RefCell::new(Vec::new())};
}

fn event(value: u32) {
    EVENTS.with_borrow_mut(|log| log.push(value));
}
fn inline(job: Box<dyn FnOnce() + Send>) {
    event(101);
    job();
}
fn reverse(n: u32, body: &(dyn Fn(u32) + Sync)) {
    event(n);
    for i in (0..n).rev() {
        event(i);
        body(i);
    }
}

fn read<const N: usize>(input: &mut &[u8]) -> [u8; N] {
    let (word, rest) = input.split_first_chunk().unwrap();
    *input = rest;
    *word
}

const N: usize = 50_000;

macro_rules! cases {
    ($handle:ident, $layout:ident, $geometry:ident, $buffer:ident, $f:ty, $i:ty, $input:ident) => {{
        let mut records = Vec::new();
        let mut mesh = Vec::new();
        let mut faces = Vec::new();
        for i in 0..N {
            let mut tri = [[0. as $f; 3]; 3];
            for (k, p) in tri.iter_mut().enumerate() {
                *p = [
                    ((i % 23) * 2 + usize::from(k == 1)) as $f,
                    ((i % 11) * 2 + usize::from(k == 2)) as $f,
                    (i % 3) as $f * 0.125,
                ];
                for x in *p {
                    records.extend(x.to_ne_bytes());
                }
                records.extend([0; 5 * size_of::<$f>()]);
            }
            mesh.push(tri);
            faces.push(std::array::from_fn(|k| (3 * (N - 1 - i) + k) as $i));
        }
        // The caller's context goes out of scope before the first build.
        let mut handle = {
            let ctx = BvhContext {
                spawn: Some(&inline),
                barrier: Some(&|| event(102)),
                parallel_for: Some(&reverse),
            };
            $handle::new_with_context(Layout::$layout as i32, &ctx).unwrap()
        };
        for mode in 0..5 {
            let case = format!("{} mode {mode}", stringify!($handle));
            let mut flags = if mode == 2 { 0 } else { BUILD_THREADED };
            if (1..=3).contains(&mode) {
                flags |= BUILD_FULL_SWEEP;
            }
            handle
                .set_settings(Settings {
                    flags,
                    ..Default::default()
                })
                .unwrap();
            match mode {
                0 => handle.build(&mesh, Quality::Default),
                1 => handle.build_indexed(mesh.as_flattened(), &faces, Quality::Default),
                _ => handle.build_strided(
                    $geometry {
                        vertices: Some(&records),
                        vertex_count: 3 * N,
                        vertex_stride: 8 * size_of::<$f>(),
                        indices: (mode == 4).then_some(&faces),
                        prim_count: N,
                    },
                    if mode == 3 {
                        Quality::Quick
                    } else {
                        Quality::Default
                    },
                ),
            }
            .unwrap();
            let events = EVENTS.take();
            assert_eq!(events.is_empty(), matches!(mode, 2 | 3), "{case}");
            for value in events.into_iter().chain([103]) {
                assert_eq!(value, u32::from_ne_bytes(read(&mut $input)), "{case}");
            }
            let $buffer::Nodes(nodes) = handle.buffer(Buffer::Nodes).unwrap() else {
                panic!("{case} missing binary nodes")
            };
            assert_eq!(
                nodes.len(),
                u32::from_ne_bytes(read(&mut $input)) as usize,
                "{case}"
            );
            let mut word = || <$i>::from_ne_bytes(read(&mut $input));
            for (i, node) in nodes.iter().enumerate() {
                if i == 1 {
                    continue;
                }
                for x in node.min {
                    assert_eq!(x.to_bits(), word(), "{case} node {i} min");
                }
                assert_eq!(node.left_first, word(), "{case} node {i} offset");
                for x in node.max {
                    assert_eq!(x.to_bits(), word(), "{case} node {i} max");
                }
                assert_eq!(node.tri_count, word(), "{case} node {i} count");
            }
            let $buffer::PrimIndices(ids) = handle.buffer(Buffer::PrimIndices).unwrap() else {
                panic!("{case} missing primitive indices")
            };
            assert_eq!(ids.len(), N);
            let mut seen = vec![false; N];
            for (i, &id) in ids.iter().enumerate() {
                assert_eq!(id, word(), "{case} primitive {i}");
                assert!(!std::mem::replace(&mut seen[id as usize], true));
            }
        }
    }};
}

#[test]
fn handles_copy_callbacks_and_reuse_them_after_serial_builds() {
    let dir = std::env::temp_dir().join(format!("load-scheduler-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let paths = load::sources(&dir);
    let bytes = oracle(&paths);
    let mut input = bytes.as_slice();
    cases!(
        SingleHandle,
        Bvh,
        SingleGeometry,
        SingleBuffer,
        f32,
        u32,
        input
    );
    cases!(
        DoubleHandle,
        Double,
        DoubleGeometry,
        DoubleBuffer,
        f64,
        u64,
        input
    );
    load::compare(&paths, &mut input);
    assert!(input.is_empty());
    std::fs::remove_dir_all(dir).unwrap();
}
