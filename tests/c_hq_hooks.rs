use std::{cell::RefCell, fmt::Write, process::Command};
use tinybvh_rust::{c_api::*, BvhContext, CpuKernel};

#[path = "support/kernels.rs"]
#[allow(dead_code)]
mod kernels;

fn oracle() -> Vec<u8> {
    let exe = format!("target/c-hq-hooks-{}", std::process::id());
    let obj = format!("{exe}.o");
    assert!(
        Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
            .args([
                "-std=c11",
                "-O2",
                "-ffp-contract=off",
                "-Icpp-reference",
                "-c",
                "tests/c_hq_hooks.c",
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

const N: usize = 50_000;

macro_rules! cases {
    ($handle:ident, $geometry:ident, $f:ty, $index:ty, [$($layout:ident),+], $check:path, $input:ident, $diffs:ident) => {{
        let vertices: Vec<_> = (0..3 * N).map(|j| {
            let group = j / 12;
            [
                ((group % 125) * 4 + usize::from(j % 3 == 1)) as $f,
                ((group / 125) * 4 + usize::from(j % 3 == 2)) as $f,
                (group % 7) as $f * 0.125,
            ]
        }).collect();
        let faces: Vec<[$index; 3]> = (0..N)
            .map(|i| std::array::from_fn(|k| (3 * N - 1 - 3 * i - k) as $index))
            .collect();
        let mut records = Vec::with_capacity(32 * vertices.len());
        for p in &vertices {
            records.extend(p.iter().flat_map(|x| x.to_ne_bytes()));
            records.resize(records.len() + 32 - size_of::<[$f; 3]>(), 0);
        }
        for layout in [$(Layout::$layout),+] {
            let ctx = BvhContext {
                spawn: Some(&inline),
                barrier: Some(&barrier),
                parallel_for: Some(&reverse),
            };
            let mut h = $handle::new_with_context(layout as i32, &ctx).unwrap();
            let spatial = matches!(layout, Layout::Cpu4 | Layout::Cpu4Double);
            h.set_settings(Settings {
                flags: BUILD_THREADED | if spatial { BUILD_SPATIAL_SPLITS } else { 0 },
                ..Default::default()
            }).unwrap();
            if matches!(layout, Layout::Bvh | Layout::Double) {
                h.build_indexed(&vertices, &faces, Quality::High).unwrap();
            } else {
                let geometry = $geometry {
                    vertices: Some(&records),
                    vertex_count: vertices.len(),
                    vertex_stride: 32,
                    indices: (!spatial).then_some(faces.as_slice()),
                    prim_count: N,
                };
                let quality = if spatial { Quality::Default } else { Quality::High };
                h.build_strided(geometry, quality).unwrap();
            }
            let end = $input.iter().position(|x| *x == b'\n').unwrap();
            let expected = std::str::from_utf8(&$input[..end]).unwrap();
            let actual = format!("trace {}{}", layout as i32, TRACE.take());
            if actual != expected {
                $diffs.push(format!("{layout:?} Rust {actual}, C {expected}"));
            }
            $input = &$input[end + 1..];
            assert_eq!(
                h.sah_cost().unwrap().to_bits(),
                u64::from_ne_bytes(read(&mut $input)),
                "{layout:?}"
            );
            $check(&mut $input, &h);
        }
    }};
}

#[test]
fn indexed_and_strided_hq_builds_follow_handle_scheduler() {
    let bytes = oracle();
    let mut input = bytes.as_slice();
    let mut diffs = Vec::new();
    cases!(
        SingleHandle,
        SingleGeometry,
        f32,
        u32,
        [Bvh, Cpu4, Cpu8],
        cpu::single::check,
        input,
        diffs
    );
    cases!(
        DoubleHandle,
        DoubleGeometry,
        f64,
        u64,
        [Double, Cpu4Double],
        inspect::check,
        input,
        diffs
    );
    assert!(input.is_empty());
    assert!(diffs.is_empty(), "{}", diffs.join("\n"));
}
