use std::{cell::RefCell, fmt::Write, process::Command};
use tinybvh_rust::{c_api::*, BvhContext, CpuKernel};

#[path = "support/kernels.rs"]
#[allow(dead_code)]
mod kernels;

#[path = "support/c_optimizer_alloc.rs"]
mod opt_alloc;
fn oracle() -> Vec<u8> {
    let exe = format!("target/c-maintenance-hooks-{}", std::process::id());
    let obj = format!("{exe}.o");
    assert!(
        Command::new(std::env::var_os("CC").unwrap_or_else(|| "cc".into()))
            .args([
                "-std=c11",
                "-O2",
                "-ffp-contract=off",
                "-Icpp-reference",
                "-c",
                "tests/c_maintenance_hooks.c",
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

const N: usize = 16_537;

macro_rules! cases {
    ($handle:ident, $f:ty, [$($layout:ident),+], $check:path, $input:ident, $diffs:ident) => {{
        let scene = |moved: bool| -> Vec<_> {
            (0..N)
                .map(|i| {
                    let shift = if moved && i % 13 == 0 { 32 } else { 0 };
                    std::array::from_fn(|k| {
                        [
                            ((i % 173) * 4 + usize::from(k == 1) + shift) as $f,
                            ((i / 173) * 4 + usize::from(k == 2)) as $f,
                            (i % 7) as $f * 0.125 + if moved { 2. } else { 0. },
                        ]
                    })
                })
                .collect()
        };
        let original = scene(false);
        let moved = scene(true);
        for layout in [$(Layout::$layout),+] {
            let ctx = BvhContext {
                parallel_for: Some(&reverse),
                ..BvhContext::serial()
            };
            let mut h = $handle::new_with_context(layout as i32, &ctx).unwrap();
            h.set_settings(Settings {
                flags: BUILD_THREADED | BUILD_KEEP_SPLITTING,
                optimize_iterations: 2,
                ..Default::default()
            })
            .unwrap();
            let steps = if matches!(layout, Layout::Bvh | Layout::Double) { 5 } else { 8 };
            for step in 0..steps {
                match step {
                    0 => h.build(&original, Quality::Default),
                    1 => h.refit(&moved),
                    2 => h.optimize(0),
                    3 => h.refit(&original),
                    5 | 7 => {
                        let mut settings = h.settings();
                        settings.flags ^= BUILD_THREADED;
                        settings.flags &= !BUILD_POST_OPTIMIZE;
                        h.set_settings(settings).unwrap();
                        h.refit(if step == 5 { &moved } else { &original })
                    }
                    6 => h.build(&moved, Quality::Default),
                    _ => {
                        let mut settings = h.settings();
                        settings.flags |= BUILD_POST_OPTIMIZE;
                        h.set_settings(settings).unwrap();
                        h.build(&original, Quality::Default)
                    }
                }
                .unwrap();
                let end = $input.iter().position(|x| *x == b'\n').unwrap();
                let expected = std::str::from_utf8(&$input[..end]).unwrap();
                let actual = format!("trace {} {step}{}", layout as i32, TRACE.take());
                if actual != expected {
                    $diffs.push(format!(
                        "{layout:?} step {step}: Rust {actual}, C {expected}"
                    ));
                }
                $input = &$input[end + 1..];
                assert_eq!(
                    h.sah_cost().unwrap().to_bits(),
                    u64::from_ne_bytes(read(&mut $input)),
                    "{layout:?} step {step}"
                );
                $check(&mut $input, &h);
            }
        }
    }};
}

#[test]
fn refit_optimize_and_restore_follow_handle_scheduler() {
    let bytes = oracle();
    let mut input = bytes.as_slice();
    let mut diffs = Vec::new();
    cases!(
        SingleHandle,
        f32,
        [Bvh, Cpu4, Cpu8],
        cpu::single::check,
        input,
        diffs
    );
    cases!(
        DoubleHandle,
        f64,
        [Double, Cpu4Double],
        inspect::check,
        input,
        diffs
    );
    opt_alloc::run(&mut input);
    assert!(input.is_empty());
    assert!(diffs.is_empty(), "{}", diffs.join("\n"));
}
