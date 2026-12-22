use std::{io::Read, process::Command, sync::Mutex};
use tinybvh_rust::{BuildSettings, BvhContext, CpuKernel};

macro_rules! comparison {
    ($module:ident, $float:ty, $index:ty, $lib:path) => {
        mod $module {
            use super::*;
            use $lib as b;
            type Float = $float;
            include!("support/dynamic_snapshot.rs");

            pub fn compare<const M: usize>(input: &mut &[u8]) {
                let n = 32768;
                let original = mesh(n);
                let mut moved = original.clone();
                for p in moved.as_flattened_mut() {
                    p[2] -= p[1] / 4.;
                }
                let trace = Mutex::new(Vec::new());
                let reverse = |count: u32, body: &(dyn Fn(u32) + Sync)| {
                    trace.lock().unwrap().push(count);
                    (0..count).rev().for_each(body);
                };
                let ctx = BvhContext {
                    spawn: None,
                    barrier: None,
                    parallel_for: Some(&reverse),
                };
                // The same triangle stream with identity indices and padded
                // vertex records must produce the same loops and packed bytes.
                let faces: Vec<[$index; 3]> = (0..n)
                    .map(|i| std::array::from_fn(|j| (3 * i + j) as $index))
                    .collect();
                let records: Vec<u8> = moved
                    .as_flattened()
                    .iter()
                    .flat_map(|&[x, y, z]| [x, y, z, 0.])
                    .flat_map(Float::to_ne_bytes)
                    .collect();
                let slice = b::VertexSlice::new(&records, n * 3, 4 * size_of::<Float>()).unwrap();
                let mut tree = b::DynamicCpuBvh::<M>::build(
                    &original,
                    BuildSettings {
                        threads: 4,
                        simd: None,
                        ..Default::default()
                    },
                );
                tree.set_kernel(CpuKernel::Scalar);
                for stage in ["refit", "optimize"] {
                    if stage == "refit" {
                        tree.refit_with_context(&moved, &ctx);
                    } else {
                        tree.optimize_with_context(2, 3, &ctx);
                    }
                    let mut expected = Vec::new();
                    loop {
                        let mut bytes = [0; 4];
                        input.read_exact(&mut bytes).unwrap();
                        let count = u32::from_ne_bytes(bytes);
                        if count == 0 {
                            break;
                        }
                        expected.push(count);
                    }
                    assert!(!expected.is_empty());
                    let actual = std::mem::take(&mut *trace.lock().unwrap());
                    assert_eq!(actual, expected, "{} CPU{M} {stage}", stringify!($float));
                    let start = *input;
                    snapshot(input, tree.packed(), n, stage);
                    if stage == "refit" {
                        tree.refit_indexed_with_context(moved.as_flattened(), &faces, &ctx);
                        assert_eq!(std::mem::take(&mut *trace.lock().unwrap()), expected);
                        let mut replay = start;
                        snapshot(&mut replay, tree.packed(), n, "indexed");
                        tree.refit_strided_with_context(slice, Some(&faces), &ctx);
                        assert_eq!(std::mem::take(&mut *trace.lock().unwrap()), expected);
                        let mut replay = start;
                        snapshot(&mut replay, tree.packed(), n, "strided");
                    }
                }
            }
        }
    };
}
comparison!(single, f32, u32, tinybvh_rust);
comparison!(double, f64, u64, tinybvh_rust::double);

#[test]
fn reverse_loops_for_packed_refit_and_optimize() {
    let exe = format!("target/cpu-refit-context-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-pthread",
                "-ffp-contract=off",
                "-Icpp-reference",
                "tests/cpu_refit_context.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let out = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut input = out.stdout.as_slice();
    single::compare::<4>(&mut input);
    single::compare::<8>(&mut input);
    double::compare::<4>(&mut input);
    double::compare::<8>(&mut input);
    assert!(input.is_empty());
}
