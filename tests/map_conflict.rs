use std::{fs, panic::AssertUnwindSafe, process::Command};
use tinybvh_rust::{self as single, double};

#[test]
fn opacity_reconversion() {
    let exe = format!("target/map-conflict-{}", std::process::id());
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/map_conflict.cpp",
                "-o",
                &exe
            ])
            .status()
            .unwrap()
            .success()
    );
    let out = Command::new(&exe).output().unwrap();
    fs::remove_file(&exe).unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let mut records = out.stdout.into_iter();
    let a = vec![1; 34];
    let b = a.clone();
    macro_rules! check {
        ($api:ident, $make:expr, $has:expr) => {{
            let mesh: Vec<$api::Triangle> = (0..17)
                .map(|i| {
                    let x = (2 * i) as _;
                    [[x, 0., 0.], [x + 1., 0., 0.], [x, 1., 0.]]
                })
                .collect();
            for mode in 0..6 {
                let mut binary = $api::Bvh::build_with_threads(&mesh, 1);
                if mode != 5 {
                    binary.set_opacity_micro_maps(&a, 1);
                }
                let mut tree = ($make)(binary);
                if mode == 1 {
                    tree.set_opacity_micro_maps(&a, 2);
                } else {
                    tree.set_opacity_micro_maps(&b, 1);
                }
                match mode {
                    2 => tree.set_opacity_micro_maps(&[], 0),
                    3 => tree.set_opacity_micro_maps(&a, 1),
                    4 => tree.set_opacity_micro_maps(&a[1..], 1),
                    _ => {}
                }
                let expected = records.next().unwrap();
                assert_eq!(expected, [2, 2, 1, 1, 2, 1][mode]);
                let result = std::panic::catch_unwind(AssertUnwindSafe(|| tree.optimize(1, 8)));
                let actual = match result {
                    Ok(()) => u8::from(($has)(&tree)),
                    Err(err) => {
                        let message = err
                            .downcast_ref::<&str>()
                            .copied()
                            .or_else(|| err.downcast_ref::<String>().map(String::as_str))
                            .unwrap();
                        assert!(
                            message.contains("source and target have different opacity micromaps."),
                            "{message}"
                        );
                        2
                    }
                };
                assert_eq!(actual, expected, "{} mode {mode}", stringify!($make));
            }
        }};
    }
    macro_rules! cpu {
        ($api:ident,$width:literal) => {
            check!(
                $api,
                |b| $api::DynamicMbvh::<$width>::from_bvh(b, 0, false, 1),
                |t: &$api::DynamicMbvh<$width>| t.wide().has_opacity_micro_maps()
            );
        };
    }
    macro_rules! packed {
        ($api:ident,$ty:ty,$make:expr) => {
            check!($api, $make, |t: &$ty| t.packed().has_opacity_micro_maps());
        };
    }
    macro_rules! pair {
        ($api:ident) => {
            cpu!($api, 4);
            cpu!($api, 8);
            packed!($api, $api::DynamicCpuBvh<4>, |b| {
                $api::DynamicCpuBvh::<4>::from_bvh(b, 1)
            });
            packed!($api, $api::DynamicCpuBvh<8>, |b| {
                $api::DynamicCpuBvh::<8>::from_bvh(b, 1)
            });
        };
    }
    pair!(single);
    pair!(double);
    packed!(single, single::DynamicGpuBvh, |b| {
        single::DynamicGpuBvh::from_bvh(b, 1)
    });
    packed!(single, single::DynamicGpu4Bvh, |b| {
        single::DynamicGpu4Bvh::from_bvh(b, 1)
    });
    packed!(single, single::DynamicAmd4Bvh, |b| {
        single::DynamicAmd4Bvh::from_bvh(b, 1)
    });
    packed!(single, single::DynamicAmd8Bvh, |b| {
        single::DynamicAmd8Bvh::from_bvh(b, 1)
    });
    packed!(single, single::DynamicCwBvh, |b| {
        single::DynamicCwBvh::from_bvh(b, 1, Default::default())
    });
    assert_eq!(records.next(), None);
}
