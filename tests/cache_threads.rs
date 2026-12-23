use std::{fs, process::Command};
use tinybvh_rust::{BuildSettings, BvhContext};

macro_rules! cases {
    ($module:path,$float:ty) => {
        use super::*;
        use $module as b;

        fn check(
            tree: &b::Bvh<'_>,
            expected: &mut std::slice::Iter<'_, u8>,
            label: &str,
            embed: bool,
        ) -> Vec<u8> {
            let mut image = Vec::new();
            tree.save(&mut image, embed).unwrap();
            let at = 4 + size_of::<$float>() + 8 + size_of::<$float>();
            assert_eq!(
                image[at],
                *expected.next().unwrap(),
                "{} {label}",
                stringify!($float)
            );
            image
        }
        pub fn run(expected: &mut std::slice::Iter<'_, u8>) {
            let mesh: Vec<b::Triangle> = (0..50000)
                .map(|i| {
                    let x = (i % 223) as $float;
                    let y = (i / 223) as $float;
                    [[x, y, 0.], [x + 0.5, y, 0.], [x, y + 0.5, 0.]]
                })
                .collect();
            for n in [19, 49999, 50000] {
                for method in ["quick", "binned", "sweep", "hploc", "spatial"] {
                    for threads in [1, 0] {
                        let settings = BuildSettings {
                            simd: None,
                            use_full_sweep: method == "sweep",
                            use_hploc: method == "hploc",
                            use_spatial_splits: method == "spatial",
                            threads,
                            ..Default::default()
                        };
                        let tree = if method == "quick" {
                            b::Bvh::build_quick_with_threads(&mesh[..n], threads)
                        } else {
                            b::Bvh::build_configured(&mesh[..n], settings)
                        };
                        let label = format!("{method} n={n} threads={threads}");
                        let image = check(&tree, expected, &label, n == 19);
                        if n != 19 {
                            continue;
                        }
                        check(&b::Bvh::load(&image).unwrap(), expected, "load", false);
                        let verbose = b::VerboseBvh::from_bvh(&tree);
                        check(
                            &b::Bvh::from_verbose(&verbose).unwrap(),
                            expected,
                            "fresh conversion",
                            false,
                        );
                        let edited = verbose.to_bvh();
                        check(&edited, expected, "round trip", false);
                        let mut slot = b::BvhSlot::from(edited);
                        slot.rebuild_quick(&mesh[..n], settings);
                        check(slot.tree().unwrap(), expected, "quick rebuild", false);
                    }
                }
            }
            for fresh in [false, true] {
                let settings = BuildSettings {
                    simd: None,
                    threads: 1,
                    ..Default::default()
                };
                let mut slot = b::BvhSlot::default();
                if !fresh {
                    slot.rebuild(&mesh[..19], settings);
                }
                slot.rebuild(
                    &mesh[..1],
                    BuildSettings {
                        use_full_sweep: true,
                        ..settings
                    },
                );
                check(slot.tree().unwrap(), expected, "singleton sweep", false);
            }
            let tree = b::Bvh::build_configured_with_context(
                &mesh,
                BuildSettings {
                    threads: 0,
                    simd: None,
                    ..Default::default()
                },
                &BvhContext::serial(),
            );
            check(&tree, expected, "serial context", false);
        }
    };
}
mod single {
    cases!(tinybvh_rust, f32);
}
mod double {
    cases!(tinybvh_rust::double, f64);
}

#[test]
fn binary_threaded_build_flag() {
    let dir = std::path::PathBuf::from(format!("target/cache-threads-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let exe = dir.canonicalize().unwrap().join("oracle");
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-O2",
                "-std=c++17",
                "-pthread",
                "-ffp-contract=off",
                "-Icpp-reference",
                "tests/cache_threads.cpp",
                "-o"
            ])
            .arg(&exe)
            .status()
            .unwrap()
            .success()
    );
    let result = Command::new(exe).current_dir(&dir).output().unwrap();
    fs::remove_dir_all(dir).unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(result.stdout.len(), 146);
    let mut expected = result.stdout.iter();
    single::run(&mut expected);
    double::run(&mut expected);
    assert_eq!(expected.len(), 0);
}
