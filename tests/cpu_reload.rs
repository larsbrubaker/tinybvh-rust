use std::{fs, path::Path, process::Command};

macro_rules! cases {
    ($module:path,$float:ty,$index:ty) => {
        use $module as b;
        fn compare<const M: usize>(dir: &Path) {
            let result = Command::new(dir.join("oracle"))
                .current_dir(dir)
                .args([size_of::<$float>().to_string(), M.to_string()])
                .output()
                .unwrap();
            assert!(result.status.success());
            let read = |name: &str| fs::read(dir.join(name)).unwrap();
            let old = read("old");
            let new = read("new");
            let other = read("other");
            let binary = read("binary");
            let maps: Vec<_> = (0..74)
                .map(|i| if i / 2 % 2 == 1 { u32::MAX } else { 0 })
                .collect();
            let mut dst = b::CpuBvh::<M>::load(&old).unwrap();
            dst.set_opacity_micro_maps(&maps, 8);
            let mut expected = result.stdout.as_slice();
            let mut check = |bytes: &[u8], count: $index, success: bool, masked: bool| {
                if !masked {
                    dst.set_opacity_micro_maps(&[], 0);
                }
                let before = dst.lines().to_vec();
                let ok = dst.reload(bytes, count).is_ok();
                assert_eq!(ok, success);
                if !ok {
                    assert_eq!(before, dst.lines());
                }
                let mut row = vec![ok as u8, dst.has_opacity_micro_maps() as u8];
                for i in 0..38 {
                    let mut ray =
                        b::Ray::new([(2 * i) as $float + 0.125, 0.25, 3.], [0., 0., -1.], 7.);
                    row.push(dst.is_occluded(&ray) as u8);
                    row.extend(dst.intersect(&mut ray).to_ne_bytes());
                    for v in [ray.hit.t, ray.hit.u, ray.hit.v] {
                        row.extend(v.to_ne_bytes());
                    }
                    row.extend(ray.hit.prim.to_ne_bytes());
                    row.extend(ray.hit.inst.to_ne_bytes());
                }
                let (cpp, rest) = expected.split_at(row.len());
                assert_eq!(row, cpp);
                expected = rest;
            };
            check(&new, 17, false, true);
            if size_of::<$index>() == 8 {
                check(&new, ((1u64 << 32) + 37) as $index, false, true);
            }
            check(&binary, 37, false, true);
            check(&other, 37, false, true);
            check(&new, 37, true, true);
            check(&old, 37, false, true);
            check(&old, 17, true, false);
            assert!(expected.is_empty());

            // The C++ reader trusts the map length and payload. Reject both
            // invalid inputs before replacing any part of the Rust tree.
            dst.set_opacity_micro_maps(&maps[..73], 8);
            let lines = dst.lines().to_vec();
            assert!(dst.reload(&new, 37).is_err());
            assert!(dst.has_opacity_micro_maps());
            assert_eq!(lines, dst.lines());
            dst.set_opacity_micro_maps(&[], 0);
            for cut in [0, 3, 4, 4 + size_of::<$index>() - 1, new.len() - 1] {
                assert!(dst.reload(&new[..cut], 37).is_err());
                assert_eq!(lines, dst.lines());
            }
        }
        pub fn run(dir: &Path) {
            compare::<4>(dir);
            compare::<8>(dir);
        }
    };
}
mod single {
    use super::*;
    cases!(tinybvh_rust, f32, u32);
}
mod double {
    use super::*;
    cases!(tinybvh_rust::double, f64, u64);
}
#[test]
fn native_reload_preserves_runtime_state() {
    let dir = std::env::current_dir()
        .unwrap()
        .join(format!("target/cpu-reload-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    assert!(
        Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
            .args([
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-Icpp-reference",
                "tests/cpu_reload.cpp",
                "-o"
            ])
            .arg(dir.join("oracle"))
            .status()
            .unwrap()
            .success()
    );
    single::run(&dir);
    double::run(&dir);
    fs::remove_dir_all(dir).unwrap();
}
