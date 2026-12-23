use std::process::Command;
use tinybvh_rust::{BuildSettings, SahCosts};

macro_rules! cases {
    ($module:path,$float:ty,$index:ty) => {
        use $module as b;
        const PRECISION: &str = stringify!($float);
        include!("support/mbvh_snapshot.rs");

        pub fn run<const M: usize>(input: &mut &[u8]) {
            let mesh: Vec<b::Triangle> = (0..37)
                .map(|i| {
                    let x = i as $float;
                    [[x, 0., 0.], [x + 0.5, 0., 0.], [x, 1., 0.]]
                })
                .collect();
            let faces: Vec<[$index; 3]> = (0..37).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
            let settings = BuildSettings {
                simd: None,
                threads: 1,
                costs: SahCosts {
                    traversal: 2.5,
                    intersection: 0.625,
                },
                ..Default::default()
            };
            let mut external = b::Bvh::build_indexed_configured(
                mesh.as_flattened(),
                &faces,
                BuildSettings {
                    costs: SahCosts {
                        traversal: 0.75,
                        intersection: 2.25,
                    },
                    ..settings
                },
            );
            external.set_opacity_micro_maps(&[1; 37], 1);
            let options = b::WideOptions {
                costs: settings.costs,
                leaf_limit: 3,
                quads: true,
                threads: 1,
                probabilities: None,
            };
            check(&b::MbvhSlot::<M>::default(), 0, input);
            let mut wide = b::MbvhSlot::<M>::from_bvh(&external, options);
            check(&wide, 1, input);
            let address = wide.wide().unwrap().nodes().as_ptr();
            {
                let mut alias = b::MbvhSlot::reference_from(&wide);
                assert_eq!(alias.wide().unwrap().nodes().as_ptr(), address);
                assert!(std::ptr::eq(alias.binary().unwrap(), &external));
                check(&alias, 2, input);
                alias.drop_reference();
                check(&alias, 3, input);
            }
            let mut moved = wide.release_ownership().unwrap();
            assert_eq!(moved.wide().unwrap().nodes().as_ptr(), address);
            check(&moved, 4, input);
            check(&wide, 5, input);
            assert!(wide.release_ownership().is_none());
            check(&wide, 6, input);
            wide.rebuild(&mesh, settings);
            check(&wide, 7, input);
            {
                let mut alias = b::MbvhSlot::reference_from(&wide);
                check(&alias, 8, input);
                alias.drop_reference();
                check(&alias, 9, input);
            }
            wide = moved.release_ownership().unwrap();
            check(&wide, 10, input);
            check(&moved, 11, input);
            wide.rebuild(&mesh, settings);
            check(&wide, 12, input);
            check(&b::MbvhSlot::<M>::from_bvh(&external, options), 13, input);
            let mut alias = b::MbvhSlot::reference_from(&wide);
            let released = alias.release_ownership().unwrap();
            assert!(std::ptr::eq(
                wide.binary().unwrap(),
                released.binary().unwrap()
            ));
            check(&alias, 14, input);
            assert!(alias.release_ownership().is_none());
            check(&alias, 15, input);
            check(&wide, 16, input);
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
fn both_layers_match_through_moves_borrows_and_rebuilds() {
    let exe = format!("target/mbvh-ownership-{}", std::process::id());
    let mut compiler = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()));
    if std::env::var_os("TINYBVH_OPTIMIZER_ASAN").is_some() {
        compiler.args(["-fsanitize=address", "-fno-omit-frame-pointer", "-g"]);
    }
    assert!(compiler
        .args([
            "-std=c++17",
            "-O2",
            "-ffp-contract=off",
            "-pthread",
            "-Icpp-reference",
            "tests/mbvh_ownership.cpp",
            "-o",
            &exe
        ])
        .status()
        .unwrap()
        .success());
    let result = Command::new(&exe).output().unwrap();
    std::fs::remove_file(exe).unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let mut bytes = result.stdout.as_slice();
    single::run::<4>(&mut bytes);
    single::run::<8>(&mut bytes);
    double::run::<4>(&mut bytes);
    double::run::<8>(&mut bytes);
    assert!(bytes.is_empty());
}

// After a borrowed binary is detached, CopyBasePropertiesFrom keeps the
// wide receiver's map. The binary layer of the next Build starts unmapped.
#[test]
fn gpu_cache_inherits_wide_resolution_after_release() {
    use tinybvh_rust::{Bvh, Gpu4Bvh, MbvhSlot, WideOptions};
    let mesh: Vec<_> = (0..37)
        .map(|i| {
            let x = i as f32;
            [[x, 0., 0.], [x + 0.5, 0., 0.], [x, 1., 0.]]
        })
        .collect();
    let mut binary = Bvh::build_with_threads(&mesh, 1);
    binary.set_opacity_micro_maps(&[1; 74], 8);
    let mut slot = MbvhSlot::<4>::from_bvh(&binary, WideOptions::default());
    drop(slot.release_ownership().unwrap());
    let mut receiver = MbvhSlot::reference_from(&slot);
    for expected in [8u32, 8, 0] {
        if expected == 0 {
            receiver.drop_reference();
        }
        receiver.rebuild(&mesh, BuildSettings::default());
        let tree = receiver.binary().unwrap();
        assert!(!tree.has_opacity_micro_maps());
        let gpu = Gpu4Bvh::from_wide(tree, receiver.wide().unwrap());
        let mut saved = Vec::new();
        gpu.save(&mut saved).unwrap();
        assert_eq!(&saved[188..192], &expected.to_ne_bytes());
        assert_eq!(&saved[192..200], &[0; 8]);
        drop(receiver.release_ownership().unwrap());
    }
}
